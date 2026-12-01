"""Summarise the K-fold cross-validation of scripts/run_cv.sh.

For every dataset and method it reports
  1. mean ± std over the folds of the per-fold metrics (compute_metrics.py on each fold's test set),
  2. the pooled metrics (all folds' predictions scored together; every child is tested exactly once) with a 95%
     child-level bootstrap confidence interval (children are resampled, since all clips of a child share its
     labels and are not independent),
  3. child-level accuracy of the per-child labels (disorder, SSD subtype, age group, gender, native language): the
     majority vote of a child's clip predictions against the child's label,
  4. paired comparison of every method with KidSpeak: the difference on each fold (and on how many folds it is
     better), and the pooled difference with a paired child-level bootstrap CI and two-sided p-value.

    python scripts/summarize_cv.py --num_folds 5            # -> outputs/cv5/cv_results.{md,json}
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import jiwer
import numpy as np
from whisper.normalizers import EnglishTextNormalizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compute_metrics import (TRANSCRIPTION_PREFIXES, age_group, binary_disorder_label, compute_metrics,  # noqa: E402
                             disorder_type, gender_label, load_prompts, parse_age, strip_prefix)

DATASETS = {'ultrasuite': 'UltraSuite', 'enni': 'ENNI', 'english_children': 'English children'}
METRICS = [  # (key, header, lower is better)
    ('binary_disorder_balanced_acc', 'Disorder bal. acc', False), ('multi_disorder_acc', 'SSD subtype acc', False),
    ('age_acc', 'Age acc', False), ('age_group_acc', 'Age-group acc', False), ('gender_acc', 'Gender acc', False),
    ('dialect_acc', 'Native-lang. acc', False), ('wer', 'WER ↓', True), ('cer', 'CER ↓', True),
]
CHILD_TASKS = [('binary_disorder', 'Disorder bal. acc'), ('multi_disorder', 'SSD subtype acc'),
               ('age_group', 'Age-group acc'), ('gender', 'Gender acc'), ('dialect', 'Native-lang. acc')]
REFERENCE = 'KidSpeak'


def methods(cv, ks_epoch, bl_epoch):
    """name -> fold -> directory with <dataset>.jsonl and <dataset>.metrics.json."""
    m = {REFERENCE: lambda k: f'outputs/{cv}/fold_{k}/kidspeak/epoch_{ks_epoch}/test'}
    for model, name in [('qwen2.5-omni', 'Qwen2.5-Omni'), ('af3', 'Audio Flamingo 3'), ('kimi-audio', 'Kimi-Audio')]:
        m[f'{name} LoRA'] = lambda k, model=model: f'outputs/baselines/{cv}/fold_{k}/{model}_lora/epoch_{bl_epoch}/test'
    for model, name in [('qwen2.5-omni', 'Qwen2.5-Omni'), ('af3', 'Audio Flamingo 3'), ('kimi-audio', 'Kimi-Audio')]:
        m[f'{name} zero-shot'] = lambda k, model=model: f'outputs/baselines/{cv}/fold_{k}/{model}/test'
    return m


def score_records(records, prompts, speaker_of, normalize):
    """Per child: task -> list of (pred label, ref label); 'wer' / 'cer' -> [errors, reference length]."""
    child = defaultdict(lambda: defaultdict(list))
    for r in records:
        q, pred, gt, spk = r['question'], r['prediction'], r['answer'], speaker_of[r['audio']]
        if q in prompts['gender']:
            child[spk]['gender'].append((gender_label(pred), gender_label(gt)))
        elif q in prompts['dialect']:
            key = 'the speaker sounds to be '
            clean = lambda t: ''.join(c for c in t.lower().split(key, 1)[1] if c.isalpha() or c == ' ').strip() \
                if key in t.lower() else None
            child[spk]['dialect'].append((clean(pred), clean(gt)))
        elif q in prompts['binary_disorder']:
            child[spk]['binary_disorder'].append((binary_disorder_label(pred, prompts),
                                                  binary_disorder_label(gt, prompts)))
        elif q in prompts['multi_disorder']:
            child[spk]['multi_disorder'].append((disorder_type(pred), disorder_type(gt)))
        elif q in prompts['age']:
            p, g = parse_age(pred), parse_age(gt)
            if g is not None:
                child[spk]['age'].append((p, g))
                child[spk]['age_group'].append((age_group(p) if p is not None else None, age_group(g)))
        elif q in prompts['transcription']:
            ref = strip_prefix(gt, TRANSCRIPTION_PREFIXES[:1])
            if not ref:
                continue
            ref, hyp = normalize(ref), normalize(strip_prefix(pred, TRANSCRIPTION_PREFIXES) or '')
            if not ref.strip():
                continue
            w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
            child[spk]['wer'].append((w.substitutions + w.deletions + w.insertions, len(ref.split())))
            child[spk]['cer'].append((c.substitutions + c.deletions + c.insertions, len(ref)))
    for spk in child:
        for task in list(child[spk]):
            if task not in ('wer', 'cer'):
                child[spk][task] = [(p, g) for p, g in child[spk][task] if g is not None]
    return child


class ChildStats:
    """Per-child sufficient statistics, so that a bootstrap resample is a weighted sum over children."""

    def __init__(self, child, children):
        self.children = children
        self.stats = {}
        for task in ['gender', 'multi_disorder', 'dialect', 'age', 'age_group']:
            self.stats[f'{task}_acc'] = np.array([[sum(p == g for p, g in child[c][task]), len(child[c][task])]
                                                  for c in children], dtype=float)
        bd = []  # per child: correct / total of the disorder class and of the typical class
        for c in children:
            pairs = child[c]['binary_disorder']
            row = []
            for cls in ('disorder', 'typical'):
                sel = [(p, g) for p, g in pairs if g == cls]
                row += [sum(p == g for p, g in sel), len(sel)]
            bd.append(row)
        self.stats['binary_disorder_balanced_acc'] = np.array(bd, dtype=float)
        for m in ('wer', 'cer'):
            self.stats[m] = np.array([[sum(e for e, _ in child[c][m]), sum(n for _, n in child[c][m])]
                                      for c in children], dtype=float)

    def value(self, key, weights):
        s = self.stats[key]
        if key == 'binary_disorder_balanced_acc':
            t = weights @ s
            recalls = [t[0] / t[1] if t[1] else None, t[2] / t[3] if t[3] else None]
            recalls = [r for r in recalls if r is not None]
            return 100 * sum(recalls) / len(recalls) if recalls else None
        num, den = weights @ s
        return 100 * num / den if den else None

    def has(self, key):
        s = self.stats[key]
        return (s[:, 3].sum() + s[:, 1].sum() if key == 'binary_disorder_balanced_acc' else s[:, 1].sum()) > 0


def child_level_acc(child, task):
    """Majority vote of a child's predictions vs. the child's label (balanced accuracy for the disorder task)."""
    votes = []
    for c, tasks in child.items():
        pairs = tasks.get(task, [])
        if not pairs:
            continue
        ref = Counter(g for _, g in pairs).most_common(1)[0][0]
        pred = Counter(p for p, _ in pairs).most_common(1)[0][0]
        votes.append((pred, ref))
    if not votes:
        return None, 0
    if task == 'binary_disorder':
        recalls = [np.mean([p == g for p, g in votes if g == cls]) for cls in {g for _, g in votes}]
        return 100 * float(np.mean(recalls)), len(votes)
    return 100 * float(np.mean([p == g for p, g in votes])), len(votes)


def fmt(x, nd=1):
    return '–' if x is None else f'{x:.{nd}f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_folds', type=int, default=5)
    parser.add_argument('--kidspeak_epoch', type=int, default=4, help='0-based index of the evaluated checkpoint')
    parser.add_argument('--baseline_epoch', type=int, default=2)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--prompt_dir', type=str, default='data_prep/prompts')
    args = parser.parse_args()
    cv = f'cv{args.num_folds}'
    folds = range(args.num_folds)
    prompts, normalize = load_prompts(args.prompt_dir), EnglishTextNormalizer()
    rng = np.random.default_rng(0)

    out, md = {}, [f'# {args.num_folds}-fold speaker-disjoint cross-validation\n',
                   'Every child is in the test set of exactly one fold. Accuracies and error rates in %. '
                   'Per-fold: mean ± std over the folds. Pooled: all folds\' predictions scored together, '
                   'with a 95% child-level bootstrap CI.\n']
    all_methods = methods(cv, args.kidspeak_epoch, args.baseline_epoch)
    for ds, title in DATASETS.items():
        speaker_of = {}
        for k in folds:
            with open(f'dataset/json_{cv}/fold_{k}/{ds}_test.json') as f:
                speaker_of.update({s['audio_name']: s['speaker'] for s in json.load(f)})
        per_fold, pooled_child, pooled, n_folds = {}, {}, {}, {}
        for name, path_of in all_methods.items():
            done = [k for k in folds if os.path.exists(os.path.join(path_of(k), f'{ds}.metrics.json'))]
            if not done:
                continue
            per_fold[name] = {}
            records = []
            for k in done:
                with open(os.path.join(path_of(k), f'{ds}.metrics.json')) as f:
                    per_fold[name][k] = json.load(f)
                with open(os.path.join(path_of(k), f'{ds}.jsonl')) as f:
                    records += [json.loads(line) for line in f if line.strip()]
            pooled[name] = compute_metrics(records, prompts)
            pooled_child[name] = score_records(records, prompts, speaker_of, normalize)
            n_folds[name] = len(done)
        if not per_fold:
            continue
        cols = [(k, h, low) for k, h, low in METRICS if any(k in r for r in pooled.values())]
        ref_pooled = next(iter(pooled.values()))
        majority = {k[:-len('_majority_baseline')] + '_acc': v for k, v in ref_pooled.items()
                    if k.endswith('_majority_baseline')}
        majority['binary_disorder_balanced_acc'] = 50.0
        n_children = len(set(speaker_of.values()))
        md.append(f'\n## {title} ({n_children} children)\n')

        # 1 + 2: per-fold mean ± std and pooled with CI
        md.append('**Per-fold mean ± std**\n')
        md.append('| | folds | ' + ' | '.join(h for _, h, _ in cols) + ' |')
        md.append('|---|---:|' + '---:|' * len(cols))
        md.append('| Majority class (pooled) | | ' + ' | '.join(fmt(majority.get(k)) for k, _, _ in cols) + ' |')
        ds_out = {'per_fold': per_fold, 'pooled': {}, 'child_level': {}, 'paired_vs_kidspeak': {}}
        for name in per_fold:
            cells = []
            for key, _, _ in cols:
                v = [per_fold[name][k][key] for k in per_fold[name] if key in per_fold[name][k]]
                cells.append(f'{np.mean(v):.1f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.1f}' if v else '–')
            md.append(f'| {name} | {n_folds[name]} | ' + ' | '.join(cells) + ' |')

        # each method's CI resamples the children it was tested on (methods may have finished different folds)
        md.append('\n**Pooled over folds (95% child-level bootstrap CI)**\n')
        md.append('| | ' + ' | '.join(h for _, h, _ in cols) + ' |')
        md.append('|---|' + '---:|' * len(cols))

        def boot_weights(n):
            idx = rng.integers(0, n, size=(args.bootstrap, n))
            return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(float)

        for name, child in pooled_child.items():
            s_all = ChildStats(child, sorted(child))
            weights = boot_weights(len(s_all.children))
            cells = []
            for key, _, _ in cols:
                if key not in pooled[name] or not s_all.has(key):
                    cells.append('–')
                    continue
                b = np.array([s_all.value(key, w) for w in weights], dtype=float)
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                cells.append(f'{pooled[name][key]:.1f} [{lo:.1f}, {hi:.1f}]')
                ds_out['pooled'].setdefault(name, {})[key] = {'value': pooled[name][key], 'ci': [lo, hi]}
            md.append(f'| {name} | ' + ' | '.join(cells) + ' |')

        # 3: child-level majority vote
        ccols = [(t, h) for t, h in CHILD_TASKS if any(child_level_acc(c, t)[1] for c in pooled_child.values())]
        if ccols:
            md.append('\n**Child level (majority vote of each child\'s clips; disorder: balanced accuracy)**\n')
            counts = {t: max(child_level_acc(c, t)[1] for c in pooled_child.values()) for t, _ in ccols}
            md.append('| | ' + ' | '.join(f'{h} ({counts[t]} children)' for t, h in ccols) + ' |')
            md.append('|---|' + '---:|' * len(ccols))
            for name, child in pooled_child.items():
                vals = {t: child_level_acc(child, t)[0] for t, _ in ccols}
                ds_out['child_level'][name] = vals
                md.append(f'| {name} | ' + ' | '.join(fmt(vals[t]) for t, _ in ccols) + ' |')

        # 4: paired comparison with KidSpeak
        if REFERENCE in per_fold and len(per_fold) > 1:
            md.append(f'\n**Paired difference to {REFERENCE}** (method − {REFERENCE}; for WER / CER negative is '
                      'better). Per fold: mean ± std of the fold differences and the number of folds on which '
                      f'the method is better. Pooled: difference on the children both methods were tested on '
                      '[95% paired child-level bootstrap CI], p.\n')
            md.append('| | ' + ' | '.join(h for _, h, _ in cols) + ' |')
            md.append('|---|' + '---:|' * len(cols))
            for name in per_fold:
                if name == REFERENCE:
                    continue
                shared = sorted(set(per_fold[name]) & set(per_fold[REFERENCE]))
                # paired bootstrap over the children both methods were tested on
                both = sorted(set(pooled_child[name]) & set(pooled_child[REFERENCE]))
                s_m, s_r = ChildStats(pooled_child[name], both), ChildStats(pooled_child[REFERENCE], both)
                weights = boot_weights(len(both))
                ones = np.ones(len(both))
                cells = []
                for key, _, low in cols:
                    d = [per_fold[name][k][key] - per_fold[REFERENCE][k][key] for k in shared
                         if key in per_fold[name][k] and key in per_fold[REFERENCE][k]]
                    if not d or not both or not s_m.has(key) or not s_r.has(key):
                        cells.append('–')
                        continue
                    wins = sum((x < 0) if low else (x > 0) for x in d)
                    b = np.array([(s_m.value(key, w) if s_m.value(key, w) is not None else np.nan)
                                  - (s_r.value(key, w) if s_r.value(key, w) is not None else np.nan)
                                  for w in weights], dtype=float)
                    diff = s_m.value(key, ones) - s_r.value(key, ones)
                    lo, hi = np.nanpercentile(b, [2.5, 97.5])
                    p = min(1.0, 2 * min(np.nanmean(b <= 0), np.nanmean(b >= 0)))
                    cells.append(f'{np.mean(d):+.1f} ± {np.std(d, ddof=1) if len(d) > 1 else 0:.1f} '
                                 f'({wins}/{len(d)})<br>{diff:+.1f} [{lo:+.1f}, {hi:+.1f}], p={p:.3f}')
                    ds_out['paired_vs_kidspeak'].setdefault(name, {})[key] = {
                        'fold_diffs': d, 'wins': wins, 'pooled_diff': diff, 'ci': [lo, hi], 'p': p,
                        'children': len(both)}
                md.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        out[ds] = ds_out

    os.makedirs(f'outputs/{cv}', exist_ok=True)
    with open(f'outputs/{cv}/cv_results.md', 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(f'outputs/{cv}/cv_results.json', 'w') as f:
        json.dump(out, f, indent=1, default=float)
    print('\n'.join(md))
    print(f'\n[!] Saved to outputs/{cv}/cv_results.md and .json')


if __name__ == '__main__':
    main()

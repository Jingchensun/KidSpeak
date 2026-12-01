"""Build the KidSpeak instruction-tuning JSON files from the raw corpora.

Every corpus is split 7:3 into train / test at the speaker level (stratified by label), so every child
appears in exactly one split. With --num_folds K, every corpus is instead split into K speaker-disjoint folds
(stratified by the same labels) and one train / test pair is written per fold: fold k is the test set and the
other K-1 folds are the training set, so every child is tested exactly once.

Expected layout under --data_root (audio_name paths in the JSON are relative to it):

    dataset/KIDS/
    ├── ultrasuite_disorder/                    # official UltraSuite downloads (wav + txt + doc only)
    │   ├── core-upx/{doc, core/<spk>/BL*/*.wav}   # 20 children with SSD (+ subtype)
    │   ├── core-uxssd/{doc, core/<spk>/BL*/*.wav} #  8 children with SSD
    │   ├── core-uxtd/{doc, core/<spk>/*.wav}      # 58 typically developing children
    │   ├── labels/{upx,uxssd,uxtd}/               # UltraSuite labels release (speaker / word labels, transcriptions)
    │   └── child_only/                            # written by this script: clips cropped to the child's speech
    ├── talkbank_dataset/v1.3/official_v1.3/
    │   ├── talkbank_childes.csv                # FASA metadata
    │   └── usable/FASA_ENNI/out/<id>/*.mp3 (+ .txt)          # one folder per child
    └── english_children/                       # english_children.zip from https://zenodo.org/records/200495
        ├── english_free_speech/files_cut_by_sentences/<spk>/*.wav
        └── english_words_sentences/<spk>/**/studio_mic/sentences/*.wav

Outputs (in --output_dir): {ultrasuite,enni,english_children}_{train,test}.json,
merged_{train,test}.json and split_stats.json. With --num_folds K, the same files are written to
--output_dir/fold_<k>/ for k = 0 .. K-1, and every sample keeps a "speaker" field (for child-level analysis).

    python data_prep/build_dataset.py --data_root dataset --output_dir dataset/json
    python data_prep/build_dataset.py --data_root dataset --output_dir dataset/json_cv5 --num_folds 5
"""
import argparse
import ast
import copy
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import soundfile as sf

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompts')
SPLITS = ('train', 'test')


def load_prompts(name):
    with open(os.path.join(PROMPT_DIR, name), encoding='utf-8') as f:
        return [line.strip() for line in f]


P = {k: load_prompts(v) for k, v in {
    'what_you_hear': 'whatyouhear.txt',
    'a_what': 'a_whatyouhear.txt',
    'transcribe': 'transctibe_english.txt',
    'dialect': 'dialect.txt',
    'binary_q': 'disorder_binary_q.txt',
    'binary_yes': 'binary_disorder_binary_isdis.txt',
    'binary_no': 'binary_disorder_binary_nodis.txt',
    'multi_q': 'disorder_multi_q.txt',
    'multi_a': 'a_disorder.txt',
    'age_q': 'age_q.txt',
    'age_a': 'age_a.txt',
    'gender_q': 'gender_q.txt',
    'gender_boy': 'gender_boy.txt',
    'gender_girl': 'gender_girl.txt',
}.items()}


def qa(question_key, answer):
    return [{'from': 'human', 'value': random.choice(P[question_key])}, {'from': 'gpt', 'value': answer}]


def speaker_split(speaker_label, seed, test_ratio=0.3):
    """Stratified speaker-level train / test split. `speaker_label` maps speaker -> stratum (e.g. TD / SLI).

    Within each stratum, round(n * test_ratio) speakers go to test, and at least one if the stratum has
    two or more speakers.
    """
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for spk, label in sorted(speaker_label.items()):
        by_label[label].append(spk)
    assignment = {}
    for label in sorted(by_label):
        spks = by_label[label]
        rng.shuffle(spks)
        n = len(spks)
        n_test = max(1, round(n * test_ratio)) if n >= 2 else 0
        for i, spk in enumerate(spks):
            assignment[spk] = 'test' if i < n_test else 'train'
    return assignment


def speaker_folds(speaker_label, seed, num_folds):
    """Stratified speaker-level K-fold assignment: speaker -> fold index.

    Within each stratum the speakers are shuffled and dealt to the folds in turn. The dealing continues across
    strata (instead of restarting at fold 0), so the folds differ by at most one speaker in total and small strata
    are spread over different folds.
    """
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for spk, label in sorted(speaker_label.items()):
        by_label[label].append(spk)
    fold, i = {}, 0
    for label in sorted(by_label):
        spks = by_label[label]
        rng.shuffle(spks)
        for spk in spks:
            fold[spk] = i % num_folds
            i += 1
    return fold


def group(samples, assignment, keep_speaker=False):
    splits = {s: [] for s in SPLITS}
    for sample in samples:
        spk = sample['speaker'] if keep_speaker else sample.pop('speaker')
        splits[assignment[spk]].append(sample)
    return splits


def split_corpus(samples, strata, is_majority, assignment, seed, keep_speaker=False):
    """Balance the binary disorder question within each split (if `is_majority` is given) and group by split."""
    if is_majority is not None:
        balance_binary_question(samples, assignment, is_majority, seed)
    return group(samples, assignment, keep_speaker)


def balance_binary_question(samples, assignment, is_majority, seed):
    """Balance the binary disorder question within each split.

    All clips are kept (for the other tasks), but the disorder question is only kept for the minority-class
    clips and for a random subset of majority-class speakers with about the same number of clips.
    `is_majority` maps speaker -> bool.
    """
    rng = random.Random(seed)
    clips = Counter(sample['speaker'] for sample in samples)
    for split in SPLITS:
        in_split = [spk for spk, s in assignment.items() if s == split and spk in clips]
        n_minority = sum(clips[spk] for spk in in_split if not is_majority[spk])
        majority = sorted(spk for spk in in_split if is_majority[spk])
        rng.shuffle(majority)
        keep, n_kept = set(), 0
        for spk in majority:
            if n_kept >= n_minority:
                break
            keep.add(spk)
            n_kept += clips[spk]
        for sample in samples:
            spk = sample['speaker']
            if assignment[spk] == split and is_majority[spk] and spk not in keep:
                sample['conversation'] = [turn for i, turn in enumerate(sample['conversation'])
                                          if not _is_binary_turn(sample['conversation'], i)]


def _is_binary_turn(conv, i):
    """True for the human question and the answer of the binary disorder QA pair."""
    q = i if i % 2 == 0 else i - 1
    return conv[q]['value'] in P['binary_q']


# ------------------------- UltraSuite (UPX + UXSSD: disorder, UXTD: typical) -------------------------
KEEP_PROMPT_TYPES = {'words', 'sentence', 'non-words'}  # shared by all three subsets; drops articulatory / non-speech
SEGMENT_MARGIN = 0.05  # seconds of context kept around each child segment


def read_lab(path):
    """HTK label file (start / end in units of 100 ns) -> [(start_sec, end_sec, label)]."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [(int(a) / 1e7, int(b) / 1e7, lab) for a, b, lab in (line.split() for line in f if line.strip())]


def clean_uxtd_transcription(text):
    """Keep the child's words only. Returns None if the child produced unintelligible / partial words."""
    tokens = [t for t in text.split() if not t.startswith('[slt:') and t != 'spn']
    if not tokens or any(t.startswith('[') for t in tokens):  # [***], [xx***], [overlap], ...
        return None
    return ' '.join(tokens).lower()


def crop(src, segments, dst):
    """Write the concatenation of `segments` (seconds) of `src` to `dst`."""
    audio, sr = sf.read(src)
    pieces = [audio[max(0, int((a - SEGMENT_MARGIN) * sr)):int((b + SEGMENT_MARGIN) * sr)] for a, b in segments]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, np.concatenate(pieces), sr)


def build_ultrasuite(data_root):
    """Clips are restricted to word / sentence / non-word prompts and cropped to the child's speech.

    Child segments come from (in order of preference) the manually revised word labels (UXSSD), the manually
    revised speaker labels, or the automatic speaker labels of the UltraSuite labels release. The cropped audio
    is written to ultrasuite_disorder/child_only/. Transcriptions: UXTD manual transcriptions and UXSSD
    manually revised word labels.
    """
    root = os.path.join(data_root, 'KIDS/ultrasuite_disorder')
    samples, strata, dropped = [], {}, Counter()
    for subset in ('upx', 'uxssd', 'uxtd'):
        prompts = pd.read_csv(os.path.join(root, f'core-{subset}/doc/prompts'), sep='\t')
        prompt_type = dict(zip(prompts['Prompt'].str.strip().str.lower(), prompts['Type']))
        labels = os.path.join(root, 'labels', subset)
        speakers = pd.read_csv(os.path.join(root, f'core-{subset}/doc/speakers'), sep='\t').set_index('speaker_id')
        for spk, info in speakers.iterrows():
            spk_dir = os.path.join(root, f'core-{subset}/core', spk)
            if not os.path.isdir(spk_dir):
                continue
            speaker = f'{subset}/{spk}'  # speaker ids are only unique within a subset
            if subset == 'uxtd':
                sessions = ['']  # UXTD has no session folders
                strata[speaker] = 'typical'
            else:
                sessions = sorted(s for s in os.listdir(spk_dir) if s.startswith('BL'))  # baseline sessions only
                strata[speaker] = info['ssd_subtype'] if subset == 'upx' else 'ssd'
            for session in sessions:
                session_dir = os.path.join(spk_dir, session)
                for name in sorted(f for f in os.listdir(session_dir) if f.endswith('.wav')):
                    wav = os.path.join(session_dir, name)
                    with open(wav.replace('.wav', '.txt')) as f:
                        prompt = f.readline().strip().lower()
                    if prompt_type.get(prompt) not in KEEP_PROMPT_TYPES:
                        dropped['prompt type'] += 1
                        continue

                    label_id = '-'.join(x for x in (spk, session, name[:-4]) if x)  # e.g. 01M-BL1-001A / 07F-001B
                    words = read_lab(os.path.join(labels, f'reference_labels/word-labels/lab/{label_id}.lab'))
                    transcription = None
                    if words:  # manually revised word labels (child's words)
                        segments = [(a, b) for a, b, _ in words]
                        transcription = ' '.join(w for _, _, w in words).lower()
                    else:
                        spk_labels = (read_lab(os.path.join(labels, f'reference_labels/speaker-labels/lab/{label_id}.lab'))
                                      or read_lab(os.path.join(labels, f'speaker_labels/lab/{label_id}.lab')))
                        segments = [(a, b) for a, b, lab in spk_labels if lab == 'CHILD']
                    if not segments:
                        dropped['no child speech'] += 1
                        continue
                    trans_file = os.path.join(labels, f'transcriptions/{label_id}.txt')
                    if subset == 'uxtd' and os.path.exists(trans_file):
                        with open(trans_file) as f:
                            transcription = clean_uxtd_transcription(f.read().strip())

                    child_wav = os.path.join(root, 'child_only', os.path.relpath(wav, root))
                    if not os.path.exists(child_wav):  # cropping is deterministic: reuse earlier crops
                        crop(wav, segments, child_wav)

                    conv = []
                    if transcription:
                        conv += qa('transcribe', f'This is the english transcription, {transcription}')
                    conv += qa('binary_q', random.choice(P['binary_no' if subset == 'uxtd' else 'binary_yes']))
                    if subset == 'upx':
                        conv += qa('multi_q', random.choice(P['multi_a']).format(info['ssd_subtype']))
                    conv += qa('age_q', random.choice(P['age_a']).format(round(float(info['age']))))
                    conv += qa('gender_q', random.choice(P['gender_girl' if info['sex'].lower() == 'female' else 'gender_boy']))
                    samples.append({'audio_name': os.path.relpath(child_wav, data_root), 'conversation': conv,
                                    'speaker': speaker})
    print(f'  ultrasuite: kept {len(samples)} clips, dropped {dict(dropped)}')
    # strata: UPX by SSD subtype, UXSSD as one group, UXTD as one group
    # SSD children (UPX + UXSSD) produce ~2/3 of the clips: balance the disorder question against UXTD
    return samples, strata, {spk: lab != 'typical' for spk, lab in strata.items()}


# ------------------------- TalkBank ENNI (TD vs. SLI) -------------------------
def build_enni(data_root):
    root = os.path.join(data_root, 'KIDS/talkbank_dataset/v1.3/official_v1.3')
    meta = pd.read_csv(os.path.join(root, 'talkbank_childes.csv'))
    meta['id_index'] = meta['audio_file'].apply(lambda x: os.path.splitext(os.path.basename(x))[0])
    meta = meta.drop_duplicates('id_index').set_index('id_index')

    samples, strata = [], {}
    out_dir = os.path.join(root, 'usable/FASA_ENNI/out')
    for folder_id in sorted(os.listdir(out_dir)):  # one folder = one child
        if folder_id not in meta.index:
            continue
        row = meta.loc[folder_id]
        info = ast.literal_eval(row['metadata'])[0]
        strata[folder_id] = row['group_type']
        for name in sorted(f for f in os.listdir(os.path.join(out_dir, folder_id)) if f.endswith('.mp3')):
            mp3 = os.path.join(out_dir, folder_id, name)
            txt = mp3.replace('.mp3', '.txt')
            conv = []
            if os.path.exists(txt):
                with open(txt) as f:
                    sentence = f.readline().strip()
                conv += qa('what_you_hear', random.choice(P['a_what']).format('child'))
                conv += qa('transcribe', f'This is the english transcription, {sentence}')
            if info.get('age_in_days') is not None:
                conv += qa('age_q', random.choice(P['age_a']).format(int(round(info['age_in_days'] / 365))))
            if info.get('sex') and info['sex'] != '-':
                conv += qa('gender_q', random.choice(P['gender_girl' if info['sex'] == 'female' else 'gender_boy']))
            if row['group_type'] == 'TD':
                conv += qa('binary_q', random.choice(P['binary_no']))
            elif row['group_type'] == 'SLI':
                conv += qa('binary_q', random.choice(P['binary_yes']))
            samples.append({'audio_name': os.path.relpath(mp3, data_root), 'conversation': conv,
                            'speaker': folder_id})
    # TD children produce ~83% of the clips: balance the disorder question against SLI
    return samples, strata, {spk: lab == 'TD' for spk, lab in strata.items()}


# ------------------------- English children (native / non-native) -------------------------
def build_english_children(data_root):
    root = os.path.join(data_root, 'KIDS/english_children')
    sources = [('english_free_speech/files_cut_by_sentences', False),
               ('english_words_sentences', True)]  # only studio_mic/sentences for the second one

    samples, strata = [], {}
    for sub, only_studio_sentences in sources:
        for dirpath, _, files in sorted(os.walk(os.path.join(root, sub))):
            if only_studio_sentences and 'studio_mic/sentences' not in dirpath:
                continue
            for name in sorted(f for f in files if f.endswith('.wav')):
                wav = os.path.join(dirpath, name)
                speaker = os.path.relpath(wav, os.path.join(root, sub)).split('/')[0][:2]  # '06_M_native' -> '06'
                if '_M_' in wav:
                    person, gender = 'boy', random.choice(P['gender_boy'])
                elif '_F_' in wav:
                    person, gender = 'girl', random.choice(P['gender_girl'])
                else:
                    person, gender = 'child', random.choice(P['gender_boy'] + P['gender_girl'])
                dialect = 'from UK' if '_native' in wav else 'not from UK' if '_nonNative' in wav else 'unknown'
                strata[speaker] = dialect
                sentence = ' '.join(name.split('.')[0].strip().split('_'))  # transcript is the file name

                conv = qa('what_you_hear', random.choice(P['a_what']).format(person))
                conv += qa('transcribe', f'This is the english transcription, {sentence}')
                conv += qa('dialect', f'The speaker sounds to be {dialect}')
                conv += qa('gender_q', gender)
                samples.append({'audio_name': os.path.relpath(wav, data_root), 'conversation': conv,
                                'speaker': speaker})
    return samples, strata, None


def write_splits(output_dir, corpora, assignments, seed, keep_speaker):
    """corpora: name -> (samples, strata, is_majority); assignments: name -> speaker -> split."""
    os.makedirs(output_dir, exist_ok=True)
    merged = {s: [] for s in SPLITS}
    stats = {}
    for name, (samples, strata, is_majority) in corpora.items():
        assignment = assignments[name]
        splits = split_corpus(copy.deepcopy(samples), strata, is_majority, assignment, seed, keep_speaker)
        stats[name] = {}
        for s in SPLITS:
            with open(os.path.join(output_dir, f'{name}_{s}.json'), 'w', encoding='utf-8') as f:
                json.dump(splits[s], f, ensure_ascii=False, indent=2)
            merged[s] += splits[s]
            speakers = sorted(k for k, v in assignment.items() if v == s)
            stats[name][s] = {'samples': len(splits[s]), 'speakers': len(speakers), 'speaker_ids': speakers}
        print(f'  {name}: ' + ', '.join(f"{s}={stats[name][s]['samples']} ({stats[name][s]['speakers']} spk)"
                                        for s in SPLITS))
    for s in SPLITS:
        with open(os.path.join(output_dir, f'merged_{s}.json'), 'w', encoding='utf-8') as f:
            json.dump(merged[s], f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, 'split_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    print('  merged: ' + ', '.join(f'{s}={len(v)}' for s, v in merged.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='dataset', help='directory that contains KIDS/')
    parser.add_argument('--output_dir', type=str, default='dataset/json')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_folds', type=int, default=0,
                        help='0: one 7:3 train / test split; K > 1: K speaker-disjoint folds in <output_dir>/fold_<k>/')
    args = parser.parse_args()
    random.seed(args.seed)

    # the samples (and their randomly sampled question wordings) are built once and shared by all folds
    builders = {'ultrasuite': build_ultrasuite, 'enni': build_enni, 'english_children': build_english_children}
    corpora = {name: build(args.data_root) for name, build in builders.items()}

    if args.num_folds <= 1:
        assignments = {name: speaker_split(strata, args.seed) for name, (_, strata, _) in corpora.items()}
        write_splits(args.output_dir, corpora, assignments, args.seed, keep_speaker=False)
        return
    folds = {name: speaker_folds(strata, args.seed, args.num_folds) for name, (_, strata, _) in corpora.items()}
    for k in range(args.num_folds):
        print(f'fold {k}:')
        assignments = {name: {spk: 'test' if f == k else 'train' for spk, f in fold.items()}
                       for name, fold in folds.items()}
        write_splits(os.path.join(args.output_dir, f'fold_{k}'), corpora, assignments, args.seed, keep_speaker=True)


if __name__ == '__main__':
    main()

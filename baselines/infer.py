"""Zero-shot evaluation of off-the-shelf speech LLMs on the KidSpeak test splits.

Every scored question of every test conversation is asked on its own (single turn, no history). Classification
questions get a short answer-format instruction (the label options), so that free-form answers can be scored;
transcription uses one fixed instruction. The raw answer is mapped back to the KidSpeak answer format, so the
output can be scored by compute_metrics.py unchanged:
    {"audio": ..., "question": <original question>, "prompt": <what the model saw>, "raw": <model answer>,
     "prediction": <raw mapped to the KidSpeak answer format>, "answer": ...}
The "describe what you hear" question is not scored by compute_metrics.py and is skipped.

Backends (each needs its own environment, see baselines/README.md):
    qwen2.5-omni   Qwen/Qwen2.5-Omni-7B (thinker only, text output)
    af3            nvidia/audio-flamingo-3-hf
    kimi-audio     moonshotai/Kimi-Audio-7B-Instruct (needs third_party/Kimi-Audio on PYTHONPATH)

Example:
    python baselines/infer.py --model qwen2.5-omni --test_file dataset/json/ultrasuite_test.json \
        --output outputs/baselines/qwen2.5-omni/test/ultrasuite.jsonl
"""
import argparse
import json
import math
import os
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compute_metrics import (DISORDER_TYPES, TRANSCRIPTION_PREFIXES, binary_disorder_label,  # noqa: E402
                             disorder_type, gender_label, load_prompts, parse_age, strip_prefix)

TRANSCRIBE = 'Transcribe the speech in this audio verbatim. Output only the transcription.'
FORMAT = {
    'gender': 'Answer with one word: boy or girl.',
    'binary_disorder': 'Answer with one word: typical or disordered.',
    'multi_disorder': 'Answer with exactly one of the following categories: ' + ', '.join(DISORDER_TYPES) + '.',
    'age': 'Answer with a single number: the age in years.',
    'dialect': 'Is the speaker from the UK (a native British English speaker) or not from the UK? '
               'Answer with one of: from UK, not from UK.',
}


def task_of(question, prompts):
    for task, key in [('gender', 'gender'), ('binary_disorder', 'binary_disorder'),
                      ('multi_disorder', 'multi_disorder'), ('age', 'age'), ('dialect', 'dialect'),
                      ('transcription', 'transcription')]:
        if question in prompts[key]:
            return task
    return None


def build_prompt(task, question):
    return TRANSCRIBE if task == 'transcription' else f'{question} {FORMAT[task]}'


def to_kidspeak_format(task, raw):
    """Map a free-form answer to the answer format that compute_metrics.py parses."""
    text = raw.strip()
    low = text.lower()
    if task == 'transcription':
        return 'This is the english transcription, ' + text
    if task == 'dialect':
        if 'not from' in low or 'non-native' in low or 'not a native' in low:
            return 'The speaker sounds to be not from UK'
        if 'uk' in low or 'british' in low or 'native' in low:
            return 'The speaker sounds to be from UK'
        return text
    return low  # gender / disorder / age parsing in compute_metrics.py is case-sensitive


def short_label(task, answer, prompts):
    """The reference answer in the short format that FORMAT asks for (fine-tuning target), or None."""
    if task == 'gender':
        return gender_label(answer)
    if task == 'binary_disorder':
        return {'disorder': 'disordered', 'typical': 'typical'}.get(binary_disorder_label(answer, prompts))
    if task == 'multi_disorder':
        return disorder_type(answer)
    if task == 'age':
        age = parse_age(answer)
        return None if age is None else str(age)
    if task == 'dialect':
        return 'not from UK' if 'not from uk' in answer.lower() else 'from UK'
    return strip_prefix(answer, TRANSCRIPTION_PREFIXES[:1])


def load_audio(path):
    import librosa
    return librosa.load(path, sr=16000)[0]


def qwen_chat_text(processor, prompt):
    """Qwen2.5-Omni chat prompt for one audio clip and one question, ending with the assistant header."""
    conversation = [
        {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a helpful assistant.'}]},
        {'role': 'user', 'content': [{'type': 'audio', 'audio': 'placeholder'}, {'type': 'text', 'text': prompt}]},
    ]
    return processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)


class QwenOmni:
    def __init__(self, model_id='Qwen/Qwen2.5-Omni-7B', adapter=None):
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = 'left'
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map='cuda').eval()
        if adapter:  # LoRA adapter from baselines/finetune.py
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()

    @torch.no_grad()
    def generate(self, audio_paths, prompts, max_new_tokens):
        inputs = self.processor(text=[qwen_chat_text(self.processor, p) for p in prompts],
                                audio=[load_audio(a) for a in audio_paths],
                                return_tensors='pt', padding=True).to('cuda')
        inputs = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in inputs.items()}
        # the thinker checkpoint carries no generation config: without <|im_end|> as EOS it never stops
        tok = self.processor.tokenizer
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  eos_token_id=[tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id],
                                  pad_token_id=tok.pad_token_id)
        return self.processor.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)


class AudioFlamingo3:
    def __init__(self, model_id='nvidia/audio-flamingo-3-hf', adapter=None):
        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = 'left'
        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map='cuda').eval()
        if adapter:  # LoRA adapter from baselines/finetune.py
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()

    @torch.no_grad()
    def generate(self, audio_paths, prompts, max_new_tokens):
        conversations = [[{'role': 'user', 'content': [{'type': 'text', 'text': p}, {'type': 'audio', 'path': a}]}]
                         for a, p in zip(audio_paths, prompts)]
        inputs = self.processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True).to('cuda')
        inputs = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in inputs.items()}
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)


class KimiAudio:
    """No batched generation in kimia_infer: samples are generated one by one."""

    def __init__(self, model_id='moonshotai/Kimi-Audio-7B-Instruct', adapter=None):
        from huggingface_hub import snapshot_download
        from kimia_infer.api.kimia import KimiAudio as Kimi
        if not os.path.exists(model_id):  # skip the 20 GB audio detokenizer / vocoder (text output only)
            model_id = snapshot_download(model_id, ignore_patterns=['audio_detokenizer/*', 'vocoder/*'])
        self.model = Kimi(model_path=model_id, load_detokenizer=False)
        if adapter:  # LoRA adapter from baselines/finetune_kimi_audio.py
            from peft import PeftModel
            self.model.alm = PeftModel.from_pretrained(self.model.alm, adapter).merge_and_unload().eval()
        self.sampling = dict(audio_temperature=0.0, audio_top_k=1, text_temperature=0.0, text_top_k=1,
                             audio_repetition_penalty=1.0, audio_repetition_window_size=64,
                             text_repetition_penalty=1.0, text_repetition_window_size=16)

    @torch.no_grad()
    def generate(self, audio_paths, prompts, max_new_tokens):
        answers = []
        for a, p in zip(audio_paths, prompts):
            messages = [{'role': 'user', 'message_type': 'text', 'content': p},
                        {'role': 'user', 'message_type': 'audio', 'content': a}]
            _, text = self.model.generate(messages, output_type='text', max_new_tokens=max_new_tokens,
                                          **self.sampling)
            answers.append(text)
        return answers


BACKENDS = {'qwen2.5-omni': QwenOmni, 'af3': AudioFlamingo3, 'kimi-audio': KimiAudio}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=list(BACKENDS), required=True)
    parser.add_argument('--model_id', type=str, default=None, help='override the default HF model id / local path')
    parser.add_argument('--adapter', type=str, default=None,
                        help='LoRA adapter directory from baselines/finetune.py or finetune_kimi_audio.py')
    parser.add_argument('--test_file', type=str, required=True)
    parser.add_argument('--audio_root', type=str, default='dataset')
    parser.add_argument('--prompt_dir', type=str, default='data_prep/prompts')
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--max_new_tokens', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--shard_id', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    prompts = load_prompts(args.prompt_dir)
    with open(args.test_file) as f:
        test_set = json.load(f)

    # one query per scored question; the shards split the queries, as in inference.py
    queries = []
    for s in test_set:
        conv = s['conversation']
        for t in range(0, len(conv) - 1, 2):
            task = task_of(conv[t]['value'], prompts)
            if task:
                queries.append({'audio': s['audio_name'], 'question': conv[t]['value'], 'task': task,
                                'prompt': build_prompt(task, conv[t]['value']), 'answer': conv[t + 1]['value']})
    chunk = math.ceil(len(queries) / args.num_shards)
    queries = queries[args.shard_id * chunk:(args.shard_id + 1) * chunk]
    output = args.output if args.num_shards == 1 else f'{args.output}.shard{args.shard_id}'

    kwargs = {}
    if args.model_id:
        kwargs['model_id'] = args.model_id
    if args.adapter:
        kwargs['adapter'] = args.adapter
    model = BACKENDS[args.model](**kwargs)

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as fout:
        for start in tqdm(range(0, len(queries), args.batch_size)):
            batch = queries[start:start + args.batch_size]
            raws = model.generate([os.path.join(args.audio_root, q['audio']) for q in batch],
                                  [q['prompt'] for q in batch], args.max_new_tokens)
            for q, raw in zip(batch, raws):
                fout.write(json.dumps({'audio': q['audio'], 'question': q['question'], 'prompt': q['prompt'],
                                       'raw': raw, 'prediction': to_kidspeak_format(q['task'], raw),
                                       'answer': q['answer']}, ensure_ascii=False) + '\n')
            fout.flush()


if __name__ == '__main__':
    main()

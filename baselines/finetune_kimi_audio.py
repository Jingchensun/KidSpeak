"""LoRA fine-tuning of Kimi-Audio-7B-Instruct (text output) on the KidSpeak instruction data.

Same samples, prompts and LoRA setup as baselines/finetune.py (LoRA on the attention / MLP projections of the LLM
layers, loss on the answer only), built on the official fine-tuning code in third_party/Kimi-Audio/finetune_codes
(which fully fine-tunes the base model with DeepSpeed). Kimi-Audio feeds every clip twice: as discrete GLM-4-Voice
semantic tokens and as continuous Whisper features. The tokens are extracted once beforehand (step 1); the Whisper
encoder runs online and stays frozen. The official model only supports a micro-batch of one sample per GPU.

Needs envs/kimi-audio and PYTHONPATH=third_party/Kimi-Audio. Run from the repository root:
    # 1. semantic tokens of every training clip, one shard per GPU, then merged
    python baselines/finetune_kimi_audio.py tokenize --output_dir checkpoint/kimi-audio_lora --num_shards 4 --shard_id 0
    python baselines/finetune_kimi_audio.py merge --output_dir checkpoint/kimi-audio_lora --num_shards 4
    # 2. training
    torchrun --nproc_per_node 4 baselines/finetune_kimi_audio.py train --output_dir checkpoint/kimi-audio_lora
scripts/finetune_baselines.sh kimi-audio runs both steps and the evaluation.
"""
import argparse
import json
import os
import random
import sys

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import build_samples  # noqa: E402
from infer import load_prompts  # noqa: E402

MODEL_ID = 'moonshotai/Kimi-Audio-7B-Instruct'
LORA_TARGET = r'model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'  # not mimo_layers (audio out)


def model_path():
    return snapshot_download(MODEL_ID, ignore_patterns=['audio_detokenizer/*', 'vocoder/*'])


def tokenize(args, samples):
    from transformers import AutoConfig
    from kimia_infer.api.prompt_manager import KimiAPromptManager
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.shard_id))
    path = model_path()
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    manager = KimiAPromptManager(model_path=path, kimia_token_offset=config.kimia_token_offset,
                                 kimia_text_audiodelaytokens=config.kimia_mimo_audiodelaytokens)
    clips = sorted({s['audio'] for s in samples})[args.shard_id::args.num_shards]
    tokens = {}
    from tqdm import tqdm
    for clip in tqdm(clips):
        tokens[clip] = manager._tokenize_audio(os.path.join(args.audio_root, clip))
    with open(os.path.join(args.output_dir, f'audio_tokens.shard{args.shard_id}.json'), 'w') as f:
        json.dump(tokens, f)


def merge(args):
    tokens = {}
    for i in range(args.num_shards):
        shard = os.path.join(args.output_dir, f'audio_tokens.shard{i}.json')
        with open(shard) as f:
            tokens.update(json.load(f))
        os.remove(shard)
    with open(os.path.join(args.output_dir, 'audio_tokens.json'), 'w') as f:
        json.dump(tokens, f)


def compute_loss(outputs, labels, num_items_in_batch=None):
    """From third_party/Kimi-Audio/finetune.py: text-stream + audio-stream loss (the latter is 0 for text answers)."""
    audio_logits, text_logits = outputs.logits
    audio_labels, text_labels, audio_loss_mask, text_loss_mask = labels
    audio_loss = torch.nn.functional.cross_entropy(audio_logits.view(-1, audio_logits.shape[-1]),
                                                   audio_labels.view(-1), reduction='none')
    text_loss = torch.nn.functional.cross_entropy(text_logits.view(-1, text_logits.shape[-1]),
                                                  text_labels.view(-1), reduction='none')
    audio_loss = (audio_loss * audio_loss_mask.view(-1)).sum() / (audio_loss_mask.view(-1).sum() + 1e-4)
    text_loss = (text_loss * text_loss_mask.view(-1)).sum() / (text_loss_mask.view(-1).sum() + 1e-4)
    return audio_loss + text_loss


def train(args, samples):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments
    from finetune_codes.datasets import LazySupervisedDataset
    from finetune_codes.model import KimiAudioModel
    from finetune_codes.modeling_kimia import MoonshotKimiaForCausalLM
    from kimia_infer.models.tokenizer.whisper_Lv3.whisper import WhisperEncoder

    class Dataset(LazySupervisedDataset):
        def __getitem__(self, i):  # the parent caches every item (waveform included) with lru_cache
            return LazySupervisedDataset.__getitem__.__wrapped__(self, i)

    path = model_path()
    with open(os.path.join(args.output_dir, 'audio_tokens.json')) as f:
        tokens = json.load(f)
    # clips of <= 80 ms (13 ENNI segments) give a single Whisper frame, which finetune_codes/modeling_kimia.py
    # squeezes to 1-D and then fails to index; they contain no speech, so they are skipped
    samples = [s for s in samples if len(tokens[s['audio']]) >= 2]
    data = [{'task_type': 'understanding', 'conversation': [
        {'role': 'user', 'message_type': 'text', 'content': s['prompt']},
        {'role': 'user', 'message_type': 'audio', 'content': os.path.join(args.audio_root, s['audio']),
         'audio_tokens': tokens[s['audio']]},
        {'role': 'assistant', 'message_type': 'text', 'content': s['target']}]} for s in samples]
    random.Random(0).shuffle(data)

    # KimiAudioModel = the LLM + the online Whisper encoder; its __init__ would download openai/whisper-large-v3
    # and keep Whisper trainable, so load the LLM and attach the frozen Whisper encoder of the checkpoint instead
    model = MoonshotKimiaForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)
    model.whisper_model = WhisperEncoder(os.path.join(path, 'whisper-large-v3'), mel_batch_size=20).to(torch.bfloat16)
    model.whisper_model.requires_grad_(False)
    model.__class__ = KimiAudioModel  # only adds the Whisper call to forward(); same modules and weights
    model.config.use_cache = False
    # no task_type: the plain PeftModel passes Kimi's extra forward() arguments through unchanged
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                                             target_modules=LORA_TARGET))
    if int(os.environ.get('LOCAL_RANK', 0)) == 0:
        print(f'{len(data)} training samples')
        model.print_trainable_parameters()

    dataset = Dataset(data, whisper_model=None, text_tokenizer=AutoTokenizer.from_pretrained(path, trust_remote_code=True),
                      max_len=512, kimia_token_offset=model.config.kimia_token_offset)
    training_args = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type='cosine', warmup_ratio=0.03, weight_decay=0.0, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=10, save_strategy='epoch', save_only_model=True, report_to='none',
        remove_unused_columns=False, dataloader_num_workers=2, dataloader_pin_memory=False,
        ddp_find_unused_parameters=False, seed=0)
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset, data_collator=dataset.collate_fn,
                      compute_loss_func=compute_loss)
    trainer.train()
    trainer.save_model(args.output_dir)
    with open(os.path.join(args.output_dir, 'log_history.json'), 'w') as f:
        json.dump(trainer.state.log_history, f, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['tokenize', 'merge', 'train'])
    parser.add_argument('--train_file', type=str, default='dataset/json/merged_train.json')
    parser.add_argument('--audio_root', type=str, default='dataset')
    parser.add_argument('--prompt_dir', type=str, default='data_prep/prompts')
    parser.add_argument('--output_dir', type=str, default='checkpoint/kimi-audio_lora')
    parser.add_argument('--num_shards', type=int, default=4)
    parser.add_argument('--shard_id', type=int, default=0)
    parser.add_argument('--epochs', type=float, default=2)
    parser.add_argument('--max_steps', type=int, default=-1, help='for quick tests; overrides --epochs')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--grad_accum', type=int, default=16, help='micro-batch is 1 per GPU')
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    samples = build_samples(args.train_file, load_prompts(args.prompt_dir))
    {'tokenize': lambda: tokenize(args, samples), 'merge': lambda: merge(args),
     'train': lambda: train(args, samples)}[args.step]()


if __name__ == '__main__':
    main()

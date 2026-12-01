"""LoRA fine-tuning of an off-the-shelf speech LLM (text output) on the KidSpeak instruction data.

    qwen2.5-omni   Qwen/Qwen2.5-Omni-7B (thinker)
    af3            nvidia/audio-flamingo-3-hf
Kimi-Audio needs its own stack and environment, see baselines/finetune_kimi_audio.py.

Every scored question of every training conversation becomes one single-turn sample, with the same prompt that
baselines/infer.py uses for zero-shot evaluation (question + answer-format instruction, fixed transcription
instruction) and the reference answer in the short format the instruction asks for ("boy", "disordered", "7",
the plain transcription, ...). The fine-tuned model is therefore evaluated with exactly the same prompts and
scoring as the zero-shot model:
    bash scripts/eval_baselines.sh qwen2.5-omni test 4 qwen2.5-omni_lora/epoch_2 --adapter <adapter dir>

The audio encoder and the LLM are frozen; LoRA adapters are trained on the attention and MLP projections of the
LLM layers, with the loss on the answer tokens only. One adapter is saved per epoch (checkpoint-*/) and the last
one in --output_dir.

Example (4 GPUs):
    torchrun --nproc_per_node 4 baselines/finetune.py --model af3 --output_dir checkpoint/af3_lora
"""
import argparse
import json
import os
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infer import build_prompt, load_audio, load_prompts, qwen_chat_text, short_label, task_of  # noqa: E402

LLM_LINEAR = r'layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'
# full module names of the LLM layers; the audio encoders have their own (audio_tower.layers...) q/k/v projections
LORA_TARGETS = {'qwen2.5-omni': r'model\.' + LLM_LINEAR, 'af3': r'language_model\.model\.' + LLM_LINEAR}
DEFAULT_IDS = {'qwen2.5-omni': 'Qwen/Qwen2.5-Omni-7B', 'af3': 'nvidia/audio-flamingo-3-hf'}
END = '<|im_end|>\n'  # end of the assistant turn in both chat templates


def build_samples(train_file, prompts):
    with open(train_file) as f:
        data = json.load(f)
    samples = []
    for s in data:
        conv = s['conversation']
        for t in range(0, len(conv) - 1, 2):
            task = task_of(conv[t]['value'], prompts)
            target = short_label(task, conv[t + 1]['value'], prompts) if task else None
            if target:
                samples.append({'audio': s['audio_name'], 'prompt': build_prompt(task, conv[t]['value']),
                                'target': target})
    return samples


def load_model(name, model_id):
    if name == 'qwen2.5-omni':
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        return (Qwen2_5OmniProcessor.from_pretrained(model_id),
                Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16))
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
    return (AutoProcessor.from_pretrained(model_id),
            AudioFlamingo3ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16))


class Collator:
    def __init__(self, name, processor, audio_root):
        self.name = name
        self.processor = processor
        self.audio_root = audio_root

    def __call__(self, batch):
        paths = [os.path.join(self.audio_root, b['audio']) for b in batch]
        if self.name == 'qwen2.5-omni':
            inputs = self.processor(text=[qwen_chat_text(self.processor, b['prompt']) + b['target'] + END for b in batch],
                                    audio=[load_audio(p) for p in paths], return_tensors='pt', padding=True)
        else:
            conversations = [[{'role': 'user', 'content': [{'type': 'text', 'text': b['prompt']},
                                                           {'type': 'audio', 'path': p}]},
                              {'role': 'assistant', 'content': [{'type': 'text', 'text': b['target']}]}]
                             for b, p in zip(batch, paths)]
            inputs = self.processor.apply_chat_template(conversations, tokenize=True, return_dict=True)
        # loss on the answer and <|im_end|> only: the last n attended tokens (both processors pad on the left)
        labels = torch.full_like(inputs['input_ids'], -100)
        for i, b in enumerate(batch):
            n = len(self.processor.tokenizer(b['target'] + END, add_special_tokens=False)['input_ids'])
            end = int(inputs['attention_mask'][i].nonzero().max()) + 1
            labels[i, end - n:end] = inputs['input_ids'][i, end - n:end]
        inputs['labels'] = labels
        return dict(inputs)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=list(LORA_TARGETS), required=True)
    parser.add_argument('--model_id', type=str, default=None)
    parser.add_argument('--train_file', type=str, default='dataset/json/merged_train.json')
    parser.add_argument('--audio_root', type=str, default='dataset')
    parser.add_argument('--prompt_dir', type=str, default='data_prep/prompts')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--epochs', type=float, default=2)
    parser.add_argument('--max_steps', type=int, default=-1, help='for quick tests; overrides --epochs')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=4, help='per GPU')
    parser.add_argument('--grad_accum', type=int, default=4)
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    samples = build_samples(args.train_file, load_prompts(args.prompt_dir))
    random.Random(0).shuffle(samples)

    processor, model = load_model(args.model, args.model_id or DEFAULT_IDS[args.model])
    model.config.use_cache = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, task_type='CAUSAL_LM',
                      target_modules=LORA_TARGETS[args.model])
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    if int(os.environ.get('LOCAL_RANK', 0)) == 0:
        print(f'{len(samples)} training samples')
        model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type='cosine', warmup_ratio=0.03, weight_decay=0.0, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=10, save_strategy='epoch', save_only_model=True, report_to='none',
        remove_unused_columns=False, dataloader_num_workers=4, ddp_find_unused_parameters=False, seed=0)
    trainer = Trainer(model=model, args=training_args, train_dataset=samples,
                      data_collator=Collator(args.model, processor, args.audio_root))
    trainer.train()
    trainer.save_model(args.output_dir)
    with open(os.path.join(args.output_dir, 'log_history.json'), 'w') as f:
        json.dump(trainer.state.log_history, f, indent=1)


if __name__ == '__main__':
    main()

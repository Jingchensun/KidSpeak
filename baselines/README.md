# Off-the-shelf speech LLMs on the KidSpeak test sets

Zero-shot evaluation and LoRA fine-tuning of three ≤8B speech LLMs, scored with the same `compute_metrics.py`
as KidSpeak:

| Model | HF id | Environment |
|---|---|---|
| Qwen2.5-Omni-7B (thinker, text output) | `Qwen/Qwen2.5-Omni-7B` | `envs/baselines` |
| Audio Flamingo 3 | `nvidia/audio-flamingo-3-hf` | `envs/baselines` |
| Kimi-Audio-7B-Instruct | `moonshotai/Kimi-Audio-7B-Instruct` | `envs/kimi-audio` + `third_party/Kimi-Audio` |

## Protocol

* **Prompts.** Every scored question of a test conversation is asked on its own (single turn, no history).
  Classification questions get an answer-format instruction with the label options (e.g. *"Answer with one word:
  boy or girl."*); transcription uses one fixed instruction (*"Transcribe the speech in this audio verbatim. Output
  only the transcription."*). The answer is mapped back to the KidSpeak answer format and scored by
  `compute_metrics.py`. The unscored "describe what you hear" question is skipped. Greedy decoding, 256 new tokens.
* **Fine-tuning.** The training conversations of `dataset/json/merged_train.json` are split the same way into
  47,110 single-turn samples, with the zero-shot prompts and the reference answer in the short format the
  instruction asks for ("boy", "disordered", "7", the plain transcription). LoRA r=16, α=32, dropout 0.05 on the
  q/k/v/o and MLP projections of the LLM layers; audio encoders frozen; loss on the answer only; lr 1e-4 cosine,
  3% warm-up, global batch 64, 2 epochs, 4× RTX A6000. Kimi-Audio skips 13 clips of ≤80 ms (47,062 samples).

Logged training losses are multiplied by #GPUs × grad-accum (16) by transformers' token-averaged loss logging;
the actual per-token loss is the logged value / 16.

## Setup

```bash
# Qwen2.5-Omni and Audio Flamingo 3
conda create -y -p envs/baselines python=3.11
envs/baselines/bin/pip install torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
envs/baselines/bin/pip install transformers==5.9.0 accelerate peft librosa soundfile jiwer openai-whisper tqdm pyyaml

# Kimi-Audio
git clone --recursive https://github.com/MoonshotAI/Kimi-Audio.git third_party/Kimi-Audio
conda create -y -p envs/kimi-audio python=3.10
envs/kimi-audio/bin/pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
envs/kimi-audio/bin/pip install transformers==4.51.3 peft==0.15.2 accelerate librosa soundfile jiwer openai-whisper tqdm pyyaml \
    loguru omegaconf==2.3.0 hyperpyyaml easydict tiktoken blobfile sentencepiece conformer==0.3.2 diffusers jsonlines \
    torchdyn==1.0.6 immutabledict ujson timm einops
envs/kimi-audio/bin/pip install --no-deps \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

## Usage

```bash
conda activate ./envs/baselines        # ./envs/kimi-audio for kimi-audio
bash scripts/eval_baselines.sh qwen2.5-omni test 4          # zero-shot -> outputs/baselines/qwen2.5-omni/test
bash scripts/finetune_baselines.sh qwen2.5-omni 4 2         # LoRA -> checkpoint/qwen2.5-omni_lora,
                                                            # eval  -> outputs/baselines/qwen2.5-omni_lora/epoch_{1,2}/test
```

## Results

Test split, accuracies and error rates in %. KidSpeak: Whisper-small + Vicuna-7B, 10 epochs. Fine-tuned rows are
the last (2nd) epoch, since there is no validation split.

**UltraSuite**

| | Disorder bal. acc | SSD subtype acc | Age acc | Age-group acc | Gender acc | WER ↓ | CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 50.0 | 23.0 | 23.0 | 57.8 | 67.8 | – | – |
| KidSpeak | 92.6 | 15.8 | 17.3 | 51.3 | 65.9 | 16.6 | 10.3 |
| Qwen2.5-Omni zero-shot | 50.0 | 14.6 | 4.1 | 11.3 | 37.7 | 55.9 | 28.0 |
| Qwen2.5-Omni LoRA | 91.9 | 11.2 | 20.0 | 55.1 | 67.8 | 13.7 | 7.7 |
| Audio Flamingo 3 zero-shot | 49.7 | 11.8 | 0.4 | 3.0 | 41.0 | 66.2 | 33.1 |
| Audio Flamingo 3 LoRA | 93.0 | 11.0 | 18.1 | 47.9 | 72.7 | 12.8 | 7.8 |
| Kimi-Audio zero-shot | 47.0 | 14.5 | 0.1 | 0.8 | 33.0 | 89.1 | 42.8 |
| Kimi-Audio LoRA | 86.0 | 8.7 | 13.3 | 52.3 | 59.3 | 14.1 | 8.2 |

**ENNI**

| | Disorder bal. acc | Age acc | Age-group acc | Gender acc | WER ↓ | CER ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Majority class | 50.0 | 21.7 | 54.3 | 56.3 | – | – |
| KidSpeak | 64.2 | 31.5 | 58.2 | 66.0 | 13.7 | 9.9 |
| Qwen2.5-Omni zero-shot | 49.5 | 7.4 | 10.9 | 47.0 | 15.8 | 11.9 |
| Qwen2.5-Omni LoRA | 71.0 | 33.8 | 57.7 | 69.4 | 5.0 | 3.5 |
| Audio Flamingo 3 zero-shot | 53.2 | 9.5 | 22.2 | 61.0 | 13.9 | 10.2 |
| Audio Flamingo 3 LoRA | 62.6 | 34.6 | 58.1 | 64.9 | 5.7 | 3.9 |
| Kimi-Audio zero-shot | 54.3 | 5.7 | 11.1 | 45.5 | 18.0 | 14.8 |
| Kimi-Audio LoRA | 72.2 | 35.6 | 56.9 | 70.2 | 4.7 | 3.3 |

**English children**

| | Gender acc | Native-lang. acc | WER ↓ | CER ↓ |
|---|---:|---:|---:|---:|
| Majority class | 58.2 | 58.2 | – | – |
| KidSpeak | 59.3 | 44.0 | 29.6 | 21.9 |
| Qwen2.5-Omni zero-shot | 44.0 | 38.5 | 32.1 | 22.1 |
| Qwen2.5-Omni LoRA | 68.1 | 31.9 | 22.1 | 15.4 |
| Audio Flamingo 3 zero-shot | 51.6 | 53.9 | 23.1 | 16.2 |
| Audio Flamingo 3 LoRA | 59.3 | 48.4 | 19.3 | 30.6 |
| Kimi-Audio zero-shot | 42.9 | 42.9 | 24.0 | 17.1 |
| Kimi-Audio LoRA | 69.2 | 40.7 | 19.3 | 13.5 |

The 30.6% CER of Audio Flamingo 3 LoRA on English children comes from a single looping answer
("the little boy said shhhh…", 500+ characters) out of 91.

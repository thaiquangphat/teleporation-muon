# Causal LM Muon / teleportation experiments

This folder supports the original custom GPT-2-style model and randomly initialized Hugging Face implementations of Llama 3.2 and Qwen2.5.

## Supported models

| `--model-name` | Hugging Face architecture | Initialization by default |
|---|---|---|
| `gpt2` | Repository's configurable GPT-2-style decoder | Random |
| `llama3.2-1b` | `meta-llama/Llama-3.2-1B` | Random |
| `llama3.2-3b` | `meta-llama/Llama-3.2-3B` | Random |
| `qwen2.5-0.5b` | `Qwen/Qwen2.5-0.5B` | Random |
| `qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B` | Random |
| `qwen2.5-3b` | `Qwen/Qwen2.5-3B` | Random |

HF model IDs can also be passed directly. The code downloads the model config and tokenizer, then calls `AutoModelForCausalLM.from_config`; it does **not** load the pretrained model weights unless `--pretrained-init` is explicitly supplied. Llama 3.2 repositories are gated on Hugging Face, so the user must have accepted Meta's access terms and have a Hugging Face token available in the environment.

Llama/Qwen always use their native RoPE implementation. The script automatically selects `rope` for these architectures. The custom GPT-2 model retains its existing learned/sinusoidal/RoPE position options.

## Environment

The repository environment should include PyTorch, `transformers>=4.45`, `datasets`, `tokenizers`, `tqdm`, `wandb`, and `pyyaml`. For local WikiText-103 text files:

```bash
mkdir -p "$HOME/data/wt103"
bash data_wkt103.sh
```

Expected files are `train.txt`, `valid.txt`, and `test.txt`.

## Llama 3.2 1B from scratch

```bash
python src/lm/train.py \
  --model-name llama3.2-1b \
  --data-dir "$HOME/data/wt103" --dataset-source local \
  --block-size 512 --batch-size 1 --eval-batch-size 1 \
  --amp-dtype bfloat16 --gradient-checkpointing \
  --max-steps 20000 --warmup-steps 500 \
  --opt muon --lr 0.002 --adam-lr 5e-5 --momentum 0.9 \
  --tele-method none --devices cuda:0 \
  --wandb-mode online --save-dir ./checkpoints-lm
```

## Qwen2.5 1.5B from scratch

```bash
python src/lm/train.py \
  --model-name qwen2.5-1.5b \
  --data-dir "$HOME/data/wt103" --dataset-source local \
  --block-size 512 --batch-size 1 --eval-batch-size 1 \
  --amp-dtype bfloat16 --gradient-checkpointing \
  --max-steps 20000 --warmup-steps 500 \
  --opt muon --lr 0.002 --adam-lr 5e-5 --momentum 0.9 \
  --tele-method none --devices cuda:0 \
  --wandb-mode online --save-dir ./checkpoints-lm
```

## Qwen2.5 3B from scratch

Start conservatively on a single H100 NVL. This is a launch template, not a claim that every sequence/batch configuration will fit; reduce sequence length or batch size if activation memory is still too high.

```bash
python src/lm/train.py \
  --model-name qwen2.5-3b \
  --data-dir "$HOME/data/wt103" --dataset-source local \
  --block-size 512 --batch-size 1 --eval-batch-size 1 \
  --amp-dtype bfloat16 --gradient-checkpointing \
  --max-steps 20000 --warmup-steps 500 \
  --opt muon --lr 0.001 --adam-lr 3e-5 --momentum 0.9 \
  --tele-method none --devices cuda:0 \
  --wandb-mode online --save-dir ./checkpoints-lm
```

## Teleportation

The existing GPT-2 methods remain available: `none`, `naive`, `csd_l2`, `csd_l2_nesterov`, `csd_l2_nesterov_frobenius`, `csd_l2_nesterov_post_orth`, and `csd_l2_nesterov_post_orth_frobenius`.

For Llama/Qwen, attention Q/K teleportation is supported (`--tele-att 1 --tele-mlp 0`). GQA is handled by using a shared RoPE-commuting map for each KV head and its associated query-head group. MLP teleportation remains available only for the custom GPT-2-style model. Muon is used for decoder-block matrices; AdamW handles embeddings, norms, and biases.

Example Qwen2.5 1.5B CSD run:

```bash
python src/lm/train.py \
  --model-name qwen2.5-1.5b --data-dir "$HOME/data/wt103" \
  --block-size 256 --batch-size 1 --eval-batch-size 1 \
  --amp-dtype bfloat16 --gradient-checkpointing \
  --opt muon --lr 0.001 --adam-lr 3e-5 --momentum 0.9 \
  --tele-method csd_l2_nesterov --nesterov \
  --tele-att 1 --tele-mlp 0 --tele-layer last --tele-candidates 4 \
  --tele-batch 4 --tele-interval 20000 --tele-start-step 501 \
  --devices cuda:0 --wandb-mode online
```

`--pretrained-init` is intentionally opt-in. Do not pass it when running scratch-training experiments.

## Memory / NDS note

The normal folder can use gradient checkpointing for 3B baseline/CSD experiments. For NDS, see `lm_nds/README.md`; NDS requires second-order differentiation and is considerably more expensive than first-order candidate scoring.

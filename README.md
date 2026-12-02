# Muon Teleportation Research Framework

This archive reorganizes the current research code into a reusable project while
preserving the original ViT and GPT-2 implementations. The standalone
`src/vit_nds/` directory is intentionally not carried forward. Its NDS scoring
logic is exposed as an optional criterion under `src/teleportation/criteria/`.

## Current criterion decision

The default and recommended criterion for current experiments is
`nuclear_pre_orth`:

\[
S_t = \left(\sum_{W\in\mathcal M}
\left\|\beta^2 B_{t-1}^{(W)} +(1-\beta^2)G_t^{(W)}\right\|_*^2\right)^{1/2}.
\]

It scores the Nesterov direction **before** Newton--Schulz orthogonalization and
selects the candidate with the largest score. Set `optimizer.nesterov: true`.
No post-orthogonalization or Frobenius criterion is exposed by the new
configuration-driven framework.

An optional `nds` criterion is also registered for future comparison. It
computes the joint Q/K directional-curvature Rayleigh quotient
\(z^\top H_{QK}z / \|z\|_2^2\) and selects the smallest value. It is a different
algorithm, not a synonym for nuclear scoring. The current integration is
vision-only, requires full precision and no gradient checkpointing, and rejects
models with Q/K normalization. The reference NDS implementation was factored
into the criterion interface rather than retained as a separate `vit_nds`
training tree.

Criterion selection is isolated from candidate generation and committing the
winning transformation. To switch in a future experiment, only change:

```yaml
teleportation:
  criterion: nuclear_pre_orth  # current default
  # criterion: nds             # optional future comparison
```

The criterion registry records whether a strategy maximizes or minimizes its
score and whether it requires second-order autograd. This avoids assuming all
criteria have the same computational requirements.

## Repository layout

```text
muon-teleportation/
├── configs/
│   ├── scratch/
│   ├── finetune/
│   ├── distillation/
│   └── experiments/
├── src/
│   ├── vit/                    # original ViT implementation retained
│   ├── lm/                     # original custom GPT-2 implementation retained
│   ├── models/                 # scratch/pretrained model factories, PEFT LoRA
│   ├── data/                   # vision and WikiText-103 loaders
│   ├── optimizers/             # shared Muon/AdamW parameter-group factory
│   ├── teleportation/
│   │   ├── adapters/           # ViT, DINOv2, custom GPT-2, Llama, Qwen
│   │   ├── criteria/           # nuclear_pre_orth and optional NDS
│   │   └── search.py           # virtual candidate search and commitment
│   └── training/               # scratch, fine-tune, distillation loops
├── scripts/
├── tests/
├── data_imet.sh
├── data_wkt103.sh
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For LoRA experiments, `peft` is included in the requirements. Gated Meta
checkpoints require the user to accept the model terms and authenticate with
Hugging Face before downloading.

## Run commands

### Scratch training

```bash
python scripts/train.py --config configs/scratch/vit_base_cifar100.yaml
python scripts/train.py --config configs/scratch/gpt2_wikitext103.yaml
```

### Pretrained fine-tuning

```bash
python scripts/finetune.py --config configs/finetune/vision/vit_base_imagenet21k_to_1k.yaml
python scripts/finetune.py --config configs/finetune/language/gpt2_xl_wikitext103.yaml
python scripts/finetune.py --config configs/finetune/language/qwen3_4b_wikitext103.yaml
```

### LoRA

```bash
python scripts/finetune.py --config configs/finetune/language/qwen3_8b_lora.yaml
```

LoRA currently runs without teleportation. Applying a symmetry only to the
frozen base weights while leaving the LoRA factors unchanged would not
necessarily preserve the effective model function. Exact factor-aware LoRA
transport is not implemented yet, so the framework rejects LoRA plus
teleportation instead of silently violating invariance.

### Knowledge distillation

```bash
# First fine-tune the ViT-Large teacher on ImageNet-1K:
python scripts/finetune.py --config configs/finetune/vision/vit_large_imagenet21k_to_1k.yaml

# Then distill its task-finetuned classifier into a ViT-Base student:
python scripts/distill.py --config configs/distillation/vision/vit_large_to_base.yaml
python scripts/distill.py --config configs/distillation/language/llama8b_to_1b.yaml
```

The vision distillation config restores the fine-tuned teacher weights from
`model.weights_path`. Do not distill from an ImageNet-21K backbone after
randomly replacing its 21K classification head with a 1K head; the teacher
needs meaningful logits over the downstream classes. The current distillation implementation is **logit distillation** (temperature-scaled
KL divergence) with optional hard-label cross-entropy. It does not yet implement
feature, attention, sequence-generation, or on-policy distillation. The language
logit-distillation path requires identical teacher/student token-to-ID mappings.
Otherwise it stops with an explicit error; sequence distillation for incompatible
tokenizers is a future extension.

### Evaluate a saved checkpoint

```bash
python scripts/evaluate.py \
  --config configs/scratch/vit_base_cifar100.yaml \
  --checkpoint outputs/scratch/vit_base_cifar100/best.pt
```

## Supported model/teleport combinations

| Model family | Scratch | Full fine-tuning | LoRA | Q/K teleportation |
|---|---:|---:|---:|---|
| Custom ViT / Hugging Face ViT | Yes | Yes | Yes | Yes |
| DINOv2 classification wrapper | No | Yes | Yes | Yes, when Q/K are separate linear projections |
| Custom GPT-2 | Yes | Yes | Not recommended | Yes |
| Llama 3.x | No | Yes | Yes | Yes, including GQA, subject to config validation |
| Qwen3 | No | Yes | Yes | Currently disabled when q_norm/k_norm are present |
| Swin | No | Not wired | Not wired | Not wired in this version |

The adapters implement the Q/K coordinate transforms and the corresponding
Muon momentum transport. For Llama GQA, the same head transform is applied to
all query heads sharing a key/value head. The Llama RoPE transform uses the
split-half rotary pairing; custom ViT/GPT-2 RoPE uses interleaved pairs. Qwen
Q/K normalization is rejected because the current transformation does not
establish exact invariance through learned per-coordinate normalization.

## Data currently wired into the new pipeline

- Vision: CIFAR-10, CIFAR-100, ImageNet in `ImageFolder` train/val layout, and
  Flowers-102.
- Language: WikiText-103 with the existing repository's fixed-block shifted
  target convention and tokenizer-aware cache. Prepare the local files with
  `bash data_wkt103.sh ./data/wt103` (requires the Kaggle CLI and credentials).

FineWeb-Edu, CC-News, and other corpora are not wired into this first version.

## Hardware and execution notes

The new runner is currently a **single-process, single-device** trainer. Set
`training.device` to `cuda:0` (or another device). It does not yet launch DDP or
FSDP across all eight Lumos GPUs. Large 8B/70B full fine-tuning should not be
assumed to fit this runner; use LoRA or add distributed training before those
experiments. Gradient accumulation and Hugging Face gradient checkpointing are
available for models that expose the standard API.

NDS performs a second-order HVP for each candidate and is substantially more
expensive than nuclear scoring. Start with a small candidate count and
infrequent teleport attempts. Use full precision (`training.precision: none`)
and disable gradient checkpointing for NDS.

## Legacy entrypoints

The original scripts remain available and are intentionally not rewritten:

```bash
python src/vit/train.py --help
python src/lm/train.py --help
```

They retain historical CLI options for reproducibility. New experiments should
prefer the YAML-driven `scripts/` entrypoints above, which expose
`nuclear_pre_orth` as the current criterion and `nds` as the optional future
criterion.

## Important

The archive was assembled without downloading model checkpoints or datasets
and without running a training smoke test, as requested. Please perform the
first execution on Lumos and share any runtime tracebacks so that environment-
specific issues can be corrected.

# Using the Muon Teleportation Framework

This guide describes the unified configuration-driven project. Run commands from the repository root, where `configs/`, `scripts/`, and `src/` are located.

## 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use a PyTorch build compatible with the CUDA version installed on the machine. The requirements file installs the Python packages, but it does not choose a CUDA wheel for a particular server.

Optional W&B configuration is kept in `wandb.yaml.example` and `wandb_config.sh`. Do not put credentials in experiment YAML files or share a ZIP containing real API keys.

## 2. Prepare datasets

### WikiText-103

```bash
bash data_wkt103.sh ./data/wt103
```

The script expects Kaggle CLI credentials and prepares:

```text
data/wt103/
├── train.txt
├── valid.txt
└── test.txt
```

### ImageNet-1K

```bash
bash data_imet.sh ./data/imagenet
```

The resulting directory should have the standard ImageFolder layout:

```text
data/imagenet/
├── train/<class-name>/*
└── val/<class-name>/*
```

CIFAR datasets are downloaded by the vision data loader. Other datasets must be placed/configured according to the corresponding YAML file and data loader.

## 3. Run the three workflows

### Scratch training

Vision Transformer on CIFAR-100:

```bash
python scripts/train.py --config configs/scratch/vit_base_cifar100.yaml
```

Custom GPT-2-style causal LM on WikiText-103:

```bash
python scripts/train.py --config configs/scratch/gpt2_wikitext103.yaml
```

### Fine-tuning

ViT-Base pretrained on ImageNet-21K, fine-tuned on ImageNet-1K:

```bash
python scripts/finetune.py --config configs/finetune/vision/vit_base_imagenet21k_to_1k.yaml
```

GPT-2 XL fine-tuning on WikiText-103:

```bash
python scripts/finetune.py --config configs/finetune/language/gpt2_xl_wikitext103.yaml
```

Other examples are under `configs/finetune/vision/` and `configs/finetune/language/`.

### Knowledge distillation

Vision teacher-to-student distillation:

```bash
python scripts/distill.py --config configs/distillation/vision/vit_large_to_base.yaml
```

Language examples:

```bash
python scripts/distill.py --config configs/distillation/language/llama8b_to_1b.yaml
python scripts/distill.py --config configs/distillation/language/qwen8b_to_4b.yaml
```

For the ViT example, first fine-tune the teacher and make sure `teacher.model.weights_path` in the distillation YAML points to the resulting task-specific checkpoint. A 21K-pretrained teacher with a newly initialized 1K classifier is not a task-trained ImageNet-1K teacher.

The current shared distillation loop implements logit distillation with an optional hard-label loss. It does not yet implement feature, attention-map, sequence, or on-policy distillation. Language logit distillation requires teacher and student tokenizers to have identical token-to-ID mappings.

## 4. Configure teleportation

Every experiment YAML has a `teleportation` section. Teleportation is only run when `enabled: true`. The initial unified adapter applies the attention Q/K symmetry; it does not yet expose the legacy MLP transformation switch. This matches the original experiment setting `tele_att=1, tele_mlp=0`.

Example:

```yaml
teleportation:
  enabled: true
  criterion: nuclear_pre_orth
  candidates: 8
  layer: all
  low: 0.8
  high: 1.2

  schedule_mode: steps
  tele_batch: 128
  tele_cons: 16
  tele_opt: 1
  tele_interval: 500
  tele_start_step: 501
  tele_limit_step: 1000
```

### Candidate/scoring fields

| Field | Meaning |
|---|---|
| `enabled` | Master switch. `false` disables candidate search regardless of the other settings. |
| `criterion` | `nuclear_pre_orth` (default) or `nds`. |
| `candidates` | Number of candidate transformations evaluated, including the identity candidate. For example, `8` means identity plus seven non-identity candidates. |
| `layer` | `all`, `first`, or `last` Transformer layer(s). |
| `low`, `high` | Lower and upper bounds used to generate the random invertible coordinate transformations. |

### Criterion choices

**`nuclear_pre_orth`** is the selected/default method. It scores the Nesterov direction before Muon's Newton–Schulz orthogonalization using the nuclear norm, and selects the candidate with the largest score. It requires `optimizer.name: muon` and `optimizer.nesterov: true`.

**`nds`** is retained as an optional second-order criterion for later comparisons. It computes a joint Q/K Hessian-vector-product Rayleigh quotient and selects the candidate with the smallest score. The current NDS path is vision-only, requires FP32 model parameters, and requires gradient checkpointing to be disabled. Use `configs/experiments/vit_base_cifar100_nds_future.yaml` only when intentionally running that comparison.

Do not confuse `nuclear_pre_orth` with post-orthogonalization nuclear scoring. The default criterion does not apply the Newton–Schulz map before taking the nuclear norm.

## 5. Teleportation scheduling: original controls restored

The framework supports the two different legacy scheduling conventions from the original source code. `tele_batch` is the number of teleportation **attempts**, not the number of examples in a training minibatch. `candidates` controls how many transformations are compared at each attempt. They are independent parameters.

### A. Vision: epoch-based scheduling

Vision uses:

```yaml
teleportation:
  enabled: true
  criterion: nuclear_pre_orth
  candidates: 6
  layer: all
  low: 0.45
  high: 1.55

  schedule_mode: epoch
  tele_batch: 4
  tele_cons: 4
  tele_opt: 1
  tele_epoch_array: [1, 6]
```

- A new schedule is created for each epoch.
- `tele_batch` is the number of scheduled attempts per selected epoch.
- `tele_cons` is the maximum consecutive attempts in each group.
- `tele_opt: 0` randomly places the attempts across the epoch.
- `tele_opt: 1` distributes consecutive groups evenly across the epoch.
- `tele_epoch_array` selects the epochs in which attempts are allowed. In the example, teleportation is attempted only in epochs 1 and 6.
- `tele_interval`, `tele_start_step`, and `tele_limit_step` are not used in epoch mode.

The original ViT launcher used `tele_batch=4, tele_cons=4` for ImageNet and `tele_batch=1, tele_cons=1` for CIFAR-100/CIFAR-10, with `tele_opt=1` and epochs `[1, 6]`. Those settings are reflected in the corresponding example YAMLs. With gradient accumulation, the schedule is indexed over optimizer-update positions; with the default accumulation of one, this matches the original minibatch-indexed behavior.

### B. Language: step-window scheduling

The original LM launcher used:

```yaml
teleportation:
  enabled: true
  criterion: nuclear_pre_orth
  candidates: 8
  layer: all
  low: 0.8
  high: 1.2

  schedule_mode: steps
  tele_batch: 128
  tele_cons: 16
  tele_opt: 1
  tele_interval: 500
  tele_start_step: 501
  tele_limit_step: 1000
```

- `tele_interval` is the length of one repeating scheduling window, measured in optimizer steps.
- `tele_batch` is the number of attempts placed inside each window.
- `tele_cons` controls the size of each consecutive group.
- `tele_opt: 0` randomly places the attempts inside each window.
- `tele_opt: 1` distributes consecutive groups evenly inside each window.
- `tele_start_step` is the first eligible 1-based optimizer step (inclusive).
- `tele_limit_step` is the last eligible 1-based optimizer step (inclusive). Set it to `0` for no upper limit.
- `tele_interval: 0` means use the full configured run length as the window length.

With `tele_batch=128`, `tele_cons=16`, `tele_opt=1`, and `tele_interval=500`, the scheduler makes eight groups of sixteen attempts in every 500-step window. With start step 501 and limit step 1000, only the second window is eligible, so the run makes exactly 128 attempts across steps 501–1000. This is the original LM launcher's behavior.

To schedule exactly sixteen consecutive attempts in the eligible window instead, set `tele_batch: 16` and `tele_cons: 16`. `tele_batch` is the total number of attempts per window, whereas `tele_cons` is the maximum consecutive run length; they are not aliases.

### C. Optional simple periodic scheduling

For a simpler alternative, use:

```yaml
teleportation:
  enabled: true
  criterion: nuclear_pre_orth
  candidates: 6
  layer: all
  low: 0.45
  high: 1.55
  schedule_mode: periodic
  every_n_steps: 500
```

This runs a teleportation attempt every 500 optimizer steps. It does not use `tele_batch`, `tele_cons`, `tele_opt`, or the epoch list. The legacy-compatible `epoch` and `steps` modes are preferred when reproducing your previous experiments.

## 6. Suggested experiment comparisons

For each model/configuration, duplicate the YAML into separate experiment files and compare:

1. AdamW without teleportation.
2. Muon without teleportation.
3. Muon with `nuclear_pre_orth`.
4. NorMuon without teleportation, when the selected model/optimizer setup supports it.

Keep all training, dataset, seed, and optimizer settings identical when comparing teleportation on/off. For `nuclear_pre_orth`, use Nesterov Muon in both the teleportation and relevant baseline settings so the update direction is matched.

## 7. Outputs, checkpoints, and evaluation

Each YAML's `output_dir` determines where the run writes `last.pt` and `best.pt`. Evaluate a saved checkpoint using the same experiment YAML:

```bash
python scripts/evaluate.py \
  --config configs/scratch/vit_base_cifar100.yaml \
  --checkpoint outputs/scratch/vit_base_cifar100/best.pt
```

Use the actual output directory from your YAML. Checkpoints store the model state, optimizer state, experiment configuration, epoch, step, and validation metric.

## 8. Current limitations to keep in mind

- The shared runner launches one process on the configured `training.device`; it does not automatically distribute a job across all eight Lumos GPUs.
- PEFT LoRA and teleportation cannot currently be enabled together. The code deliberately rejects that combination until the base-weight symmetry is transported through the adapter factors exactly. The supplied LoRA examples therefore have teleportation disabled.
- Qwen models with Q/K normalization are rejected by the teleportation adapter until an exact symmetry for that normalization is implemented. Fine-tuning without teleportation remains available.
- Llama's grouped-query attention uses its dedicated adapter. Other architectures need an adapter and function-preservation validation before enabling teleportation.
- The current attention symmetry is Q/K-focused. The old experiment setting `tele_mlp=0` is preserved; MLP teleportation is not silently enabled.
- NDS is a second-order vision-only option in this version. Keep `nuclear_pre_orth` as the default for the main experiment series.

For architecture additions, implement and validate an adapter in `src/teleportation/adapters/` without changing the training workflow or criterion implementation.

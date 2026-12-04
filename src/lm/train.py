#!/usr/bin/env python3
"""Step-based GPT-2 training on WikiText with Muon/CSD teleportation."""

from __future__ import annotations

import argparse
import math
import os
import random
import warnings
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn
try:
    import wandb
except ImportError:  # allows --help and model utilities without optional W&B install
    wandb = None
import yaml
from tqdm import tqdm

from datamodule import get_wikitext_dataloaders
from model import GPT2LMConfig, GPT2LMForCausalLM, build_hf_causal_lm, is_hf_decoder_name, resolve_model_name
from teleport import create_lm_muon_optimizer, generate_tele_scheduler, try_teleportation


def list_of_ints(value: str) -> list[int]:
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from exc



CSD_TELE_METHODS = {
    "csd_l2",
    "csd_l2_nesterov",
    "csd_l2_nesterov_frobenius",
    "csd_l2_nesterov_post_orth",
    "csd_l2_nesterov_post_orth_frobenius",
    "muon_alignment",  # backward-compatible alias for csd_l2_nesterov
}
NESTEROV_CSD_TELE_METHODS = CSD_TELE_METHODS - {"csd_l2"}
TELEPORT_METHODS = {"naive", *CSD_TELE_METHODS}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step-based configurable causal-LM Muon/CSD teleportation on WikiText")
    parser.add_argument("--data-dir", type=str, default="./data/wt103")
    parser.add_argument("--dataset-source", type=str, default="local", choices=["local", "huggingface"])
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--dataset-config", type=str, default="wikitext-103-raw-v1")
    parser.add_argument("--model-name", type=str, default="gpt2", help="gpt2, llama3.2-1b/3b, qwen2.5-0.5b/1.5b/3b, or a compatible HF model ID. HF weights are random by default.")
    parser.add_argument(
        "--position-embedding", type=str, default="sinusoidal_ape",
        choices=["ape", "learned", "learnable", "learned_ape", "sinusoidal_ape", "rope"],
        help="Position encoding: learned APE, fixed sinusoidal APE, or RoPE.",
    )
    parser.add_argument("--d-model", "--d_model", "--n-embd", "--n_embd", dest="d_model", type=int, default=128)
    parser.add_argument("--num-hidden-layers", "--n-layer", "--n_layer", dest="num_hidden_layers", type=int, default=16)
    parser.add_argument("--num-heads", "--n-head", "--n_head", dest="num_heads", type=int, default=8)
    parser.add_argument("--intermediate-size", "--d-inner", "--d_inner", dest="intermediate_size", type=int, default=2048)
    parser.add_argument("--max-position-embeddings", type=int, default=1024)
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "gelu", "gelu_new", "silu"])
    parser.add_argument("--dropout", type=float, default=0.1, help="Embedding and residual dropout")
    parser.add_argument("--attention-dropout", type=float, default=0.0)
    parser.add_argument("--layer-norm-epsilon", type=float, default=1e-5)
    parser.add_argument(
        "--pretrained-init", action="store_true",
        help="Load pretrained HF weights. Without this flag, GPT-2/Llama/Qwen parameters are randomly initialized.",
    )
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--force-retokenize", action="store_true")
    parser.add_argument(
        "--train-fraction", type=float, default=1.0,
        help="Fraction of fixed-length WikiText training blocks to use (e.g. 0.1).",
    )
    parser.add_argument("--data-seed", type=int, default=42, help="Seed for the fixed training-block subset")

    # Step-based training is the default. --epochs is retained as a compatibility
    # option for older scripts; it is converted to epochs * batches_per_epoch
    # only when --max-steps is not supplied.
    parser.add_argument("--max-steps", type=int, default=None, help="Total number of optimizer updates (default: 1000)")
    parser.add_argument("--epochs", type=int, default=None, help="Deprecated compatibility option; converted to steps")
    parser.add_argument("--log-interval", type=int, default=10, help="Log training metrics every N optimizer steps")
    parser.add_argument("--eval-interval", type=int, default=100, help="Run validation every N optimizer steps")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Linear learning-rate warmup steps")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--devices", type=str, default="cuda:0")
    parser.add_argument("--save-dir", "--save_dir", dest="save_dir", type=str, default="./checkpoints-wikitext")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Optional cap per data pass; 0 uses the full training loader")
    parser.add_argument("--max-eval-batches", type=int, default=0, help="Optional cap per evaluation; 0 uses the full split")
    parser.add_argument("--amp-dtype", type=str, default="none", choices=["none", "bfloat16"])
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Trade compute for activation memory (recommended for 3B models).")

    parser.add_argument("--opt", type=str, default="muon", choices=["muon", "adamw"])
    parser.add_argument("--lr", type=float, default=0.002, help="Muon LR; used as AdamW LR when --opt=adamw")
    parser.add_argument("--adam-lr", type=float, default=5e-5)
    parser.add_argument("--momentum", type=float, default=0.9)
    momentum_group = parser.add_mutually_exclusive_group()
    momentum_group.add_argument(
        "--nesterov", action="store_true",
        help="Use Nesterov-corrected Muon updates throughout training (legacy behavior).",
    )
    momentum_group.add_argument(
        "--tele-nesterov-only", action="store_true",
        help=(
            "Keep ordinary EMA Muon updates during training, but use the Nesterov "
            "direction when scoring Nesterov-CSD teleportation candidates."
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-scheduler", type=str, default="cosine", choices=["none", "cosine", "step", "plateau"])
    parser.add_argument("--lr-min", type=float, default=1e-6, help="Minimum LR for cosine/step schedules")
    parser.add_argument("--lr-step-size", type=int, default=1000, help="Step-scheduler decay interval after warmup")
    parser.add_argument("--lr-gamma", type=float, default=0.5, help="Step/plateau scheduler decay factor")
    parser.add_argument("--grad-clip", type=float, default=0.0)

    parser.add_argument(
        "--tele-method", type=str, default="none",
        choices=[
            "none", "naive", "csd_l2", "csd_l2_nesterov",
            "csd_l2_nesterov_frobenius", "csd_l2_nesterov_post_orth",
            "csd_l2_nesterov_post_orth_frobenius", "muon_alignment",
        ],
    )
    # Retained to avoid breaking old launch commands. Epoch-gated teleportation
    # is not used by step-based training; use tele-start-step/tele-limit-step.
    parser.add_argument("--tele-epoch-array", type=list_of_ints, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tele-att", type=int, default=1)
    parser.add_argument("--tele-mlp", type=int, default=0)
    parser.add_argument("--tele-layer", type=str, default="all", choices=["all", "first", "last"])
    parser.add_argument("--tele-candidates", type=int, default=6)
    parser.add_argument("--csd-score-scope", choices=["all_muon", "transformed"], default="all_muon", help="CSD matrix scope; all_muon matches src/vit.")
    parser.add_argument("--n-teleport", type=int, default=6, help="Total naive candidates, including identity")
    parser.add_argument("--tele-high", type=float, default=1.1)
    parser.add_argument("--tele-low", type=float, default=0.9)
    parser.add_argument("--tele-sign", type=int, default=0)
    parser.add_argument("--tele-batch", type=int, default=32, help="Teleport attempts per teleport scheduling window")
    parser.add_argument("--tele-cons", type=int, default=16)
    parser.add_argument("--tele-opt", type=int, default=1, choices=[0, 1])
    parser.add_argument("--tele-interval", type=int, default=0, help="Teleport scheduling window in steps; 0 means the full run")
    parser.add_argument("--tele-start-step", type=int, default=1, help="First eligible optimizer step for teleportation (1-based)")
    parser.add_argument("--tele-limit-step", type=int, default=0, help="Last eligible step; 0 means no limit")

    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, choices=["online", "offline", "disabled"], default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_wandb_settings(args: argparse.Namespace) -> tuple[str, Optional[str], str]:
    if wandb is None:
        raise ImportError("Training requires wandb. Install requirements.txt or use the configured environment.")
    config_path = os.environ.get("WANDB_CONFIG_PATH", "./wandb.yaml")
    file_config = {}
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as config_file:
            file_config = yaml.safe_load(config_file) or {}
        if not isinstance(file_config, dict):
            raise ValueError(f"W&B config must be a YAML mapping: {config_path}")

    mode = args.wandb_mode or os.environ.get("WANDB_MODE") or file_config.get("mode") or "online"
    project = args.wandb_project or os.environ.get("WANDB_PROJECT") or file_config.get("project")
    entity = args.wandb_entity or os.environ.get("WANDB_ENTITY") or file_config.get("entity") or None
    api_key = os.environ.get("WANDB_API_KEY") or file_config.get("api_key")
    if mode not in {"online", "offline", "disabled"}:
        raise ValueError("W&B mode must be online, offline, or disabled")
    if not project and mode == "disabled":
        project = "muon-teleportation-wikitext-lm"
    if not project:
        raise ValueError("Set project in wandb.yaml, WANDB_PROJECT, or --wandb-project")
    if mode == "online" and not api_key:
        raise ValueError("Set api_key in wandb.yaml or WANDB_API_KEY for online W&B")
    if api_key:
        os.environ["WANDB_API_KEY"] = str(api_key)
    return str(project), str(entity) if entity else None, str(mode)


def build_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    if args.opt == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
        )
    return create_lm_muon_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        adam_lr=args.adam_lr,
        nesterov=args.nesterov,
    )


def build_model(
    args: argparse.Namespace,
    tokenizer,
    device: torch.device,
) -> tuple[nn.Module, dict[str, object]]:
    """Construct GPT-2 custom, Llama 3.2, or Qwen2.5 architecture."""
    if is_hf_decoder_name(args.model_name):
        if args.position_embedding != "rope":
            warnings.warn("Llama 3.2 and Qwen2.5 require RoPE; overriding --position-embedding to rope.", stacklevel=2)
            args.position_embedding = "rope"
        model, report = build_hf_causal_lm(
            model_name=args.model_name, cache_dir=args.cache_dir,
            pretrained_init=bool(args.pretrained_init),
        )
        if len(tokenizer) != model.config.vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary ({len(tokenizer)}) does not match {model.model_name} "
                f"vocabulary ({model.config.vocab_size}). Use the model's matching tokenizer."
            )
    else:
        if args.pretrained_init:
            model, report = GPT2LMForCausalLM.from_pretrained(
                model_name=resolve_model_name(args.model_name),
                position_embedding=args.position_embedding, cache_dir=args.cache_dir,
            )
            expected = (int(args.d_model), int(args.num_hidden_layers),
                        int(args.num_heads), int(args.intermediate_size))
            actual = (int(model.config.n_embd), int(model.config.n_layer),
                      int(model.config.n_head), int(model.config.n_inner or 4 * model.config.n_embd))
            if expected != actual:
                raise ValueError(f"--pretrained-init dimensions mismatch: requested {expected}, checkpoint {actual}.")
            if len(tokenizer) != model.config.vocab_size:
                raise ValueError("Tokenizer vocabulary does not match GPT-2 checkpoint vocabulary.")
        else:
            config = GPT2LMConfig(
                vocab_size=len(tokenizer), n_positions=int(args.max_position_embeddings),
                n_embd=int(args.d_model), n_layer=int(args.num_hidden_layers),
                n_head=int(args.num_heads), n_inner=int(args.intermediate_size),
                embd_pdrop=float(args.dropout), attn_pdrop=float(args.attention_dropout),
                resid_pdrop=float(args.dropout), layer_norm_epsilon=float(args.layer_norm_epsilon),
                activation_function=str(args.activation),
            )
            model = GPT2LMForCausalLM(config, position_embedding=args.position_embedding)
            report = {"checkpoint": None, "pretrained_weights_loaded": False, "initialization": "scratch"}
    if args.block_size > model.config.n_positions:
        raise ValueError(
            f"block_size={args.block_size} exceeds configured context length "
            f"{model.config.n_positions}"
        )
    return model.to(device), report

def build_run_name(args: argparse.Namespace) -> str:
    model_tag = args.model_name.replace("/", "-")
    if args.tele_method == "naive":
        teleport_tag = (
            f"-ntele{args.n_teleport}-att{args.tele_att}-mlp{args.tele_mlp}"
            f"-teleint{args.tele_interval}-telebatch{args.tele_batch}"
            f"-telecons{args.tele_cons}-start{args.tele_start_step}-limit{args.tele_limit_step}"
        )
    elif args.tele_method in CSD_TELE_METHODS:
        teleport_tag = (
            f"-cands{args.tele_candidates}-att{args.tele_att}-mlp{args.tele_mlp}"
            f"-teleint{args.tele_interval}-telebatch{args.tele_batch}"
            f"-telecons{args.tele_cons}-start{args.tele_start_step}-limit{args.tele_limit_step}"
        )
    else:
        teleport_tag = ""
    return (
        f"WikiText-{args.dataset_config}-{model_tag}-{args.position_embedding}-"
        f"tele-high{args.tele_high}-tele-low{args.tele_low}"
        f"{args.opt}-lr{args.lr}-adam{args.adam_lr}-"
        f"{args.tele_method}-nag{int(args.nesterov)}"
        f"{'-tele-nesterov-only' if args.tele_nesterov_only else ''}"
        f"{teleport_tag}-seed{args.seed}"
    )


def autocast_context(args: argparse.Namespace, device: torch.device):
    if device.type == "cuda" and args.amp_dtype == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This CUDA device does not support bfloat16 autocast")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def compute_loss(logits: torch.Tensor, targets: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
    return criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def apply_step_learning_rates(
    optimizer: torch.optim.Optimizer,
    base_lrs: list[float],
    step: int,
    args: argparse.Namespace,
) -> None:
    """Set warmup/cosine/step learning rates for the upcoming optimizer update."""
    warmup = int(args.warmup_steps)
    if warmup > 0 and step <= warmup:
        scale = float(step) / float(warmup)
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * scale
        return

    if args.lr_scheduler == "plateau":
        # ReduceLROnPlateau owns the rates after warmup; do not overwrite them.
        return

    if args.lr_scheduler == "cosine":
        decay_steps = max(1, int(args.max_steps) - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            min_lr = min(float(args.lr_min), base_lr)
            group["lr"] = min_lr + (base_lr - min_lr) * cosine
    elif args.lr_scheduler == "step":
        decay_steps = max(1, int(args.lr_step_size))
        num_decays = max(0, (step - warmup) // decay_steps)
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = max(float(args.lr_min), base_lr * (float(args.lr_gamma) ** num_decays))
    else:  # none
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr


def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion: nn.Module,
    args: argparse.Namespace,
    desc: str,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    processed_batches = 0
    with torch.no_grad():
        for batch_index, (input_ids, targets) in enumerate(tqdm(loader, desc=desc, leave=False)):
            if args.max_eval_batches > 0 and batch_index >= args.max_eval_batches:
                break
            input_ids = input_ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast_context(args, device):
                logits = model(input_ids=input_ids).logits
                loss = compute_loss(logits, targets, criterion)
            count = int((targets != -100).sum().item())
            total_loss += float(loss.item()) * count
            total_tokens += count
            processed_batches += 1
    if total_tokens == 0:
        raise RuntimeError("Evaluation processed zero tokens")
    mean_loss = total_loss / total_tokens
    perplexity = math.exp(min(mean_loss, 20.0))
    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "tokens": float(total_tokens),
        "batches": float(processed_batches),
    }


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    if args.log_interval <= 0 or args.eval_interval <= 0:
        raise ValueError("log-interval and eval-interval must be positive")
    if args.max_train_batches < 0 or args.max_eval_batches < 0:
        raise ValueError("max-train-batches and max-eval-batches must be non-negative")
    if args.train_fraction <= 0.0 or args.train_fraction > 1.0:
        raise ValueError("train-fraction must be in (0, 1]")
    if args.warmup_steps < 0:
        raise ValueError("warmup-steps must be non-negative")
    if args.lr_min < 0.0 or args.lr_step_size <= 0 or args.lr_gamma <= 0.0:
        raise ValueError("lr-min must be non-negative; lr-step-size and lr-gamma must be positive")
    if args.tele_start_step < 1 or args.tele_limit_step < 0 or args.tele_interval < 0:
        raise ValueError("tele-start-step must be >= 1; tele-limit-step and tele-interval must be >= 0")
    if args.tele_epoch_array is not None:
        warnings.warn(
            "--tele-epoch-array is deprecated and ignored in step-based mode; "
            "use --tele-start-step, --tele-limit-step, and --tele-interval instead.",
            stacklevel=2,
        )
    if args.tele_method in TELEPORT_METHODS and args.opt != "muon":
        raise ValueError("LM teleportation with optimizer-state transport requires --opt muon")
    if args.tele_method in TELEPORT_METHODS and not (args.tele_att or args.tele_mlp):
        raise ValueError("Enable --tele-att 1 and/or --tele-mlp 1 for teleportation")
    if args.tele_method == "naive" and args.n_teleport < 2:
        raise ValueError("Naive teleportation requires --n-teleport >= 2")
    if args.tele_method in CSD_TELE_METHODS and args.tele_candidates < 2:
        raise ValueError("CSD teleportation requires --tele-candidates >= 2")
    if args.tele_nesterov_only:
        if args.opt != "muon":
            raise ValueError("--tele-nesterov-only requires --opt muon.")
        if args.tele_method not in NESTEROV_CSD_TELE_METHODS:
            raise ValueError(
                "--tele-nesterov-only requires a Nesterov CSD --tele-method."
            )

    if args.tele_method in NESTEROV_CSD_TELE_METHODS and not (
        args.nesterov or args.tele_nesterov_only
    ):
        raise ValueError(
            "This Nesterov CSD criterion requires either --nesterov (Nesterov Muon "
            "updates throughout training) or --tele-nesterov-only (EMA Muon updates "
            "with Nesterov used only for teleportation scoring)."
        )

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(args.seed)
    device = torch.device(args.devices if torch.cuda.is_available() else "cpu")

    tokenizer_name = resolve_model_name(args.model_name)
    train_loader, val_loader, test_loader, tokenizer, data_sizes = get_wikitext_dataloaders(
        dataset_config=args.dataset_config,
        model_name=tokenizer_name,
        block_size=args.block_size,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        force_retokenize=args.force_retokenize,
        dataset_source=args.dataset_source,
        train_fraction=args.train_fraction,
        data_seed=args.data_seed,
    )

    if len(train_loader) <= 0:
        raise RuntimeError("The training loader contains no batches")
    batches_per_epoch = len(train_loader)
    if args.max_train_batches > 0:
        batches_per_epoch = min(batches_per_epoch, args.max_train_batches)
    if args.max_steps is None:
        if args.epochs is not None:
            if args.epochs <= 0:
                raise ValueError("epochs must be positive when using the deprecated compatibility option")
            args.max_steps = int(args.epochs) * batches_per_epoch
            warnings.warn(
                f"--epochs is deprecated; converted {args.epochs} passes to {args.max_steps} optimizer steps. "
                "Use --max-steps for new experiments.",
                stacklevel=2,
            )
        else:
            args.max_steps = 1000
    elif args.epochs is not None:
        warnings.warn("Both --max-steps and --epochs were supplied; --max-steps takes precedence.", stacklevel=2)
    if args.max_steps <= 0:
        raise ValueError("max-steps must be positive")
    if args.warmup_steps >= args.max_steps and args.warmup_steps > 0:
        raise ValueError("warmup-steps must be smaller than max-steps")
    if args.tele_interval == 0:
        args.tele_interval = args.max_steps

    run_name = build_run_name(args)
    save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)

    model, load_report = build_model(args, tokenizer, device)
    if args.gradient_checkpointing:
        if not hasattr(model, "gradient_checkpointing_enable"):
            raise ValueError("Gradient checkpointing is currently supported for Llama/Qwen HF backbones only.")
        model.gradient_checkpointing_enable()
    optimizer = build_optimizer(model, args)
    base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    if args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.lr_gamma, patience=1,
            min_lr=args.lr_min,
        )
    else:
        scheduler = None

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    project, entity, mode = load_wandb_settings(args)
    tokenizer.save_pretrained(save_dir)

    selected_train_tokens = int(data_sizes.get("train_selected_tokens", data_sizes.get("train_tokens", 0)))
    tokens_per_full_batch = args.batch_size * args.block_size
    print("\n========== CAUSAL LM WIKITEXT CONFIGURATION ==========")
    print("Device:", device)
    print("Position embedding:", model.position_embedding)
    print("Tokenizer:", args.model_name)
    print("Initialization:", load_report)
    print("Model parameters:", sum(p.numel() for p in model.parameters()))
    print("Architecture:", getattr(model.config, "model_type", "gpt2-custom"))
    print("Model width/layers/query-heads/KV-heads/FFN:", model.config.n_embd, model.config.n_layer, model.config.n_head, getattr(model.config, "n_kv_head", model.config.n_head), model.config.n_inner)
    print("Activation:", model.config.activation_function)
    if args.gradient_checkpointing:
        print("Gradient checkpointing: enabled")
    print("Train/validation/test sizes:", data_sizes)
    print("Effective train tokens:", selected_train_tokens)
    print("Train fraction:", args.train_fraction)
    print("Max optimizer steps:", args.max_steps)
    print("Tokens per full batch:", tokens_per_full_batch)
    print("Approx. tokens at max steps:", args.max_steps * tokens_per_full_batch)
    print("Warmup/evaluation/log intervals:", args.warmup_steps, args.eval_interval, args.log_interval)
    print("=======================================================\n")

    with wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        config=vars(args),
        dir=save_dir,
        mode=mode,
        job_type="language-model-finetuning",
    ) as run:
        tele_scheduler = None
        if args.tele_method in TELEPORT_METHODS and args.tele_batch > 0:
            tele_scheduler = generate_tele_scheduler(
                tele_batch=args.tele_batch,
                number_of_batch=args.tele_interval,
                tele_opt=args.tele_opt,
                tele_cons=args.tele_cons,
            )

        global_step = 0
        total_processed_tokens = 0
        best_val_loss = float("inf")
        best_step = 0
        best_epoch = 0
        train_iterator = iter(train_loader)
        epoch = 1
        batch_index_in_epoch = 0
        interval_loss_sum = 0.0
        interval_tokens = 0

        progress = tqdm(range(1, args.max_steps + 1), desc="Training", unit="step")
        for step_number in progress:
            if batch_index_in_epoch >= batches_per_epoch:
                epoch += 1
                batch_index_in_epoch = 0
                train_iterator = iter(train_loader)
            try:
                input_ids, targets = next(train_iterator)
            except StopIteration:
                epoch += 1
                batch_index_in_epoch = 0
                train_iterator = iter(train_loader)
                try:
                    input_ids, targets = next(train_iterator)
                except StopIteration as exc:
                    raise RuntimeError("The training loader produced no batches") from exc

            batch_index_in_epoch += 1
            input_ids = input_ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            model.train()

            apply_step_learning_rates(optimizer, base_lrs, step_number, args)

            teleport_is_scheduled = (
                tele_scheduler is not None
                and step_number >= args.tele_start_step
                and (args.tele_limit_step == 0 or step_number <= args.tele_limit_step)
                and bool(tele_scheduler[(step_number - 1) % args.tele_interval])
            )
            if teleport_is_scheduled:
                accepted, _teleport_info = try_teleportation(
                    model=model,
                    optimizer=optimizer,
                    batch=(input_ids, targets),
                    criterion=criterion,
                    args=args,
                    step_index=global_step,
                )

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args, device):
                logits = model(input_ids=input_ids).logits
                loss = compute_loss(logits, targets, criterion)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            token_count = int((targets != -100).sum().item())
            loss_value = float(loss.detach().float().item())
            interval_loss_sum += loss_value * token_count
            interval_tokens += token_count
            total_processed_tokens += token_count
            global_step = step_number

            progress.set_postfix(
                loss=f"{loss_value:.3f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                epoch=epoch,
            )

            should_log = (global_step % args.log_interval == 0) or (global_step == args.max_steps)
            should_eval = (global_step % args.eval_interval == 0) or (global_step == args.max_steps)

            train_log = None
            if should_log and interval_tokens > 0:
                interval_loss = interval_loss_sum / interval_tokens
                train_log = {
                    "train/loss": interval_loss,
                    "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
                if args.opt == "muon":
                    train_log["train/muon_learning_rate"] = float(optimizer.param_groups[0]["lr"])
                    train_log["train/adam_learning_rate"] = float(optimizer.param_groups[1]["lr"])
                else:
                    train_log["train/adamw_learning_rate"] = float(optimizer.param_groups[0]["lr"])
                interval_loss_sum = 0.0
                interval_tokens = 0

            if should_eval:
                val_metrics = evaluate(
                    model,
                    val_loader,
                    device,
                    criterion,
                    args,
                    desc=f"[Step {global_step}/{args.max_steps}] Validation",
                )

                if scheduler is not None and global_step >= args.warmup_steps:
                    scheduler.step(val_metrics["loss"])

                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "epoch": epoch,
                    "batch_index_in_epoch": batch_index_in_epoch,
                    "global_step": global_step,
                    "processed_tokens": total_processed_tokens,
                    "validation_loss": val_metrics["loss"],
                    "validation_perplexity": val_metrics["perplexity"],
                    "model_config": model.config_dict(),
                    "position_embedding": args.position_embedding,
                    "model_name": args.model_name,
                    "args": vars(args),
                }
                torch.save(checkpoint, os.path.join(save_dir, "last.pt"))
                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    best_step = global_step
                    best_epoch = epoch
                    torch.save(checkpoint, os.path.join(save_dir, "best.pt"))

                validation_log = {
                    "validation/loss": val_metrics["loss"],
                    "validation/perplexity": val_metrics["perplexity"],
                }
                if train_log is not None:
                    validation_log.update(train_log)
                run.log(validation_log, step=global_step)
                model.train()
            elif train_log is not None:
                run.log(train_log, step=global_step)

        best_checkpoint_path = os.path.join(save_dir, "best.pt")
        if not os.path.isfile(best_checkpoint_path):
            raise RuntimeError("No best validation checkpoint was saved")
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model_state_dict"])
        test_metrics = evaluate(
            model, test_loader, device, criterion, args, desc="Final test evaluation"
        )
        print(
            f"Final test loss: {test_metrics['loss']:.6f}; "
            f"perplexity: {test_metrics['perplexity']:.4f}"
        )

        run.summary["best/validation_loss"] = best_val_loss
        run.summary["best/validation_perplexity"] = math.exp(min(best_val_loss, 20.0))
        run.summary["best/step"] = best_step
        run.summary["best/epoch"] = best_epoch



if __name__ == "__main__":
    main()

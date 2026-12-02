from __future__ import annotations

from typing import Any

import torch


def _torch_dtype(value: str | None):
    if value in (None, "auto", "none"):
        return "auto" if value == "auto" else None
    mapping = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16,
               "float16": torch.float16, "fp32": torch.float32, "float32": torch.float32}
    try:
        return mapping[value.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported model dtype {value!r}") from exc


def load_tokenizer(config: dict):
    from transformers import AutoTokenizer

    model_cfg = config.get("model", config)
    source = model_cfg.get("tokenizer", model_cfg.get("checkpoint"))
    if not source:
        raise ValueError("A model checkpoint or tokenizer must be configured for language tasks")
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        cache_dir=model_cfg.get("cache_dir"),
        revision=model_cfg.get("revision"),
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer



def _load_optional_weights(model, model_cfg: dict, info: dict):
    """Load a project checkpoint on top of a base model configuration.

    This is used by teacher models that were first fine-tuned in this project:
    the HF checkpoint provides architecture/initial weights, while weights_path
    restores the task-specific classifier or language-model head.
    """
    weights_path = model_cfg.get("weights_path")
    if not weights_path:
        return model, info
    import os
    if not os.path.isfile(os.path.expanduser(str(weights_path))):
        raise FileNotFoundError(f"model.weights_path does not exist: {weights_path}")
    checkpoint = torch.load(os.path.expanduser(str(weights_path)), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "The project checkpoint does not match the selected model. "
            f"Missing keys: {missing[:8]}; unexpected keys: {unexpected[:8]}"
        )
    info = dict(info)
    info["weights_path"] = str(weights_path)
    info["task_weights_loaded"] = True
    return model, info

def load_model(config: dict, *, task: str | None = None, tokenizer=None):
    """Instantiate a scratch or pretrained vision/causal-LM model."""
    from transformers import AutoModelForCausalLM, AutoModelForImageClassification

    model_cfg = config.get("model", {})
    task = task or str(config.get("task", "vision"))
    architecture = str(model_cfg.get("architecture", "vit")).lower()
    mode = str(config.get("mode", "scratch")).lower()
    checkpoint = model_cfg.get("checkpoint")
    cache_dir = model_cfg.get("cache_dir")
    revision = model_cfg.get("revision")
    dtype = _torch_dtype(model_cfg.get("dtype"))

    if task == "vision":
        if mode == "scratch":
            if architecture not in {"vit", "deit"}:
                raise ValueError("Scratch vision initialization currently supports ViT/DeiT only")
            from transformers import ViTConfig, ViTForImageClassification
            from src.vit.model import ViTRoPEForImageClassification

            image_size = int(model_cfg.get("image_size", 224))
            patch_size = int(model_cfg.get("patch_size", 16))
            hidden = int(model_cfg.get("hidden_size", 192))
            layers = int(model_cfg.get("num_hidden_layers", 12))
            heads = int(model_cfg.get("num_attention_heads", 3))
            intermediate = int(model_cfg.get("intermediate_size", 768))
            num_labels = int(model_cfg.get("num_labels", 1000))
            channels = int(model_cfg.get("num_channels", 3))
            config_obj = ViTConfig(
                image_size=image_size, patch_size=patch_size,
                hidden_size=hidden, num_hidden_layers=layers,
                num_attention_heads=heads, intermediate_size=intermediate,
                num_channels=channels, num_labels=num_labels,
                qkv_bias=True, hidden_act=str(model_cfg.get("hidden_act", "gelu")),
                hidden_dropout_prob=float(model_cfg.get("dropout", 0.0)),
                attention_probs_dropout_prob=float(model_cfg.get("attention_dropout", 0.0)),
            )
            if str(model_cfg.get("position_embedding", "learnable")).lower() == "rope":
                model = ViTRoPEForImageClassification(config_obj)
                return _load_optional_weights(model, model_cfg, {"initialization": "scratch", "checkpoint": None})
            model = ViTForImageClassification(config_obj)
            return _load_optional_weights(model, model_cfg, {"initialization": "scratch", "checkpoint": None})

        if not checkpoint:
            raise ValueError("Pretrained vision fine-tuning requires model.checkpoint")
        load_kwargs = {
            "num_labels": int(model_cfg.get("num_labels", 1000)),
            "ignore_mismatched_sizes": bool(model_cfg.get("ignore_mismatched_sizes", True)),
            "cache_dir": cache_dir,
            "revision": revision,
        }
        if dtype is not None:
            load_kwargs["torch_dtype"] = dtype
        model = AutoModelForImageClassification.from_pretrained(checkpoint, **load_kwargs)
        info = {"initialization": "pretrained", "checkpoint": checkpoint}
        return _load_optional_weights(model, model_cfg, info)

    if task in {"language", "causal_lm", "lm"}:
        if architecture in {"gpt2_custom", "custom_gpt2"}:
            from src.lm.model import GPT2LMConfig, GPT2LMForCausalLM
            if mode == "scratch":
                tokenizer = tokenizer or load_tokenizer(config)
                config_obj = GPT2LMConfig(
                    vocab_size=len(tokenizer),
                    n_positions=int(model_cfg.get("max_position_embeddings", 1024)),
                    n_embd=int(model_cfg.get("hidden_size", 128)),
                    n_layer=int(model_cfg.get("num_hidden_layers", 16)),
                    n_head=int(model_cfg.get("num_attention_heads", 8)),
                    n_inner=int(model_cfg.get("intermediate_size", 2048)),
                    embd_pdrop=float(model_cfg.get("dropout", 0.1)),
                    attn_pdrop=float(model_cfg.get("attention_dropout", 0.0)),
                    resid_pdrop=float(model_cfg.get("dropout", 0.1)),
                    activation_function=str(model_cfg.get("activation", "gelu")),
                )
                model = GPT2LMForCausalLM(
                    config_obj, position_embedding=str(model_cfg.get("position_embedding", "rope"))
                )
                return _load_optional_weights(model, model_cfg, {"initialization": "scratch", "checkpoint": None})
            if not checkpoint:
                raise ValueError("Pretrained custom GPT-2 requires model.checkpoint")
            model, info = GPT2LMForCausalLM.from_pretrained(
                model_name=checkpoint,
                position_embedding=str(model_cfg.get("position_embedding", "learned_ape")),
                cache_dir=cache_dir,
                revision=revision,
            )
            return _load_optional_weights(model, model_cfg, info)

        if mode == "scratch":
            raise ValueError(
                "Scratch initialization for Llama/Qwen is not configured; use custom_gpt2 "
                "or load a pretrained checkpoint."
            )
        if not checkpoint:
            raise ValueError("Pretrained language fine-tuning requires model.checkpoint")
        load_kwargs = {
            "cache_dir": cache_dir,
            "revision": revision,
            "trust_remote_code": bool(model_cfg.get("trust_remote_code", False)),
        }
        if dtype is not None:
            load_kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(checkpoint, **load_kwargs)
        info = {"initialization": "pretrained", "checkpoint": checkpoint}
        return _load_optional_weights(model, model_cfg, info)

    raise ValueError(f"Unsupported task {task!r}")


def apply_lora(model, config: dict):
    """Apply PEFT LoRA. Teleportation over LoRA is deliberately rejected for now."""
    lora_cfg = config.get("finetuning", {})
    if str(lora_cfg.get("method", "full")).lower() != "lora":
        return model
    if bool(config.get("teleportation", {}).get("enabled", False)):
        raise NotImplementedError(
            "Teleportation with PEFT LoRA is disabled until the base-weight symmetry "
            "is transported through LoRA A/B factors exactly. Run LoRA without teleportation."
        )
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError("Install peft to use finetuning.method='lora'") from exc
    lora = LoraConfig(
        r=int(lora_cfg.get("rank", 8)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=lora_cfg.get("target_modules"),
        bias=str(lora_cfg.get("bias", "none")),
        # Use generic PEFT wrapping for vision so pixel_values are forwarded
        # unchanged; decoder LMs use PEFT's causal-LM wrapper.
        task_type=None if config.get("task") == "vision" else "CAUSAL_LM",
    )
    return get_peft_model(model, lora)

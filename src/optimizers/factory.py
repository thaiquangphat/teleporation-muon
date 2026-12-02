from __future__ import annotations

import torch


def build_optimizer(model, config: dict, *, architecture: str = "", lora: bool = False):
    name = str(config.get("name", "adamw")).lower()
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 0.0))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("The model has no trainable parameters")

    if name == "adamw" or lora:
        optimizer = torch.optim.AdamW(
            [p for _, p in trainable], lr=lr,
            betas=tuple(config.get("betas", (0.9, 0.95))),
            eps=float(config.get("eps", 1e-8)), weight_decay=weight_decay,
        )
        optimizer.parameter_names = {id(p): n for n, p in trainable}
        return optimizer

    if name != "muon":
        raise ValueError(f"Unsupported optimizer {name!r}. Current implementations: adamw, muon")

    from src.vit.muon import SingleDeviceMuonWithAuxAdam

    momentum = float(config.get("momentum", 0.9))
    nesterov = bool(config.get("nesterov", False))
    adam_lr = float(config.get("adam_lr", min(lr, 3e-4)))
    adam_weight_decay = float(config.get("adam_weight_decay", weight_decay))
    muon_only_name_parts = tuple(
        str(part).lower() for part in config.get(
            "adamw_name_parts",
            ["embed", "lm_head", "classifier", "pooler", "score", "norm"],
        )
    )
    muon_parameters, adam_parameters = [], []
    architecture_name = str(architecture).lower().replace("-", "_")
    for param_name, parameter in trainable:
        if architecture_name in {"gpt2_custom", "custom_gpt2", "gpt2"}:
            is_muon_matrix = parameter.ndim >= 2 and param_name.startswith("transformer.h.")
        else:
            is_muon_matrix = (
                parameter.ndim >= 2
                and not any(part in param_name.lower() for part in muon_only_name_parts)
            )
        (muon_parameters if is_muon_matrix else adam_parameters).append(parameter)
    if not muon_parameters:
        raise ValueError("Muon has no eligible matrix parameters")
    if not adam_parameters:
        # A model consisting only of matrix parameters is still valid. Add a
        # zero-sized auxiliary group only if the optimizer implementation
        # allows it; instead fail clearly so users can use AdamW or configure
        # an explicit auxiliary parameter group.
        raise ValueError("Muon requires at least one auxiliary AdamW parameter")

    optimizer = SingleDeviceMuonWithAuxAdam([
        {
            "params": muon_parameters, "use_muon": True, "lr": lr,
            "momentum": momentum, "nesterov": nesterov,
            "weight_decay": weight_decay,
        },
        {
            "params": adam_parameters, "use_muon": False, "lr": adam_lr,
            "betas": tuple(config.get("adam_betas", (0.9, 0.95))),
            "eps": float(config.get("adam_eps", 1e-10)),
            "weight_decay": adam_weight_decay,
        },
    ])
    optimizer.parameter_names = {id(p): n for n, p in trainable}
    optimizer.diagnostics_enabled = False
    return optimizer

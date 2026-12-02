from __future__ import annotations

import os
import torch


def save_checkpoint(path, model, optimizer, *, epoch, step, metric, config):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch), "step": int(step), "metric": float(metric),
        "config": config,
    }, path)

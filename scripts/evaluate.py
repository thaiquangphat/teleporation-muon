#!/usr/bin/env python3
"""Evaluate a saved checkpoint. Use the experiment YAML for model construction."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import torch

from src.training.runner import read_config
from src.models.factory import apply_lora, load_model, load_tokenizer
from src.data.vision import build_vision_loaders
from src.data.language import build_language_loaders
from src.training.runner import _device, _evaluate_vision, _evaluate_language


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    task = str(config.get("task", "vision"))
    device = _device(config)
    tokenizer = load_tokenizer(config) if task in {"language", "lm", "causal_lm"} else None
    model, _ = load_model(config, task=task, tokenizer=tokenizer)
    model = apply_lora(model, config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    model.to(device)
    if task == "vision":
        _, val = build_vision_loaders(config)
        loss, metric = _evaluate_vision(model, val, device, str(config.get("training", {}).get("precision", "none")))
        print({"validation_loss": loss, "accuracy": metric})
    else:
        _, val, _, _ = build_language_loaders(config, tokenizer)
        loss = _evaluate_language(model, val, device, str(config.get("training", {}).get("precision", "none")))
        import math
        print({"validation_loss": loss, "perplexity": math.exp(min(loss, 20.0))})


if __name__ == "__main__":
    main()

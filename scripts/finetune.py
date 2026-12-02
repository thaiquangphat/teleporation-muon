#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from src.training.runner import read_config, run_standard


def main():
    parser = argparse.ArgumentParser(description="Run a pretrained-model fine-tuning experiment")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    config["mode"] = "finetune"
    run_standard(config)


if __name__ == "__main__":
    main()

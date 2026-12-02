#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root, or pass an explicit output directory:
#   bash data_wkt103.sh ./data/wt103
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${1:-$SCRIPT_DIR/data/wt103}"
DOWNLOAD_DIR="$SCRIPT_DIR/data/.wikitext103-download"
mkdir -p "$DATA_DIR" "$DOWNLOAD_DIR"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Kaggle CLI is required. Install it and configure Kaggle credentials first." >&2
  exit 1
fi

kaggle datasets download -d vadimkurochkin/wikitext-103 -p "$DOWNLOAD_DIR"
unzip -o "$DOWNLOAD_DIR/wikitext-103.zip" -d "$DOWNLOAD_DIR"
SOURCE_DIR="$DOWNLOAD_DIR/wikitext-103/wikitext-103"

for split in train valid test; do
  source_file="$SOURCE_DIR/wiki.${split}.tokens"
  if [[ ! -f "$source_file" ]]; then
    echo "Expected WikiText file was not found: $source_file" >&2
    exit 1
  fi
  case "$split" in
    train) target_file="$DATA_DIR/train.txt" ;;
    valid) target_file="$DATA_DIR/valid.txt" ;;
    test) target_file="$DATA_DIR/test.txt" ;;
  esac
  cp "$source_file" "$target_file"
done

echo "WikiText-103 files prepared under $DATA_DIR"

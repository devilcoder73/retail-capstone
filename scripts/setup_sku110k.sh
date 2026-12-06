#!/usr/bin/env bash
# Download SKU-110K from the authors' official link and build the YOLO dataset in data/sku110k.
# Usage (from repo root): bash scripts/setup_sku110k.sh [max_side, default 1280] [dest dir, default /content]
# The download streams into tar (no 12 GB archive on disk) and is skipped if already complete.
# Meant for Colab. Locally, run scripts/prepare_sku110k.py on your own copy instead.
set -euo pipefail
MAX_SIDE=${1:-1280}
DEST=${2:-/content}
URL=http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz

if [ ! -f "$DEST/SKU110K_fixed/.complete" ]; then
  SECONDS=0
  if [ -d "$DEST/SKU110K_fixed" ]; then
    echo "$DEST/SKU110K_fixed exists without .complete (interrupted download?). Delete it and rerun." >&2
    exit 1
  fi
  curl -sSL --retry 3 "$URL" | tar -xz -C "$DEST"
  touch "$DEST/SKU110K_fixed/.complete"
  echo "SKU-110K downloaded in $((SECONDS / 60)) min $((SECONDS % 60)) s"
fi

mkdir -p data
SECONDS=0
python scripts/prepare_sku110k.py "$DEST/SKU110K_fixed" data/sku110k "$MAX_SIDE" > data/sku110k_audit.log
echo "YOLO dataset (max side $MAX_SIDE) built in $((SECONDS / 60)) min $((SECONDS % 60)) s; audit: data/sku110k/audit.json"

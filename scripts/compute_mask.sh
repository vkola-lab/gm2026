#!/usr/bin/env bash
set -euo pipefail

# -------------------------
# Paths
# -------------------------
SLIDE_GLOB="<path/to/WSI/dataset>/*.svs"     # *.svs, *.tiff, etc.
OUT_DIR="<path/to/masks>"

# -------------------------
# Thresholds
# -------------------------
TH_H_L=0.8
TH_H_U=2.0
TH_S=0.03
TH_V=0.2

# -------------------------
# Run
# -------------------------
python ../preprocessing/WSI/compute_mask.py \
  -o "${OUT_DIR}" \
  -H "${TH_H_L}" \
  -U "${TH_H_U}" \
  -S "${TH_S}" \
  -V "${TH_V}" \
  "${SLIDE_GLOB}"

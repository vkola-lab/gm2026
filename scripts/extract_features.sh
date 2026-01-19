#!/usr/bin/env bash
set -euo pipefail

# -------------------------
# Configuration
# -------------------------
PATCH_GLOB="<path/to/WSI/patch/folder>*"   # WSI patch folders; each subfolder contains patch images named like x_y.jpeg
OUT_ROOT="<path/to/output/root>"

# compute parameters
BATCH_SIZE=128
NUM_WORKERS=8
PRECISION="bf16"     # bf16 | fp16 | fp32
EDGE_TOL=1           # 8-neighborhood
PIN_MEMORY=true

# -------------------------
# Environment
# -------------------------
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# -------------------------
# Run
# -------------------------
python ../preprocessing/WSI/extract_features.py \
  --dataset "${PATCH_GLOB}" \
  --output "${OUT_ROOT}" \
  --batch_size ${BATCH_SIZE} \
  --num_workers ${NUM_WORKERS} \
  --precision ${PRECISION} \
  --tol ${EDGE_TOL} \
  --pin-memory \
  --meta

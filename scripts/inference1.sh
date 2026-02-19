#!/usr/bin/env bash
set -euo pipefail

# - If scenario is WSI_GE (no --mask-gene/--mask-wsi), inference1.py will run 3 views automatically:
#   (both, wsi-only, gene-only)
# - If passing --mask-gene or --mask-wsi, it will run the single "default" view only.
# - If --ckpt-dir is omitted, ckpt_dir is inferred from ckpt-root/model_name/con_name reconstructed from args.

python ../src/model/inference1.py \
  --cuda-loc 0 \
  --root "<paired/data/root>" \
  --gene-dir "<gene/data/root>"   $(: e.g. ../../preprocessing/gene/abcd/csv)  \
  --img-dir "<img/data/root>"      $(: e.g. ../../preprocessing/WSI/img_data/uni)  \
  --n-fold 5 \
  --batch-size 4 \
  --acm-steps 2 \
  --d-model 256 \
  --nhead 4 \
  --nenc 1 \
  --n-cluster 20 \
  --epochs 50 \
  --lr 2e-4 \
  --weight-decay 0.02 \
  --mdrop 0.3 \
  --ckpt-root "../ckpt" \
  --sort-config-keys \
  --save-npy

# if using explicit --ckpt-dir (skips con_name inference):
# python ../src/model/inference1.py \
#   --cuda-loc 0 \
#   --root "<paired/data/root>" \
#   --gene-dir "<gene/data/root>" \
#   --img-dir "<img/data/root>" \
#   --n-fold 5 \
#   --batch-size 4 \
#   --ckpt-dir "../ckpt/WSI_GE/<con_name>" \
#   --save-npy
#
# WSI-only inference (runs a single default view with gene masked):
# python ../src/model/inference1.py ... --mask-gene
#
# GE-only inference (runs a single default view with WSI masked):
# python ../src/model/inference1.py ... --mask-wsi
#
# External testing (add --external; --ext-gene-dir for external gene data dir):
# python ../src/model/inference1.py ... --external --ext-gene-dir "<ext/gene/data/root>"
#
# External DECAMP cohort specifically:
# python ../src/model/inference1.py ... --external --decamp --ext-gene-dir "<ext/gene/data/root>"
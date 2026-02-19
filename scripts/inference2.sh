#!/usr/bin/env bash
set -euo pipefail

python ../src/model/inference2.py \
  --cuda-loc 0 \
  --root "<paired/fusion/data/root>" \
  --gene-dir "<gene/data/root>"   $(: e.g. ../../preprocessing/gene/flexible_fusion/csv) \
  --img-dir "<img/data/root>"    $(: e.g. ../../preprocessing/WSI/img_data/uni/flexible_fusion) \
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
# python ../src/model/inference2.py \
#   --cuda-loc 0 \
#   --root "<paired/data/root>" \
#   --gene-dir "<gene/data/root>" \
#   --img-dir "<img/data/root>" \
#   --n-fold 5 \
#   --batch-size 4 \
#   --ckpt-dir "../ckpt/flexible_fusion/<con_name>" \
#   --save-npy
#
# WSI-only inference (runs a single default view with gene masked):
# python ../src/model/inference2.py ... --mask-gene
#
# GE-only inference (runs a single default view with WSI masked):
# python ../src/model/inference2.py ... --mask-wsi
#
# External testing (--ext-gene-dir and --ext-img-dir can differ from --gene-dir/--img-dir):
# python ../src/model/inference2.py ... --external \
#   --ext-gene-dir "<ext/gene/data/root>" \
#   --ext-img-dir "<ext/img/data/root>"
#
# External DECAMP cohort specifically:
# python ../src/model/inference2.py ... --external --decamp \
#   --ext-gene-dir "<ext/gene/data/root>" \
#   --ext-img-dir "<ext/img/data/root>"
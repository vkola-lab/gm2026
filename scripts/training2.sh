#!/usr/bin/env bash
set -euo pipefail

python ../src/model/training2.py \
  --cuda-loc 0 \
  --root "<paired/fusion/data/root>" \
  --gene-dir "<gene/data/root>"   $(: e.g. ../../preprocessing/gene/flexible_fusion/csv) \
  --img-dir "<img/data/root>"    $(: e.g. ../../preprocessing/WSI/img_data/uni) \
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
  --sort-config-keys

##### other scenarios #####
# Set explicit final stochastic masking probs per modality (overrides --mdrop):
# python ../src/model/training2.py ... --p-ge 0.4 --p-wsi 0.2
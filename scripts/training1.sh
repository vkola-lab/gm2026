#!/bin/bash
set -euo pipefail

# - Default scenario is WSI_GE (train on both, eval on wsi/gene/both) as long as --mask-gene/--mask-wsi isnot set.
# - For WSI_GE stochastic masking, optionally set --p-ge / --p-wsi (defaults to --mdrop if omitted).

python ../src/model/training1.py \
  --cuda-loc 0 \
  --root "<paired/data/root>" \
  --gene-dir "<gene/data/root>"  $(: e.g. ../../preprocessing/gene/abcd/csv) \
  --img-dir "<img/data/root>"    $(: e.g. ../../preprocessing/WSI/img_data/uni) \
  --feat-model uni \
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
# WSI-only (mask gene):
# python ../src/model/training1.py ... --mask-gene
#
# GE-only (mask WSI):
# python ../src/model/training1.py ... --mask-wsi
#
# WSI_GE + explicit final stochastic masking probs (overrides --mdrop):
# python ../src/model/training1.py ... --p-ge 0.3 --p-wsi 0.3
#!/usr/bin/env bash
set -euo pipefail

# -------------------------
# Paths
# -------------------------
SLIDE_GLOB="<path/to/WSI/dataset>/*.svs"    # *.svs, *.tif, etc.
OUT_ROOT="<path/to/output/root>"
MASK_DIR="<path/to/masks>"    # either a directory containing <slide_id>.npz for each slide or a single .npz file if running one slide

# -------------------------
# Tiling parameters
# -------------------------
JOBS=8            # -j worker processes
TILE_SIZE=128     # -s tile size
OVERLAP=0         # -e overlap
FORMAT="jpeg"     # -f jpeg|png
QUALITY=90        # -Q jpeg quality
ROIPC=15          # -R minimum tissue percentage (used with mask)
MASK_TYPE=1       # -m 1: keep tiles with tissue >= threshold; 0: keep <= threshold
MAG=-1            # -M -1 for all mags; or e.g. 20 to force 20x if present

# normalization (optional, leave empty to disable)
# example: "57,22,-8,20,10,5"
NORMALIZE=""

# -------------------------
# Run
# -------------------------
echo "Running:"
python ../preprocessing/WSI/tile_WSI.py \
  -o "${OUT_ROOT}" \
  -j "${JOBS}" \
  -s "${TILE_SIZE}" \
  -e "${OVERLAP}" \
  -f "${FORMAT}" \
  -Q "${QUALITY}" \
  -B "${MASK_DIR}" \
  -R "${ROIPC}" \
  -m "${MASK_TYPE}" \
  -M "${MAG}" \
  ${NORMALIZE:+-N "${NORMALIZE}"} \
  "${SLIDE_GLOB}"
#!/bin/bash
set -euo pipefail

# One-command A/B/C segmentation evaluation after features are already uplifted.
# A = Direct + Otsu
# B = fixed LUDVIG graph diffusion + Otsu
# C = B + QSG-Cut

SCENE=${1:?Usage: bash script/lerf_qsg_eval.sh <scene> [baseline|ray|core|dual] [ray_threshold] [core_coverage]}
MODE=${2:-baseline}
RAY=${3:-0.30}
CORE=${4:-0.40}

echo "============================================================"
echo "LERF A/B/C evaluation"
echo "Scene: ${SCENE}"
echo "Feature source: ${MODE}"
echo "A = Direct + Otsu"
echo "B = fixed LUDVIG Diffusion + Otsu (k=68, iterations=200)"
echo "C = seeded Otsu-restricted QSG-Cut v2"
echo "============================================================"

bash script/lerf_eval.sh \
  "${SCENE}" \
  lerf_eval_qsg \
  "${MODE}" \
  "${RAY}" \
  "${CORE}" \
  --qsg_cut

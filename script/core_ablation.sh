#!/bin/bash
set -euo pipefail

SCENE=${1:-ramen}
CONFIG=${2:-lerf_eval}
FIXED_RAY=${FIXED_RAY:-0.10}
BEST_METRIC=${BEST_METRIC:-iou_uplifted}
CORE_VALUES=(0.30 0.40 0.50 0.60 0.70 0.80 0.90 1.00)

OUT="logs/ablation/${SCENE}/core"
mkdir -p "${OUT}"

if [ ! -f "logs/lerf/${SCENE}/clip/baseline/features.npy" ] || [ ! -f "logs/lerf/${SCENE}/dinov2/baseline/features.npy" ]; then
    bash script/lerf_uplift.sh "${SCENE}" baseline
fi

bash script/lerf_eval.sh "${SCENE}" "${CONFIG}" baseline 2>&1 | tee "${OUT}/baseline.log"

for K in "${CORE_VALUES[@]}"; do
    T_TAG=$(awk -v x="${FIXED_RAY}" 'BEGIN { printf "%03d", int(x*100+0.5) }')
    K_TAG=$(awk -v x="${K}" 'BEGIN { printf "%03d", int(x*100+0.5) }')
    EXP="dual_t${T_TAG}_k${K_TAG}"

    echo "===== tau_r=${FIXED_RAY}, kappa=${K} ====="

    if [ -f "logs/lerf/${SCENE}/clip/${EXP}/features.npy" ] && [ -f "logs/lerf/${SCENE}/dinov2/${EXP}/features.npy" ]; then
        echo "[SKIP] Existing uplift: ${EXP}"
    else
        bash script/lerf_uplift.sh "${SCENE}" dual "${FIXED_RAY}" "${K}"
    fi

    bash script/lerf_eval.sh "${SCENE}" "${CONFIG}" dual "${FIXED_RAY}" "${K}" 2>&1 | tee "${OUT}/core_${K}.log"
done

python script/summarize_ablation.py     --kind core     --result_dir "${OUT}"     --baseline_log "${OUT}/baseline.log"     --points "${CORE_VALUES[@]}"     --metric "${BEST_METRIC}"

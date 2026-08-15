#!/bin/bash
set -euo pipefail

SCENE=${1:-ramen}
CONFIG=${2:-lerf_eval}
FIXED_CORE=${FIXED_CORE:-0.80}
BEST_METRIC=${BEST_METRIC:-iou_uplifted}
RAY_VALUES=(0.00 0.05 0.10 0.20 0.30 0.40 0.50 0.60)

OUT="logs/ablation/${SCENE}/ray"
mkdir -p "${OUT}"

if [ ! -f "logs/lerf/${SCENE}/clip/baseline/features.npy" ] || [ ! -f "logs/lerf/${SCENE}/dinov2/baseline/features.npy" ]; then
    bash script/lerf_uplift.sh "${SCENE}" baseline
fi

bash script/lerf_eval.sh "${SCENE}" "${CONFIG}" baseline 2>&1 | tee "${OUT}/baseline.log"

for T in "${RAY_VALUES[@]}"; do
    T_TAG=$(awk -v x="${T}" 'BEGIN { printf "%03d", int(x*100+0.5) }')
    K_TAG=$(awk -v x="${FIXED_CORE}" 'BEGIN { printf "%03d", int(x*100+0.5) }')
    EXP="dual_t${T_TAG}_k${K_TAG}"

    echo "===== tau_r=${T}, kappa=${FIXED_CORE} ====="

    if [ -f "logs/lerf/${SCENE}/clip/${EXP}/features.npy" ] && [ -f "logs/lerf/${SCENE}/dinov2/${EXP}/features.npy" ]; then
        echo "[SKIP] Existing uplift: ${EXP}"
    else
        bash script/lerf_uplift.sh "${SCENE}" dual "${T}" "${FIXED_CORE}"
    fi

    bash script/lerf_eval.sh "${SCENE}" "${CONFIG}" dual "${T}" "${FIXED_CORE}" 2>&1 | tee "${OUT}/ray_${T}.log"
done

python script/summarize_ablation.py     --kind ray     --result_dir "${OUT}"     --baseline_log "${OUT}/baseline.log"     --points "${RAY_VALUES[@]}"     --metric "${BEST_METRIC}"

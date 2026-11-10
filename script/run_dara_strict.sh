#!/usr/bin/env bash
set -euo pipefail
# Usage: CUDA_VISIBLE_DEVICES=3 DARA_PYTHON=/path/to/python bash script/run_dara_strict.sh figurines dual
cd "$(dirname "$0")/.."
scene=${1:?scene required}
mode=${2:-dual}
tr=${3:-0.30}
ta=${4:-0.01}
k=${5:-0.40}
python_bin=${DARA_PYTHON:-python}
export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD${PYTHONPATH:+:$PYTHONPATH}"
height=728; width=986
case "$scene" in
  teatime) height=730; width=988 ;;
  ramen) height=731; width=988 ;;
  waldo_kitchen) height=725; width=985 ;;
esac
exp_name=$("$python_bin" -c 'import sys; from argparse import Namespace; from utils.dara_gate import strict_config; print(strict_config({},Namespace(dara_mode=sys.argv[1],ray_threshold=float(sys.argv[2]),ray_absolute=float(sys.argv[3]),core_coverage=float(sys.argv[4])))["experiment_name"])' "$mode" "$tr" "$ta" "$k")
scene_path="dataset/lerf_ovs/$scene"
ply="$scene_path/gs/point_cloud/iteration_30000/point_cloud.ply"
for model in dinov2 clip; do
  "$python_bin" ludvig_uplift.py --colmap_dir "$scene_path" --gs_source "$ply" \
    --config "configs/dara_strict_${model}.yaml" --tag "$scene/$model" \
    --height "$height" --width "$width" --dara_mode "$mode" \
    --ray_threshold "$tr" --ray_absolute "$ta" --core_coverage "$k"
done
"$python_bin" script/eval_dara_strict.py --colmap_dir "$scene_path" --gs_source "$ply" \
  --config configs/dara_strict_eval.yaml --tag "$scene/evaluation/$exp_name" \
  --clip_bundle "logs/dara_audited/$scene/clip/$exp_name" \
  --dino_bundle "logs/dara_audited/$scene/dinov2/$exp_name" --height "$height" --width "$width" --eval_3d

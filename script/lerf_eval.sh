#!/bin/bash
scene=$1
config=$2
mode=${3:-dual}
ray_threshold=${4:-0.30}
core_coverage=${5:-0.40}

it="30000"
src_path="lerf_ovs"

height=728
width=986
if [ "$scene" = "teatime" ]; then
    width=988; height=730
elif [ "$scene" = "ramen" ]; then
    width=988; height=731
elif [ "$scene" = "waldo_kitchen" ]; then
    width=985; height=725
fi

fmt_param () {
    awk -v x="$1" 'BEGIN { printf "%03d", int(x * 100 + 0.5) }'
}
t_tag=$(fmt_param "$ray_threshold")
k_tag=$(fmt_param "$core_coverage")

case "$mode" in
    baseline) exp_name="baseline" ;;
    ray)      exp_name="ray_t${t_tag}_sp" ;;
    core)     exp_name="core_k${k_tag}_sp" ;;
    dual)     exp_name="dual_t${t_tag}_k${k_tag}_sp" ;;
    *)
        echo "Error: mode must be baseline | ray | core | dual"
        exit 1
        ;;
esac

echo "[DARA] scene=${scene} evaluate=${exp_name}"

extra_args=("${@:6}")

python ludvig_clip.py \
    --colmap_dir ./dataset/${src_path}/$scene \
    --gs_source ./dataset/${src_path}/$scene/gs/point_cloud/iteration_$it/point_cloud.ply \
    --config configs/${config}.yaml \
    --dino_features logs/lerf/${scene}/dinov2/${exp_name}/features.npy \
    --clip_features logs/lerf/${scene}/clip/${exp_name}/features.npy \
    --load_ply dinov2/${exp_name}/gaussians.ply \
    --height ${height} \
    --width ${width} \
    --tag ${scene} \
    --n_runs 5 \
    "${extra_args[@]}"

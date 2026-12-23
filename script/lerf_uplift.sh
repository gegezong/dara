#!/bin/bash
scene=$1
mode=${2:-dual}
ray_threshold=${3:-0.10}
core_coverage=${4:-0.80}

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

echo "[DARA] scene=${scene} mode=${mode} experiment=${exp_name}"

extra_args=("${@:5}")

model=dinov2
python ludvig_uplift.py \
    --colmap_dir ./dataset/${src_path}/$scene \
    --gs_source ./dataset/${src_path}/$scene/gs/point_cloud/iteration_$it/point_cloud.ply \
    --config configs/lerf_${model}.yaml \
    --height ${height} \
    --width ${width} \
    --tag ${scene}/${model} \
    --dara_mode ${mode} \
    --ray_threshold ${ray_threshold} \
    --core_coverage ${core_coverage} \
    "${extra_args[@]}"

model=clip
python ludvig_uplift.py \
    --colmap_dir ./dataset/${src_path}/$scene \
    --gs_source ./dataset/${src_path}/$scene/gs/point_cloud/iteration_$it/point_cloud.ply \
    --load_ply dinov2/${exp_name}/gaussians.ply \
    --config configs/lerf_${model}.yaml \
    --height ${height} \
    --width ${width} \
    --tag ${scene}/${model} \
    --dara_mode ${mode} \
    --ray_threshold ${ray_threshold} \
    --core_coverage ${core_coverage} \
    "${extra_args[@]}"

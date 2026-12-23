#!/bin/bash
scene=$1
mode=${2:-baseline}
ray_threshold=${3:-0.10}
core_coverage=${4:-0.80}

src_path="scannet"
height=968
width=1296

echo "[DARA] scene=${scene} mode=${mode} ray_threshold=${ray_threshold} core_coverage=${core_coverage}"

mkdir -p logs/ScanNet/${scene}
extra_args=("${@:5}")

python ludvig_uplift.py \
    --colmap_dir ./dataset/${src_path}/$scene \
    --gs_source ./dataset/${src_path}/$scene/gs/point_cloud/iteration_30000/point_cloud.ply \
    --config configs/opengaussian_scannet.yaml \
    --height ${height} \
    --width ${width} \
    --tag ${scene} \
    --save_visualizations \
    --dara_mode ${mode} \
    --ray_threshold ${ray_threshold} \
    --core_coverage ${core_coverage} \
    "${extra_args[@]}"

#!/usr/bin/env python3
"""
Extract target-only 3D Gaussians from LUDVIG's open-vocabulary
CLIP + DINOv2 graph-diffusion segmentation.

Run this command from the DARA repository root.

Typical usage (run all stages):
    python applications/dara/dara_extract_target_gaussians_legacy.py \
        --scene-dir ./dataset/bonsai \
        --gs-source ./dataset/bonsai/gs/point_cloud/iteration_30000/point_cloud.ply \
        --prompt "bonsai in a ceramic pot" \
        --tag bonsai_extract \
        --height 1066 --width 1600 \
        --threshold 0.006 \
        --render

Reuse already-computed DINOv2 / CLIP features:
    python applications/dara/dara_extract_target_gaussians_legacy.py \
        --scene-dir ./dataset/bonsai \
        --gs-source ./dataset/bonsai/gs/point_cloud/iteration_30000/point_cloud.ply \
        --prompt "bonsai in a ceramic pot" \
        --tag bonsai_extract \
        --reuse-features \
        --threshold 0.006 \
        --render

Outputs:
    logs/<tag>/extraction/
        target.ply
        background.ply
        target_mask.npy
        relevance.npy
        target_indices.npy
        background_indices.npy
        metadata.json
        masks/*.jpg              (with --render)
        target_rgb/*.jpg         (with --render)
        background_rgb/*.jpg     (with --render)

Important:
GaussianModel.prune_points_noopt(perm) keeps the entries in perm.
The official removal code therefore keeps low-relevance/background Gaussians.
This script uses the complementary high-relevance indices to save target.ply.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from PIL import Image
from skimage import filters

from dara_uplift import DARAUplift
from utils.config import Config
from utils.image import save_img
from evaluation.removal.clip_diffusion import CLIPDiffusionRemoval


def infer_image_size(scene_dir: str):
    image_dir = Path(scene_dir) / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Cannot infer image size because {image_dir} does not exist. "
            "Pass --height and --width explicitly."
        )

    candidates = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"):
        candidates.extend(image_dir.glob(ext))
    if not candidates:
        raise FileNotFoundError(
            f"No images found in {image_dir}. Pass --height and --width explicitly."
        )

    with Image.open(sorted(candidates)[0]) as im:
        w, h = im.size
    return h, w


def common_runtime_cfg(args, config, tag):
    return Config(
        {
            "config": config,
            "colmap_dir": args.scene_dir,
            "gs_source": args.gs_source,
            "height": args.height,
            "width": args.width,
            "save_visualizations": args.save_stage_visualizations,
            "tag": tag,
        }
    )


def run_uplifting_stages(args):
    """Run the same two feature stages used by LUDVIG's removal demo."""

    dino_config = {
        "dst_dir": args.dst_dir,
        "prune_gaussians": args.prune_gaussians,
        "feature": {
            "name": "predictors.dino.DINOv2Dataset",
            "dino_ckpt": args.dino_ckpt,
            "dino_cfg": args.dino_cfg,
            "n_components": args.dino_components,
        },
    }

    print("\n[1/3] Uplifting DINOv2 features...")
    dino = DARAUplift(
        common_runtime_cfg(args, dino_config, f"{args.tag}/dinov2")
    )
    dino.uplift()
    dino.save()
    del dino
    torch.cuda.empty_cache()

    clip_config = {
        "dst_dir": args.dst_dir,
        "load_ply": "dinov2/gaussians.ply",
        "feature": {
            "name": "predictors.clip.CLIPDataset",
        },
        "normalize": True,
        "apply_pca": True,
    }

    print("\n[2/3] Uplifting CLIP features...")
    clip = DARAUplift(
        common_runtime_cfg(args, clip_config, f"{args.tag}/clip")
    )
    clip.uplift()
    clip.save()
    del clip
    torch.cuda.empty_cache()


def require_reused_files(args):
    root = Path(args.dst_dir) / args.tag
    required = [
        root / "dinov2" / "gaussians.ply",
        root / "dinov2" / "features.npy",
        root / "clip" / "features.npy",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "--reuse-features was given, but these required files are missing:\n  "
            + "\n  ".join(missing)
        )


def build_segmentation_model(args):
    """
    Load the pruned Gaussian scene and the already-uplifted CLIP features.
    No evaluation class is configured here because we invoke the official
    CLIPDiffusionRemoval class directly and export the complementary subset.
    """
    eval_config = {
        "dst_dir": args.dst_dir,
        "load_ply": "dinov2/gaussians.ply",
        "feature": "clip/features.npy",
    }

    model = DARAUplift(common_runtime_cfg(args, eval_config, args.tag))
    model.uplift()  # loads clip/features.npy
    return model


def compute_threshold(scores: torch.Tensor, threshold_spec: str) -> float:
    """
    Match LUDVIG's normalized relevance convention:
        score = feature[:, 0] / feature.max()

    threshold_spec can be a numeric value or one of:
        li, otsu, yen
    """
    try:
        return float(threshold_spec)
    except ValueError:
        pass

    method = threshold_spec.lower()
    values = scores.detach().cpu().numpy()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise RuntimeError("No finite relevance scores are available for thresholding.")

    methods = {
        "li": filters.threshold_li,
        "otsu": filters.threshold_otsu,
        "yen": filters.threshold_yen,
    }
    if method not in methods:
        raise ValueError(
            f"Unknown --threshold {threshold_spec!r}. "
            "Use a numeric value, li, otsu, or yen."
        )
    return float(methods[method](values))


def save_subset(gaussian, indices: torch.Tensor, path: Path):
    """
    GaussianModel.prune_points_noopt(indices, backup=True) keeps 'indices'.
    Save the selected subset, then restore the original full model.
    """
    if indices.numel() == 0:
        raise RuntimeError(f"Refusing to save empty Gaussian subset: {path.name}")

    gaussian.prune_points_noopt(indices, backup=True)
    gaussian.save_ply(str(path))
    gaussian.recover_points()


@torch.no_grad()
def render_binary_masks(model, target_mask: torch.Tensor, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    color = target_mask[:, None].float().repeat(1, 3)
    for cam in model.colmap_cameras:
        mask_2d = model.render(color, cam)
        save_img(str(out_dir / f"{cam.image_name}.jpg"), mask_2d)


@torch.no_grad()
def render_subset_rgb(model, indices: torch.Tensor, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.gaussian.prune_points_noopt(indices, backup=True)
    try:
        for cam in model.colmap_cameras:
            rgb = model.render_rgb(cam)["render"]
            save_img(str(out_dir / f"{cam.image_name}.jpg"), rgb)
    finally:
        model.gaussian.recover_points()


def extract(args):
    print("\n[3/3] Computing LUDVIG CLIP+DINOv2 graph-diffusion relevance...")

    model = build_segmentation_model(args)

    # This is the official LUDVIG removal class retained for compatibility.
    # Its constructor computes CLIP relevancy and graph-diffused 3D weights.
    extractor = CLIPDiffusionRemoval(
        gaussian=model.gaussian,
        features=model.features,
        render_fn=model.render,
        render_rgb=model.render_rgb,
        logdir=model.logdir,
        image_dir=model.colmap_dir,
        colmap_cameras=model.colmap_cameras,
        scene=model.scene,
        height=model.img_height,
        width=model.img_width,
        prompt=args.prompt,
        diffusion_cfg={
            "num_neighbors": args.num_neighbors,
            "num_iterations": args.num_iterations,
            "feature_bandwidth": args.feature_bandwidth,
            "reg_bandwidth": args.reg_bandwidth,
        },
        # The constructor stores this but does not apply it until __call__.
        # We intentionally do NOT call __call__, because official __call__
        # exports the background/removal scene rather than target-only PLY.
        thresholding=0.0,
    )

    raw = extractor.features[:, 0]
    max_value = raw.max()
    if not torch.isfinite(max_value) or max_value.item() <= 0:
        raise RuntimeError(
            f"Invalid maximum relevance {max_value.item()}. "
            "Cannot reproduce LUDVIG's score normalization."
        )

    scores = raw / max_value
    threshold = compute_threshold(scores, args.threshold)

    # Official Removal.__call__ keeps (score < threshold), i.e. background.
    # For target extraction we keep the complementary set.
    target_mask = scores >= threshold
    background_mask = ~target_mask

    target_indices = torch.where(target_mask)[0]
    background_indices = torch.where(background_mask)[0]

    n_total = scores.numel()
    n_target = target_indices.numel()
    n_background = background_indices.numel()

    print(f"Threshold: {threshold:.8f}")
    print(f"Target Gaussians:     {n_target:,} / {n_total:,} ({100*n_target/n_total:.2f}%)")
    print(f"Background Gaussians: {n_background:,} / {n_total:,} ({100*n_background/n_total:.2f}%)")

    out_dir = Path(args.dst_dir) / args.tag / "extraction"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "relevance.npy", scores.detach().cpu().numpy())
    np.save(out_dir / "target_mask.npy", target_mask.detach().cpu().numpy())
    np.save(out_dir / "target_indices.npy", target_indices.detach().cpu().numpy())
    np.save(out_dir / "background_indices.npy", background_indices.detach().cpu().numpy())

    metadata = {
        "prompt": args.prompt,
        "threshold_spec": args.threshold,
        "threshold_value": threshold,
        "num_gaussians": int(n_total),
        "num_target_gaussians": int(n_target),
        "num_background_gaussians": int(n_background),
        "target_fraction": float(n_target / n_total),
        "diffusion": {
            "num_neighbors": args.num_neighbors,
            "num_iterations": args.num_iterations,
            "feature_bandwidth": args.feature_bandwidth,
            "reg_bandwidth": args.reg_bandwidth,
        },
        "source_gaussians": str(
            Path(args.dst_dir) / args.tag / "dinov2" / "gaussians.ply"
        ),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("Saving target.ply...")
    save_subset(model.gaussian, target_indices, out_dir / "target.ply")

    print("Saving background.ply...")
    save_subset(model.gaussian, background_indices, out_dir / "background.ply")

    if args.render:
        print("Rendering projected target masks...")
        render_binary_masks(model, target_mask, out_dir / "masks")

        print("Rendering target-only RGB views...")
        render_subset_rgb(model, target_indices, out_dir / "target_rgb")

        print("Rendering background-only RGB views...")
        render_subset_rgb(model, background_indices, out_dir / "background_rgb")

    print(f"\nDone. Results saved to: {out_dir}")
    print(f"Target-only Gaussian PLY: {out_dir / 'target.ply'}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Extract target-only Gaussians using LUDVIG open-vocabulary segmentation."
    )
    p.add_argument("--scene-dir", required=True,
                   help="Scene directory containing images/ and COLMAP data.")
    p.add_argument("--gs-source", required=True,
                   help="Original trained 3DGS point_cloud.ply.")
    p.add_argument("--prompt", required=True,
                   help='Text query, e.g. "bonsai in a ceramic pot".')
    p.add_argument("--tag", required=True,
                   help="Experiment name under --dst-dir.")
    p.add_argument("--dst-dir", default="logs")

    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)

    p.add_argument(
        "--threshold",
        default="0.006",
        help="Numeric normalized relevance threshold (official bonsai demo uses 0.006), "
             "or automatic: li / otsu / yen.",
    )

    p.add_argument("--num-neighbors", type=int, default=160)
    p.add_argument("--num-iterations", type=int, default=200)
    p.add_argument("--feature-bandwidth", type=float, default=5.0)
    p.add_argument("--reg-bandwidth", type=float, default=1.0)

    p.add_argument("--dino-ckpt",
                   default="./checkpoints/dinov2_vitg14_reg4_pretrain.pth")
    p.add_argument("--dino-cfg",
                   default="./dinov2/configs/vitg14_pretrain.yaml")
    p.add_argument("--dino-components", type=int, default=40)
    p.add_argument("--prune-gaussians", type=int, default=600000)

    p.add_argument(
        "--reuse-features",
        action="store_true",
        help="Skip DINOv2/CLIP uplifting and reuse logs/<tag>/dinov2 + clip.",
    )
    p.add_argument(
        "--render",
        action="store_true",
        help="Also render projected masks, target-only RGB, and background-only RGB.",
    )
    p.add_argument(
        "--save-stage-visualizations",
        action="store_true",
        help="Ask LUDVIG to save feature-stage visualizations too.",
    )
    args = p.parse_args()

    if args.height is None or args.width is None:
        h, w = infer_image_size(args.scene_dir)
        args.height = h if args.height is None else args.height
        args.width = w if args.width is None else args.width
        print(f"Inferred image size: H={args.height}, W={args.width}")

    return args


def main():
    args = parse_args()

    if args.reuse_features:
        require_reused_files(args)
    else:
        run_uplifting_stages(args)

    extract(args)


if __name__ == "__main__":
    main()

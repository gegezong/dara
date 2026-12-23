#!/usr/bin/env python3
"""
Extract target-only 3D Gaussians from LUDVIG's open-vocabulary
CLIP + DINOv2 graph-diffusion segmentation.

Place this file in the root of the official naver/ludvig repository.

Typical usage (run all stages):
    python ludvig_extract_target_gaussians.py \
        --scene-dir ./dataset/bonsai \
        --gs-source ./dataset/bonsai/gs/point_cloud/iteration_30000/point_cloud.ply \
        --prompt "bonsai in a ceramic pot" \
        --tag bonsai_extract \
        --height 1066 --width 1600 \
        --threshold 0.006 \
        --render

Reuse already-computed DINOv2 / CLIP features:
    python ludvig_extract_target_gaussians.py \
        --scene-dir ./dataset/bonsai \
        --gs-source ./dataset/bonsai/gs/point_cloud/iteration_30000/point_cloud.ply \
        --prompt "bonsai in a ceramic pot" \
        --tag bonsai_extract \
        --reuse-features \
        --threshold 0.006 \
        --render

Outputs:
    logs/<tag>/extraction/<dara_experiment>/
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
LUDVIG's GaussianModel.prune_points_noopt(perm) KEEPS the entries in perm.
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

from ludvig_uplift import LUDVIGUplift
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


def resolved_dara(args):
    """Resolve the DARA settings exactly as this repository's ludvig_uplift.py does."""
    mode = args.dara_mode
    tau = float(args.ray_threshold)
    kappa = float(args.core_coverage)
    return mode, tau, kappa


def dara_experiment_name(args):
    """Match LUDVIGUplift's DARA output-directory naming."""
    mode, tau, kappa = resolved_dara(args)

    def fmt(value):
        return f"{int(round(float(value) * 100)):03d}"

    if mode == "baseline":
        return "baseline"
    if mode == "ray":
        return f"ray_t{fmt(tau)}_sp"
    if mode == "core":
        return f"core_k{fmt(kappa)}_sp"
    if mode == "dual":
        return f"dual_t{fmt(tau)}_k{fmt(kappa)}_sp"
    raise ValueError(f"Unsupported DARA mode: {mode}")


def tag_relative_artifact(tag: str, *parts: str) -> str:
    """
    Convert an artifact under logs/<tag>/... into the path expected by
    LUDVIGUplift, which resolves load_ply/feature relative to:
        logs/<scene>/
    where scene == tag.split("/")[0].

    Examples:
        tag="bonsai_extract"
            -> dinov2/.../gaussians.ply

        tag="lerf/figurines"
            -> figurines/dinov2/.../gaussians.ply

    This fixes the uploaded DARA/LUDVIG behavior:
        self.scene = tag.split("/")[0]
        load = os.path.join(dst_dir, self.scene, load_ply)
    """
    tag_parts = [p for p in str(tag).replace("\\", "/").split("/") if p]
    tail = tag_parts[1:]  # path below self.scene
    return Path(*tail, *parts).as_posix()


def common_runtime_cfg(args, config, tag):
    # These three fields are CLI overrides explicitly supported by the
    # uploaded DARA version of ludvig_uplift.py.
    return Config(
        {
            "config": config,
            "colmap_dir": args.scene_dir,
            "gs_source": args.gs_source,
            "height": args.height,
            "width": args.width,
            "save_visualizations": args.save_stage_visualizations,
            "tag": tag,
            "dara_mode": args.dara_mode,
            "ray_threshold": args.ray_threshold,
            "core_coverage": args.core_coverage,
        }
    )


def _artifact_candidates(stage_root: Path, filename: str):
    """Return existing candidates, newest first, including DARA nested run dirs."""
    if not stage_root.exists():
        return []
    candidates = [p for p in stage_root.rglob(filename) if p.is_file()]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates


def _ensure_stage_alias(stage_root: Path, filename: str, preferred_dir=None):
    """
    Make the official LUDVIG path <stage_root>/<filename> resolve even when
    DARA saved the artifact under an extra directory such as
    dual_t030_k040_sp/.  A relative symlink avoids duplicating large PLY/NPY files.
    """
    stage_root.mkdir(parents=True, exist_ok=True)
    dst = stage_root / filename

    preferred = None
    if preferred_dir is not None:
        preferred = Path(preferred_dir) / filename
        if not preferred.is_file():
            preferred = None

    # If a specific DARA experiment is requested, make sure an old alias does
    # not silently point at a different ablation setting.
    if dst.is_symlink():
        if preferred is not None and dst.exists() and dst.resolve() == preferred.resolve():
            return dst
        dst.unlink()
    elif dst.exists():
        # Keep a real official-layout file. Exact DARA-stage paths are used by
        # this script, so this file will not cause the wrong ablation to load.
        return dst

    candidates = []
    if preferred is not None:
        candidates.append(preferred)

    for candidate in _artifact_candidates(stage_root, filename):
        # Do not accidentally choose the destination itself.
        if candidate.resolve() != dst.resolve(strict=False):
            candidates.append(candidate)

    # Deduplicate while preserving preference/newest ordering.
    unique = []
    seen = set()
    for candidate in candidates:
        key = str(candidate.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(candidate)

    if not unique:
        return None

    src = unique[0].resolve()
    rel_src = os.path.relpath(src, start=dst.parent.resolve())
    dst.symlink_to(rel_src)
    print(f"[compat] {dst} -> {rel_src}")
    return dst


def normalize_stage_layout(args, stage: str, preferred_dir=None):
    """Expose DARA nested outputs at paths expected by upstream LUDVIG."""
    stage_root = Path(args.dst_dir) / args.tag / stage
    result = {}
    for filename in ("gaussians.ply", "features.npy"):
        result[filename] = _ensure_stage_alias(
            stage_root, filename, preferred_dir=preferred_dir
        )
    return result


def selected_stage_dir(args, stage: str) -> Path:
    return Path(args.dst_dir) / args.tag / stage / dara_experiment_name(args)


def _stage_ready(args, stage: str, required):
    stage_dir = selected_stage_dir(args, stage)
    ready = all((stage_dir / name).is_file() for name in required)
    if ready:
        normalize_stage_layout(args, stage, preferred_dir=stage_dir)
    return ready


def run_uplifting_stages(args):
    """
    Run/reuse DINOv2 and CLIP for the EXACT requested DARA ablation.

    This avoids silently reusing dual_t030_k040_sp when, for example,
    --dara-mode baseline or different tau/kappa values are requested.
    """
    exp = dara_experiment_name(args)
    print(
        f"[DARA selection] mode={args.dara_mode} | "
        f"tau_r={args.ray_threshold:.4f} | kappa={args.core_coverage:.4f} | "
        f"experiment={exp}"
    )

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

    dino_dir = selected_stage_dir(args, "dinov2")
    if _stage_ready(args, "dinov2", required=("gaussians.ply", "features.npy")):
        print(f"\n[1/3] Reusing DINOv2 stage: {dino_dir}")
    else:
        print("\n[1/3] Uplifting DINOv2 features...")
        dino = LUDVIGUplift(
            common_runtime_cfg(args, dino_config, f"{args.tag}/dinov2")
        )
        expected = dino_dir.resolve(strict=False)
        actual = Path(dino.logdir).resolve(strict=False)
        if actual != expected:
            raise RuntimeError(
                "DARA experiment-name mismatch.\n"
                f"Expected: {expected}\n"
                f"LUDVIGUplift chose: {actual}"
            )
        dino.uplift()
        dino.save()
        normalize_stage_layout(args, "dinov2", preferred_dir=dino.logdir)
        del dino
        torch.cuda.empty_cache()

    # Use the exact selected DARA Gaussian file, not a potentially stale alias.
    dino_ply_rel = tag_relative_artifact(
        args.tag, "dinov2", exp, "gaussians.ply"
    )

    clip_config = {
        "dst_dir": args.dst_dir,
        "load_ply": dino_ply_rel,
        "feature": {
            "name": "predictors.clip.CLIPDataset",
        },
        "normalize": True,
        "apply_pca": True,
    }

    clip_dir = selected_stage_dir(args, "clip")
    if _stage_ready(args, "clip", required=("gaussians.ply", "features.npy")):
        print(f"\n[2/3] Reusing CLIP stage: {clip_dir}")
    else:
        print("\n[2/3] Uplifting CLIP features...")
        clip = LUDVIGUplift(
            common_runtime_cfg(args, clip_config, f"{args.tag}/clip")
        )
        expected = clip_dir.resolve(strict=False)
        actual = Path(clip.logdir).resolve(strict=False)
        if actual != expected:
            raise RuntimeError(
                "DARA experiment-name mismatch.\n"
                f"Expected: {expected}\n"
                f"LUDVIGUplift chose: {actual}"
            )
        clip.uplift()
        clip.save()
        normalize_stage_layout(args, "clip", preferred_dir=clip.logdir)
        del clip
        torch.cuda.empty_cache()


def require_reused_files(args):
    exp = dara_experiment_name(args)
    root = Path(args.dst_dir) / args.tag
    required = [
        root / "dinov2" / exp / "gaussians.ply",
        root / "dinov2" / exp / "features.npy",
        root / "clip" / exp / "features.npy",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "--reuse-features was given, but the selected DARA experiment is incomplete:\n  "
            + "\n  ".join(missing)
        )

    # CLIPDiffusionRemoval in the uploaded code hardcodes:
    #   <logdir>/dinov2/features.npy
    # so expose the selected DINO run through the official-layout alias.
    normalize_stage_layout(args, "dinov2", preferred_dir=root / "dinov2" / exp)
    normalize_stage_layout(args, "clip", preferred_dir=root / "clip" / exp)


def build_segmentation_model(args):
    """
    Load the exact DARA-pruned Gaussian scene and matching CLIP features.
    """
    exp = dara_experiment_name(args)
    eval_config = {
        "dst_dir": args.dst_dir,
        "load_ply": tag_relative_artifact(
            args.tag, "dinov2", exp, "gaussians.ply"
        ),
        "feature": tag_relative_artifact(
            args.tag, "clip", exp, "features.npy"
        ),
    }

    print(
        "[paths] segmentation load_ply = "
        f"{eval_config['load_ply']} | feature = {eval_config['feature']}"
    )
    model = LUDVIGUplift(common_runtime_cfg(args, eval_config, args.tag))
    model.uplift()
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

    # This is the official LUDVIG class used by demo_removal.py.
    # Its constructor computes CLIP relevancy and graph-diffused 3D weights.
    extractor = CLIPDiffusionRemoval(
        gaussian=model.gaussian,
        features=model.features,
        render_fn=model.render,
        render_rgb=model.render_rgb,
        # IMPORTANT for this DARA fork:
        # CLIPDiffusionRemoval hardcodes DINO loading as
        #   os.path.join(logdir, "dinov2", "features.npy")
        # model.logdir has an extra DARA suffix (e.g. dual_t030_k040_sp),
        # so it is the wrong base directory here.
        logdir=str(Path(args.dst_dir) / args.tag),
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

    out_dir = (
        Path(args.dst_dir) / args.tag / "extraction" / dara_experiment_name(args)
    )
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
        "dara": {
            "mode": args.dara_mode,
            "ray_threshold": args.ray_threshold,
            "core_coverage": args.core_coverage,
            "experiment_name": dara_experiment_name(args),
        },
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

    # DARA controls from the uploaded ludvig_uplift.py.
    # Defaults intentionally match that repository:
    # ray_gate=True, core_gate=True, ray_threshold=0.30, core_coverage=0.40.
    p.add_argument(
        "--dara-mode",
        choices=["baseline", "ray", "core", "dual"],
        default="dual",
        help="DARA uplifting mode. Default: dual.",
    )
    p.add_argument(
        "--ray-threshold",
        type=float,
        default=0.30,
        help="DARA ray-relative contribution threshold tau_r. Default: 0.30.",
    )
    p.add_argument(
        "--core-coverage",
        type=float,
        default=0.40,
        help="DARA projection-core coverage kappa. Default: 0.40.",
    )

    p.add_argument(
        "--reuse-features",
        action="store_true",
        help="Require reuse of existing DINOv2/CLIP outputs. Without this flag, "
             "the script still auto-resumes any stage it can find.",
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

    if not (0.0 <= args.ray_threshold <= 1.0):
        p.error("--ray-threshold must be in [0, 1].")
    if not (0.0 < args.core_coverage <= 1.0):
        p.error("--core-coverage must be in (0, 1].")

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

    # Re-point compatibility aliases to the exact selected ablation.
    exp = dara_experiment_name(args)
    root = Path(args.dst_dir) / args.tag
    normalize_stage_layout(args, "dinov2", preferred_dir=root / "dinov2" / exp)
    normalize_stage_layout(args, "clip", preferred_dir=root / "clip" / exp)

    extract(args)


if __name__ == "__main__":
    main()

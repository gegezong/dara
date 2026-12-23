#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper-style ScanNet semantic segmentation visualization for LUDVIG.

What it does
------------
1) Reads ScanNet GT semantic point cloud:
       dataset/scannet/<scene>/<scene>_vh_clean_2.labels.ply
2) Reads LUDVIG uplifted 3D CLIP features:
       logs/ScanNet/<scene>/features.npy
3) Reads the Gaussian means from:
       logs/ScanNet/<scene>/gaussians.ply
   and falls back to:
       dataset/scannet/<scene>/gs/point_cloud/iteration_30000/point_cloud.ply
4) Assigns each Gaussian one of the 19 ScanNet classes by maximum cosine
   similarity to OpenGaussian's CLIP text features.
5) Saves paper-style PNG figures directly (no GUI required):
       <out>/<scene>/gt.png
       <out>/<scene>/ludvig.png
       <out>/<scene>/comparison.png
   If multiple scenes are requested, also saves:
       <out>/comparison_grid.png

Optional:
    --include_gaussian_gt
adds a "Gaussian pseudo-GT" panel ONLY when GT points and Gaussian means have
a verified 1-to-1 correspondence. This is the OpenGaussian/LUDVIG fixed-point
case; it is NOT the Dr.Splat/VALA pseudo-label propagation protocol.

Run this script from the LUDVIG repository root.
"""

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless server
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData


# OpenGaussian/LUDVIG ScanNet 19-class setup (NYU40 IDs).
TARGET_IDS = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36],
    dtype=np.int64,
)

NYU40_NAMES = {
    0: "unlabeled",
    1: "wall",
    2: "floor",
    3: "cabinet",
    4: "bed",
    5: "chair",
    6: "sofa",
    7: "table",
    8: "door",
    9: "window",
    10: "bookshelf",
    11: "picture",
    12: "counter",
    14: "desk",
    16: "curtain",
    24: "refrigerator",
    28: "showercurtain",  # exact spelling used by OpenGaussian eval_scannet.py
    33: "toilet",
    34: "sink",
    36: "bathtub",
}

# Common ScanNet/NYU-style palette for the evaluated classes.
NYU40_COLORS = {
    0:  (210, 210, 210),
    1:  (174, 199, 232),
    2:  (152, 223, 138),
    3:  (31, 119, 180),
    4:  (255, 187, 120),
    5:  (188, 189, 34),
    6:  (140, 86, 75),
    7:  (255, 152, 150),
    8:  (214, 39, 40),
    9:  (197, 176, 213),
    10: (148, 103, 189),
    11: (196, 156, 148),
    12: (23, 190, 207),
    14: (247, 182, 210),
    16: (219, 219, 141),
    24: (255, 127, 14),
    28: (158, 218, 229),
    33: (44, 160, 44),
    34: (112, 128, 144),
    36: (227, 119, 194),
}

DEFAULT_SCENES = [
    "scene0000_00",
    "scene0062_00",
    "scene0070_00",
    "scene0097_00",
    "scene0140_00",
    "scene0200_00",
    "scene0347_00",
    "scene0400_00",
    "scene0590_00",
    "scene0645_00",
]


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    # stable enough for 3DGS opacity logits
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def read_gt_ply(path):
    ply = PlyData.read(str(path))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    if "label" not in v.dtype.names:
        raise RuntimeError(f'GT PLY has no "label" property: {path}')
    labels = np.asarray(v["label"], dtype=np.int64)
    return xyz, labels


def read_gaussian_ply(path):
    ply = PlyData.read(str(path))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    if "opacity" in v.dtype.names:
        opacity = sigmoid(v["opacity"]).astype(np.float32)
    else:
        opacity = np.ones(len(xyz), dtype=np.float32)
        print(f'[WARN] No "opacity" field in {path}; treating all Gaussians as visible.')
    return xyz, opacity


def locate_text_features(user_path):
    if user_path:
        p = Path(user_path)
        if not p.is_file():
            raise FileNotFoundError(f"text_features.json not found: {p}")
        return p

    candidates = [
        Path("assets/text_features.json"),
        Path("../OpenGaussian/assets/text_features.json"),
        Path("OpenGaussian/assets/text_features.json"),
    ]
    for p in candidates:
        if p.is_file():
            return p

    raise FileNotFoundError(
        "Cannot find OpenGaussian assets/text_features.json.\n"
        "Pass it explicitly, e.g.\n"
        "  --text_features /path/to/OpenGaussian/assets/text_features.json"
    )


def load_query_features(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    aliases = {
        "showercurtain": ["showercurtain", "shower curtain"],
    }

    feats = []
    used_names = []
    for nyu_id in TARGET_IDS:
        name = NYU40_NAMES[int(nyu_id)]
        candidates = aliases.get(name, [name])

        found = None
        found_name = None
        for c in candidates:
            if c in data:
                found = data[c]
                found_name = c
                break

        if found is None:
            raise KeyError(
                f'Class text "{name}" is missing from {json_path}. '
                f"Tried aliases: {candidates}"
            )

        feats.append(np.asarray(found, dtype=np.float32))
        used_names.append(found_name)

    q = np.stack(feats, axis=0)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    return q, used_names


def classify_features(features, query_features):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"Expected features.npy shape [N,D], got {features.shape}")
    if features.shape[1] != query_features.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: Gaussian features are {features.shape[1]}D, "
            f"text features are {query_features.shape[1]}D."
        )

    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
    sim = features @ query_features.T
    pred_local = sim.argmax(axis=1)
    pred_nyu40 = TARGET_IDS[pred_local]
    return pred_nyu40


def labels_to_colors(labels, ignored_color=(0.82, 0.82, 0.82)):
    labels = np.asarray(labels, dtype=np.int64)
    colors = np.empty((len(labels), 3), dtype=np.float32)
    colors[:] = np.asarray(ignored_color, dtype=np.float32)
    for k, rgb in NYU40_COLORS.items():
        if k == 0:
            continue
        m = labels == k
        if np.any(m):
            colors[m] = np.asarray(rgb, dtype=np.float32) / 255.0
    return colors


def camera_basis(azim_deg, elev_deg):
    """
    Build an orthographic camera basis from matplotlib-like azimuth/elevation.
    Returns right, up, view vectors in world coordinates.
    """
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)

    view = np.array(
        [math.cos(el) * math.cos(az),
         math.cos(el) * math.sin(az),
         math.sin(el)],
        dtype=np.float64,
    )
    view /= np.linalg.norm(view) + 1e-12

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(view, world_up)) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    right = np.cross(view, world_up)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, view)
    up /= np.linalg.norm(up) + 1e-12
    return right, up, view


def project_points(xyz, azim_deg, elev_deg):
    xyz = np.asarray(xyz, dtype=np.float64)
    center = np.median(xyz, axis=0)
    p = xyz - center[None, :]
    right, up, view = camera_basis(azim_deg, elev_deg)
    x = p @ right
    y = p @ up
    depth = p @ view
    return np.stack([x, y], axis=1), depth


def robust_bounds(xy, pad=0.04):
    # Robust bounds prevent a few outlier Gaussians from destroying framing.
    lo = np.percentile(xy, 0.25, axis=0)
    hi = np.percentile(xy, 99.75, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    return (
        lo[0] - pad * span[0],
        hi[0] + pad * span[0],
        lo[1] - pad * span[1],
        hi[1] + pad * span[1],
    )


def draw_cloud(
    ax,
    xyz,
    labels,
    azim,
    elev,
    bounds=None,
    point_size=0.55,
    alpha=1.0,
    show_ignored=True,
    title=None,
):
    xy, depth = project_points(xyz, azim, elev)
    colors = labels_to_colors(labels)

    if not show_ignored:
        keep = np.isin(labels, TARGET_IDS)
        xy = xy[keep]
        depth = depth[keep]
        colors = colors[keep]

    # Painter's algorithm: far points first, near points last.
    order = np.argsort(depth)
    xy = xy[order]
    colors = colors[order]

    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=colors,
        s=point_size,
        marker=".",
        linewidths=0,
        alpha=alpha,
        rasterized=True,
    )

    if bounds is None:
        bounds = robust_bounds(xy)

    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_facecolor("white")
    if title:
        ax.set_title(title, fontsize=11, pad=5)


def direct_gaussian_gt(gt_xyz, gt_labels, gaussian_xyz, tol=1e-4):
    """
    Valid only for the OpenGaussian/LUDVIG fixed-position protocol.
    Returns labels if point count/order/positions are 1-to-1; otherwise None.
    """
    if len(gt_xyz) != len(gaussian_xyz):
        return None, float("inf")

    max_err = float(np.max(np.linalg.norm(
        gt_xyz.astype(np.float64) - gaussian_xyz.astype(np.float64), axis=1
    )))
    if max_err > tol:
        return None, max_err
    return gt_labels.copy(), max_err


def remap_gt_for_metric(gt_labels):
    """
    Mirror OpenGaussian/LUDVIG eval_scannet.py:
    original NYU40 IDs -> contiguous 1..19; all other classes -> 0.
    """
    out = np.zeros_like(gt_labels, dtype=np.int64)
    for j, nyu_id in enumerate(TARGET_IDS, start=1):
        out[gt_labels == nyu_id] = j
    return out


def remap_pred_for_metric(pred_nyu40):
    out = np.zeros_like(pred_nyu40, dtype=np.int64)
    for j, nyu_id in enumerate(TARGET_IDS, start=1):
        out[pred_nyu40 == nyu_id] = j
    return out


def calculate_metrics_like_ludvig(gt_labels, pred_nyu40, opacity, opacity_threshold):
    gt = remap_gt_for_metric(gt_labels)
    pred = remap_pred_for_metric(pred_nyu40)

    gt = gt.copy()
    gt[opacity < opacity_threshold] = 0
    pred = pred.copy()
    pred[gt == 0] = 0

    valid_classes = np.unique(gt)
    valid_classes = valid_classes[valid_classes != 0]

    ious = []
    accs = []
    for cls in valid_classes:
        inter = np.sum((gt == cls) & (pred == cls))
        union = np.sum((gt == cls) | (pred == cls))
        total = np.sum(gt == cls)
        if union > 0:
            ious.append(inter / union)
        if total > 0:
            accs.append(inter / total)

    miou = float(np.mean(ious)) if ious else float("nan")
    macc = float(np.mean(accs)) if accs else float("nan")
    return miou, macc


def load_scene(
    scene,
    data_root,
    log_root,
    iteration,
    query_features,
    opacity_threshold,
):
    data_dir = Path(data_root) / scene
    log_dir = Path(log_root) / scene

    gt_path = data_dir / f"{scene}_vh_clean_2.labels.ply"
    feat_path = log_dir / "features.npy"

    if not gt_path.is_file():
        raise FileNotFoundError(f"GT file not found: {gt_path}")
    if not feat_path.is_file():
        raise FileNotFoundError(
            f"LUDVIG features not found: {feat_path}\n"
            f"Run first: bash script/scannet.sh {scene}"
        )

    # Prefer LUDVIG's saved Gaussian PLY because it is guaranteed to correspond
    # to features.npy if pruning happened.
    gaussian_candidates = [
        log_dir / "gaussians.ply",
        data_dir / "gs" / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply",
    ]
    gaussian_path = next((p for p in gaussian_candidates if p.is_file()), None)
    if gaussian_path is None:
        raise FileNotFoundError(
            "No Gaussian PLY found. Tried:\n  " +
            "\n  ".join(str(p) for p in gaussian_candidates)
        )

    gt_xyz, gt_labels = read_gt_ply(gt_path)
    gaussian_xyz, opacity = read_gaussian_ply(gaussian_path)
    features = np.load(feat_path)

    if len(features) != len(gaussian_xyz):
        raise RuntimeError(
            f"{scene}: features.npy has {len(features)} rows but Gaussian PLY has "
            f"{len(gaussian_xyz)} points.\n"
            f"features: {feat_path}\n"
            f"gaussian: {gaussian_path}\n"
            "Use logs/ScanNet/<scene>/gaussians.ply generated by the same LUDVIG run."
        )

    pred_labels = classify_features(features, query_features)
    visible = opacity >= opacity_threshold

    gaussian_gt, align_err = direct_gaussian_gt(gt_xyz, gt_labels, gaussian_xyz)

    metrics = None
    if gaussian_gt is not None:
        metrics = calculate_metrics_like_ludvig(
            gaussian_gt, pred_labels, opacity, opacity_threshold
        )

    return {
        "scene": scene,
        "gt_xyz": gt_xyz,
        "gt_labels": gt_labels,
        "gaussian_xyz": gaussian_xyz,
        "opacity": opacity,
        "visible": visible,
        "pred_labels": pred_labels,
        "gaussian_gt": gaussian_gt,
        "align_err": align_err,
        "metrics": metrics,
        "gt_path": gt_path,
        "gaussian_path": gaussian_path,
        "feat_path": feat_path,
    }


def scene_bounds(scene_data, azim, elev):
    gt_xy, _ = project_points(scene_data["gt_xyz"], azim, elev)
    return robust_bounds(gt_xy)


def save_single_scene(
    d,
    out_dir,
    azim,
    elev,
    point_size,
    opacity_threshold,
    include_gaussian_gt,
    show_ignored,
    dpi,
):
    scene_out = Path(out_dir) / d["scene"]
    scene_out.mkdir(parents=True, exist_ok=True)
    bounds = scene_bounds(d, azim, elev)

    # 1) GT
    fig, ax = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    draw_cloud(
        ax, d["gt_xyz"], d["gt_labels"], azim, elev,
        bounds=bounds, point_size=point_size, show_ignored=show_ignored,
        title="GT point cloud with labels",
    )
    fig.savefig(scene_out / "gt.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2) LUDVIG prediction at Gaussian means
    vis = d["visible"]
    fig, ax = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    draw_cloud(
        ax, d["gaussian_xyz"][vis], d["pred_labels"][vis], azim, elev,
        bounds=bounds, point_size=point_size, show_ignored=True,
        title="LUDVIG",
    )
    fig.savefig(scene_out / "ludvig.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    cols = 3 if include_gaussian_gt else 2
    fig, axes = plt.subplots(
        1, cols, figsize=(4.2 * cols, 3.6), constrained_layout=True
    )
    if cols == 2:
        axes = np.asarray(axes).reshape(2)

    draw_cloud(
        axes[0], d["gt_xyz"], d["gt_labels"], azim, elev,
        bounds=bounds, point_size=point_size, show_ignored=show_ignored,
        title="GT point cloud\nwith labels",
    )

    col = 1
    if include_gaussian_gt:
        if d["gaussian_gt"] is not None:
            draw_cloud(
                axes[1],
                d["gaussian_xyz"][vis],
                d["gaussian_gt"][vis],
                azim, elev,
                bounds=bounds,
                point_size=point_size,
                show_ignored=show_ignored,
                title="3D Gaussians (mean)\nwith GT labels",
            )
        else:
            axes[1].axis("off")
            axes[1].text(
                0.5, 0.5,
                "No verified 1-to-1\nGT ↔ Gaussian alignment\n\n"
                "Do not call this pseudo-GT\nwithout a label-transfer protocol.",
                ha="center", va="center", fontsize=10,
                transform=axes[1].transAxes,
            )
            axes[1].set_title("Gaussian pseudo-GT unavailable", fontsize=11)
        col = 2

    title = "LUDVIG"
    if d["metrics"] is not None:
        miou, macc = d["metrics"]
        title += f"\nmIoU {100*miou:.1f} / mAcc {100*macc:.1f}"

    draw_cloud(
        axes[col],
        d["gaussian_xyz"][vis],
        d["pred_labels"][vis],
        azim, elev,
        bounds=bounds,
        point_size=point_size,
        show_ignored=True,
        title=title,
    )

    fig.savefig(
        scene_out / "comparison.png",
        dpi=dpi, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)


def save_grid(
    all_data,
    out_dir,
    azim,
    elev,
    point_size,
    include_gaussian_gt,
    show_ignored,
    dpi,
):
    if len(all_data) <= 1:
        return

    cols = 3 if include_gaussian_gt else 2
    rows = len(all_data)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4.0 * cols, 3.1 * rows),
        squeeze=False,
        constrained_layout=True,
    )

    for r, d in enumerate(all_data):
        bounds = scene_bounds(d, azim, elev)
        vis = d["visible"]

        draw_cloud(
            axes[r, 0], d["gt_xyz"], d["gt_labels"], azim, elev,
            bounds=bounds, point_size=point_size,
            show_ignored=show_ignored,
            title="GT point cloud\nwith labels" if r == 0 else None,
        )
        axes[r, 0].text(
            -0.03, 0.5, d["scene"],
            rotation=90, va="center", ha="right",
            fontsize=9, transform=axes[r, 0].transAxes,
        )

        col = 1
        if include_gaussian_gt:
            if d["gaussian_gt"] is not None:
                draw_cloud(
                    axes[r, 1],
                    d["gaussian_xyz"][vis],
                    d["gaussian_gt"][vis],
                    azim, elev,
                    bounds=bounds,
                    point_size=point_size,
                    show_ignored=show_ignored,
                    title="3D Gaussians (mean)\nwith GT labels" if r == 0 else None,
                )
            else:
                axes[r, 1].axis("off")
                axes[r, 1].text(
                    0.5, 0.5, "pseudo-GT unavailable",
                    ha="center", va="center", fontsize=9,
                    transform=axes[r, 1].transAxes,
                )
                if r == 0:
                    axes[r, 1].set_title("Gaussian pseudo-GT", fontsize=11)
            col = 2

        draw_cloud(
            axes[r, col],
            d["gaussian_xyz"][vis],
            d["pred_labels"][vis],
            azim, elev,
            bounds=bounds,
            point_size=point_size,
            show_ignored=True,
            title="LUDVIG" if r == 0 else None,
        )

    out_path = Path(out_dir) / "comparison_grid.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved grid: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate paper-style ScanNet semantic segmentation PNGs for LUDVIG."
    )
    p.add_argument(
        "--scenes", nargs="+", default=["scene0000_00"],
        help="One or more ScanNet scene IDs. Use --scenes all for the 10 official scenes."
    )
    p.add_argument("--data_root", default="dataset/scannet")
    p.add_argument("--log_root", default="logs/ScanNet")
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument(
        "--text_features", default=None,
        help="Path to OpenGaussian/assets/text_features.json"
    )
    p.add_argument(
        "--out", default="logs/ScanNet/semantic_vis",
        help="Output directory for PNG visualizations."
    )
    p.add_argument(
        "--opacity_threshold", type=float, default=0.1,
        help="Match OpenGaussian/LUDVIG evaluation: ignore Gaussians with opacity < threshold."
    )
    p.add_argument(
        "--azim", type=float, default=-45.0,
        help="Camera azimuth in degrees."
    )
    p.add_argument(
        "--elev", type=float, default=62.0,
        help="Camera elevation in degrees."
    )
    p.add_argument(
        "--point_size", type=float, default=0.65,
        help="2D marker size. Try 0.3--1.5 depending on point count."
    )
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument(
        "--include_gaussian_gt", action="store_true",
        help=(
            "Add a Gaussian-GT panel only if the script verifies exact 1-to-1 "
            "alignment between GT points and Gaussian means."
        )
    )
    p.add_argument(
        "--hide_ignored", action="store_true",
        help="Hide points whose NYU40 labels are outside the 19 evaluated classes."
    )
    return p.parse_args()


def main():
    args = parse_args()
    if len(args.scenes) == 1 and args.scenes[0].lower() == "all":
        args.scenes = DEFAULT_SCENES

    text_path = locate_text_features(args.text_features)
    query_features, used_names = load_query_features(text_path)

    print(f"[INFO] text features: {text_path}")
    print(f"[INFO] classes: {', '.join(used_names)}")
    print(f"[INFO] output: {args.out}")

    all_data = []
    for scene in args.scenes:
        print(f"\n===== {scene} =====")
        d = load_scene(
            scene=scene,
            data_root=args.data_root,
            log_root=args.log_root,
            iteration=args.iteration,
            query_features=query_features,
            opacity_threshold=args.opacity_threshold,
        )
        all_data.append(d)

        print(f"[INFO] GT points:       {len(d['gt_xyz'])}")
        print(f"[INFO] Gaussian means:  {len(d['gaussian_xyz'])}")
        print(f"[INFO] visible @ alpha>={args.opacity_threshold}: {int(d['visible'].sum())}")
        print(f"[INFO] Gaussian PLY:    {d['gaussian_path']}")
        print(f"[INFO] features:        {d['feat_path']}")

        if d["gaussian_gt"] is not None:
            print(
                "[INFO] Verified 1-to-1 GT/Gaussian position alignment "
                f"(max error {d['align_err']:.3e})."
            )
            if d["metrics"] is not None:
                miou, macc = d["metrics"]
                print(
                    f"[CHECK] OpenGaussian-style point metric from this run: "
                    f"mIoU={100*miou:.2f}, mAcc={100*macc:.2f}"
                )
        else:
            print(
                "[WARN] No exact 1-to-1 GT/Gaussian alignment. "
                f"Max/alignment error: {d['align_err']}. "
                "A Dr.Splat/VALA-style pseudo-GT requires a dedicated GT-to-Gaussian "
                "label propagation procedure; this script will not fake it with nearest-neighbor labels."
            )

        save_single_scene(
            d=d,
            out_dir=args.out,
            azim=args.azim,
            elev=args.elev,
            point_size=args.point_size,
            opacity_threshold=args.opacity_threshold,
            include_gaussian_gt=args.include_gaussian_gt,
            show_ignored=not args.hide_ignored,
            dpi=args.dpi,
        )
        print(f"[OK] Saved: {Path(args.out) / scene / 'comparison.png'}")

    save_grid(
        all_data=all_data,
        out_dir=args.out,
        azim=args.azim,
        elev=args.elev,
        point_size=args.point_size,
        include_gaussian_gt=args.include_gaussian_gt,
        show_ignored=not args.hide_ignored,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Short-command frontend for the DARA/LUDVIG target-Gaussian workflow.

Put this file in the DARA repository root, next to:
    ludvig_extract_target_gaussians_dara.py
    dara_edit.py

Examples
--------
LERF-OVS figurines / elephant toy:

    # Segment/extract (auto-detects dataset path, GS PLY, image size;
    # defaults to DARA baseline and K=32)
    python dara_run.py figurines "elephant toy"

    # Segment if needed, then remove the elephant
    python dara_run.py figurines "elephant toy" --action delete

    # Segment if needed, then recolor the elephant red
    python dara_run.py figurines "elephant toy" --action recolor --color red

    # Recolor again: existing segmentation is reused, so no graph diffusion
    python dara_run.py figurines "elephant toy" --action recolor --color "#00aaff"

    # Restore original colors/full scene
    python dara_run.py figurines "elephant toy" --action restore

For a new threshold / segmentation:
    python dara_run.py figurines "elephant toy" --threshold 0.004 --force-segment

For ablations:
    python dara_run.py figurines "elephant toy" \
        --dara-mode ray --ray-threshold 0.2 --force-segment

Notes
-----
- LERF-OVS scenes are auto-detected under dataset/lerf_ovs/<scene>.
- Other scenes are auto-detected under dataset/<scene>.
- The latest gs/point_cloud/iteration_*/point_cloud.ply is selected.
- For LERF-OVS, the default log tag is lerf/<scene>, which allows
  DINO/CLIP features to be shared across multiple text targets.
- Target-specific segmentation results are stored under:
    logs/<tag>/extraction/<DARA experiment>/<target_slug>/
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Keep repository imports working when this application is launched by path
# (``python applications/dara/dara_run.py ...``).
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


GENERATED_NAMES = (
    "target.ply",
    "background.ply",
    "target_mask.npy",
    "relevance.npy",
    "target_indices.npy",
    "background_indices.npy",
    "metadata.json",
    "masks",
    "target_rgb",
    "background_rgb",
)


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text or "target"


def fmt_pct(v: float) -> str:
    return f"{int(round(float(v) * 100)):03d}"


def dara_experiment_name(mode: str, tau: float, kappa: float) -> str:
    if mode == "baseline":
        return "baseline"
    if mode == "ray":
        return f"ray_t{fmt_pct(tau)}_sp"
    if mode == "core":
        return f"core_k{fmt_pct(kappa)}_sp"
    if mode == "dual":
        return f"dual_t{fmt_pct(tau)}_k{fmt_pct(kappa)}_sp"
    raise ValueError(mode)


def resolve_scene(scene: str, dataset_root: Path) -> Path:
    raw = Path(scene)
    candidates = []

    if raw.is_dir():
        candidates.append(raw)

    candidates.extend(
        [
            dataset_root / "lerf_ovs" / scene,
            dataset_root / scene,
        ]
    )

    for p in candidates:
        if p.is_dir():
            return p.resolve()

    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find scene {scene!r}. Tried:\n  {tried}"
    )


def find_latest_gs(scene_dir: Path) -> Path:
    gs_root = scene_dir / "gs"
    if not gs_root.is_dir():
        raise FileNotFoundError(f"Missing Gaussian Splatting directory: {gs_root}")

    numbered = []
    pattern = re.compile(r"iteration_(\d+)$")
    for p in gs_root.glob("point_cloud/iteration_*/point_cloud.ply"):
        m = pattern.match(p.parent.name)
        if m:
            numbered.append((int(m.group(1)), p))

    if numbered:
        numbered.sort(key=lambda x: x[0])
        return numbered[-1][1].resolve()

    fallback = sorted(gs_root.rglob("point_cloud.ply"))
    if fallback:
        return fallback[-1].resolve()

    raise FileNotFoundError(
        f"No point_cloud.ply found recursively under {gs_root}"
    )


def is_lerf_ovs(scene_dir: Path) -> bool:
    return "lerf_ovs" in scene_dir.parts


def default_tag_for_scene(scene_dir: Path) -> str:
    if is_lerf_ovs(scene_dir):
        return f"lerf/{scene_dir.name}"
    # Keeps compatibility with the bonsai experiment already created.
    return f"{scene_dir.name}_extract"


def find_extractor(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(p)

    candidates = [
        REPO_ROOT / "applications/dara/ludvig_extract_target_gaussians_dara_v3.py",
        REPO_ROOT / "applications/dara/ludvig_extract_target_gaussians_dara.py",
        REPO_ROOT / "applications/dara/ludvig_extract_target_gaussians_dara_v2.py",
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()

    raise FileNotFoundError(
        "Could not find the extraction script. Expected "
        "ludvig_extract_target_gaussians_dara.py in the current directory. "
        "Use --extractor PATH if it has another name."
    )


def find_editor(explicit: str | None) -> Path:
    p = Path(explicit) if explicit else REPO_ROOT / "applications/dara/dara_edit.py"
    if p.is_file():
        return p.resolve()
    raise FileNotFoundError(
        f"Could not find edit helper: {p}. Put dara_edit.py in the DARA root."
    )


def target_result_dir(dst_dir: Path, tag: str, exp: str, target: str) -> Path:
    return dst_dir / tag / "extraction" / exp / slugify(target)


def legacy_result_dir(dst_dir: Path, tag: str, exp: str) -> Path:
    return dst_dir / tag / "extraction" / exp


def result_is_ready(p: Path) -> bool:
    return (p / "target_indices.npy").is_file() and (p / "metadata.json").is_file()


def stage_generated_results(stage_root: Path, final_dir: Path):
    """
    The underlying extractor writes into extraction/<experiment>/.
    Move only its known generated artifacts into a target-specific subdir,
    while leaving previous target subdirs untouched.
    """
    final_dir.mkdir(parents=True, exist_ok=True)

    moved_any = False
    for name in GENERATED_NAMES:
        src = stage_root / name
        if not src.exists() and not src.is_symlink():
            continue

        dst = final_dir / name
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        elif dst.exists() or dst.is_symlink():
            dst.unlink()

        shutil.move(str(src), str(dst))
        moved_any = True

    if not moved_any:
        raise RuntimeError(
            f"Extraction finished, but no expected artifacts were found in {stage_root}"
        )


def enrich_metadata(result_dir: Path, scene_dir: Path, gs_source: Path, target: str):
    meta_path = result_dir / "metadata.json"
    if not meta_path.is_file():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["scene_dir"] = str(scene_dir)
    meta["original_gs_source"] = str(gs_source)
    meta["target_slug"] = slugify(target)
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_segmentation(args, scene_dir: Path, gs_source: Path, tag: str, exp: str) -> Path:
    dst_dir = Path(args.dst_dir)
    final_dir = target_result_dir(dst_dir, tag, exp, args.target)
    legacy_dir = legacy_result_dir(dst_dir, tag, exp)

    # Current/older workflow: allow immediate editing of an already-created
    # legacy result without rerunning graph diffusion.
    if not args.force_segment:
        if result_is_ready(final_dir):
            print(f"[reuse] Existing target segmentation: {final_dir}")
            return final_dir

        if result_is_ready(legacy_dir):
            # If the legacy folder itself contains a result, use it directly.
            # This is especially useful for the user's already-computed bonsai.
            print(f"[reuse] Existing legacy segmentation: {legacy_dir}")
            return legacy_dir

    extractor = find_extractor(args.extractor)

    threshold = args.threshold
    if threshold == "auto":
        # Practical automatic threshold for this helper. The upstream LERF
        # evaluator also uses automatic thresholding, but this helper exposes
        # Otsu/Li/Yen through the extraction script rather than reproducing the
        # evaluator's full benchmark logic.
        threshold = "otsu" if is_lerf_ovs(scene_dir) else "0.006"

    cmd = [
        sys.executable,
        str(extractor),
        "--scene-dir", str(scene_dir),
        "--gs-source", str(gs_source),
        "--prompt", args.target,
        "--tag", tag,
        "--dst-dir", str(dst_dir),
        "--threshold", str(threshold),
        "--num-neighbors", str(args.num_neighbors),
        "--num-iterations", str(args.num_iterations),
        "--dara-mode", args.dara_mode,
        "--ray-threshold", str(args.ray_threshold),
        "--core-coverage", str(args.core_coverage),
    ]
    if args.render:
        cmd.append("--render")

    print("[run]", " ".join(f'"{x}"' if " " in x else x for x in cmd))
    subprocess.run(cmd, check=True)

    stage_root = legacy_result_dir(dst_dir, tag, exp)
    final_dir = target_result_dir(dst_dir, tag, exp, args.target)
    stage_generated_results(stage_root, final_dir)
    enrich_metadata(final_dir, scene_dir, gs_source, args.target)

    print(f"[saved] Target-specific result: {final_dir}")
    return final_dir


def run_edit(args, result_dir: Path):
    editor = find_editor(args.editor)

    if args.action == "extract":
        return

    cmd = [sys.executable, str(editor), args.action, str(result_dir)]

    if args.action == "recolor":
        if not args.color:
            raise ValueError("--color is required for --action recolor")
        cmd += ["--color", args.color]
        if args.preserve_sh:
            cmd.append("--preserve-sh")
        if args.target_only:
            cmd.append("--target-only")

    print("[edit]", " ".join(f'"{x}"' if " " in x else x for x in cmd))
    subprocess.run(cmd, check=True)


def parse_args():
    p = argparse.ArgumentParser(
        description="Short-command DARA/LUDVIG segmentation + Gaussian editing frontend."
    )
    p.add_argument("scene", help='Scene name, e.g. "figurines", or a scene directory.')
    p.add_argument("target", help='Text target, e.g. "elephant toy".')

    p.add_argument(
        "--action",
        choices=["extract", "delete", "recolor", "restore"],
        default="extract",
        help="What to do after obtaining/reusing the segmentation.",
    )
    p.add_argument("--color", default=None,
                   help='For recolor: red, "#00aaff", "255,128,0", etc.')
    p.add_argument(
        "--preserve-sh",
        action="store_true",
        help="For recolor: preserve higher-order SH instead of making the target "
             "a view-independent solid color.",
    )
    p.add_argument(
        "--target-only",
        action="store_true",
        help="For recolor: output only the recolored target rather than the full scene.",
    )

    p.add_argument("--dataset-root", default="dataset")
    p.add_argument("--dst-dir", default="logs")
    p.add_argument("--tag", default=None)
    p.add_argument(
        "--threshold",
        default="auto",
        help='Segmentation threshold: numeric, "otsu", "li", "yen", or "auto".',
    )

    # Defaults chosen for the user's 24 GB GPU and current successful setup.
    p.add_argument("--num-neighbors", type=int, default=32)
    p.add_argument("--num-iterations", type=int, default=200)
    p.add_argument(
        "--dara-mode",
        choices=["baseline", "ray", "core", "dual"],
        default="baseline",
    )
    p.add_argument("--ray-threshold", type=float, default=0.30)
    p.add_argument("--core-coverage", type=float, default=0.40)

    p.add_argument(
        "--force-segment",
        action="store_true",
        help="Recompute graph diffusion/mask even if this target already has results.",
    )
    p.add_argument(
        "--no-render",
        dest="render",
        action="store_false",
        help="Do not render target/background preview images during segmentation.",
    )
    p.set_defaults(render=True)

    p.add_argument("--extractor", default=None)
    p.add_argument("--editor", default=None)
    return p.parse_args()


def main():
    args = parse_args()

    if args.action == "recolor" and not args.color:
        raise SystemExit("--action recolor requires --color.")

    scene_dir = resolve_scene(args.scene, Path(args.dataset_root))
    gs_source = find_latest_gs(scene_dir)
    tag = args.tag or default_tag_for_scene(scene_dir)
    exp = dara_experiment_name(
        args.dara_mode, args.ray_threshold, args.core_coverage
    )

    print(f"[scene] {scene_dir}")
    print(f"[gs]    {gs_source}")
    print(f"[tag]   {tag}")
    print(
        f"[DARA]  {exp} | K={args.num_neighbors} | "
        f"iterations={args.num_iterations}"
    )

    result_dir = run_segmentation(args, scene_dir, gs_source, tag, exp)
    run_edit(args, result_dir)

    print(f"\nResult directory: {result_dir}")


if __name__ == "__main__":
    main()

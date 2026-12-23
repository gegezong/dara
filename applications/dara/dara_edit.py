#!/usr/bin/env python3
"""
Fast post-segmentation editing for DARA/LUDVIG Gaussian results.

This script NEVER modifies the source Gaussian PLY in-place.
Therefore "restore" is deterministic: it simply points/copies back to the
untouched source scene.

Examples
--------
Delete a segmented target:
    python dara_edit.py delete \
        logs/lerf/figurines/extraction/dual_t030_k040_sp/elephant_toy

Recolor target red in the FULL scene:
    python dara_edit.py recolor \
        logs/lerf/figurines/extraction/dual_t030_k040_sp/elephant_toy \
        --color red

Recolor only target.ply:
    python dara_edit.py recolor \
        logs/bonsai_extract/extraction/dual_t030_k040_sp \
        --color "#00aaff" --target-only

Restore the original full Gaussian scene:
    python dara_edit.py restore \
        logs/lerf/figurines/extraction/dual_t030_k040_sp/elephant_toy
"""

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


SH_C0 = 0.28209479177387814

NAMED_COLORS = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
    "orange": (255, 165, 0),
    "purple": (128, 0, 128),
    "pink": (255, 105, 180),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
}


def parse_color(value: str) -> np.ndarray:
    s = value.strip().lower()

    if s in NAMED_COLORS:
        rgb = np.asarray(NAMED_COLORS[s], dtype=np.float32) / 255.0
        return rgb

    if re.fullmatch(r"#[0-9a-f]{6}", s):
        rgb = np.asarray(
            [int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)],
            dtype=np.float32,
        ) / 255.0
        return rgb

    parts = [p.strip() for p in s.split(",")]
    if len(parts) == 3:
        vals = np.asarray([float(p) for p in parts], dtype=np.float32)
        if np.all((0.0 <= vals) & (vals <= 1.0)):
            return vals
        if np.all((0.0 <= vals) & (vals <= 255.0)):
            return vals / 255.0

    raise ValueError(
        f"Unsupported color {value!r}. Examples: red, #00aaff, 255,128,0, 0.2,0.5,1.0"
    )


def color_slug(rgb: np.ndarray) -> str:
    u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    return f"{u8[0]:02x}{u8[1]:02x}{u8[2]:02x}"


def rgb_to_sh_dc(rgb: np.ndarray) -> np.ndarray:
    # Same convention as Graphdeco Gaussian Splatting RGB2SH:
    # SH = (RGB - 0.5) / C0
    return (rgb.astype(np.float32) - 0.5) / SH_C0


def load_metadata(result_dir: Path) -> dict:
    p = result_dir / "metadata.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def infer_experiment_and_log_root(result_dir: Path):
    """
    Supports both:
      logs/<tag>/extraction/<exp>/
      logs/<tag>/extraction/<exp>/<target>/
    """
    parts = list(result_dir.resolve().parts)
    if "extraction" not in parts:
        return None, None

    i = len(parts) - 1 - parts[::-1].index("extraction")
    if i + 1 >= len(parts):
        return None, None

    exp = parts[i + 1]
    log_root = Path(*parts[:i])
    return exp, log_root


def resolve_source_ply(result_dir: Path, metadata: dict, explicit: str | None) -> Path:
    candidates = []

    if explicit:
        candidates.append(Path(explicit))

    for key in ("source_gaussians", "original_gs_source"):
        value = metadata.get(key)
        if value:
            candidates.append(Path(value))

    exp, log_root = infer_experiment_and_log_root(result_dir)
    if exp and log_root:
        candidates.extend(
            [
                log_root / "dinov2" / exp / "gaussians.ply",
                log_root / "dinov2" / "gaussians.ply",
            ]
        )

    for p in candidates:
        if p.is_file():
            return p.resolve()

    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not resolve the full DARA-pruned source Gaussian PLY. Tried:\n  "
        + tried
    )


def load_target_indices(result_dir: Path, n_vertices: int) -> np.ndarray:
    p = result_dir / "target_indices.npy"
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}")

    idx = np.asarray(np.load(p), dtype=np.int64).reshape(-1)
    if idx.size == 0:
        raise RuntimeError("Target segmentation contains zero Gaussians.")
    if idx.min() < 0 or idx.max() >= n_vertices:
        raise RuntimeError(
            "target_indices.npy does not match the source PLY. "
            f"indices range=[{idx.min()}, {idx.max()}], source N={n_vertices}."
        )
    return idx


def write_vertex_ply(source_ply: PlyData, data: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    element = PlyElement.describe(data, "vertex")
    out = PlyData(
        [element],
        text=source_ply.text,
        byte_order=source_ply.byte_order,
        comments=list(source_ply.comments),
        obj_info=list(source_ply.obj_info),
    )
    out.write(str(out_path))


def load_scene(result_dir: Path, source_override: str | None):
    metadata = load_metadata(result_dir)
    source_path = resolve_source_ply(result_dir, metadata, source_override)
    if metadata.get("source_sha256"):
        with source_path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != metadata["source_sha256"]:
                raise ValueError("Source PLY differs from the one used to export the Gaussian IDs.")

    print(f"[source] {source_path}")
    ply = PlyData.read(str(source_path))
    vertex = ply["vertex"].data
    idx = load_target_indices(result_dir, len(vertex))

    print(f"[target] {len(idx):,} / {len(vertex):,} Gaussians")
    return metadata, source_path, ply, vertex, idx


def action_delete(args):
    result_dir = Path(args.result_dir).resolve()
    _, source_path, ply, vertex, idx = load_scene(result_dir, args.source)

    keep = np.ones(len(vertex), dtype=bool)
    keep[idx] = False
    deleted = vertex[keep].copy()

    out = Path(args.output) if args.output else result_dir / "edits" / "deleted.ply"
    write_vertex_ply(ply, deleted, out)

    print(f"[delete] Removed {len(idx):,} target Gaussians.")
    print(f"[saved]  {out.resolve()}")


def action_recolor(args):
    result_dir = Path(args.result_dir).resolve()
    _, source_path, ply, vertex, idx = load_scene(result_dir, args.source)

    rgb = parse_color(args.color)
    dc = rgb_to_sh_dc(rgb)
    hex_name = color_slug(rgb)

    if args.target_only:
        data = vertex[idx].copy()
        edit_idx = np.arange(len(data), dtype=np.int64)
        default_name = f"target_recolor_{hex_name}.ply"
    else:
        data = vertex.copy()
        edit_idx = idx
        default_name = f"scene_recolor_{hex_name}.ply"

    required = ["f_dc_0", "f_dc_1", "f_dc_2"]
    missing = [name for name in required if name not in data.dtype.names]
    if missing:
        raise RuntimeError(f"PLY is missing SH DC properties: {missing}")

    data["f_dc_0"][edit_idx] = dc[0]
    data["f_dc_1"][edit_idx] = dc[1]
    data["f_dc_2"][edit_idx] = dc[2]

    rest_names = sorted(
        [name for name in data.dtype.names if name.startswith("f_rest_")],
        key=lambda n: int(n.split("_")[-1]),
    )

    if not args.preserve_sh:
        # Zero higher-order SH so selected Gaussians are approximately
        # view-independent and display the requested solid color.
        for name in rest_names:
            data[name][edit_idx] = 0.0

    out = Path(args.output) if args.output else result_dir / "edits" / default_name
    write_vertex_ply(ply, data, out)

    rgb255 = np.clip(np.rint(rgb * 255), 0, 255).astype(int).tolist()
    print(
        f"[recolor] RGB={rgb255}; "
        f"higher-order SH={'preserved' if args.preserve_sh else 'zeroed'}"
    )
    print(f"[saved]   {out.resolve()}")
    print(
        "[note] Source PLY was not modified, so original colors remain recoverable."
    )


def action_restore(args):
    result_dir = Path(args.result_dir).resolve()
    metadata = load_metadata(result_dir)
    source = resolve_source_ply(result_dir, metadata, args.source)

    out = Path(args.output) if args.output else result_dir / "edits" / "restored_original.ply"
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists() or out.is_symlink():
        out.unlink()

    if args.copy:
        shutil.copy2(source, out)
        mode = "copied"
    else:
        rel = os.path.relpath(source, start=out.parent.resolve())
        out.symlink_to(rel)
        mode = "symlinked"

    print(f"[restore] Original source {mode}.")
    print(f"[saved]   {out.resolve(strict=False)}")
    print(f"[source]  {source}")


def make_parser():
    p = argparse.ArgumentParser(
        description="Delete/recolor/restore already-segmented DARA Gaussian targets."
    )
    sub = p.add_subparsers(dest="action", required=True)

    delete = sub.add_parser("delete", help="Remove target Gaussians from the full scene.")
    delete.add_argument("result_dir")
    delete.add_argument("--source", default=None)
    delete.add_argument("--output", default=None)
    delete.set_defaults(func=action_delete)

    recolor = sub.add_parser("recolor", help="Recolor target Gaussians.")
    recolor.add_argument("result_dir")
    recolor.add_argument("--color", required=True)
    recolor.add_argument("--source", default=None)
    recolor.add_argument("--output", default=None)
    recolor.add_argument(
        "--preserve-sh",
        action="store_true",
        help="Keep higher-order SH. Without this flag they are zeroed for solid color.",
    )
    recolor.add_argument(
        "--target-only",
        action="store_true",
        help="Write only the recolored target instead of the full scene.",
    )
    recolor.set_defaults(func=action_recolor)

    restore = sub.add_parser("restore", help="Recover/reference the untouched source scene.")
    restore.add_argument("result_dir")
    restore.add_argument("--source", default=None)
    restore.add_argument("--output", default=None)
    restore.add_argument(
        "--copy",
        action="store_true",
        help="Copy the source PLY instead of creating a lightweight symlink.",
    )
    restore.set_defaults(func=action_restore)

    return p


def main():
    args = make_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

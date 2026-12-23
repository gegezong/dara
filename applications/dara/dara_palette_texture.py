#!/usr/bin/env python3
"""
Texture-preserving four-color Gaussian editing + rendered 2x2 comparison.

This version fixes the "pure color blob" problem by DEFAULTING to a
texture-preserving recolor mode ("tint") instead of replacing the target
with a flat solid color.

Recommended usage:
    python dara_palette_texture.py figurines "elephant toy"

This uses the existing segmentation result under:
    logs/lerf/figurines/extraction/baseline/elephant_toy/

Optional:
    # stronger or weaker recolor
    python dara_palette_texture.py figurines "elephant toy" --strength 0.75
    python dara_palette_texture.py figurines "elephant toy" --strength 1.0

    # compare with pure solid-color style (old behavior)
    python dara_palette_texture.py figurines "elephant toy" --mode solid

Outputs:
    edits/palette_texture/
        ply/
        renders/
        color_edit_2x2.png
        palette_metadata.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SH_C0 = 0.28209479177387814

PALETTE = [
    ("Red",    "#E53935"),
    ("Pink",   "#F06292"),
    ("Yellow", "#FBC02D"),
    ("Green",  "#43A047"),
    # ("Brown1",  "#8D4726"),
    # ("Brown2",  "#DBC6B4")
]


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "target"


def parse_hex(value: str) -> np.ndarray:
    s = value.strip().lower()
    if not re.fullmatch(r"#[0-9a-f]{6}", s):
        raise ValueError(value)
    return np.asarray(
        [int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)],
        dtype=np.float32,
    ) / 255.0


def dara_experiment_name(mode: str, tau: float, kappa: float) -> str:
    def fmt(v):
        return f"{int(round(float(v) * 100)):03d}"
    if mode == "baseline":
        return "baseline"
    if mode == "ray":
        return f"ray_t{fmt(tau)}_sp"
    if mode == "core":
        return f"core_k{fmt(kappa)}_sp"
    if mode == "dual":
        return f"dual_t{fmt(tau)}_k{fmt(kappa)}_sp"
    raise ValueError(mode)


def resolve_result_dir(args) -> Path:
    if args.result_dir:
        p = Path(args.result_dir)
        if not p.is_dir():
            raise FileNotFoundError(p)
        return p.resolve()

    exp = dara_experiment_name(
        args.dara_mode, args.ray_threshold, args.core_coverage
    )
    target = slugify(args.target)
    p = Path(args.logs_dir) / "lerf" / args.scene / "extraction" / exp / target
    if p.is_dir():
        return p.resolve()

    raise FileNotFoundError(
        "Could not find target result directory:\n"
        f"  {p}\n"
        "Pass --result-dir explicitly if needed."
    )


def load_metadata(result_dir: Path) -> dict:
    p = result_dir / "metadata.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def infer_exp_and_log_root(result_dir: Path):
    parts = list(result_dir.resolve().parts)
    if "extraction" not in parts:
        return None, None
    i = len(parts) - 1 - parts[::-1].index("extraction")
    if i + 1 >= len(parts):
        return None, None
    exp = parts[i + 1]
    log_root = Path(*parts[:i])
    return exp, log_root


def resolve_source_ply(result_dir: Path, metadata: dict) -> Path:
    exp, log_root = infer_exp_and_log_root(result_dir)
    candidates = []
    if exp and log_root:
        candidates.extend([
            log_root / "dinov2" / exp / "gaussians.ply",
            log_root / "dinov2" / "gaussians.ply",
        ])
    if metadata.get("source_gaussians"):
        candidates.append(Path(metadata["source_gaussians"]))

    for p in candidates:
        if p.is_file():
            return p.resolve()

    raise FileNotFoundError(
        "Cannot find the DARA-pruned source Gaussian PLY. Tried:\n  "
        + "\n  ".join(str(p) for p in candidates)
    )


def load_target_indices(result_dir: Path, n_gaussians: int) -> np.ndarray:
    p = result_dir / "target_indices.npy"
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}")
    idx = np.asarray(np.load(p), dtype=np.int64).reshape(-1)
    if idx.size == 0:
        raise RuntimeError("target_indices.npy is empty.")
    if idx.min() < 0 or idx.max() >= n_gaussians:
        raise RuntimeError(
            "target_indices.npy does not match source Gaussian count: "
            f"range=[{idx.min()}, {idx.max()}], N={n_gaussians}"
        )
    return idx


def infer_image_size(scene_dir: Path):
    image_dir = scene_dir / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image folder: {image_dir}")
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        images.extend(image_dir.glob(ext))
    if not images:
        raise FileNotFoundError(f"No images found in {image_dir}")
    with Image.open(sorted(images)[0]) as im:
        w, h = im.size
    return h, w


def build_render_model(scene_dir: Path, source_ply: Path, h: int, w: int):
    from ludvig_base import LUDVIGBase
    from utils.config import Config

    cfg = Config({
        "config": {
            "dst_dir": "logs",
            "tag": "_palette_texture_render",
        },
        "colmap_dir": str(scene_dir),
        "gs_source": str(source_ply),
        "height": h,
        "width": w,
    })
    return LUDVIGBase(cfg)


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    arr = (
        x.detach()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    arr = (arr * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def find_best_saved_mask(result_dir: Path):
    mask_dir = result_dir / "masks"
    if not mask_dir.is_dir():
        return None, None

    best_path = None
    best_score = -1.0
    for p in sorted(mask_dir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("L").resize((160, 120)), dtype=np.float32)
            score = float((arr / 255.0).sum())
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_path = p

    if best_path is None:
        return None, None
    return best_path.stem, best_path


def choose_camera(cameras, spec: str, result_dir: Path):
    if spec == "auto":
        best_name, mask_path = find_best_saved_mask(result_dir)
        if best_name is not None:
            for i, cam in enumerate(cameras):
                name = str(getattr(cam, "image_name", i))
                if name == best_name or Path(name).stem == best_name:
                    print(f"[camera] auto -> {i}: {name}")
                    return cam, mask_path
        print("[camera] auto failed; fallback -> camera 0")
        return cameras[0], None

    if re.fullmatch(r"\d+", str(spec)):
        i = int(spec)
        if not 0 <= i < len(cameras):
            raise IndexError(f"Camera index {i} outside [0, {len(cameras)-1}]")
        cam = cameras[i]
        print(f"[camera] {i}: {getattr(cam, 'image_name', i)}")
        return cam, None

    for i, cam in enumerate(cameras):
        name = str(getattr(cam, "image_name", i))
        if spec == name or spec == Path(name).stem or spec in name:
            print(f"[camera] {i}: {name}")
            return cam, None

    raise ValueError(f"No camera matched {spec!r}")


def bbox_from_saved_mask(mask_path: Path, w: int, h: int):
    if mask_path is None or not mask_path.is_file():
        return None
    with Image.open(mask_path) as im:
        m = np.asarray(im.convert("L").resize((w, h)))
    ys, xs = np.where(m > 20)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


@torch.no_grad()
def bbox_from_gaussians(model, cam, target_idx_t):
    n = model.gaussian._xyz.shape[0]
    feature = torch.zeros((n, 3), dtype=torch.float32, device="cuda")
    feature[target_idx_t] = 1.0
    mask = model.render(feature, cam)[0].detach().cpu().numpy()
    ys, xs = np.where(mask > 0.03)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def expand_bbox(bbox, w: int, h: int, padding: float):
    if bbox is None:
        return (0, 0, w, h)
    x0, y0, x1, y1 = bbox
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    px = int(round(bw * padding))
    py = int(round(bh * padding))
    x0 = max(0, x0 - px)
    y0 = max(0, y0 - py)
    x1 = min(w, x1 + px)
    y1 = min(h, y1 + py)

    cw = x1 - x0
    ch = y1 - y0
    target_ratio = 4.0 / 3.0
    if cw / max(ch, 1) < target_ratio:
        want = int(round(ch * target_ratio))
        extra = want - cw
        x0 = max(0, x0 - extra // 2)
        x1 = min(w, x1 + extra - extra // 2)
    else:
        want = int(round(cw / target_ratio))
        extra = want - ch
        y0 = max(0, y0 - extra // 2)
        y1 = min(h, y1 + extra - extra // 2)
    return (x0, y0, x1, y1)


def shdc_to_rgb_tensor(dc: torch.Tensor) -> torch.Tensor:
    # dc shape [N, 3] or [..., 3]
    return dc * SH_C0 + 0.5


@torch.no_grad()
def apply_solid_color(model, target_idx_t, rgb: np.ndarray, preserve_sh: bool):
    # Old behavior: replace DC with one solid color.
    sh = torch.tensor(
        (rgb.astype(np.float32) - 0.5) / SH_C0,
        dtype=model.gaussian._features_dc.dtype,
        device=model.gaussian._features_dc.device,
    )
    model.gaussian._features_dc[target_idx_t, 0, :] = sh[None, :]
    if not preserve_sh and model.gaussian._features_rest.numel() > 0:
        model.gaussian._features_rest[target_idx_t] = 0.0


@torch.no_grad()
def apply_tint_color(
    model,
    target_idx_t,
    rgb: np.ndarray,
    strength: float = 0.90,
    gain_min: float = 0.25,   # retained for CLI compatibility
    gain_max: float = 3.0,    # retained for CLI compatibility
):
    """
    Appearance-preserving recolor.

    Key correction:
        RGB = SH_DC * C0 + 0.5
    SH_DC itself is NOT RGB. Directly multiplying SH coefficients by RGB
    gains can push negative coefficients in the wrong direction, which is
    why "red" could remain cyan/blue in the previous version.

    Strategy:
      1. Convert DC SH -> RGB correctly.
      2. Preserve each Gaussian's original local brightness.
      3. Apply the requested target hue in RGB space.
      4. Convert RGB -> DC SH correctly.
      5. Preserve higher-order view-dependent shading by projecting the
         original higher-order RGB coefficients to luminance, then tinting
         that signed detail toward the requested hue.

    Geometry, opacity, scale and rotation are unchanged.
    """
    dc = model.gaussian._features_dc[target_idx_t, 0, :]  # [M, 3]

    # Correct SH DC -> RGB.
    rgb_orig = shdc_to_rgb_tensor(dc).clamp(0.0, 1.0)

    rgb_target = torch.tensor(
        rgb,
        dtype=dc.dtype,
        device=dc.device,
    ).clamp(0.0, 1.0)

    # Keep the requested hue ratios while keeping all channels <= 1.
    target_unit = rgb_target / rgb_target.max().clamp_min(1e-6)

    # Preserve local brightness (similar to HSV V).
    value = rgb_orig.max(dim=-1, keepdim=True).values

    # Same local brightness, requested hue.
    rgb_colorized = value * target_unit[None, :]

    # Keep a small amount of the original local chromatic variation.
    rgb_new = (
        (1.0 - strength) * rgb_orig
        + strength * rgb_colorized
    ).clamp(0.0, 1.0)

    # Correct RGB -> SH DC.
    model.gaussian._features_dc[target_idx_t, 0, :] = (
        rgb_new - 0.5
    ) / SH_C0

    # Recolor higher-order SH without destroying shading/highlights.
    if model.gaussian._features_rest.numel() > 0:
        rest = model.gaussian._features_rest[target_idx_t]  # [M, SH, 3]

        luma_weights = torch.tensor(
            [0.2126, 0.7152, 0.0722],
            dtype=rest.dtype,
            device=rest.device,
        )

        # Signed view-dependent brightness detail.
        luminance_detail = (
            rest * luma_weights[None, None, :]
        ).sum(dim=-1, keepdim=True)  # [M, SH, 1]

        tinted_detail = (
            luminance_detail * target_unit[None, None, :]
        )

        # strength controls how completely old chroma is replaced.
        model.gaussian._features_rest[target_idx_t] = (
            (1.0 - strength) * rest
            + strength * tinted_detail
        )

    return {
        "mean_rgb_before": rgb_orig.mean(dim=0).detach().cpu().numpy().tolist(),
        "mean_rgb_after": rgb_new.mean(dim=0).detach().cpu().numpy().tolist(),
        "target_unit_rgb": target_unit.detach().cpu().numpy().tolist(),
        "strength": float(strength),
    }


def load_font(size: int, bold=True):
    candidates = []
    if bold:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        ]
    candidates += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def resize_panel(im: Image.Image, width: int):
    scale = width / im.width
    height = max(1, int(round(im.height * scale)))
    return im.resize((width, height), Image.Resampling.LANCZOS)


def compose_2x2(items, out_path: Path, title: str):
    if len(items) != 4:
        raise ValueError("Need exactly 4 images.")

    bg = (246, 247, 249)
    card = (255, 255, 255)
    border = (218, 221, 226)
    text = (38, 42, 48)

    outer = 34
    gap = 22
    panel_w = 560
    label_h = 58
    title_h = 72

    panels = [resize_panel(im, panel_w) for _, _, im in items]
    panel_h = max(im.height for im in panels)

    canvas_w = outer * 2 + panel_w * 2 + gap
    canvas_h = outer * 2 + title_h + 2 * (panel_h + label_h) + gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(30, bold=True)
    label_font = load_font(25, bold=True)

    tb = draw.textbbox((0, 0), title, font=title_font)
    tw = tb[2] - tb[0]
    draw.text(((canvas_w - tw) // 2, outer - 2), title, fill=text, font=title_font)

    for k, ((label, rgb, _), panel) in enumerate(zip(items, panels)):
        row, col = divmod(k, 2)
        x = outer + col * (panel_w + gap)
        y = outer + title_h + row * (panel_h + label_h + gap)

        draw.rounded_rectangle(
            (x, y, x + panel_w, y + panel_h + label_h),
            radius=16, fill=card, outline=border, width=2
        )

        image_y = y + (panel_h - panel.height) // 2
        canvas.paste(panel, (x, image_y))

        swatch = tuple(np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8).tolist())
        swatch_size = 20
        lb = draw.textbbox((0, 0), label, font=label_font)
        label_w = lb[2] - lb[0]
        total_w = swatch_size + 12 + label_w
        sx = x + (panel_w - total_w) // 2
        sy = y + panel_h + (label_h - swatch_size) // 2

        draw.rounded_rectangle(
            (sx, sy, sx + swatch_size, sy + swatch_size),
            radius=5, fill=swatch
        )
        draw.text((sx + swatch_size + 12, y + panel_h + 13), label, fill=text, font=label_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=95)


def parse_args():
    p = argparse.ArgumentParser(
        description="Texture-preserving four-color Gaussian recolor + 2x2 rendering."
    )
    p.add_argument("scene", help='LERF-OVS scene, e.g. "figurines"')
    p.add_argument("target", help='Segmented target text, e.g. "elephant toy"')

    p.add_argument("--result-dir", default=None)
    p.add_argument("--logs-dir", default="logs")

    p.add_argument(
        "--dara-mode",
        choices=["baseline", "ray", "core", "dual"],
        default="baseline",
    )
    p.add_argument("--ray-threshold", type=float, default=0.30)
    p.add_argument("--core-coverage", type=float, default=0.40)

    p.add_argument(
        "--mode",
        choices=["tint", "solid"],
        default="tint",
        help="tint=preserve texture/shading (recommended); solid=old flat-color behavior.",
    )
    p.add_argument(
        "--strength",
        type=float,
        default=0.90,
        help="Recolor strength in [0,1]. Default 0.90; try 0.80 for a softer edit.",
    )
    p.add_argument(
        "--gain-max",
        type=float,
        default=3.0,
        help="Maximum per-channel tint gain. Default 3.0.",
    )

    p.add_argument(
        "--camera",
        default="auto",
        help='Camera index/name, or "auto".',
    )
    p.add_argument(
        "--full-frame",
        action="store_true",
        help="Use full image instead of an automatic crop near the target.",
    )
    p.add_argument(
        "--crop-padding",
        type=float,
        default=0.45,
        help="Target crop padding fraction. Default 0.45.",
    )
    p.add_argument(
        "--preserve-sh",
        action="store_true",
        help=(
            "Only meaningful for --mode solid. Keeps higher SH instead of zeroing them. "
            "Ignored in tint mode because tint already preserves SH."
        ),
    )

    args = p.parse_args()
    if not (0.0 <= args.strength <= 1.0):
        p.error("--strength must be in [0,1].")
    return args


@torch.no_grad()
def main():
    args = parse_args()

    result_dir = resolve_result_dir(args)
    metadata = load_metadata(result_dir)
    source_ply = resolve_source_ply(result_dir, metadata)

    scene_dir_value = metadata.get("scene_dir")
    if not scene_dir_value:
        raise RuntimeError(
            "metadata.json has no scene_dir. Use the current dara_run workflow output."
        )
    scene_dir = Path(scene_dir_value).resolve()
    h, w = infer_image_size(scene_dir)

    print(f"[result] {result_dir}")
    print(f"[source] {source_ply}")
    print(f"[scene]  {scene_dir}")
    print(f"[image]  {w}x{h}")
    print(f"[mode]   {args.mode}")
    if args.mode == "tint":
        print(f"[tint]   strength={args.strength:.2f}, gain_max={args.gain_max:.2f}")

    model = build_render_model(scene_dir, source_ply, h, w)

    target_idx_np = load_target_indices(result_dir, model.gaussian._xyz.shape[0])
    target_idx_t = torch.from_numpy(target_idx_np).long().cuda()
    print(f"[target] {len(target_idx_np):,} / {model.gaussian._xyz.shape[0]:,} Gaussians")

    cam, saved_mask = choose_camera(model.colmap_cameras, args.camera, result_dir)

    if args.full_frame:
        crop = (0, 0, w, h)
        print("[crop] full frame")
    else:
        crop = bbox_from_saved_mask(saved_mask, w, h)
        if crop is None:
            crop = bbox_from_gaussians(model, cam, target_idx_t)
        crop = expand_bbox(crop, w, h, args.crop_padding)
        print(f"[crop] {crop}")

    out_root = result_dir / "edits" / "palette_texture_v2"
    ply_dir = out_root / "ply"
    render_dir = out_root / "renders"
    ply_dir.mkdir(parents=True, exist_ok=True)
    render_dir.mkdir(parents=True, exist_ok=True)

    original_dc = model.gaussian._features_dc.detach().clone()
    original_rest = model.gaussian._features_rest.detach().clone()

    items = []
    palette_meta = {
        "prompt": metadata.get("prompt", args.target),
        "threshold_value": metadata.get("threshold_value"),
        "source_gaussians": str(source_ply),
        "camera": str(getattr(cam, "image_name", args.camera)),
        "crop": None,
        "mode": args.mode,
        "strength": args.strength,
        "palette": {},
        "per_color": {},
    }

    for label, hex_color in PALETTE:
        rgb = parse_hex(hex_color)
        slug = label.lower()

        model.gaussian._features_dc.copy_(original_dc)
        model.gaussian._features_rest.copy_(original_rest)

        extra = {}
        if args.mode == "tint":
            extra = apply_tint_color(
                model,
                target_idx_t,
                rgb,
                strength=args.strength,
                gain_max=args.gain_max,
            )
        else:
            apply_solid_color(
                model,
                target_idx_t,
                rgb,
                preserve_sh=args.preserve_sh,
            )

        ply_path = ply_dir / f"scene_{slug}.ply"
        model.gaussian.save_ply(str(ply_path))

        rendered = model.render_rgb(cam)["render"]
        image = tensor_to_pil(rendered).crop(crop)
        render_path = render_dir / f"{slug}.png"
        image.save(render_path)

        items.append((label, rgb, image))
        palette_meta["palette"][label] = hex_color
        palette_meta["per_color"][label] = {
            "ply": str(ply_path),
            "render": str(render_path),
            **extra,
        }

        print(f"[{label:6s}] {ply_path}")
        print(f"         {render_path}")

    model.gaussian._features_dc.copy_(original_dc)
    model.gaussian._features_rest.copy_(original_rest)

    grid_path = out_root / "color_edit_2x2.png"
    compose_2x2(
        items,
        grid_path,
        title=f"{metadata.get('prompt', args.target).title()} - Appearance-Preserving Recoloring",
    )

    palette_meta["crop"] = [int(v) for v in crop]
    palette_meta["grid"] = str(grid_path)
    (out_root / "palette_metadata.json").write_text(
        json.dumps(palette_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nDone.")
    print(f"[2x2]     {grid_path}")
    print(f"[PLY]     {ply_dir}")
    print(f"[renders] {render_dir}")


if __name__ == "__main__":
    main()

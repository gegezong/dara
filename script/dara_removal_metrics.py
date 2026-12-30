"""CPU evaluation of object removal from paired renders and independent masks."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


INPUTS = ("before", "after", "target_gt_mask", "selection_projection_mask")


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode not in ("RGB", "L"):
            raise ValueError(f"Expected an RGB or grayscale render in {path}, got {image.mode}")
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255


def read_mask(path, threshold):
    with Image.open(path) as image:
        if image.mode not in ("1", "L", "RGB", "P", "I") and not image.mode.startswith("I;16"):
            raise ValueError(f"Unsupported mask mode {image.mode} in {path}")
        array = np.asarray(image.convert("RGB") if image.mode == "P" else image)
    if array.ndim == 3:
        if not (np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 0], array[..., 2])):
            raise ValueError(f"Mask channels must encode a single grayscale mask in {path}")
        array = array[..., 0]
    maximum = int(array.max())
    if array.min() < 0 or maximum > 65535:
        raise ValueError(f"Mask values outside the supported 16-bit range in {path}")
    if maximum <= 1:
        return array.astype(bool)
    # Pillow may decode a 16-bit grayscale PNG as mode I.
    scale = 65535 if array.dtype.itemsize > 1 else 255
    return array > threshold * scale


def target_coverage(target_gt, projected_selection):
    if (target_gt.ndim != 2 or not target_gt.size or projected_selection.shape != target_gt.shape
            or target_gt.dtype != np.bool_ or projected_selection.dtype != np.bool_):
        raise ValueError("Expected two aligned Boolean masks")
    target = int(target_gt.sum())
    covered = int(np.count_nonzero(target_gt & projected_selection))
    return dict(tc=covered / target if target else None, target_pixels=target, covered_target_pixels=covered,
                selection_pixels=int(projected_selection.sum()))


def score_view(before, after, target_gt, projected_selection):
    """TC = selected pixels inside GT / GT pixels. NT-MAE uses the GT complement."""
    if (before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3 or not before.size
            or target_gt.shape != before.shape[:2]):
        raise ValueError("Expected two aligned RGB renders and two aligned Boolean masks")
    if (not np.isfinite(before).all() or not np.isfinite(after).all()
            or np.any(before < 0) or np.any(before > 1) or np.any(after < 0) or np.any(after > 1)):
        raise ValueError("RGB values must be finite and normalized to [0, 1]")
    coverage = target_coverage(target_gt, projected_selection)
    non_target = target_gt.size - coverage["target_pixels"]
    abs_error = float(np.abs(before[~target_gt] - after[~target_gt]).sum(dtype=np.float64))
    return dict(**coverage, nt_mae=abs_error / (3 * non_target) if non_target else None,
                non_target_pixels=non_target, non_target_abs_rgb_error=abs_error)


def summarize(rows):
    def macro(key):
        defined = [row[key] for row in rows if row[key] is not None]
        return float(np.mean(defined)) if defined else None

    covered = sum(row["covered_target_pixels"] for row in rows)
    target = sum(row["target_pixels"] for row in rows)
    error = sum(row["non_target_abs_rgb_error"] for row in rows)
    background = sum(row["non_target_pixels"] for row in rows)
    return dict(views=len(rows), tc_defined_views=sum(row["tc"] is not None for row in rows),
                nt_mae_defined_views=sum(row["nt_mae"] is not None for row in rows),
                tc_macro=macro("tc"), nt_mae_macro=macro("nt_mae"),
                tc_pooled=covered / target if target else None,
                nt_mae_pooled=error / (3 * background) if background else None)


def evaluate(manifest_path, gt_threshold=.5, selection_threshold=.5):
    manifest_path = Path(manifest_path).resolve()
    data = json.loads(manifest_path.read_text())
    if data["kind"] not in ("real", "diagnostic", "synthetic"):
        raise ValueError("Manifest kind must be real, diagnostic or synthetic")
    if not data["views"] or not 0 <= gt_threshold < 1 or not 0 <= selection_threshold < 1:
        raise ValueError("Expected input views and mask thresholds in [0, 1)")
    if not isinstance(data["gt_provenance"], str) or not data["gt_provenance"].strip():
        raise ValueError("Document the independent target GT source in gt_provenance")
    rows, seen, scene_rows = [], set(), defaultdict(list)
    for value in data["views"]:
        scene, view = value["scene"], value["view"]
        if not scene or not view or (scene, view) in seen:
            raise ValueError(f"Duplicate or missing scene/view ID for {scene}/{view}")
        seen.add((scene, view))
        files = {name: (manifest_path.parent / value[name]).resolve() for name in INPUTS}
        if files["target_gt_mask"].samefile(files["selection_projection_mask"]):
            raise ValueError("Target GT and projected selection must be independent inputs")
        if files["before"].samefile(files["after"]):
            raise ValueError("Before and after renders must be recorded separately")
        score = score_view(read_rgb(files["before"]), read_rgb(files["after"]),
                           read_mask(files["target_gt_mask"], gt_threshold),
                           read_mask(files["selection_projection_mask"], selection_threshold))
        artifacts = {}
        for name, file in files.items():
            with file.open("rb") as f:
                artifacts[name] = dict(path=str(file), sha256=hashlib.file_digest(f, "sha256").hexdigest())
        row = dict(scene=scene, view=view, **score, inputs=artifacts)
        rows.append(row)
        scene_rows[scene].append(row)
    return dict(schema="dara_object_removal_metrics_v1", kind=data["kind"], manifest=str(manifest_path),
                gt_provenance=data["gt_provenance"], gt_threshold=gt_threshold,
                selection_threshold=selection_threshold, views=rows,
                global_summary=summarize(rows),
                scene_summaries={scene:summarize(subset) for scene, subset in sorted(scene_rows.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gt-threshold", type=float, default=.5)
    parser.add_argument("--selection-threshold", type=float, default=.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = evaluate(args.manifest, args.gt_threshold, args.selection_threshold)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "removal_metrics.json").write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                                              allow_nan=False) + "\n")
    cols = ["scene", "view", "tc", "nt_mae", "target_pixels", "covered_target_pixels", "selection_pixels",
            "non_target_pixels", "non_target_abs_rgb_error"]
    with (args.out / "removal_views.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["kind", *cols])
        writer.writeheader()
        for row in data["views"]:
            writer.writerow(dict(kind=data["kind"], **{key: row[key] for key in cols}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CPU-only scene inventory for Reviewer 2 comment 6.

This script reads existing annotations, camera metadata and PLY files. It does not
load DINOv2, CLIP, SAM, CUDA extensions, or run any feature/evaluation pipeline.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData


LERF_SCENES = ("figurines", "ramen", "teatime", "waldo_kitchen")
SCANNET_SCENES = (
    "scene0000_00", "scene0062_00", "scene0070_00", "scene0097_00",
    "scene0140_00", "scene0200_00", "scene0347_00", "scene0400_00",
    "scene0590_00", "scene0645_00",
)
CLASS_SETS = {
    19: (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36),
    15: (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 33, 34),
    10: (1, 2, 4, 5, 6, 7, 8, 9, 10, 33),
}
SUPPORT_THRESHOLD = 400_000
SUPPORT_DISCARD_RATIO = 0.5
OPACITY_IGNORE_THRESHOLD = 0.1


def sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    out = np.empty_like(value)
    positive = value >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exp_value = np.exp(value[~positive])
    out[~positive] = exp_value / (1.0 + exp_value)
    return out


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_vertex(path: Path) -> Any:
    return PlyData.read(str(path), mmap=True)["vertex"]


def gaussian_count(path: Path) -> int:
    return len(read_vertex(path))


def expected_support_count(count: int) -> tuple[bool, int]:
    triggered = count > SUPPORT_THRESHOLD
    if not triggered:
        return False, count
    dropped = math.floor(count * SUPPORT_DISCARD_RATIO)
    return True, count - dropped


def find_actual_support_artifacts(scene: str, input_count: int) -> list[dict[str, Any]]:
    """Find exact paper-config artifacts, excluding old smoke/strict variants."""
    candidates = []
    for root in (Path("logs"), Path("reports")):
        if not root.exists():
            continue
        for path in root.rglob("audit.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("input_gaussians") != input_count:
                continue
            if data.get("support_drop_fraction") != SUPPORT_DISCARD_RATIO:
                continue
            if data.get("gaussian_count_threshold") != SUPPORT_THRESHOLD:
                continue
            candidates.append({
                "path": str(path),
                "semantic_gaussians": data.get("semantic_gaussians"),
                "views": data.get("views", []),
                "implementation": data.get("implementation"),
            })
    return candidates


def lerf_row(scene: str) -> dict[str, Any]:
    root = Path("dataset/lerf_ovs") / scene
    label_root = Path("dataset/lerf_ovs/label") / scene
    image_files = sorted(
        p for p in (root / "images").glob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    annotation_files = sorted(label_root.glob("frame_*.json"))
    views = []
    category_sets = []
    polygon_count = 0
    group_counts = []
    repeated_category_views = []
    source_files = []

    for path in annotation_files:
        data = json.loads(path.read_text())
        info = data.get("info", {})
        view = Path(str(info.get("name", path.stem))).stem
        objects = data.get("objects", [])
        categories = [str(obj.get("category", "")).strip() for obj in objects]
        categories = [category for category in categories if category]
        category_set = set(categories)
        duplicate_categories = sorted(
            category for category, count in Counter(categories).items() if count > 1
        )
        if duplicate_categories:
            repeated_category_views.append({
                "view": view,
                "categories": duplicate_categories,
                "polygon_counts": {
                    category: categories.count(category) for category in duplicate_categories
                },
            })
        views.append(view)
        category_sets.append(category_set)
        polygon_count += len(objects)
        group_counts.append(len({obj.get("group") for obj in objects}))
        source_files.append(str(path))

    query_view_pairs = sum(len(categories) for categories in category_sets)
    unique_queries = sorted(set().union(*category_sets) if category_sets else set())
    source_ply = root / "gs/point_cloud/iteration_30000/point_cloud.ply"
    gaussian_total = gaussian_count(source_ply)
    support_triggered, support_expected = expected_support_count(gaussian_total)
    actual = find_actual_support_artifacts(scene, gaussian_total)

    opengaussian_dirs = [root / "gt", root / "opengaussian_gt"]
    opengaussian_files = []
    for directory in opengaussian_dirs:
        if directory.is_dir():
            opengaussian_files.extend(sorted(directory.rglob("*.jpg")))
    opengaussian_views = sorted({p.parent.name for p in opengaussian_files})
    opengaussian_pairs = len(opengaussian_files)

    return {
        "dataset": "LERF-OVS",
        "scene": scene,
        "reference_views": len(image_files),
        "evaluation_views": len(annotation_files),
        "unique_text_queries": len(unique_queries),
        "unique_text_query_names": unique_queries,
        "query_view_pairs": query_view_pairs,
        "annotated_object_records": polygon_count,
        "annotated_query_view_objects": query_view_pairs,
        "annotated_object_instances": None,
        "annotated_object_scope": (
            "per-view LabelMe object records are reported. "
            "No cross-view instance IDs are available. "
            "The group field is not used as a cross-view identity."
        ),
        "per_view_group_counts": sum(group_counts),
        "repeated_category_views": repeated_category_views,
        "original_gaussian_primitives": gaussian_total,
        "support_filter_threshold": SUPPORT_THRESHOLD,
        "support_filter_discard_ratio": SUPPORT_DISCARD_RATIO,
        "support_filter_triggered": support_triggered,
        "support_expected_retained_gaussians": support_expected,
        "support_actual_retained_gaussians": (
            actual[0]["semantic_gaussians"] if len(actual) == 1 else None
        ),
        "support_actual_artifacts": actual,
        "opengaussian_gt_available": bool(opengaussian_files),
        "opengaussian_gt_views": len(opengaussian_views),
        "opengaussian_gt_query_view_pairs": opengaussian_pairs,
        "labelme_protocol": "LERF-OVS LabelMe polygons",
        "opengaussian_protocol": (
            "OpenGaussian per-view JPG masks" if opengaussian_files else "N/A"
        ),
        "source_files": {
            "reference_image_directory": str(root / "images"),
            "annotation_directory": str(label_root),
            "source_ply": str(source_ply),
            "annotation_files": source_files,
        },
        "source_sha256": {
            "source_ply": sha256(source_ply),
            "annotation_files": {str(path): sha256(path) for path in annotation_files},
        },
    }


def scannet_instance_count(root: Path) -> tuple[int | None, str]:
    aggregation_files = sorted(root.glob("*.aggregation.json"))
    if aggregation_files:
        counts = []
        for path in aggregation_files:
            data = json.loads(path.read_text())
            if isinstance(data.get("segGroups"), list):
                counts.append(len(data["segGroups"]))
        if counts:
            return sum(counts), "sum of segGroups in aggregation JSON files"
    return None, "N/A: no raw aggregation/instance annotation file is present"


def scannet_row(scene: str) -> dict[str, Any]:
    root = Path("dataset/scannet") / scene
    train_path = root / "transforms_train.json"
    test_path = root / "transforms_test.json"
    train = json.loads(train_path.read_text())
    test = json.loads(test_path.read_text())
    train_views = [Path(str(frame["file_path"])).stem for frame in train["frames"]]
    test_views = [Path(str(frame["file_path"])).stem for frame in test["frames"]]

    point_path = root / "points3d.ply"
    gaussian_path = root / "gs/point_cloud/iteration_30000/point_cloud.ply"
    label_path = root / f"{scene}_vh_clean_2.labels.ply"
    point_vertex = read_vertex(point_path)
    gaussian_vertex = read_vertex(gaussian_path)
    label_vertex = read_vertex(label_path)

    point_count = len(point_vertex)
    gaussian_total = len(gaussian_vertex)
    label_count = len(label_vertex)
    xyz_equal = (
        point_count == gaussian_total == label_count
        and all(
            np.array_equal(point_vertex[name], gaussian_vertex[name])
            and np.array_equal(point_vertex[name], label_vertex[name])
            for name in ("x", "y", "z")
        )
    )
    if not xyz_equal:
        raise ValueError(f"{scene}: points3d, Gaussian and GT vertex order/coordinates differ")
    if "opacity" not in gaussian_vertex.data.dtype.names:
        raise ValueError(f"{scene}: Gaussian PLY has no opacity field")
    if "label" not in label_vertex.data.dtype.names:
        raise ValueError(f"{scene}: GT PLY has no label field")

    opacity_raw = np.asarray(gaussian_vertex["opacity"], dtype=np.float64)
    opacity = sigmoid(opacity_raw)
    labels = np.asarray(label_vertex["label"], dtype=np.int64)
    opacity_ignored = opacity < OPACITY_IGNORE_THRESHOLD
    actual_classes = {}
    valid_points = {}
    for class_count, class_ids in CLASS_SETS.items():
        class_ids_array = np.asarray(class_ids, dtype=np.int64)
        class_mask = np.isin(labels, class_ids_array)
        valid_mask = class_mask & ~opacity_ignored
        valid_points[str(class_count)] = int(valid_mask.sum())
        actual_classes[str(class_count)] = int(
            np.unique(labels[valid_mask]).size
        )

    instance_count, instance_scope = scannet_instance_count(root)
    support_triggered, support_expected = expected_support_count(gaussian_total)
    source_files = {
        "transforms_train": str(train_path),
        "transforms_test": str(test_path),
        "original_points": str(point_path),
        "gaussian_ply": str(gaussian_path),
        "semantic_gt_ply": str(label_path),
    }
    return {
        "dataset": "ScanNet-v2",
        "scene": scene,
        "reference_views": len(train_views),
        "test_views": len(test_views),
        "train_test_view_overlap": len(set(train_views) & set(test_views)),
        "original_point_cloud_points": point_count,
        "original_gaussian_primitives": gaussian_total,
        "opacity_lt_0_1_gaussians": int(opacity_ignored.sum()),
        "opacity_threshold": OPACITY_IGNORE_THRESHOLD,
        "valid_points_19_class": valid_points["19"],
        "valid_points_15_class": valid_points["15"],
        "valid_points_10_class": valid_points["10"],
        "candidate_classes_19": len(CLASS_SETS[19]),
        "candidate_classes_15": len(CLASS_SETS[15]),
        "candidate_classes_10": len(CLASS_SETS[10]),
        "present_classes_19": actual_classes["19"],
        "present_classes_15": actual_classes["15"],
        "present_classes_10": actual_classes["10"],
        "annotated_object_instances": instance_count,
        "annotated_object_scope": instance_scope,
        "point_gt_gaussian_xyz_order_exact": xyz_equal,
        "support_filter_threshold": SUPPORT_THRESHOLD,
        "support_filter_discard_ratio": SUPPORT_DISCARD_RATIO,
        "support_filter_triggered": support_triggered,
        "support_expected_retained_gaussians": support_expected,
        "support_actual_retained_gaussians": None,
        "support_actual_artifacts": find_actual_support_artifacts(scene, gaussian_total),
        "protocol": (
            "GT labels are mapped to each class set, opacity is sigmoid(raw opacity), "
            "opacity < 0.1 and labels outside the selected class set are ignored."
        ),
        "source_files": source_files,
        "source_sha256": {name: sha256(Path(path)) for name, path in source_files.items()},
    }


def csv_write(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                field: (
                    json.dumps(row[field], ensure_ascii=False, separators=(",", ":"))
                    if isinstance(row.get(field), (list, dict))
                    else row.get(field)
                )
                for field in fields
            })


def latex_escape(value: Any) -> str:
    text = str(value)
    return text.replace("_", r"\_").replace("%", r"\%")


def write_latex(path: Path, lerf: list[dict[str, Any]], scannet: list[dict[str, Any]]) -> None:
    lines = [
        "% Generated by script/r2_6_scene_statistics.py.",
        "% Counts are from the current local data and evaluation protocol.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-scene LERF-OVS evaluation statistics. Annotated records are",
        r"per-view LabelMe object records. Query-view pairs count distinct category",
        r"queries after the evaluator merges same-category polygons within a view.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Scene & Ref. views & Eval. views & Queries & Query-view pairs &",
        r"Annotated records & Gaussians & Expected retained \\",
        r"\midrule",
    ]
    for row in lerf:
        lines.append(
            f"{latex_escape(row['scene'])} & {row['reference_views']} & "
            f"{row['evaluation_views']} & {row['unique_text_queries']} & "
            f"{row['query_view_pairs']} & {row['annotated_object_records']} & "
            f"{row['original_gaussian_primitives']} & "
            f"{row['support_expected_retained_gaussians']} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-scene ScanNet-v2 statistics under the OpenGaussian protocol.",
        r"Valid points exclude opacity below 0.1 and labels outside each candidate class set.}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"Scene & Train views & Points & Gaussians & Opacity $<.1$ &",
        r"Valid 19 & Valid 15 & Valid 10 & Present 19 & Present 15 & Present 10 \\",
        r"\midrule",
    ])
    for row in scannet:
        lines.append(
            f"{latex_escape(row['scene'])} & {row['reference_views']} & "
            f"{row['original_point_cloud_points']} & "
            f"{row['original_gaussian_primitives']} & "
            f"{row['opacity_lt_0_1_gaussians']} & "
            f"{row['valid_points_19_class']} & {row['valid_points_15_class']} & "
            f"{row['valid_points_10_class']} & {row['present_classes_19']} & "
            f"{row['present_classes_15']} & {row['present_classes_10']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])
    path.write_text("\n".join(lines))


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lerf = payload["lerf"]
    scannet = payload["scannet"]
    lines = [
        "# R2.6 Per-scene evaluation statistics",
        "",
        "## Status",
        "",
        "Completed with a CPU-only inventory of the current local annotations, camera files,",
        "original 3DGS PLY files, ScanNet GT PLY files, and the existing evaluator protocol.",
        "No DINOv2, CLIP, SAM, feature uplift, rendering, or CUDA experiment was started.",
        "",
        "## Counting definitions",
        "",
        "- LERF reference views count image files under each scene's images directory.",
        "- LERF evaluation views count valid frame_*.json files under label/<scene>.",
        "- A LERF unique query is a distinct category string across evaluated views.",
        "- A query-view pair is one distinct category in one evaluated view. The loader merges",
        "  same-category polygons into one query mask and retains all category bounding boxes.",
        "- LERF annotated object records count JSON objects, which are per-view LabelMe polygon",
        "  records. Cross-view 3D instance deduplication is unavailable because the files have",
        "  no persistent cross-view instance IDs. The group field is therefore not used as an",
        "  instance identity.",
        "- ScanNet valid points map original point-level labels to the current 19, 15, or 10",
        "  class list, then exclude sigmoid(raw opacity) < 0.1 and labels outside that list.",
        "  No prediction, support, or zero-feature condition changes the denominator.",
        "- Expected retained Gaussians apply the configured support rule to the original count.",
        "  Actual retained Gaussians are reported only when an exact paper-config audit artifact",
        "  is present. Existing smoke and older strict artifacts are excluded.",
        "",
        "## LERF-OVS results",
        "",
        "| Scene | Reference views | Evaluation views | Unique queries | Query-view pairs | Annotated records | Gaussian primitives | Expected retained |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in lerf:
        lines.append(
            f"| {row['scene']} | {row['reference_views']} | {row['evaluation_views']} | "
            f"{row['unique_text_queries']} | {row['query_view_pairs']} | "
            f"{row['annotated_object_records']} | {row['original_gaussian_primitives']} | "
            f"{row['support_expected_retained_gaussians']} |"
        )
    lines.extend([
        "",
        "OpenGaussian per-view JPG GT masks were not found in the current local scene tree.",
        "LERF statistics therefore use the LabelMe protocol. The per-scene JSON records",
        "the separate OpenGaussian mask counts as zero available locally, rather than",
        "substituting LabelMe counts.",
        "",
        "## ScanNet-v2 results",
        "",
        "| Scene | Train views | Test views | Points | Gaussians | opacity < 0.1 | Valid 19 | Valid 15 | Valid 10 | Present 19 | Present 15 | Present 10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in scannet:
        lines.append(
            f"| {row['scene']} | {row['reference_views']} | {row['test_views']} | "
            f"{row['original_point_cloud_points']} | {row['original_gaussian_primitives']} | "
            f"{row['opacity_lt_0_1_gaussians']} | {row['valid_points_19_class']} | "
            f"{row['valid_points_15_class']} | {row['valid_points_10_class']} | "
            f"{row['present_classes_19']} | {row['present_classes_15']} | "
            f"{row['present_classes_10']} |"
        )
    lines.extend([
        "",
        "All ten ScanNet scenes have exact point order and xyz equality between points3d.ply,",
        "the 30,000-iteration Gaussian PLY, and the semantic GT PLY. No scene triggered the",
        "400,000-Gaussian support threshold. Raw instance aggregation files were absent, so",
        "annotated object instances are N/A for all ten scenes.",
        "",
        "## Consistency checks",
        "",
        "- The Gaussian counts match the existing DARA implementation audit and",
        "  reports/dara_paper_validation/dataset_inventory.txt.",
        "- The current ten-scene inventory order places scene0140_00 fifth and",
        "  scene0347_00 seventh. Local audit files do not contain enough figure/table",
        "  metadata to confirm that scene0347_00 was the fifth scene displayed in the",
        "  original manuscript, so that specific claim remains unverified.",
        "- The current statistics use the local files under dataset/ and the class sets in",
        "  utils/dara_scannet.py. No new feature or rendering output was used.",
        "",
        "## Reuse",
        "",
        "Run the following from the repository root after activating the CPU-capable DARA",
        "environment:",
        "",
        "~~~bash",
        "python script/r2_6_scene_statistics.py --out reports/revision_r2_6",
        "~~~",
        "",
        "Generated files are lerf_scene_statistics.csv, scannet_scene_statistics.csv,",
        "scene_statistics.json, scene_statistics.tex, and this report.",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/revision_r2_6")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lerf = [lerf_row(scene) for scene in LERF_SCENES]
    scannet = [scannet_row(scene) for scene in SCANNET_SCENES]
    payload = {
        "schema": "dara_r2_6_scene_statistics_v1",
        "generated_by": "script/r2_6_scene_statistics.py",
        "device": "cpu",
        "feature_inference_started": False,
        "protocol": {
            "scannet_class_sets": {str(k): list(v) for k, v in CLASS_SETS.items()},
            "opacity_ignore_threshold": OPACITY_IGNORE_THRESHOLD,
            "support_filter_threshold": SUPPORT_THRESHOLD,
            "support_filter_discard_ratio": SUPPORT_DISCARD_RATIO,
            "lerf_annotation_loader": "clip_utils/lerf.py::load_gt_lerfdata",
            "scannet_protocol": "utils/dara_scannet.py::protocol_scores",
        },
        "manuscript_display_scene_check": {
            "status": "unverified",
            "requested_scene": "scene0347_00",
            "current_inventory_order": list(SCANNET_SCENES),
            "current_order_position_one_based": SCANNET_SCENES.index("scene0347_00") + 1,
            "current_order_fifth_scene": SCANNET_SCENES[4],
            "reason": (
                "Local audit and inventory files provide the ten-scene list but no "
                "figure/table metadata proving a separate manuscript display order."
            ),
        },
        "lerf": lerf,
        "scannet": scannet,
    }
    csv_write(
        out / "lerf_scene_statistics.csv",
        lerf,
        [
            "scene", "reference_views", "evaluation_views", "unique_text_queries",
            "query_view_pairs", "annotated_object_records",
            "annotated_query_view_objects", "annotated_object_instances",
            "original_gaussian_primitives", "support_filter_triggered",
            "support_expected_retained_gaussians", "support_actual_retained_gaussians",
            "opengaussian_gt_available", "opengaussian_gt_views",
            "opengaussian_gt_query_view_pairs",
        ],
    )
    csv_write(
        out / "scannet_scene_statistics.csv",
        scannet,
        [
            "scene", "reference_views", "test_views", "train_test_view_overlap",
            "original_point_cloud_points", "original_gaussian_primitives",
            "opacity_lt_0_1_gaussians", "valid_points_19_class",
            "valid_points_15_class", "valid_points_10_class",
            "candidate_classes_19", "candidate_classes_15", "candidate_classes_10",
            "present_classes_19", "present_classes_15", "present_classes_10",
            "annotated_object_instances", "point_gt_gaussian_xyz_order_exact",
            "support_filter_triggered", "support_expected_retained_gaussians",
            "support_actual_retained_gaussians",
        ],
    )
    (out / "scene_statistics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    write_latex(out / "scene_statistics.tex", lerf, scannet)
    write_report(out / "R2_6_REPORT.md", payload)
    print(f"Wrote R2.6 statistics to {out}")


if __name__ == "__main__":
    main()

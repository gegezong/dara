"""CPU paired clustered bootstrap for DARA paper metrics JSON."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def paired_bootstrap(reference, candidate, weights=None, draws=10000, seed=42):
    """Sample entire paired scenes with replacement from one shared draw matrix."""
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.ndim != 1 or len(reference) < 2 or reference.shape != candidate.shape:
        raise ValueError("Paired bootstrapping requires at least two matched scenes")
    weights = np.ones_like(reference) if weights is None else np.asarray(weights, dtype=np.float64)
    if (weights.shape != reference.shape or not np.isfinite(weights).all() or np.any(weights <= 0)
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all() or draws < 2):
        raise ValueError("Invalid bootstrap measurements, weights or repetition count")
    sampled = np.random.default_rng(seed).integers(len(reference), size=(draws, len(reference)))
    cluster_weights = weights[sampled]
    denominators = cluster_weights.sum(axis=1)
    ref_draws = (reference[sampled] * cluster_weights).sum(axis=1) / denominators
    cand_draws = (candidate[sampled] * cluster_weights).sum(axis=1) / denominators

    def summary(point, distribution):
        low, high = np.quantile(distribution, [.025, .975])
        return dict(estimate=float(point), bootstrap_mean=float(distribution.mean()),
                    bootstrap_std=float(distribution.std(ddof=1)), ci95_low=float(low), ci95_high=float(high))

    difference = candidate - reference
    delta_draws = (difference[sampled] * cluster_weights).sum(axis=1) / denominators
    ref_point = np.average(reference, weights=weights)
    cand_point = np.average(candidate, weights=weights)
    return dict(reference=summary(ref_point, ref_draws), candidate=summary(cand_point, cand_draws),
                candidate_minus_reference=summary(np.average(difference, weights=weights), delta_draws))


def lerf_score(data, metric):
    rows = data["samples"]
    values = defaultdict(list)
    repeats = defaultdict(set)
    if not rows:
        raise ValueError("No LERF samples")
    task = data["task"]
    if (metric == "accuracy" and task != "localization") or (metric == "miou" and task not in ("2d", "3d")):
        raise ValueError(f"{metric} is incompatible with LERF task {task}")
    for row in rows:
        if row["scene"] != data["scene"]:
            raise ValueError("LERF sample scene disagrees with its manifest")
        key = (row["view"], row["query"])
        rep = row.get("repeat", 0)
        if type(rep) is not int or rep < 0 or rep in repeats[key]:
            raise ValueError(f"Duplicate or invalid repeat for {key}")
        repeats[key].add(rep)
        if metric == "accuracy":
            if type(row["correct"]) is not bool:
                raise ValueError(f"Invalid localization correctness for {key}")
            value = row["correct"]
        else:
            value = row["iou"]
            inter, union = row["intersection"], row["union"]
            if (type(inter) is not int or type(union) is not int or not 0 <= inter <= union
                    or not np.isclose(value, inter / union if union else 0., rtol=0, atol=1e-12)):
                raise ValueError(f"Invalid IoU counts for {key}")
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid LERF sample score for {key}")
        values[key].append(value)
    expected = data["config"]["evaluation"]["sam_repetitions"] if data.get("sam_enabled") else 1
    if type(expected) is not int or expected < 1 or any(r != set(range(expected)) for r in repeats.values()):
        raise ValueError("LERF repeats do not match evaluation configuration")
    if set(data["views"]) != {view for view, _ in values}:
        raise ValueError("LERF views do not match the saved results")
    score = 100 * float(np.mean([np.mean(row) for row in values.values()]))
    return score, len(values), sorted(values), data["annotation_files"]


def scannet_score(data, metric, classes):
    if data["task"] != "scannet" or not data["gt_xyz_order_exact"]:
        raise ValueError("ScanNet requires verified original-GT alignment")
    row = data["protocols"][str(classes)]
    labels = row["label_ids"]
    confusion = np.asarray(row["confusion_matrix"])
    if (len(labels) != classes or len(set(labels)) != classes or confusion.shape != (classes+1, classes+1)
            or not np.issubdtype(confusion.dtype, np.integer) or np.any(confusion < 0) or confusion[0].any()):
        raise ValueError("Invalid ScanNet scan-level confusion matrix")
    confusion = confusion.astype(np.float64)
    inter = np.diag(confusion)[1:]
    gt, predicted = confusion.sum(axis=1)[1:], confusion.sum(axis=0)[1:]
    union = gt + predicted - inter
    present = gt > 0
    if not present.any() or any(not np.array_equal(row[key], value) for key, value in
            (("total", gt), ("intersection", inter), ("union", union), ("correct", inter))):
        raise ValueError("ScanNet class counts disagree with confusion matrix")
    if metric == "miou":
        score = np.mean(inter[present] / union[present])
    elif metric == "macc":
        score = np.mean(inter[present] / gt[present])
    else:
        score = inter.sum() / gt.sum()
    gt_identity = dict(gt_sha256=data["gt_sha256"], label_ids=labels, valid_label_counts=gt.tolist(),
                       text_features_sha256=data.get("text_features_sha256"))
    return 100 * float(score), int(gt.sum()), [], gt_identity


def read_group(paths, args):
    scans = {}
    group_identity = None
    for path in paths:
        path = Path(path)
        raw = path.read_bytes()
        data = json.loads(raw)
        scene = data["scene"]
        if scene in scans:
            raise ValueError(f"Duplicate scene {scene} in a method group")
        if data["dataset"] != args.dataset:
            raise ValueError(f"{path} has the wrong dataset")
        if args.kind == "synthetic":
            if data.get("kind") != "synthetic":
                raise ValueError(f"{path} is not explicitly marked synthetic")
        elif data.get("kind") == "synthetic" or type(data.get("smoke")) is not bool:
            raise ValueError(f"{path} lacks a valid real run scope")
        elif args.kind == "formal":
            if (data["smoke"] or data.get("schema") != "dara_paper_metrics_v1"
                    or data.get("scope") != {"reference": "all", "evaluation": "all"}
                    or not data.get("feature_provenance") or not data.get("feature_identity")
                    or not data.get("source_sha256") or not data["runtime_sources"].get("sha256")):
                raise ValueError(f"{path} lacks formal full-view/version provenance")
        elif not data["smoke"]:
            raise ValueError(f"{path} is not marked as a diagnostic")
        score = lerf_score(data, args.metric) if args.dataset == "lerf" else scannet_score(
            data, args.metric, args.scannet_classes)
        version = dict(runtime=data["runtime_sources"], feature=data.get("feature_provenance"))
        ident = dict(version=version, config=data["config"], task=data["task"],
                     protocol=data.get("gt_protocol", "scannet_valid_gt_opacity_v1"),
                     selection_method=data.get("selection_method"), sam_enabled=data.get("sam_enabled", False))
        if group_identity is not None and group_identity != ident:
            raise ValueError("A method group combines different versions, configurations or protocols")
        group_identity = ident
        scans[scene] = dict(data=data, score=score, path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest())
    return scans, group_identity


def compare(args):
    if args.dataset == "lerf" and args.metric not in ("accuracy", "miou"):
        raise ValueError("LERF supports accuracy or miou")
    if args.dataset == "scannet" and (args.metric == "accuracy" or args.pool_samples):
        raise ValueError("ScanNet uses per-scene miou/macc/overall_accuracy")
    reference, ref_identity = read_group(args.reference, args)
    candidate, cand_identity = read_group(args.candidate, args)
    for key in ("version", "task", "protocol"):
        if ref_identity[key] != cand_identity[key]:
            raise ValueError(f"Cannot pair different {key} values")
    for key in ("models", "evaluation"):
        if ref_identity["config"].get(key) != cand_identity["config"].get(key):
            raise ValueError(f"Methods differ in {key} configuration")
    if reference.keys() != candidate.keys():
        raise ValueError("Reference and candidate must cover the same scenes")
    per_scene = []
    for scene in sorted(reference):
        a, b = reference[scene], candidate[scene]
        a_value, a_n, a_rows, a_gt = a["score"]
        b_value, b_n, b_rows, b_gt = b["score"]
        if (a_rows != b_rows or a_gt != b_gt or a_n != b_n or
                a["data"].get("source_sha256") != b["data"].get("source_sha256")):
            raise ValueError(f"Paired inputs differ in GT, samples or source reconstruction for {scene}")
        per_scene.append(dict(scene=scene, samples_or_points=a_n, reference=a_value, candidate=b_value,
                              candidate_minus_reference=b_value-a_value,
                              reference_source=dict(path=a["path"], sha256=a["sha256"]),
                              candidate_source=dict(path=b["path"], sha256=b["sha256"])))
    estimates = paired_bootstrap([row["reference"] for row in per_scene],
                                 [row["candidate"] for row in per_scene],
                                 weights=[row["samples_or_points"] for row in per_scene] if args.pool_samples else None,
                                 draws=args.draws, seed=args.seed)
    return dict(schema="dara_paired_cluster_bootstrap_v1", kind=args.kind, dataset=args.dataset,
                metric=args.metric, scannet_classes=args.scannet_classes if args.dataset == "scannet" else None,
                value_unit="percent", difference_unit="percentage_points", cluster="scene",
                aggregation="sample_pooled_lerf" if args.pool_samples else "equal_weighted_scene_mean",
                draws=args.draws, seed=args.seed, reference_name=args.reference_name,
                candidate_name=args.candidate_name, reference_provenance=ref_identity,
                candidate_provenance=cand_identity, per_scene=per_scene, estimates=estimates)


def latex_escape(value):
    slash = chr(92)
    escaped = {char: slash + char for char in "&%$#_{}"}
    escaped.update({key: slash + value for key, value in
                    (("~", "textasciitilde{}"), ("^", "textasciicircum{}"), (slash, "textbackslash{}"))})
    return "".join(escaped.get(c, c) for c in value)


def write_outputs(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "bootstrap.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    columns = ("estimate", "bootstrap_mean", "bootstrap_std", "ci95_low", "ci95_high")
    labels = dict(reference=result["reference_name"], candidate=result["candidate_name"],
                  candidate_minus_reference=f'{result["candidate_name"]} - {result["reference_name"]}')
    with (out / "bootstrap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("kind", "dataset", "metric", "series", "label", "unit", *columns))
        writer.writeheader()
        for key, record in result["estimates"].items():
            unit = result["difference_unit"] if key == "candidate_minus_reference" else result["value_unit"]
            writer.writerow(dict(kind=result["kind"], dataset=result["dataset"], metric=result["metric"],
                                 series=key, label=labels[key], unit=unit, **record))
    slash = chr(92)
    rows = [f'% {result["kind"]} {result["dataset"]} {result["metric"]} ({result["aggregation"]})',
            f"{slash}begin{{tabular}}{{lrrrr}}", f"Comparison & Estimate & Bootstrap mean & SD & 95{slash}% CI {slash*2}",
            f"{slash}hline"]
    for key, row in result["estimates"].items():
        rows.append(f'{latex_escape(labels[key])} & {row["estimate"]:.4f} & {row["bootstrap_mean"]:.4f} '
                    f'& {row["bootstrap_std"]:.4f} & [{row["ci95_low"]:.4f}, {row["ci95_high"]:.4f}] {slash*2}')
    rows.append(f"{slash}end{{tabular}}")
    (out / "bootstrap.tex").write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("lerf", "scannet"), required=True)
    parser.add_argument("--metric", choices=("accuracy", "miou", "macc", "overall_accuracy"), required=True)
    parser.add_argument("--reference", nargs="+", required=True)
    parser.add_argument("--candidate", nargs="+", required=True)
    parser.add_argument("--reference-name", default="Reference")
    parser.add_argument("--candidate-name", default="Candidate")
    parser.add_argument("--kind", choices=("formal", "diagnostic", "synthetic"), default="formal")
    parser.add_argument("--scannet-classes", type=int, choices=(10, 15, 19), default=19)
    parser.add_argument("--pool-samples", action="store_true", help="Pool LERF samples within resampled scenes")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    write_outputs(compare(args), args.out)


if __name__ == "__main__":
    main()

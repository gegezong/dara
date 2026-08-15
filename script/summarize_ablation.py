#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


PATTERNS = {
    "localization_accuracy": re.compile(r"Localization accuracy:\s*([0-9.]+)"),
    "iou_uplifted": re.compile(r"IoU uplifted:\s*([0-9.]+)"),
    "iou_diffusion": re.compile(r"IoU diffusion(?: \(3D protocol\))?:\s*([0-9.]+)"),
    "macc_uplifted": re.compile(
        r"Segmentation mAcc uplifted \(Acc@0\.25\):\s*([0-9.]+)"
    ),
    "macc_diffusion": re.compile(
        r"Segmentation mAcc diffusion "
        r"(?:\(Acc@0\.25\)|\(3D protocol, Acc@0\.25\)):\s*([0-9.]+)"
    ),
}


def parse_log(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    out = {}
    for key, pat in PATTERNS.items():
        m = pat.search(text)
        out[key] = float(m.group(1)) if m else None
    return out


def fmt(v):
    return "" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ray", "core"], required=True)
    ap.add_argument("--result_dir", required=True)
    ap.add_argument("--baseline_log", required=True)
    ap.add_argument("--points", nargs="+", required=True)

    # Kept only so old ray/core shell scripts remain compatible.
    # It is deliberately ignored: parameter sensitivity should not
    # automatically declare a single "best" value from one scene/metric.
    ap.add_argument("--metric", default=None, help=argparse.SUPPRESS)

    args = ap.parse_args()

    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    baseline = parse_log(args.baseline_log)
    rows = []
    for point in args.points:
        log_path = result_dir / f"{args.kind}_{point}.log"
        if not log_path.exists():
            raise FileNotFoundError(log_path)
        row = parse_log(log_path)
        row["parameter"] = float(point)
        rows.append(row)

    # Prevent an old run_best_dual.sh from accidentally using stale auto-selected files.
    for stale_name in ("best_value.txt", "best_summary.txt"):
        stale = result_dir / stale_name
        if stale.exists():
            stale.unlink()

    columns = [
        "setting",
        "parameter",
        "localization_accuracy",
        "iou_uplifted",
        "macc_uplifted",
        "iou_diffusion",
        "macc_diffusion",
    ]

    with (result_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerow([
            "baseline",
            "",
            fmt(baseline["localization_accuracy"]),
            fmt(baseline["iou_uplifted"]),
            fmt(baseline["macc_uplifted"]),
            fmt(baseline["iou_diffusion"]),
            fmt(baseline["macc_diffusion"]),
        ])
        for r in rows:
            w.writerow([
                args.kind,
                fmt(r["parameter"]),
                fmt(r["localization_accuracy"]),
                fmt(r["iou_uplifted"]),
                fmt(r["macc_uplifted"]),
                fmt(r["iou_diffusion"]),
                fmt(r["macc_diffusion"]),
            ])

    with (result_dir / "results.md").open("w", encoding="utf-8") as f:
        f.write(
            "| Setting | Parameter | Localization Acc. | "
            "IoU Uplifted | mAcc Uplifted | IoU Diffusion | mAcc Diffusion |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        f.write(
            f"| Baseline | - | {fmt(baseline['localization_accuracy'])} | "
            f"{fmt(baseline['iou_uplifted'])} | {fmt(baseline['macc_uplifted'])} | "
            f"{fmt(baseline['iou_diffusion'])} | {fmt(baseline['macc_diffusion'])} |\n"
        )
        for r in rows:
            f.write(
                f"| {args.kind} | {fmt(r['parameter'])} | "
                f"{fmt(r['localization_accuracy'])} | {fmt(r['iou_uplifted'])} | "
                f"{fmt(r['macc_uplifted'])} | {fmt(r['iou_diffusion'])} | "
                f"{fmt(r['macc_diffusion'])} |\n"
            )

        f.write(
            "\nNo parameter is automatically selected. "
            "Choose the final setting from the multi-scene stability trend.\n"
        )

    xs = [r["parameter"] for r in rows]
    xlabel = "Ray threshold" if args.kind == "ray" else "Core coverage"

    # IoU curve
    plt.figure(figsize=(6.2, 4.2))
    if all(r["iou_uplifted"] is not None for r in rows):
        plt.plot(xs, [r["iou_uplifted"] for r in rows], marker="o", label="IoU uplifted")
    if all(r["iou_diffusion"] is not None for r in rows):
        plt.plot(xs, [r["iou_diffusion"] for r in rows], marker="o", label="IoU diffusion")
    plt.xlabel(xlabel)
    plt.ylabel("IoU (%)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(result_dir / "iou_curve.png", dpi=220)
    plt.close()

    # VALA-style segmentation mAcc = Acc@0.25 curve
    if any(r["macc_uplifted"] is not None or r["macc_diffusion"] is not None for r in rows):
        plt.figure(figsize=(6.2, 4.2))
        if all(r["macc_uplifted"] is not None for r in rows):
            plt.plot(
                xs,
                [r["macc_uplifted"] for r in rows],
                marker="o",
                label="mAcc uplifted",
            )
        if all(r["macc_diffusion"] is not None for r in rows):
            plt.plot(
                xs,
                [r["macc_diffusion"] for r in rows],
                marker="o",
                label="mAcc diffusion",
            )
        plt.xlabel(xlabel)
        plt.ylabel("mAcc / Acc@0.25 (%)")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(result_dir / "macc_curve.png", dpi=220)
        plt.close()

    # Localization curve
    plt.figure(figsize=(6.2, 4.2))
    plt.plot(xs, [r["localization_accuracy"] for r in rows], marker="o")
    plt.xlabel(xlabel)
    plt.ylabel("Localization Accuracy (%)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(result_dir / "localization_curve.png", dpi=220)
    plt.close()

    if args.metric is not None:
        print("[INFO] --metric is ignored; no automatic best parameter is selected.")

    print(f"[DONE] {result_dir / 'results.csv'}")
    print(f"[DONE] {result_dir / 'results.md'}")
    print(f"[DONE] {result_dir / 'iou_curve.png'}")
    if (result_dir / "macc_curve.png").exists():
        print(f"[DONE] {result_dir / 'macc_curve.png'}")
    print(f"[DONE] {result_dir / 'localization_curve.png'}")


if __name__ == "__main__":
    main()

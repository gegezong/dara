#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def row_l2_normalize(x, eps=1e-12):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps), norms[:, 0]


def main():
    ap = argparse.ArgumentParser(
        description="Compare baseline and DARA Gaussian feature arrays."
    )
    ap.add_argument("--baseline", required=True, help="Path to baseline features.npy")
    ap.add_argument("--candidate", required=True, help="Path to DARA features.npy")
    ap.add_argument("--output", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    base = np.load(args.baseline)
    cand = np.load(args.candidate)

    if base.shape != cand.shape:
        raise ValueError(
            f"Feature shapes differ: baseline={base.shape}, candidate={cand.shape}"
        )
    if base.ndim != 2:
        raise ValueError(f"Expected [N,D] features, got shape {base.shape}")

    base = base.astype(np.float64, copy=False)
    cand = cand.astype(np.float64, copy=False)

    base_n, base_norm = row_l2_normalize(base)
    cand_n, cand_norm = row_l2_normalize(cand)

    valid = (base_norm > 1e-12) & (cand_norm > 1e-12)
    n_total = base.shape[0]
    n_valid = int(valid.sum())

    if n_valid == 0:
        raise RuntimeError("No Gaussian has non-zero features in both arrays.")

    cos = np.sum(base_n[valid] * cand_n[valid], axis=1)
    cos = np.clip(cos, -1.0, 1.0)

    raw_l2 = np.linalg.norm(base[valid] - cand[valid], axis=1)

    stats = {
        "baseline": str(Path(args.baseline)),
        "candidate": str(Path(args.candidate)),
        "shape": list(base.shape),
        "gaussians_total": int(n_total),
        "gaussians_compared": n_valid,
        "gaussians_compared_percent": 100.0 * n_valid / n_total,
        "cosine_mean": float(cos.mean()),
        "cosine_median": float(np.median(cos)),
        "cosine_p05": float(np.percentile(cos, 5)),
        "cosine_p10": float(np.percentile(cos, 10)),
        "cosine_min": float(cos.min()),
        "mean_cosine_distance_1_minus_cos": float((1.0 - cos).mean()),
        "percent_cos_lt_0_999": float(100.0 * (cos < 0.999).mean()),
        "percent_cos_lt_0_99": float(100.0 * (cos < 0.99).mean()),
        "percent_cos_lt_0_95": float(100.0 * (cos < 0.95).mean()),
        "raw_l2_mean": float(raw_l2.mean()),
        "raw_l2_median": float(np.median(raw_l2)),
    }

    print("=== Feature comparison ===")
    print(f"Shape: {base.shape}")
    print(
        f"Compared Gaussians: {n_valid}/{n_total} "
        f"({stats['gaussians_compared_percent']:.3f}%)"
    )
    print(f"Cosine mean   : {stats['cosine_mean']:.6f}")
    print(f"Cosine median : {stats['cosine_median']:.6f}")
    print(f"Cosine p05    : {stats['cosine_p05']:.6f}")
    print(f"Cosine p10    : {stats['cosine_p10']:.6f}")
    print(f"Mean (1-cos)  : {stats['mean_cosine_distance_1_minus_cos']:.6f}")
    print(f"cos < 0.999   : {stats['percent_cos_lt_0_999']:.3f}%")
    print(f"cos < 0.99    : {stats['percent_cos_lt_0_99']:.3f}%")
    print(f"cos < 0.95    : {stats['percent_cos_lt_0_95']:.3f}%")
    print(f"Raw L2 mean   : {stats['raw_l2_mean']:.6f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"Saved JSON: {out}")


if __name__ == "__main__":
    main()

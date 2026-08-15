#!/bin/bash
set -euo pipefail

SCENE=${1:-ramen}
CONFIG=${2:-lerf_eval}

if [ "${SCENE}" = "all" ]; then
  for S in ramen teatime figurines waldo_kitchen; do
    bash "$0" "${S}" "${CONFIG}"
  done
  exit 0
fi

case "${SCENE}" in
  ramen|teatime|figurines|waldo_kitchen) ;;
  *)
    echo "Use: ramen | teatime | figurines | waldo_kitchen | all"
    exit 1
    ;;
esac

read -r -a RAYS <<< "${RAY_VALUES:-0 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40}"
read -r -a CORES <<< "${CORE_VALUES:-0.20 0.30 0.40 0.50 0.60 0.80 1.00}"

OUT="logs/ablation/${SCENE}/dual_grid"
mkdir -p "${OUT}"

echo "[DARA ORACLE GRID] scene=${SCENE}"
echo "Ray : ${RAYS[*]}"
echo "Core: ${CORES[*]}"

if [ ! -f "logs/lerf/${SCENE}/clip/baseline/features.npy" ] || \
   [ ! -f "logs/lerf/${SCENE}/dinov2/baseline/features.npy" ]; then
  bash script/lerf_uplift.sh "${SCENE}" baseline
fi

bash script/lerf_eval.sh "${SCENE}" "${CONFIG}" baseline \
  2>&1 | tee "${OUT}/baseline.log"

for T in "${RAYS[@]}"; do
  for K in "${CORES[@]}"; do
    T_TAG=$(awk -v x="${T}" 'BEGIN { printf "%03d", int(x*100+0.5) }')
    K_TAG=$(awk -v x="${K}" 'BEGIN { printf "%03d", int(x*100+0.5) }')
    EXP="dual_t${T_TAG}_k${K_TAG}"
    LOG="${OUT}/${EXP}.log"

    echo
    echo "===== ${SCENE}: tau_r=${T}, kappa=${K} ====="

    if [ -f "logs/lerf/${SCENE}/clip/${EXP}/features.npy" ] && \
       [ -f "logs/lerf/${SCENE}/dinov2/${EXP}/features.npy" ]; then
      echo "[SKIP UPLIFT] Existing features: ${EXP}"
    else
      bash script/lerf_uplift.sh "${SCENE}" dual "${T}" "${K}"
    fi

    bash script/lerf_eval.sh "${SCENE}" "${CONFIG}" dual "${T}" "${K}" \
      2>&1 | tee "${LOG}"
  done
done

python - "${OUT}" "${SCENE}" "${RAYS[*]}" "${CORES[*]}" <<'PY'
import csv, re, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
scene = sys.argv[2]
rays = [float(x) for x in sys.argv[3].split()]
cores = [float(x) for x in sys.argv[4].split()]

PATS = {
    "loc": re.compile(r"Localization accuracy:\s*([0-9.]+)"),
    "iou_up": re.compile(r"IoU uplifted:\s*([0-9.]+)"),
    "macc_up": re.compile(r"Segmentation mAcc uplifted \(Acc@0\.25\):\s*([0-9.]+)"),
    "iou_diff": re.compile(r"IoU diffusion(?: \(3D protocol\))?:\s*([0-9.]+)"),
    "macc_diff": re.compile(
        r"Segmentation mAcc diffusion(?: \(3D protocol, Acc@0\.25\)| \(Acc@0\.25\))?:\s*([0-9.]+)"
    ),
}

def parse(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    d = {}
    for k, p in PATS.items():
        m = p.search(text)
        d[k] = float(m.group(1)) if m else None
    return d

def tag(x):
    return f"{int(x*100+0.5):03d}"

def fmt(x):
    return "" if x is None else f"{x:.3f}"

baseline = parse(out / "baseline.log")
rows = []
for t in rays:
    for k in cores:
        exp = f"dual_t{tag(t)}_k{tag(k)}"
        log = out / f"{exp}.log"
        d = parse(log)
        if d["iou_up"] is None or d["macc_up"] is None:
            raise RuntimeError(f"Cannot parse IoU/mAcc uplifted from {log}")
        d.update(ray=t, core=k, exp=exp)
        rows.append(d)

# Oracle selection:
# 1) max direct IoU
# 2) keep settings within 0.2 IoU point of max
# 3) max direct mAcc
# 4) conservative tie-break: smaller ray, larger core
best_iou = max(r["iou_up"] for r in rows)
band = [r for r in rows if r["iou_up"] >= best_iou - 0.2 - 1e-12]
best_macc = max(r["macc_up"] for r in band)
band = [r for r in band if abs(r["macc_up"] - best_macc) < 1e-12]
oracle = sorted(band, key=lambda r: (r["ray"], -r["core"]))[0]

pure_iou = max(rows, key=lambda r: (r["iou_up"], r["macc_up"], -r["ray"], r["core"]))
diff_rows = [r for r in rows if r["iou_diff"] is not None]
pure_diff = max(diff_rows, key=lambda r: (r["iou_diff"], r["macc_diff"] or -1)) if diff_rows else None

csv_path = out / "dual_grid_results.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["scene","ray_threshold","core_coverage","localization_accuracy",
                "iou_uplifted","macc_uplifted","iou_diffusion","macc_diffusion","experiment"])
    for r in rows:
        w.writerow([scene, f"{r['ray']:.3f}", f"{r['core']:.3f}", fmt(r["loc"]),
                    fmt(r["iou_up"]), fmt(r["macc_up"]), fmt(r["iou_diff"]),
                    fmt(r["macc_diff"]), r["exp"]])

md_path = out / "dual_grid_results.md"
with md_path.open("w", encoding="utf-8") as f:
    f.write(f"# DARA Dual Oracle Grid — {scene}\n\n")
    f.write("| Ray | Core | Loc. Acc. | IoU Uplifted | mAcc Uplifted | IoU Diffusion | mAcc Diffusion |\n")
    f.write("|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in rows:
        f.write(f"| {r['ray']:.3f} | {r['core']:.3f} | {fmt(r['loc'])} | {fmt(r['iou_up'])} | "
                f"{fmt(r['macc_up'])} | {fmt(r['iou_diff'])} | {fmt(r['macc_diff'])} |\n")

    f.write("\n## Scene-wise oracle (diagnostic only)\n")
    f.write(f"- tau_r = **{oracle['ray']:.3f}**\n")
    f.write(f"- kappa = **{oracle['core']:.3f}**\n")
    f.write(f"- IoU uplifted = **{oracle['iou_up']:.3f}**\n")
    f.write(f"- mAcc uplifted = **{oracle['macc_up']:.3f}**\n")
    f.write("- Rule: within 0.2 of best direct IoU, then max direct mAcc, then conservative tie-break.\n")

    f.write("\n## Pure diagnostic maxima\n")
    f.write(f"- Max direct IoU: tau_r={pure_iou['ray']:.3f}, kappa={pure_iou['core']:.3f}, "
            f"IoU={pure_iou['iou_up']:.3f}, mAcc={pure_iou['macc_up']:.3f}\n")
    if pure_diff:
        f.write(f"- Max diffusion IoU: tau_r={pure_diff['ray']:.3f}, kappa={pure_diff['core']:.3f}, "
                f"IoU={pure_diff['iou_diff']:.3f}, mAcc={fmt(pure_diff['macc_diff'])}\n")

(out / "oracle_params.txt").write_text(
    f"scene={scene}\n"
    f"ray_threshold={oracle['ray']:.3f}\n"
    f"core_coverage={oracle['core']:.3f}\n"
    f"iou_uplifted={oracle['iou_up']:.3f}\n"
    f"macc_uplifted={oracle['macc_up']:.3f}\n",
    encoding="utf-8"
)

for metric, title, filename in [
    ("loc", "Localization Accuracy", "heatmap_localization.png"),
    ("iou_up", "IoU Uplifted", "heatmap_iou_uplifted.png"),
    ("macc_up", "mAcc Uplifted (Acc@0.25)", "heatmap_macc_uplifted.png"),
    ("iou_diff", "IoU Diffusion", "heatmap_iou_diffusion.png"),
    ("macc_diff", "mAcc Diffusion (Acc@0.25)", "heatmap_macc_diffusion.png"),
]:
    mat = np.full((len(rays), len(cores)), np.nan)
    for r in rows:
        i = rays.index(r["ray"])
        j = cores.index(r["core"])
        if r[metric] is not None:
            mat[i, j] = r[metric]
    if np.all(np.isnan(mat)):
        continue
    plt.figure(figsize=(7,5))
    im = plt.imshow(mat, aspect="auto")
    plt.colorbar(im, label=title)
    plt.xticks(range(len(cores)), [f"{x:.2f}" for x in cores])
    plt.yticks(range(len(rays)), [f"{x:.2f}" for x in rays])
    plt.xlabel("Core coverage kappa")
    plt.ylabel("Ray threshold tau_r")
    plt.title(f"{scene}: {title}")
    for i in range(len(rays)):
        for j in range(len(cores)):
            if not np.isnan(mat[i,j]):
                plt.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out / filename, dpi=220)
    plt.close()

# Line plots: x = Ray threshold, one curve per Core coverage.
# A baseline horizontal line is added when the corresponding baseline metric exists.
line_specs = [
    ("loc", "Localization Accuracy", "line_localization.png"),
    ("iou_up", "IoU Uplifted", "line_iou_uplifted.png"),
    ("macc_up", "mAcc Uplifted (Acc@0.25)", "line_macc_uplifted.png"),
    ("iou_diff", "IoU Diffusion", "line_iou_diffusion.png"),
    ("macc_diff", "mAcc Diffusion (Acc@0.25)", "line_macc_diffusion.png"),
]

for metric, title, filename in line_specs:
    if all(r[metric] is None for r in rows):
        continue

    plt.figure(figsize=(7.2, 5.2))

    for k in cores:
        ys = []
        xs = []
        for t in rays:
            match = next(r for r in rows if r["ray"] == t and r["core"] == k)
            if match[metric] is not None:
                xs.append(t)
                ys.append(match[metric])
        if xs:
            plt.plot(xs, ys, marker="o", label=f"kappa={k:.2f}")

    if baseline.get(metric) is not None:
        plt.axhline(
            baseline[metric],
            linestyle="--",
            linewidth=1.5,
            label=f"Baseline={baseline[metric]:.3f}",
        )

    plt.xlabel("Ray threshold tau_r")
    plt.ylabel(title)
    plt.title(f"{scene}: {title}")
    plt.xticks(rays, [f"{x:.2f}" for x in rays])
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / filename, dpi=220)
    plt.close()

print("\n================ ORACLE ================")
print(f"scene={scene}")
print(f"tau_r={oracle['ray']:.3f}")
print(f"kappa={oracle['core']:.3f}")
print(f"IoU uplifted={oracle['iou_up']:.3f}")
print(f"mAcc uplifted={oracle['macc_up']:.3f}")
print("========================================")
print(f"Saved: {csv_path}")
print(f"Saved: {md_path}")
print(f"Saved: {out / 'oracle_params.txt'}")
PY

echo "[DONE] ${SCENE}"
echo "[RESULT] ${OUT}/oracle_params.txt"

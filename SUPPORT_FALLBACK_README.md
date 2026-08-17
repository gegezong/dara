# DARA Support-Preserving Fallback (strict 2-pass)

This patch implements the agreed lightweight safeguards without adding a third Gaussian-association traversal.

## Final logic

### Ray fallback
- Main relative threshold: the runtime `ray_threshold` (new default `0.30`).
- `K_min = 5`.
- `tau_floor = 0.05`.
- Pass 1 keeps only the top-5 marginal contributions `c_i = T_i * alpha_i` in registers.
- If the 5th-largest contribution is below `ray_threshold * c_max`, fewer than five contributors survive the main gate, so this pixel ray uses `0.05` in Pass 2.
- Otherwise the main threshold is unchanged.
- No full sorting and no contributor list are stored.
- If the main threshold is already `<= 0.05`, fallback never makes it stricter.

### Core fallback
- Main core coverage: the runtime `core_coverage` (new default `0.40`).
- `N_min = 6`.
- Pass 1 counts effective pixels satisfying the normal Core condition for every Gaussian in the current view.
- If a Gaussian-view pair has fewer than 6 effective Core pixels, Core gating is disabled only for that Gaussian-view pair in Pass 2.
- Ray gating, alpha, transmittance, early termination, and the final `T * alpha` semantic weight are not changed by the fallback.

## Why it is still 2-pass

When Ray or Core is enabled:
1. Analysis pass: Ray top-5/cutoff + Core support count.
2. Accumulation pass: original semantic accumulation with the final Ray cutoff and per-Gaussian Core ON/OFF decision.

The two passes are two CUDA kernel launches over the same pixel-Gaussian associations. The kernel boundary provides the grid-wide synchronization needed by the per-Gaussian Core counts. There is no third traversal.

When both gates are disabled (`baseline`), the analysis kernel is skipped and the original single accumulation pass is used.

## Output isolation

To avoid accidentally reusing old fixed-gate features, new non-baseline runs use `_sp` suffixes:
- `ray_t030_sp`
- `core_k040_sp`
- `dual_t030_k040_sp`

Baseline remains `baseline`.

## Apply patch

From the DARA repository root:

```bash
tar -xzf DARA_support_fallback_2pass_patch.tar.gz -C .
```

## Recompile CUDA extension

```bash
cd gaussiansplatting/submodules/diff-gaussian-rasterization
rm -rf build
rm -f diff_gaussian_rasterization/_C*.so
PIP_NO_CACHE_DIR=1 python -m pip install -e . --no-build-isolation --no-deps
```

Verify which extension is loaded:

```bash
python - <<'PY'
import diff_gaussian_rasterization as d
from diff_gaussian_rasterization import _C
print("python package:", d.__file__)
print("CUDA extension:", _C.__file__)
print("import OK")
PY
```

Return to DARA root:

```bash
cd /remote-home/yxy/DARA
```

## Recommended first tests

```bash
# Ray safeguard only
bash script/lerf_uplift.sh figurines ray 0.30 0.40
bash script/lerf_eval.sh figurines lerf_eval ray 0.30 0.40

# Core safeguard only
bash script/lerf_uplift.sh figurines core 0.30 0.40
bash script/lerf_eval.sh figurines lerf_eval core 0.30 0.40

# Dual safeguard
bash script/lerf_uplift.sh figurines dual 0.30 0.40
bash script/lerf_eval.sh figurines lerf_eval dual 0.30 0.40
```

The fourth argument is ignored by Ray-only and the third argument is ignored by Core-only at the gate level; they are kept to preserve the existing shell interface.

## Validation performed here

- Python syntax checks passed.
- Shell `bash -n` checks passed.
- Static source checks confirm exactly two association traversal loops in `apply_weights.cu`.
- CUDA compilation could not be executed in the artifact environment because it has no CUDA toolkit / `nvcc`; compile on the `dara_env` server using the command above.

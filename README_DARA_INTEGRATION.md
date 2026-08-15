# DARA Gate integration for LUDVIG

This package adds **Ray Gate** and **Projection-Core Gate** to LUDVIG's direct 2D-to-3D feature uplifting path.

## 1. Supported modes

The same code supports all ablation settings:

| Mode | Ray Gate | Core Gate |
|---|---:|---:|
| `baseline` | OFF | OFF |
| `ray` | ON | OFF |
| `core` | OFF | ON |
| `dual` | ON | ON |

If no DARA configuration is provided, the default is **dual-axis**:

- `ray_threshold = 0.10`
- `core_coverage = 0.80`

These are initial/default experimental values, not final tuned values.

## 2. Recommended YAML block

Add the following block to the YAML used by `ludvig_uplift.py`:

```yaml
dara:
  ray_gate: true
  core_gate: true
  ray_threshold: 0.10
  core_coverage: 0.80
```

The YAML is the reproducible experiment record. Command-line parameters can override it for quick ablations.

## 3. Command-line usage

Keep your original LUDVIG command unchanged and append one of the following options.

```bash
# DARA dual-axis (default)
python ludvig_uplift.py \
  --gs_source <GS_SOURCE> \
  --colmap_dir <COLMAP_DIR> \
  --config <CONFIG_YAML> \
  --dara_mode dual

# Original direct uplift / baseline
python ludvig_uplift.py \
  --gs_source <GS_SOURCE> \
  --colmap_dir <COLMAP_DIR> \
  --config <CONFIG_YAML> \
  --dara_mode baseline

# Ray Gate only
python ludvig_uplift.py \
  --gs_source <GS_SOURCE> \
  --colmap_dir <COLMAP_DIR> \
  --config <CONFIG_YAML> \
  --dara_mode ray

# Core Gate only
python ludvig_uplift.py \
  --gs_source <GS_SOURCE> \
  --colmap_dir <COLMAP_DIR> \
  --config <CONFIG_YAML> \
  --dara_mode core
```

Thresholds can be overridden without editing YAML:

```bash
--ray_threshold 0.05
--core_coverage 0.70
```

Precedence is:

1. code defaults (`dual`, `0.10`, `0.80`)
2. YAML `dara:` values
3. command-line overrides (highest priority)

## 4. What the CUDA implementation does

### Ray Gate

For each pixel ray, a first rasterization traversal computes

```text
c_i = alpha_i * T_i
c_max = max_i c_i
```

The second traversal keeps the semantic association only if

```text
c_i >= ray_threshold * c_max
```

The first pass uses the original rendering contribution only; Core Gate is deliberately not applied when computing `c_max`.

### Projection-Core Gate

For a Gaussian-pixel interaction, the rasterizer already has

```text
power = -0.5 * MahalanobisDistance^2
rho = exp(power)
```

The interaction is kept only if

```text
rho >= 1 - core_coverage
```

Thus `core_coverage=0.80` corresponds to density threshold `rho >= 0.20`.

### Dual-axis

The feature is accumulated only if both enabled gates pass. The original continuous rendering contribution `alpha*T` is still used as the aggregation weight.

**Important:** rejected semantic associations still update transmittance `T`. DARA changes semantic accumulation only; it does not modify the original visibility/occlusion computation.

## 5. Files that must be copied

Copy this package into the root of your existing LUDVIG repository while preserving paths.

A twelfth file, `cuda_rasterizer/rasterizer.h`, is included because the additional DARA arguments must be declared in the `CudaRasterizer::Rasterizer::apply_weights` interface. It was not part of the original 11-file request but is technically necessary for a clean parameter chain.

## 6. Rebuild the CUDA extension

After copying the files, rebuild the local rasterizer extension in the same conda environment in which LUDVIG already works:

```bash
cd gaussiansplatting/submodules/diff-gaussian-rasterization
rm -rf build
pip install . --no-build-isolation --force-reinstall
cd ../../../
```

If your original reproduction used a different installation command, use the same command you previously used, but make sure the extension is actually rebuilt after editing `.cu/.h` files.

## 7. First four tests to run

Do **not** immediately run all LERF scenes. Use one scene/query first.

### Test A — baseline compatibility

```bash
--dara_mode baseline
```

The result should match your successfully reproduced direct-uplift baseline (allowing only tiny floating-point differences).

### Test B — Ray identity limit

```bash
--dara_mode ray --ray_threshold 0.0
```

This should be numerically very close to the baseline because every valid interaction passes the relative threshold.

### Test C — Core identity limit

```bash
--dara_mode core --core_coverage 1.0
```

This should also be numerically very close to the baseline because the density threshold becomes zero.

### Test D — default DARA

```bash
--dara_mode dual --ray_threshold 0.10 --core_coverage 0.80
```

The log should report:

```text
[DARA] mode=dual | ray_gate=True ... | core_gate=True ...
```

and after uplifting it prints the number of Gaussians with non-zero semantic support.

## 8. Very important when doing ablations

If the YAML `feature` entry is a string pointing to an already saved `.npy` feature file, `ludvig_uplift.py` directly loads that file and returns without running the rasterizer. In that case changing DARA mode has no effect.

Therefore, for Ray/Core/Dual ablations you must **re-run the uplifting stage** and must not reuse a `features.npy` generated by a different gate mode.

Use different output tags/log directories for each experiment, e.g.:

```text
baseline
ray_t010
core_k080
dual_t010_k080
```

## 9. Static checks already performed

The delivered Python files pass `python -m py_compile`, and the modified C++/CUDA call chain was checked for matching argument order and balanced braces/parentheses.

This environment has no CUDA compiler/GPU, so the extension cannot be runtime-compiled here. The first real validation step on your machine is therefore the rebuild in Section 6, followed by Test A.

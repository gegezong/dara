# DARA examples

These are the four maintained user-facing workflows. They are thin wrappers
around the project entrypoints, so the implementation remains in one place.

## 1. Open-vocabulary localization

Localization evaluates text queries against an existing paper bundle. The
bundle must already have been created with `script/dara_paper.py prepare`.

```bash
python script/dara_paper.py prepare --dataset lerf --scene ramen \
  --out logs/dara_paper/ramen/bundle
examples/01_localization.sh \
  logs/dara_paper/ramen/bundle logs/dara_paper/ramen/localization
```

The output contains `metrics.json` with the per-query localization records.

## 2. Target segmentation

This example extracts the text-selected Gaussian subset and its complement.
It saves `target_indices.npy`, `target_mask.npy`, `target.ply`,
`background.ply`, and optional rendered masks under `logs/`.

```bash
examples/02_segmentation.sh figurines "elephant toy"
```

Use `--force-segment` to recompute an existing target. Use `--threshold otsu`,
`--threshold li`, or a numeric threshold to control the relevance cut.

The benchmark 2D segmentation path is separate and remains available as
`python script/dara_paper.py evaluate --task 2d ...`.

## 3. Object removal

Removal reuses the target segmentation and writes a new PLY with the selected
Gaussian vertices omitted. It does not inpaint an image or modify the source
PLY.

```bash
examples/03_removal.sh figurines "rubber duck"
```

The edited PLY is written below the target result directory in `edits/`.

## 4. Object recoloring

Recoloring reuses the same target indices and changes the selected Gaussians'
SH DC color coefficients. By default, higher-order SH coefficients are
zeroed for a view-independent solid color. Add `--preserve-sh` when the
directional appearance should be retained.

```bash
examples/04_recolor.sh figurines "toy elephant" red
```

For a texture-preserving four-color comparison, use the dedicated maintained
entrypoint instead:

```bash
python applications/dara/dara_palette_texture.py figurines "toy elephant" \
  --mode tint --strength 0.90
```

## Historical entrypoints

The root-level `demo.py` and `demo_removal.py` are legacy LUDVIG-compatible
scripts. They hard-code old scenes and old configuration files. They remain
for reproducibility of the historical setup, but they are not the maintained
examples and should not be used for new runs.

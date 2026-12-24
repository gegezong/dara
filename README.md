# DARA: Dual-Axis Rendering-Aware Feature Aggregation for Open-Vocabulary Scene Understanding in 3D Gaussian Splatting

DARA attaches open-vocabulary features to a reconstructed 3D Gaussian Splatting scene without training an additional scene model. It supports text-driven localization, 2D segmentation, 3D object selection, semantic segmentation, and scene editing.

**DARA-Gate** filters pixel-to-Gaussian associations using relative rendering contribution and projection-core coverage. A DINOv2-guided spatial graph propagates the aggregated CLIP features before text queries. **QSG-Cut** then uses query-dependent edge weights to select 3D objects. The propagated features, graph, and original Gaussian IDs are saved as a reusable scene bundle.

![DARA overview showing multiview inputs, dual-axis feature aggregation, query-conditioned graph cut, and scene outputs](pictures/Overview.png)

## Table of contents

1. [Setup](#setup)
2. [Project structure](#project-structure)
3. [Demo](#demo)
   - [From images to a reusable scene bundle](#from-images-to-a-reusable-scene-bundle)
   - [Open-vocabulary localization](#open-vocabulary-localization)
   - [Object selection and editing](#object-selection-and-editing)
4. [Reproducing results](#reproducing-results)
   - [LERF-OVS](#lerf-ovs)
   - [ScanNet-v2](#scannet-v2)
   - [CPU analyses](#cpu-analyses)
5. [Citation and acknowledgments](#citation-and-acknowledgments)
6. [License](#license)

## Setup

The paper environment uses Python 3.11 on Linux x86-64. Conda reads the pinned Python dependencies from [requirements.txt](requirements.txt), including PyTorch 2.5.1 with CUDA 11.8.

```bash
git clone https://github.com/gegezong/dara.git
cd dara
conda env create -f environment.yml
conda activate dara_env
cp -n .env.example .env
source script/activate_dara.sh
python -m pip check
```

Build the in-tree CUDA extensions before GPU preparation or rendering. The rasterizer build defaults to compute capability 8.9. Set `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` in your local `.env` or export them after loading it.

```bash
python -m pip install --no-build-isolation ./gaussiansplatting/submodules/simple-knn
bash script/build_dara_strict.sh
```

See the [migration guide](docs/SERVER_MIGRATION.md) for the reference environment, CPU checks, and data layout.

Place the pretrained models at the paths declared in [the paper configuration](configs/dara_paper.yaml).

| Component | Model | Checkpoint |
| --- | --- | --- |
| Visual features | DINOv2 ViT-g/14 with four registers | `checkpoints/dinov2_vitg14_reg4_pretrain.pth` |
| Open-vocabulary features | OpenCLIP ViT-B/16 | `checkpoints/CLIP-ViT-B-16/open_clip_model.safetensors` |
| Optional 2D mask refinement | SAM ViT-H | `checkpoints/sam_vit_h_4b8939.pth` |

## Project structure

| Path | Contents |
| --- | --- |
| [`script/dara_paper.py`](script/dara_paper.py) | Scene preparation, benchmark evaluation, text-guided selection, and removal render export |
| [`configs/dara_paper.yaml`](configs/dara_paper.yaml) | Model paths and paper experiment settings |
| [`diffusion/`](diffusion/) | Spatial graph construction, feature propagation, and graph-cut solvers |
| [`applications/dara/`](applications/dara/) | Gaussian selection and scene editing utilities |
| [`pictures/`](pictures/) | DARA overview and qualitative figures |
| [`reports/`](reports/) | Verification records and diagnostic outputs |

## Demo

### From images to a reusable scene bundle

Use a reconstructed LERF-OVS scene. This example prepares `ramen` using the data layout described in [LERF-OVS](#lerf-ovs).

```bash
run=logs/dara_paper/ramen
python script/dara_paper.py prepare --dataset lerf --scene ramen --out "$run/bundle"
```

The bundle stores per-Gaussian DINOv2 and CLIP features, observation support, the spatial base graph, and the original Gaussian ID mapping. Its manifest records the effective settings, input fingerprints, and preparation timings. Reuse the same bundle for the tasks below.

### Open-vocabulary localization

```bash
python script/dara_paper.py evaluate --task localization \
  --bundle logs/dara_paper/ramen/bundle --out logs/dara_paper/ramen/localization
```

![Qualitative localization examples for sheep, green apple, chopsticks, and knife](pictures/Localization.png)

### Object selection and editing

Export the original Gaussian IDs for a text query. The editing utility uses those IDs to write edited PLYs.

```bash
run=logs/dara_paper/ramen
python script/dara_paper.py select --query bowl --selection-method qsg_cut \
  --bundle "$run/bundle" --out "$run/select_bowl"
python applications/dara/dara_edit.py delete "$run/select_bowl"
python applications/dara/dara_edit.py recolor "$run/select_bowl" --color '#00aaff'
```

![Qualitative DARA examples of removing a rubber duck and a package, and recoloring a toy elephant](pictures/Object_edit.png)

## Reproducing results

### LERF-OVS

Use `figurines`, `ramen`, `teatime`, or `waldo_kitchen`. Place the reconstructed scene and associated LabelMe annotations in the following layout.

```text
dataset/lerf_ovs/
├── <scene>/
│   ├── images/
│   ├── sparse/
│   └── gs/point_cloud/iteration_30000/point_cloud.ply
└── label/<scene>/
    └── frame_*.json
```

Use one bundle per scene to evaluate localization, 2D segmentation with and without SAM, and the 3D selection methods. The example below assumes the Ramen bundle and localization output from the demo.

```bash
run=logs/dara_paper/ramen
python script/dara_paper.py evaluate --task 2d --bundle "$run/bundle" --out "$run/seg2d"
python script/dara_paper.py evaluate --task 2d --sam --bundle "$run/bundle" --out "$run/seg2d_sam"
for method in threshold fixed_gc rm_fixed_gc qsg_cut; do
  python script/dara_paper.py evaluate --task 3d --selection-method "$method" \
    --bundle "$run/bundle" --out "$run/seg3d_$method"
done
```

The default LERF-OVS evaluation uses LabelMe polygons. Use `--opengaussian-gt /path/to/<scene>/gt` for 3D evaluation with the independent OpenGaussian per-object JPG masks. Each evaluation writes `metrics.json` with the GT protocol and per-view, per-query records. Use a fresh output directory for each run.

### ScanNet-v2

Place each scene under `dataset/scannet/<scene>/` with its `color/`, `transforms_train.json`, `language_features/`, reconstructed `gs/point_cloud/iteration_30000/point_cloud.ply`, and `<scene>_vh_clean_2.labels.ply`. The evaluator checks the reconstruction coordinates and point ordering against the GT.

```bash
scene=scene0062_00
run="logs/dara_paper/$scene"
python script/dara_paper.py prepare --dataset scannet --scene "$scene" --out "$run/bundle"
python script/dara_paper.py evaluate --task scannet --bundle "$run/bundle" --out "$run/eval"
```

The output includes scene-wise metrics and class counts for the 19-, 15-, and 10-class protocols. See the [implementation audit](DARA_IMPLEMENTATION_AUDIT.md) for the full scene lists, gate settings, and experimental controls.

### CPU analyses

These tools use saved artifacts. With a prepared LERF-OVS bundle, compare Fixed GC, RM-Fixed GC, and QSG-Cut on the same features and text queries.

```bash
CUDA_VISIBLE_DEVICES="" python script/dara_paper.py compare-cuts-cpu \
  --bundle logs/dara_paper/ramen/bundle --queries bowl egg --out logs/dara_paper/ramen/cpu_cuts
```

- [`script/dara_bootstrap.py`](script/dara_bootstrap.py) reads paired benchmark evaluation records and reports scene-clustered uncertainty in CSV, JSON, and LaTeX.
- [`script/dara_removal_metrics.py`](script/dara_removal_metrics.py) measures target coverage and non-target RGB error from paired renders and masks.

The [revision notes](DARA_REVISION_CPU_PROGRESS.md) give the analysis commands, input requirements, and diagnostic results. The [project map](PROJECT_MAP.md) documents the repository layout and compatibility entry points.

## Citation and acknowledgments

When referencing this implementation, use the DARA manuscript title above and link to the [DARA repository](https://github.com/gegezong/dara).

DARA builds on feature-uplifting code from [LUDVIG](https://github.com/naver/ludvig). See [NOTICE.txt](NOTICE.txt) for component acknowledgments.

## License

See [LICENSE.txt](LICENSE.txt) and [NOTICE.txt](NOTICE.txt) for the applicable terms and component notices.

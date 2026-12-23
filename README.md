# DARA

DARA is a training-free research implementation for open-vocabulary understanding and editing of reconstructed 3D Gaussian Splatting scenes.

DARA-Gate filters pixel-to-Gaussian correspondences using relative rendering contribution and projection-core coverage. The pipeline uplifts DINOv2 and CLIP features, builds a spatial graph guided by DINOv2 affinity, and propagates CLIP features before text queries. QSG-Cut uses query-conditioned edge weights for 3D object selection. One scene bundle supports localization, 2D and 3D segmentation, and object editing.

![DARA workflow from multiview input to open-vocabulary scene outputs](pictures/Overview.png)

## Installation

```bash
git clone https://github.com/gegezong/dara.git
cd dara
conda env create -f environment.yml
conda activate dara
```

For GPU preparation and rendering, build the in-tree rasterizer against the CUDA toolkit and PyTorch in the active environment. Set `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` for your machine. The build script defaults to CUDA 11.8 and compute capability 8.9.

```bash
bash script/build_dara_strict.sh
export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Place pretrained checkpoints under `checkpoints/` as specified in [the paper configuration](configs/dara_paper.yaml). The default models are DINOv2 ViT-g/14 with four registers, OpenCLIP ViT-B/16, and SAM ViT-H. SAM is used for the optional 2D refinement experiment.

## LERF-OVS

Place `figurines`, `ramen`, `teatime`, and `waldo_kitchen` under `dataset/lerf_ovs/`. Each scene needs its `images/`, COLMAP `sparse/`, and `gs/point_cloud/iteration_30000/point_cloud.ply`. Place the associated LabelMe annotations under `dataset/lerf_ovs/label/<scene>/`.

Preparing a scene writes reusable features, the base graph, and a mapping to the original Gaussian IDs. Pass the same bundle to each evaluation.

```bash
scene=ramen
run="logs/dara_paper/$scene"
python script/dara_paper.py prepare --dataset lerf --scene "$scene" --out "$run/bundle"
python script/dara_paper.py evaluate --task localization --bundle "$run/bundle" --out "$run/localization"
python script/dara_paper.py evaluate --task 2d --bundle "$run/bundle" --out "$run/seg2d"
python script/dara_paper.py evaluate --task 2d --sam --bundle "$run/bundle" --out "$run/seg2d_sam"
python script/dara_paper.py evaluate --task 3d --selection-method qsg_cut \
  --bundle "$run/bundle" --out "$run/seg3d_qsg_cut"
```

The 3D evaluation also accepts `threshold`, `fixed_gc`, and `rm_fixed_gc`. To evaluate against OpenGaussian's per-object JPG masks, pass `--opengaussian-gt` with the directory containing the per-view mask folders. Evaluation metadata records the GT protocol.

<details>
<summary>See qualitative localization examples</summary>

![DARA localization examples for sheep, green apple, chopsticks, and knife](pictures/Localization.png)

</details>

## ScanNet-v2

Place each reconstructed scene under `dataset/scannet/<scene>/` with `color/`, `transforms_train.json`, `language_features/`, `gs/point_cloud/iteration_30000/point_cloud.ply`, and the corresponding `<scene>_vh_clean_2.labels.ply`. Center coordinates and point ordering are checked against the GT at evaluation time.

```bash
scene=scene0062_00
run="logs/dara_paper/$scene"
python script/dara_paper.py prepare --dataset scannet --scene "$scene" --out "$run/bundle"
python script/dara_paper.py evaluate --task scannet --bundle "$run/bundle" --out "$run/eval"
```

The evaluator writes scene-wise results for the 19-, 15-, and 10-class protocols. Scene lists and full experiment commands are in the [implementation audit](DARA_IMPLEMENTATION_AUDIT.md).

## Selection and editing

Use `select` to export the original IDs for a text query, then pass the selection to the editing command.

```bash
bundle=logs/dara_paper/ramen/bundle
selection=logs/dara_paper/ramen/select_bowl
python script/dara_paper.py select --bundle "$bundle" --query bowl --out "$selection"
python applications/dara/dara_edit.py delete "$selection"
python applications/dara/dara_edit.py recolor "$selection" --color '#00aaff'
```

<details>
<summary>See qualitative object editing examples</summary>

![DARA examples of object removal and recoloring](pictures/Object_edit.png)

</details>

## Evaluation tools and reproducibility

- `script/dara_paper.py compare-cuts-cpu` compares the three graph cuts on a cached LERF-OVS bundle.
- `script/dara_bootstrap.py` reports paired scene-clustered uncertainty from per-sample results.
- `script/dara_removal_metrics.py` evaluates target coverage and non-target RGB error from saved renders and masks.

See the [project map](PROJECT_MAP.md), [implementation audit](DARA_IMPLEMENTATION_AUDIT.md), and [Reviewer 2 revision notes](DARA_REVISION_CPU_PROGRESS.md) for configurations, historical baselines, and the corresponding verification records.

## Acknowledgments and license

DARA builds on feature-uplifting code from [LUDVIG](https://github.com/naver/ludvig) and uses the datasets and foundation models credited in the implementation audit. Upstream copyright and component notices are available in [LICENSE.txt](LICENSE.txt) and [NOTICE.txt](NOTICE.txt).

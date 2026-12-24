# DARA: Dual-Axis Rendering-Aware Feature Aggregation for Open-Vocabulary Scene Understanding in 3D Gaussian Splatting

DARA is a training-free research framework for open-vocabulary scene understanding and editing with 3D Gaussian Splatting.

It combines rendering-aware feature aggregation, spatially coherent representation enhancement, and query-guided 3D reasoning in a unified pipeline. The framework supports open-vocabulary localization, image-level segmentation, 3D object selection, and scene editing across reconstructed environments.

![DARA overview](pictures/Overview.png)

## Research highlights

- Rendering-aware feature aggregation for reliable 2D-to-3D semantic correspondence
- Dual-axis reasoning over image evidence and 3D scene structure
- Query-guided object selection for open-vocabulary scene interaction
- Training-free integration with reconstructed Gaussian Splatting scenes

## Quick start

The project uses a Conda environment with Python and the required vision and 3D processing dependencies.

~~~bash
git clone --branch experiment/dara-gate-validation \
  https://github.com/gegezong/dara.git
cd dara
conda env create -f environment.yml
conda activate dara_env
cp -n .env.example .env
source script/activate_dara.sh
python -m pip check
~~~

The repository entry point prepares a reusable scene representation and applies text queries to the prepared scene. A minimal localization example is shown below.

~~~bash
run=logs/dara_demo/ramen
python script/dara_paper.py prepare \
  --dataset lerf --scene ramen --out "$run/bundle"
python script/dara_paper.py evaluate \
  --task localization \
  --bundle "$run/bundle" \
  --out "$run/localization"
~~~

The commands assume that the required local scene assets and model files have already been placed according to the project configuration. The detailed server setup and experiment procedures are documented separately in [read_me.md](read_me.md).

## Supported scene collections

DARA is evaluated on reconstructed scenes from two complementary collections.

| Collection | Scene content | Supported analysis |
| --- | --- | --- |
| LERF-OVS | Object-centric and indoor scenes with open-vocabulary annotations | Localization, 2D segmentation, 3D selection, and editing |
| ScanNet-v2 | Indoor RGB-D reconstructions with semantic scene annotations | Scene-level semantic understanding and 3D evaluation |

The LERF-OVS examples include figurines, ramen, teatime, and waldo_kitchen. ScanNet-v2 provides indoor scenes with reconstructed geometry, camera views, and language-aligned features.

## Qualitative results

### Open-vocabulary localization

![DARA localization results](pictures/Localization.png)

### Scene editing

![DARA scene editing results](pictures/Object_edit.png)

## Project scope

This repository accompanies the DARA manuscript and contains the research implementation, qualitative examples, evaluation utilities, and supporting project materials.

## Citation

If you find DARA useful, please cite the accompanying manuscript:

> **DARA: Dual-Axis Rendering-Aware Feature Aggregation for Open-Vocabulary Scene Understanding in 3D Gaussian Splatting**

## License

See [LICENSE.txt](LICENSE.txt) and [NOTICE.txt](NOTICE.txt) for licensing and third-party notices.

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
git clone https://github.com/gegezong/dara.git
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

The commands assume that the required local scene assets and model files have already been placed according to the project configuration. Detailed private experiment records are maintained in the companion [little_paper repository](https://github.com/gegezong/little_paper).

## Four maintained examples

The user-facing workflows are collected under [`examples/`](examples/). They
cover localization, target segmentation, Gaussian removal, and Gaussian
recoloring while delegating implementation to the maintained project entrypoints.

```bash
examples/01_localization.sh logs/dara_demo/ramen/bundle logs/dara_demo/ramen/localization
examples/02_segmentation.sh figurines "elephant toy"
examples/03_removal.sh figurines "rubber duck"
examples/04_recolor.sh figurines "toy elephant" red
```

See [`examples/README.md`](examples/README.md) for inputs, outputs, and the
difference between benchmark 2D segmentation and target-Gaussian extraction.

## Dataset access

DARA uses public scene collections and the corresponding reconstructed scene assets. Download the source data from the upstream projects, then place the extracted scene folders under the repository's dataset directory.

### LERF-OVS

The four object-centric and indoor scenes used by DARA are figurines, ramen, teatime, and waldo_kitchen.

- Download the expanded LERF scenes and COLMAP data from the [LangSplat dataset release](https://github.com/minghanqin/LangSplat#datasets).
- The [OpenGaussian repository](https://github.com/yanmin-wu/OpenGaussian) also documents preprocessed LERF-OVS packages with images and language features.
- Keep the scene names and reconstructed geometry together when organizing the files.

The project expects the following high-level layout:

~~~text
dataset/lerf_ovs/
├── <scene>/
│   ├── images/
│   ├── gs/
│   │   └── point_cloud/iteration_30000/point_cloud.ply
│   └── sparse/
└── label/
    └── <scene>/
        └── frame_*.json
~~~

The label directory contains the open-vocabulary annotations used by the evaluation utilities. The exact annotation and reconstruction package can vary with the upstream release.

### ScanNet-v2

ScanNet is distributed under its own terms of use.

- Request access and follow the download instructions in the [official ScanNet repository](https://github.com/ScanNet/ScanNet).
- For a prepared research layout containing scene reconstructions and language-aligned features, consult the [OpenGaussian data preparation instructions](https://github.com/yanmin-wu/OpenGaussian).
- DARA uses the standard ScanNet scene naming convention and reads the RGB views, camera metadata, reconstructed geometry, semantic labels, and language-aligned features supplied by the selected release.

The high-level layout is:

~~~text
dataset/scannet/
└── <scene>/
    ├── color/
    ├── language_features/
    ├── transforms_train.json
    ├── transforms_test.json
    ├── points3d.ply
    └── gs/
~~~

After the assets are placed, the quick-start localization command can prepare a scene bundle and evaluate a text query.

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

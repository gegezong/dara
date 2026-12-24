# DARA: Dual-Axis Rendering-Aware Feature Aggregation for Open-Vocabulary Scene Understanding in 3D Gaussian Splatting

DARA is a training-free research framework for open-vocabulary scene understanding and editing with 3D Gaussian Splatting.

It combines rendering-aware feature aggregation, spatially coherent representation enhancement, and query-guided 3D reasoning in a unified pipeline. The framework is designed to support open-vocabulary localization, image-level segmentation, 3D object selection, and scene editing across reconstructed environments.

![DARA overview](pictures/Overview.png)

## Research highlights

- Rendering-aware feature aggregation for more reliable 2D-to-3D semantic correspondence
- Dual-axis reasoning that considers both image evidence and 3D scene structure
- Query-guided object selection for open-vocabulary scene interaction
- A unified framework for understanding and editing Gaussian Splatting scenes
- Training-free integration with existing reconstructed scenes

## Qualitative results

### Open-vocabulary localization

![DARA localization results](pictures/Localization.png)

### Scene editing

![DARA scene editing results](pictures/Object_edit.png)

## Project scope

This repository accompanies the DARA manuscript and contains the research implementation, qualitative examples, evaluation utilities, and supporting project materials. The public overview focuses on the method and its research use cases.

## Citation

If you find DARA useful, please cite the accompanying manuscript:

> **DARA: Dual-Axis Rendering-Aware Feature Aggregation for Open-Vocabulary Scene Understanding in 3D Gaussian Splatting**

## License

See [LICENSE.txt](LICENSE.txt) and [NOTICE.txt](NOTICE.txt) for licensing and third-party notices.

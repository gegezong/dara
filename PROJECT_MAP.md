# DARA 项目结构与论文主线

## 论文核心

DARA 用于训练无关的开放词汇三维场景理解，包含两个核心模块。

1. **DARA-gate（特征提取 / uplift 阶段）**
   - Ray Gate：按像素光线上的相对 Gaussian 贡献过滤弱关联。
   - Projection-Core Gate：按 Gaussian 投影密度过滤边缘关联。
   - 消融模式：`baseline`、`ray`、`core`、`dual`。
2. **QSG-Cut（图传播与三维选择）**
   - 以三维 Gaussian 中心构建空间 kNN 图，以 DINOv2 特征计算基础亲和度。
   - 在文本查询前执行 CLIP 特征传播，并保存可复用的图、特征和原始 Gaussian ID。
   - 三维选择使用全图浮点 Potts 能量，支持 Fixed GC、RM-Fixed GC 和 QSG-Cut。

下游应用属于论文实验与展示流程：目标 Gaussian 提取、删除、重着色、palette / texture 可视化。

## 目录约定

- `dara_*.py`、`utils/`、`diffusion/`、`predictors/` 和 `evaluation/` 包含场景工具、特征提升、图算法和评估流程。
- `gaussiansplatting/`：Gaussian Splatting 与 DARA CUDA rasterizer。
- `applications/dara/`：目标 Gaussian 提取、删除、重着色、palette 和 texture 可视化。
- `applications/visualization/`：ScanNet 等结果可视化脚本。
- `script/dara_paper.py` 为当前论文的特征构建、评估和三维选择入口，参数在 `configs/dara_paper.yaml`。
- `script/dara_bootstrap.py` 和 `script/dara_removal_metrics.py` 为返修用的独立 CPU 评价工具。
- `script/lerf_qsg_eval.sh` 和 `configs/lerf_eval_qsg.yaml` 保留历史 seeded/Otsu 图割流水线。
- `archive/legacy/` 保存历史脚本和相关实验记录。当前项目插图位于 `pictures/`。
- `archive/patches/`：补丁包和 support-fallback 压缩包，只用于归档。

## 当前论文入口

```bash
python script/dara_paper.py prepare --dataset lerf --scene ramen --out logs/ramen/paper_bundle
python script/dara_paper.py evaluate --task 3d --selection-method rm_fixed_gc \
  --bundle logs/ramen/paper_bundle --out logs/ramen/rm_fixed_gc
```

主实验、历史协议对照和 CUDA 构建要求见 [实现审查](DARA_IMPLEMENTATION_AUDIT.md)。返修实验命令及 CPU 验证见 [返修记录](DARA_REVISION_CPU_PROGRESS.md)。

目标提取、编辑和可视化入口位于 `applications/dara/`。历史特征提升和 seeded/Otsu 评估可通过 `script/lerf_uplift.sh` 与 `script/lerf_qsg_eval.sh` 复现。旧 Python 入口集中在 [历史兼容目录](archive/legacy/compat/README.md)，来源和许可见 [NOTICE.txt](NOTICE.txt) 与 [LICENSE.txt](LICENSE.txt)。

## 清理原则

- 不删除论文核心代码或下游应用代码。
- 新实验必须使用独立配置和输出目录，不能覆盖 baseline 或其他 gate 模式。
- `archive/` 中的代码不作为正式入口；如果重新启用，先补充实验记录和验证结果。
- CUDA 扩展修改后必须重新编译，不能仅复用旧的 `.so`。

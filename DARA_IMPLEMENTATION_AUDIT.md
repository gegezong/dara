# DARA 论文与实现审查

## 修改前的执行路径

审查基线为 `experiment/dara-gate-validation` 的现有工作区，提交为 `ef39d160353ac549bfe1ce71c417da1db204d7b1`，包含已有的未提交修改。审查范围以附件中的方法规范为准。

| 方法或协议 | 源文件与符号 | 修改前状态 | 实际行为与修复措施 |
| --- | --- | --- | --- |
| §4.1–4.4 渲染贡献与门控 | `cuda_rasterizer/apply_weights.cu`，两遍 tile kernel | PASS | 严格路径按像素统计最大 Tα。第二遍用 max(τᵣm, τₐ) 与二维 conic 密度的交集累积。透射率更新在门控分支外。保留 CUDA 路径。 |
| §4.5 权重与归一化 | `utils/dara_gate.py`，`uplifting_strict` | PASS | numerator 和 support 共享门控权重，跨视角求和后除以 support 并 L2 归一化。 |
| §4.6 条件筛选 | `utils/dara_gate.py`，`select_support` | FAIL | 严格版也会在小场景丢弃一半。论文入口对 N > 400000 启用筛选并保留原 ID。 |
| §3 DINOv2 registers | `dinov2/models/vision_transformer.py`，`prepare_tokens_with_masks` | FAIL | 网络没有 register 参数，权重用 strict=False 加载。增加可选 register 结构与严格加载。 |
| §5 基础图和传播 | `diffusion/base.py`、`diffusion/clip.py` | MISSING | 旧路径是依赖文本的 relevance diffusion，包含 Otsu 和 logistic regression。实现独立的可复用空间图和 CLIP propagation。 |
| §6.1 相对相关性 | `clip_utils/openclip_encoder.py`，`OpenCLIPNetwork.get_relevancy` | PASS | 固定四参考词，两两 softmax 取最小，γ=10。 |
| §6.2–6.5 QSG 与 Fixed GC | `diffusion/qsg_cut.py`，`QSGCut` | FAIL | 现有算法仅裁切候选子图，额外使用种子和自适应带宽。保留历史入口，新增全图浮点 Potts 求解。 |
| §7.1–7.3 LERF | `script/eval_dara_strict.py`，`StrictLUDVIGCLIP.evaluate` | PARTIAL | 历史路径共用 query diffusion，图割后继续渲染连续分数。拆分定位、二维掩码和三维选择路径。 |
| §7.4 ScanNet | `script/eval_scannet_strict.py`，`evaluate` | PARTIAL | 检查原场景逐顶点对齐并应用 opacity 规则，仅支持 19 类且没有传播和类别计数。 |
| §8 重建日志与 ScanNet 缓存权重 | 各场景原始 PLY、相机文件、OpenGaussian Stage-0 与 LUDVIG 缓存入口 | UNVERIFIED | 缺少完整的历史训练日志和预计算图像特征的 checkpoint 元数据。用实际 PLY 坐标、相机和上游协议交叉核查。 |
| §10 缓存和样本级结果 | `utils/dara_artifacts.py`、`script/run_dara_pipeline.py` | PARTIAL | 输入缓存记录相机和权重，传播结果和图未持久化，指标主要为汇总。 |


## 修复后的执行路径与默认值

| 规范 | 实际入口与计算位置 | 生效配置 | 复核 |
| --- | --- | --- | --- |
| §2 冻结 3DGS | `utils/dara_paper.py::load_scene, prepare` 只读取已有 PLY，关闭 Gaussian 参数梯度。CUDA uplift、图传播与评估都在 no-grad 下执行。 | 原始位姿、尺度、旋转、opacity、SH | PASS |
| §3 DINOv2 | `dinov2/configs/vitg14_reg_pretrain.yaml`，`dinov2/setup.py::build_model_for_eval`，`DinoVisionTransformer.prepare_tokens_with_masks, get_intermediate_layers`。加载四个 register，位置编码只对应 CLS 和 patch，注意力使用 register，图像特征只取末层 patch。 | ViT-g/14 reg4，权重严格匹配，固定冻结推理，LUDVIG 的 14 像素 patch、全视角标准化与 PCA 40。 | PASS |
| §3 CLIP、SAM | `predictors/clip.py::CLIPDataset` 延续 LUDVIG 的 7 个窗口尺度、步幅、裁块缩放与归一化。`OpenCLIPNetwork` 冻结图文编码，文本查询重新核对图像提取 checkpoint。`utils/sam.py::load_sam1` 仅在需要时加载。 | ViT-B/16 LAION-2B（本地模型卡）；SAM ViT-H `sam_vit_h_4b8939.pth`。 | PASS（ScanNet 上游预计算权重见待确认项） |
| §4.1 真正的边际贡献 | `rasterizer_impl.cu` 复用原始 tile 含深度排序。`apply_weights.cu::analyzeCUDA_apply_weights, renderCUDA_apply_weights` 保留 alpha 上限 0.99、alpha 下限 1/255 与透射率 10⁻⁴ 提前终止。 | \(w=T\alpha\)，原始路径的提前终止项不加入累计。 | PASS |
| §4.2–4.4 两轴交集与遮挡 | `apply_weights.cu` 第一遍算每像素 \(\max_i w_i\)，第二遍按 \(w_i\ge\max(\tau_r m,\tau_a)\) 和 conic 投影密度 \(\exp(\mathrm{power})\ge 1-\kappa\) 控制原始贡献累积。`T = test_T` 在门控分支后。 | τᵣ 0.2，τₐ 0.01，κ 0.8。等价 \(d^2\le 3.218875825\)。Ray 和 Projection 可分别关闭。 | PASS |
| §4.5 支持度与特征聚合 | `utils/dara_gate.py::uplifting_strict, normalize_aggregate`。各视角权重、分子和分母配对，经有限值检查后分块归一化。 | ε = 10⁻⁸，零支持度保留零特征。DINO 与 CLIP 支持度在浮点原子累加容差内相符。 | PASS |
| §4.6 语义节点筛选 | `select_support`。仅 \(N>400000\) 时按 gated support 去掉 \(\lfloor 0.5N\rfloor\) 低支持节点，同分保留较小原始 ID。语义图按照保留 ID 排序。 | 400,000 / 0.5。原 PLY 仍用于后续 RGB 和相关性图。 | PASS |
| §5.1–5.2 基础图 | `diffusion/dara_graph.py::build_base_graph`。cKDTree 查询三维欧氏邻居，邻接取无向并集，去重与自环，DINO L2 后逐边计算 RBF。 | k 32，σ_D 0.5，小图按 \(\min(k,N-1)\) 实际查询。 | PASS |
| §5.3 传播 | `row_normalized_affinity, propagate_clip`。原始无向 RBF 图用于图割，传播建立单独的 CSR 行归一化矩阵，逐轮使用上一轮邻居和固定 \(f^{(0)}\)，每轮 L2。 | α 0.2，2 轮。关闭后原样返回初始 CLIP。 | PASS |
| §6.1 语义相关性 | `diffusion/dara_cut.py::query_relevance`。归一化图文向量，计算 \(\mathrm{sigmoid}(\gamma(s_q-\max_r s_r))\)，等价于四个 binary softmax 中取最小正类相关性。 | γ **10**，沿用 LERF/LUDVIG 编码器。参考词 `object`、`things`、`stuff`、`texture`。传播后仍为零的向量对应 0.5。 | PASS |
| §6.2–6.5 全图能量 | `min_cut, pairwise_affinity`。Source → 节点容量为 \(-\log(1-p)\)，节点 → Sink 容量为 \(-\log p\)。每条无向边添加一组正反容量，跨 cut 只支付一次。 | λ 4，unary ε = 10⁻⁸，`PyMaxflow==1.3.2` 的双精度 GraphFloat。Fixed GC 与 QSG-Cut 共用所有设置，开关只影响 \(\exp(-(p_i-p_j)^2)\)。 | PASS |
| §7.1 定位 | `script/dara_paper.py::evaluate_lerf` 渲染相关性，沿用默认 5×5 平均平滑和 LUDVIG 的 bbox 命中判定。 | 定位只运行 peak 和 bbox 评估。 | PASS |
| §7.2 二维分割 | `evaluate_lerf, threshold_mask` 渲染相关性并用 Otsu 生成二维掩码。可通过 `--sam` 使用原 LUDVIG 的单掩码策略，每次 20 组三正点提示，候选投票后阈值化，共 3 次重复。 | cutoff 0，Otsu，样本记录每次 IoU 及交并集。 | PASS（真实权重的 CPU 细化已验证） |
| §7.3 三维选择 | `select_ids, render_values`。先用 Threshold、Fixed GC 或 QSG-Cut 得到原始 ID，然后在原始相机渲染所选子集的 alpha silhouette，以 0.7 二值化。 | 用同一 3D 渲染和 mIoU 协议比较三种选择方式。可用 `--opengaussian-gt` 读取上游逐对象掩码。 | PARTIAL（上游 JPG GT 缺失，当前闭环使用本地 polygons） |
| §7.4 ScanNet | `evaluate_scannet, utils/dara_scannet.py::protocol_scores`。单次读取同一组传播特征，分别对 19/15/10 候选计算 argmax。GT 与原 PLY 逐坐标核对。 | opacity < 0.1 忽略。mIoU 和 mAcc 对有效 GT 中出现的类平均，另存 overall accuracy。零特征及未覆盖点的弃权保留在 GT 分母内。 | PASS |
| §10 复用、统计与编辑 | `utils/dara_paper.py::prepare, load_features`，`script/dara_paper.py::downstream`。可复用聚合/传播特征、无向边、支持度和 ID，校验产物哈希并记时。 | 场景/相机/图/门控/传播/模型与输入文件进入 bundle 身份。定位和分割记录 scene/view/query，ScanNet 记录逐类别计数与混淆矩阵。 | PASS |

CUDA 严格路径中第一次累积贡献和第二次门控累积使用同一套可见性分支。投影椭圆的 κ 定义是理想二维 Gaussian 的概率质量。通过门控的关联沿用原 alpha-compositing 权重。严格版 CUDA 的旧 baseline 模式在两门都关闭时恢复直接提升，Python 侧的历史阈值、旧 bundle 和脚本入口仍可运行。

## 数据、重建与索引审查

读取了原始 `iteration_30000/point_cloud.ply` 的顶点表。LERF 相机来自每个场景的 `sparse/0`，四个场景均为居中 PINHOLE，COLMAP 图像尺寸与对应的评估标注分辨率一致。所有评估帧均出现在对应的 COLMAP 相机集中。恢复训练的实际参数以这里的 PLY 和随附 `gs/cfg_args` 为准。

| LERF-OVS | 原 Gaussian | 全部 COLMAP 视角 | 评估帧 | 高 × 宽 |
| --- | ---: | ---: | ---: | --- |
| figurines | 614,510 | 299 | 4 | 728 × 986 |
| ramen | 583,990 | 131 | 7 | 731 × 988 |
| teatime | 1,964,241 | 177 | 6 | 730 × 988 |
| waldo_kitchen | 1,670,589 | 187 | 5 | 725 × 985 |

ScanNet 的十个源 PLY 均与本地 `points3d.ply` 及 GT PLY 的 xyz 按顶点顺序完全一致，且层级目录为 30,000 次迭代。该证据支持 Stage-0 fixed-point 产物的索引约束。上游 `train_scannet_stage0.sh` 使用 `--frozen_init_pts --iterations 30000 -r 2 --eval`，训练源码在此开关下跳过 densification。当前工作中没有启动重建。参考 [OpenGaussian Stage-0 脚本](https://github.com/yanmin-wu/OpenGaussian/blob/main/scripts/train_scannet_stage0.sh)。

| ScanNet-v2 | 原 Gaussian | train/test 中的帧数 | train/test 帧名交集 | 触发筛选 |
| --- | ---: | ---: | ---: | --- |
| scene0000_00 | 81,369 | 279 / 279 | 279 | 否 |
| scene0062_00 | 51,610 | 37 / 37 | 37 | 否 |
| scene0070_00 | 109,380 | 67 / 67 | 67 | 否 |
| scene0097_00 | 72,007 | 38 / 38 | 38 | 否 |
| scene0140_00 | 372,941 | 215 / 215 | 215 | 否 |
| scene0200_00 | 83,291 | 56 / 56 | 56 | 否 |
| scene0347_00 | 67,984 | 54 / 54 | 54 | 否 |
| scene0400_00 | 155,959 | 64 / 64 | 64 | 否 |
| scene0590_00 | 222,957 | 135 / 135 | 135 | 否 |
| scene0645_00 | 352,477 | 226 / 226 | 226 | 否 |

ScanNet 从 `transforms_train.json` 加载相机，沿用上游 968×1296 分辨率与同焦距的相机约定。提供的 train/test 帧名相同，评估对象是原始三维 GT 顶点。19/15/10 类使用上游 NYU40 ID 列表，所有 train 相机均能找到两个预计算特征文件。参考 [OpenGaussian ScanNet evaluator](https://github.com/yanmin-wu/OpenGaussian/blob/main/scripts/eval_scannet.py)。

## 协议选择与待确认项

- ScanNet 默认沿用 LUDVIG/OpenGaussian 提供的 `language_features` 实例特征和 `assets/text_features.json`。文本文件与本地 LUDVIG 副本逐字节一致。运行时只用冻结的预计算语义特征和 DINOv2，三维语义评分不调用 SAM。实例图前处理的完整 OpenCLIP checkpoint 来源仍需上游元数据确认。若实验要求明确使用同一图文 checkpoint，可显式将 `evaluation.scannet_clip_source` 设为 `online`，记录对应独立配置。参考 [LUDVIG ScanNet 说明](https://github.com/juliettemarrie/ludvig)。
- OpenGaussian 的 3D 评估从目标 Gaussian 子集渲染 opacity silhouette，阈值为 0.7，并读取上游逐帧、逐对象 JPG 掩码。本地只有 LERF-OVS 的 LabelMe 多边形，现有路径统一使用它生成的 GT，报告中保留 `gt_protocol`。若提供上游导出 GT，可由 `--opengaussian-gt` 直接读取以复核 mIoU。上游还会对其聚类输出执行可见性与几何后处理。论文的三个选择方法直接使用各自的最终 Gaussian ID。参考 [OpenGaussian 3D 渲染](https://github.com/yanmin-wu/OpenGaussian/blob/main/render_lerf_by_text.py)、[OpenGaussian LERF IoU](https://github.com/yanmin-wu/OpenGaussian/blob/main/scripts/compute_lerf_iou.py)。
- 历史 seeded/Otsu QSG 仍可从旧 LUDVIG 入口调用。论文入口使用全图实数容量，结果文件和旧的 `strict_bundle_v2` 具有不同 schema。浮点求解器的终端方向已通过穷举对照。参考 [PyMaxflow 求解器源码](https://github.com/pmneila/PyMaxflow/blob/master/maxflow/__init__.py)。
- 四个 LERF 和十个 ScanNet 的完整主实验未启动。单卡全流程峰值需在有足够空闲显存时按下列命令复核。文件名和重建配置支持 30,000 次迭代约定，此次没有原始训练过程日志以独立重放全部场景。


## 实际执行的验证

- **35/35 单元与集成测试通过。** 使用 Python 3.11、Torch 2.5.1+cu118 和 PyMaxflow 1.3.2。门控 CUDA 与独立 NumPy 实现对照验证了双关闭、单门、双门交集、被拒关联仍遮挡、各向异性、alpha 截断和提前终止。测试也覆盖 400,000 边界、KNN 去重与对称、DINO RBF、CSR 行归一化、两轮固定锚点、关闭传播、四参考词相关性，以及 14 组小图的 Fixed GC/QSG-Cut 穷举能量比较。实际 CUDA 渲染测试验证了聚合、传播和原始 ID 映射后的 RGB 不变性。[完整测试日志](reports/dara_paper_validation/unittest.txt)
- **真实 ScanNet 闭环。** scene0062_00 使用帧 0、100 和全部 51,610 个原始点。DINO 与 CLIP 的 3,677,337 个候选关联和 351,547 个 gated 关联统计一致，图有 898,137 条无向边。重新加载 bundle 后，按三个类别设置对全场景 GT 顶点评分。19 类有 35,118 个有效 GT 点，其中 22,828 个弃权。准备耗时 40.08 秒，GPU 峰值分配 658.35 MiB、保留 798.00 MiB，评分耗时 2.81 秒。[ScanNet 原始分类统计](reports/dara_paper_validation/scannet_scene0062_smoke.json)
- **LERF 小规模闭环。** 从真实 ramen 源 PLY 按 NumPy Random Generator 种子 0 抽取 24,000 行，按源顺序保存到临时场景。复用 `frame_00006`、`frame_00024` 的真实相机和图像，评估首个标注帧的 10 个查询。同一个 bundle 完成定位、二维分割、Threshold、Fixed GC 和 QSG-Cut，五条评估路径的原始 RGB 均逐位一致。准备耗时 55.98 秒，GPU 峰值分配 690.92 MiB、保留 777.99 MiB。[定位样本](reports/dara_paper_validation/lerf_ramen_localization_smoke.json)、[二维无 SAM 样本](reports/dara_paper_validation/lerf_ramen_2d_smoke.json)、[Threshold 样本](reports/dara_paper_validation/lerf_ramen_threshold_smoke.json)、[Fixed GC 样本](reports/dara_paper_validation/lerf_ramen_fixed_smoke.json)、[QSG-Cut 样本](reports/dara_paper_validation/lerf_ramen_3d_smoke.json)
- **真实 SAM 与场景编辑。** 同一 LERF 诊断场景使用原 SAM ViT-H checkpoint 在 CPU 执行模型，生产提示和评估代码记录了 10 个查询 × 3 次重复，共 30 条样本。三维 Threshold 选择的 `bowl` 输出 19,786 个原始 ID。删除输出含 4,214 个 Gaussian，重着色输出含 24,000 个 Gaussian。源 PLY 哈希保持一致，编辑入口拒绝了另一份 PLY。[SAM 样本](reports/dara_paper_validation/lerf_ramen_sam_cpu_smoke.json)、[编辑选择](reports/dara_paper_validation/lerf_ramen_selection_smoke.json)
- **单卡显存实测的范围。** 首次尝试把 DINOv2 放在 RTX 4090 时，同卡已有任务占用约 22 GiB，模型装载时触发 CUDA OOM。两次端到端诊断使用同一冻结 DINOv2 checkpoint 在 CPU 编码，DARA-Gate、传播和渲染在单张 RTX 4090 上运行。峰值为 PyTorch 分配器实测。最大 LERF 场景的全量 512 维 float32 聚合累积器约 3.75 GiB，50% 筛选后每份 CLIP 矩阵约 1.87 GiB。正式全分辨率实测仍需足够空闲的单卡。稀疏空间图构建和浮点最大流使用主机内存。[准备阶段原始记录](reports/dara_paper_validation/preparation_smoke_profiles.json)
- **CUDA 二进制与输入完整性。** 运行时加载仓库内的 `_C.cpython-311-x86_64-linux-gnu.so`。源码和产物通过现有构建清单校验，二进制 SHA-256 是 `04ed39fe260e584a2bf72f5dcffbec8ec26f7c51c9541879d0e53a4e0657601c`。此次实现复用该产物。Python 通过语法编译和 `git diff --check`。[真实数据扫描](reports/dara_paper_validation/dataset_inventory.txt)

## 复现实验命令

从仓库根目录，在原 LUDVIG 运行环境执行。选择有足够空闲显存的 GPU，输出目录可放到其他可写实验盘。已有输出目录会拒绝覆盖。

~~~bash
python -m pip install PyMaxflow==1.3.2
export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD"
export CUDA_VISIBLE_DEVICES=0
# Run only if the matching in-tree CUDA build is missing or stale.
# bash script/build_dara_strict.sh

out=logs/dara_paper
entry=script/dara_paper.py
for scene in figurines ramen teatime waldo_kitchen; do
  python "$entry" prepare --dataset lerf --scene "$scene" --case 9 --out "$out/$scene/features"
  python "$entry" evaluate --task localization --bundle "$out/$scene/features" --out "$out/$scene/localization"
  python "$entry" evaluate --task 2d --bundle "$out/$scene/features" --out "$out/$scene/seg2d"
  python "$entry" evaluate --task 2d --sam --bundle "$out/$scene/features" --out "$out/$scene/seg2d_sam"
  python "$entry" evaluate --task 3d --case 9 --bundle "$out/$scene/features" --out "$out/$scene/seg3d"
done

for scene in scene0000_00 scene0062_00 scene0070_00 scene0097_00 scene0140_00 \
             scene0200_00 scene0347_00 scene0400_00 scene0590_00 scene0645_00; do
  python "$entry" prepare --dataset scannet --scene "$scene" --out "$out/$scene/features"
  python "$entry" evaluate --task scannet --bundle "$out/$scene/features" --out "$out/$scene/metrics"
done

python "$entry" select --bundle "$out/ramen/features" --query bowl --out "$out/ramen/selection_bowl"
python applications/dara/dara_edit.py delete "$out/ramen/selection_bowl"
python applications/dara/dara_edit.py recolor "$out/ramen/selection_bowl" --color '#00aaff'
~~~

### 九种三维消融

| Case | Prop. | Ray | Projection | 3D 选择 | 可复用的准备产物 |
| --- | --- | --- | --- | --- | --- |
| 1 | 关 | 关 | 关 | Threshold | 1 |
| 2 | 开 | 关 | 关 | Threshold | 2 |
| 3 | 开 | 开 | 关 | Threshold | 3 |
| 4 | 开 | 关 | 开 | Threshold | 4 |
| 5 | 开 | 开 | 开 | Threshold | 5 |
| 6 | 关 | 开 | 开 | Threshold | 6 |
| 7 | 开 | 开 | 开 | Fixed GC | 5 |
| 8 | 开 | 关 | 关 | QSG-Cut | 2 |
| 9 | 开 | 开 | 开 | QSG-Cut | 5 |

~~~bash
out=logs/dara_paper_ablations
entry=script/dara_paper.py
for scene in figurines ramen teatime waldo_kitchen; do
  for case in 1 2 3 4 5 6; do
    python "$entry" prepare --dataset lerf --scene "$scene" --case "$case" --out "$out/$scene/features_$case"
  done
  for case in 1 2 3 4 5 6 7 8 9; do
    prep=$case
    case "$case" in 7|9) prep=5 ;; 8) prep=2 ;; esac
    python "$entry" evaluate --task 3d --case "$case" --bundle "$out/$scene/features_$prep" \
      --out "$out/$scene/case_$case"
  done
done

# Two-view diagnostic with CPU DINO inference when available GPU memory is limited.
python "$entry" prepare --dataset scannet --scene scene0062_00 --smoke --smoke-dino-cpu \
  --out "$out/diagnostic_features"
python "$entry" evaluate --task scannet --smoke --bundle "$out/diagnostic_features" \
  --out "$out/diagnostic_metrics"
~~~

`prepare` 输出 `clip.npy`、`clip_initial.npy`、`dino.npy`、`support.npy`、`original_ids.npy`、`base_graph.npz` 和带配置、SHA、耗时及峰值显存的 `manifest.json`。评估从 bundle 读取相同的节点与图，`metrics.json` 持久化逐场景、逐帧、逐查询样本，或 ScanNet 的按类交集、并集、正确数、GT 点数及混淆矩阵，可作为聚类自助法输入。目录由调用方指定，特征身份由实际配置及输入 SHA 决定。

## 结论

论文入口已实现并验证 DARA-Gate、查询无关 CLIP 传播、全图 Fixed GC/QSG-Cut 和四种任务的独立路径。正式实验的剩余核验集中在完整单卡显存与运行时间、OpenGaussian 3D 原始 JPG 掩码对照，以及 ScanNet 预计算图文资产的上游 checkpoint 元数据。

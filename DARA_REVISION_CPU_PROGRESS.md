# DARA Reviewer 2 CPU 返修进展

已完成 R2.11 图割对照、R2.9 配对统计工具和 R2.8 删除评价工具，并用真实缓存和明确标记的人工数据分别验证。本轮禁用 CUDA，Ramen 完整场景仍处于暂停状态。原始数据、历史缓存和历史结果均原位保留。

| 意见 | 已完成 | 正式结论所需数据 |
| --- | --- | --- |
| R2.11 | 三种图割共用求解器，真实 Ramen smoke 数据上完成十个查询的权重匹配和 ID 对照 | 完整 LERF-OVS 场景的三种方法逐样本指标 |
| R2.9 | LERF-OVS 和 ScanNet-v2 CPU bootstrap，含 10,000 次人工验证、CSV、JSON、LaTeX | 同算法版本、同 GT 协议、同样本的完整配对结果 |
| R2.8 | CPU TC 与 NT-MAE，含边界检查、分场景汇总、人工验证和旧投影的 TC 诊断 | 同一相机、同一源场景的未遮罩删除前后 RGB，以及独立 GT |

## R2.11 Regularization-Matched Fixed GC

[`diffusion/dara_cut.py`](diffusion/dara_cut.py) 为每个查询按无向边计算 `rho_q = sum(a_query)/sum(a_base)`，RM-Fixed GC 使用 `lambda_match_q = lambda * rho_q` 和原始基础边权。三种方法共享节点、拓扑、clipped unary 和 PyMaxFlow 浮点求解器。Fixed GC 的容量仍为 `lambda*a_base`，QSG-Cut 仍为 `lambda*a_base*exp(-(p_i-p_j)^2)`。基础边权和为零时，令 `rho_q=lambda_match_q=0`，pairwise 代价为零；无节点返回空选择。

[`script/dara_paper.py`](script/dara_paper.py) 的 `evaluate --task 3d` 和 `select` 均接受 `fixed_gc`、`rm_fixed_gc` 与 `qsg_cut`。正式评估保存逐查询的总无向边容量与有效 λ。`compare-cuts-cpu` 检查 bundle、特征、图及原始 ID 哈希，只在 CPU 处理已有图与文本相关性。Bundle 的旧 CUDA 光栅化产物无需重新加载。[求解器](diffusion/dara_cut.py) · [入口](script/dara_paper.py)

真实 Ramen smoke bundle 含 24,000 个节点和 463,951 条无向边。旧 bundle 只有特征和图，文本相关性由同一 OpenCLIP checkpoint 用 CPU FP32 生成，三种方法读取完全相同的相关性矩阵。十个查询的 `rho_q` 为 0.99926116–0.99994571，RM-Fixed GC 与 QSG-Cut 实际加入求解器的无向边容量总和，最大绝对差为 `4.66e-10`。

| 查询 | Fixed GC | RM-Fixed GC | QSG-Cut |
| --- | ---: | ---: | ---: |
| bowl | 3,805 | 3,805 | 3,805 |
| egg | 23,819 | 23,819 | 23,819 |
| nori | 3,805 | 3,805 | 3,805 |
| 其余七个查询，各查询 | 0 | 0 | 0 |

十个查询的三对选择集合均一致，所有双向差集为空。样本中 `egg` 接近全图选择，七个查询为空，且调制前后的容量和非常接近。结果仅用于说明这个小规模缓存上的预算和选择集合。[首次 CPU 相关性与比较](reports/dara_revision_cpu/ramen_smoke_cuts/comparison.json) · [缓存重放](reports/dara_revision_cpu/ramen_smoke_cuts_replay/comparison.json) · [原始 Gaussian ID](reports/dara_revision_cpu/ramen_smoke_cuts_replay/selected_original_ids.npz) · [逐方向差集 ID](reports/dara_revision_cpu/ramen_smoke_cuts_replay/selection_difference_ids.npz)

## R2.9 Paired Clustered Bootstrap

[`script/dara_bootstrap.py`](script/dara_bootstrap.py) 默认固定种子 42，以场景为整群，做 10,000 次有放回重采样。每次沿用同一组场景下标计算两个方法，配对差按 candidate − reference 直接计算。默认对场景等权，LERF 可用 `--pool-samples` 在重采样场景中按样本数汇总。LERF 先对同一帧–查询的 SAM 重复求均值，ScanNet 根据 10/15/19 类逐场景混淆矩阵计算 mIoU、mAcc 或 overall accuracy。输出点估计、bootstrap 均值、bootstrap 标准差与 2.5/97.5 百分位区间。原指标单位是百分比，差值单位是百分点。

新版评估记录写入入口与算法源码版本、特征提取源码和 CUDA 扩展身份、完整参考视角与评估范围。正式统计同时核对两组的场景集合、源码版本、模型和评估配置、GT 指纹及样本；同组不同配置、重复场景及不齐的样本会被拒绝。历史诊断和人工数据由各自的运行类型显式区分。当前盘点中有旧版聚合分数和真实 smoke 记录，满足新版正式配对来源要求的记录为零。

人工 LERF 输入的配对差恒为 +25 个百分点，重采样区间为 [25, 25]；人工 ScanNet 数据验证了从混淆矩阵恢复 mIoU 后的配对重采样。两套人工数据各做了 10,000 次，均有三种输出格式。[LERF 人工数据输出](reports/dara_revision_cpu/synthetic_lerf_bootstrap/bootstrap.json) · [ScanNet 人工数据输出](reports/dara_revision_cpu/synthetic_scannet_bootstrap/bootstrap.json)

## R2.8 Object Removal

[`script/dara_removal_metrics.py`](script/dara_removal_metrics.py) 的 JSON manifest 包含 `kind`、`gt_provenance`，以及每个视角的 `scene`、`view`、`before`、`after`、`target_gt_mask`、`selection_projection_mask`。相对路径以 manifest 所在目录为基准。图像按 8 位 sRGB 归一化，掩码采用独立阈值，默认 0.5，0/1 二值图直接按二值解码。程序检查对齐的尺寸、输入类型、有效 RGB 范围、重复视角和独立掩码来源路径。

- **TC** 为 `|GT ∩ selected_projection| / |GT|`。目标为空时该视角的 TC 为 `null`。
- **NT-MAE** 在独立 GT 掩码的补集上，对删除前后 RGB 的逐通道绝对差求均值。GT 覆盖整幅图时该视角的 NT-MAE 为 `null`。
- JSON 和 CSV 保留逐视角指标及分子分母，汇总同时提供按有效视角等权和按有效像素汇总的值。人工图像得到 TC = 0.5、NT-MAE = 1/6。[人工删除评价](reports/dara_revision_cpu/synthetic_removal_metrics/removal_metrics.json)

历史 Bonsai 的 `removal`、`masks` 和 `rgb_masks` 各有 292 个对应视角。旧实现的 `rgb_masks` 是原图乘投影掩码，无法提供 NT-MAE 所需的未遮罩删除前 RGB。历史 `target_rgb` 与 `background_rgb` 也是单独子集的渲染。检查到部分 LERF 旧投影与独立 LabelMe 标注的查询、帧名和尺寸匹配，已用归一化 JPEG 上的 0.5 阈值计算了 10 个历史归档案例中的 26 条 TC 诊断记录，保留每项路径和协议。归档中有重复结果，因此没有合并成正式指标。NT-MAE 仍缺少可追溯的同一相机、同一选择下的未遮罩删除前后 RGB。[历史局部 TC](reports/dara_revision_cpu/historical_tc_diagnostics.json) · [旧版 Bonsai 渲染代码](evaluation/removal/base.py)

新版 `render-removal-inputs` 供 GPU 恢复后使用。它核对选择对应的原始 PLY，按同一相机输出 lossless PNG 的删除前后 RGB、投影掩码和独立 LERF LabelMe GT，并生成 CPU 评价 manifest。本轮只检查入口与语法，该渲染入口的实际运行待 GPU 恢复。

## 历史数据和安全复用

[机器可读盘点](reports/dara_revision_cpu/artifact_inventory.json)列出路径、数据范围、能查到的配置、哈希和版本信息。以下数量按找到的文件路径计，包括归档或副本。

| 数据 | 查到的证据 | 可复用范围 |
| --- | --- | --- |
| 新版 LERF 缓存 | Ramen 24,000 行 smoke bundle，2 个参考视角，验证全部六项 artifact SHA-256 | CPU 三方法 smoke 图割和相关性重放 |
| 新版 ScanNet 缓存 | scene0062_00 的 51,610 行 smoke bundle，2 个参考视角。CPU 从原始点和缓存重算 19/15/10 类，三个混淆矩阵均与历史记录逐项一致 | 原始 ID、分类和指标逻辑复核。[CPU 重放](reports/dara_revision_cpu/scannet_smoke_replay.json) |
| LERF 历史特征 | 188 个旧式裸数组路径和 6 个 Strict-v1 数组路径，涉及 LUDVIG、旧 gate/support fallback 及严格门控诊断 | 保留按其历史流水线溯源。新版 bundle 需查询无关传播特征、图及原始索引 |
| ScanNet 历史特征 | 26 个旧式裸数组路径和 2 个 Strict-v1 数组路径。十场景的 1,171 个训练视角均具备原始 `language_features/*_{s,f}.npy` | 预计算二维实例语义输入可继续进入新版准备流程。旧三维特征仅按原版本使用 |
| 二维中间缓存 | 3 个旧 manifests，每个包含 2 帧，分别为 CLIP、DINO、ScanNet | 原始记录可用于追溯。新版 prepare 的模型配置、抽取逻辑和摄影视角需要匹配 |
| 历史完整场景记录 | 56 个旧摘要或消融 CSV 路径。旧 LERF 日志可查到场景结果及部分配置，例如 68 邻居的 query diffusion；新版逐样本记录来自 smoke | 保留旧版描述性统计，未形成当前同版本的正式配对样本 |
| OpenGaussian JPG GT | 四个场景在所查 DARA、OpenGaussian、LUDVIG、CAGE 数据路径均未发现按帧分目录的对象 JPG | LabelMe JSON 可用于当前 LERF-OVS 评估。OpenGaussian 原始逐对象 JPG 独立核验 |

## CPU 验证与改动位置

42 项测试中 28 项 CPU 测试通过，14 项依赖 CUDA 的测试跳过。新测试覆盖空图与零基础边权、三种图割的能量穷举、实际边权预算、成对重采样、版本混用拒绝、渲染文件解码、投影与 GT 独立性及空区域。CPU 重放再次得到完全相同的 30 个选择数组并核验 60 个双向差集数组。[测试日志](reports/dara_revision_cpu/unittest_cpu.txt)

本轮新增 [统计入口](script/dara_bootstrap.py)、[删除评价入口](script/dara_removal_metrics.py) 和 [CPU 测试](tests/test_dara_revision_cpu.py)。修改了 [图割](diffusion/dara_cut.py)、[论文入口](script/dara_paper.py)、[特征元数据与缓存加载](utils/dara_paper.py) 和 [OpenCLIP 编码](clip_utils/openclip_encoder.py)。GPU 仍采用原有 FP16 模型，CPU 比较显式使用 FP32 文本编码。后续实际缺口为完整场景正式指标、同协议配对样本和原始 OpenGaussian 对象 JPG。

## GPU 恢复后的执行命令

以下为未来运行，使用原论文配置。每个场景构建一次特征，并让三种图割共享该 bundle。

~~~bash
set -e
export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD"
# Activate the DARA environment and select a reserved GPU before running.
export CUDA_VISIBLE_DEVICES=0
python -m pip install PyMaxflow==1.3.2

out=logs/dara_revision_r2
for scene in figurines ramen teatime waldo_kitchen; do
  python script/dara_paper.py prepare --dataset lerf --scene "$scene" \
    --config configs/dara_paper.yaml --out "$out/lerf/$scene/bundle"
  for method in fixed_gc rm_fixed_gc qsg_cut; do
    python script/dara_paper.py evaluate --task 3d --selection-method "$method" \
      --bundle "$out/lerf/$scene/bundle" --out "$out/lerf/$scene/$method"
  done
done
for control in fixed_gc rm_fixed_gc; do
  python script/dara_bootstrap.py --dataset lerf --metric miou \
    --reference "$out"/lerf/*/"$control"/metrics.json \
    --candidate "$out"/lerf/*/qsg_cut/metrics.json \
    --reference-name "$control" --candidate-name qsg_cut --out "$out/bootstrap_lerf_$control"
done
~~~

可为所有三维评估统一加上 `--opengaussian-gt /path/to/<scene>/gt`，前提是同批实验能取得全部独立 JPG 掩码。下例继续使用 LabelMe。R2.8 的 `bowl` 从独立 LabelMe 标注生成 GT，投影二值化使用论文配置阈值。

~~~bash
out=logs/dara_revision_r2
python script/dara_paper.py select --selection-method qsg_cut --query bowl \
  --bundle "$out/lerf/ramen/bundle" --out "$out/removal/ramen_bowl/selection"
python script/dara_paper.py render-removal-inputs \
  --selection "$out/removal/ramen_bowl/selection" --out "$out/removal/ramen_bowl/rendered"
python script/dara_removal_metrics.py --manifest "$out/removal/ramen_bowl/rendered/manifest.json" \
  --out "$out/removal/ramen_bowl/scores"
~~~

ScanNet 配对示例使用双门关闭、传播开启的 Case 2 作为对照，双门与传播开启的 Case 5 作为候选。定位与二维分割可从每个 LERF bundle 分别调用 `evaluate --task localization` 和 `evaluate --task 2d`，SAM 对照用同一 bundle 加 `--sam`。

~~~bash
out=logs/dara_revision_r2
for scene in scene0000_00 scene0062_00 scene0070_00 scene0097_00 scene0140_00 \
             scene0200_00 scene0347_00 scene0400_00 scene0590_00 scene0645_00; do
  for case in 2 5; do
    python script/dara_paper.py prepare --dataset scannet --scene "$scene" --case "$case" \
      --config configs/dara_paper.yaml --out "$out/scannet/$scene/case_$case/bundle"
    python script/dara_paper.py evaluate --task scannet \
      --bundle "$out/scannet/$scene/case_$case/bundle" --out "$out/scannet/$scene/case_$case/eval"
  done
done
for classes in 19 15 10; do
  for metric in miou macc; do
    python script/dara_bootstrap.py --dataset scannet --metric "$metric" --scannet-classes "$classes" \
      --reference "$out"/scannet/*/case_2/eval/metrics.json \
      --candidate "$out"/scannet/*/case_5/eval/metrics.json \
      --reference-name prop_only --candidate-name dara_gate_prop \
      --out "$out/bootstrap_scannet_${classes}_${metric}"
  done
done
~~~

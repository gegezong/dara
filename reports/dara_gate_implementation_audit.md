# DARA-Gate 实现一致性审计

> 后续工程化更新（2026-11-10）：下文保留审计当时结论。真实 CLIP/DINO 端到端验证、ScanNet 严格评估、可配置筛选和缓存来源校验的最新状态见 [实现补全报告](dara_gate_implementation_completion.md)。

审计日期：2026-11-10。依据：用户本轮给出的算法规范，未把 README 或历史实验命名当作正确性的证明。本文的“严格版”是 **strict_v1**，不是性能优化版。

## 1. 结论与证据边界

**修复前不能把当前历史实现称为符合本轮规范的 DARA-Gate。** 实际 CUDA 中两个门控确实参与特征累加，但存在支持不足时的回退、缺失绝对贡献阈值、support 按通道重复累加、非统一的支持度裁剪、跨阶段裁剪改变遮挡，以及扩展导入来源不确定等问题。

本次新增独立的 `strict_v1`，保留 `legacy` 默认及原 CUDA 绑定行为。严格版已通过 **17 项数值/配置/实际 CUDA/管线/诊断统计测试**，以及真实 `figurines` 场景 614,510 个 Gaussian、3 个视角的关联统计；本轮另补充 LERF/ScanNet 各两个视角的条件删除数量和贡献质量（第8节）。严格聚合、50% 语义集合筛选、图优化接口和最终评估渲染已在合成管线中实际调用。

**这些结果验证实现机制，不证明语义精度提高。** 真实场景诊断使用 XY+常数探针特征，分辨率 96×128；没有把探针、随机 DINO 图特征或合成文本分数标记成 CLIP/DINO 基准结果。未完成全场景基础模型特征重提取及正式 mIoU/定位精度消融，未提出或开展算法优化。用户已明确要求第一阶段自主完成、第二阶段暂不启动；本次严格遵守，没有开展正式精度消融或大规模扫描。

## 2. 三个层面及版本保全

- **预期设计**：固定 `tau_r` 与 `tau_a` 的完整射线贡献筛选，投影协方差定义的核心质量筛选，两项二值门控相乘，原始贡献聚合，可靠 support 排序筛掉最低 50%，原渲染场景不变。
- **实际实现**：以下逐项区分历史分支与严格分支；源码存在不代表所用 Python 环境正在执行该源码。
- **实验验证**：CPU 独立参考、CUDA 数值比较、合成端到端与真实几何关联统计分别记录。正式语义任务效果仍待验证。

修复前 HEAD：`a0949b5bc4854a6826d119810998b29e1b2c07ae`（support-fallback）。工作树原来已有修改、删除及未跟踪源码，不能仅凭该 HEAD 复现审计对象。已创建标签 `dara-gate-pre-audit-20261110` 指向该 HEAD；未提交部分以快照保全。

保全材料：

- [baseline.json](audit_evidence/baseline.json)：原 HEAD、源码快照路径、SHA-256。
- [pre_audit_status.txt](audit_evidence/pre_audit_status.txt)：原工作树状态。
- [pre_audit.patch.gz](audit_evidence/pre_audit.patch.gz)：原工作树相对 HEAD 的完整 tracked 差异，含二进制差异。
- `archive/audit/dara_pre_audit_20261110.tar.gz`：审计前 tracked + untracked 源码快照，SHA-256 `bde76ccdab83e1b493e55f2d1857bfd24d2afc0a00fbc3de1d3b034305fc2659`；保留 `/tmp/dara_pre_audit_20261110.tar.gz` 副本。未包含被忽略的数据集、权重、结果和编译二进制。恢复请解压到独立目录，勿覆盖当前工作树。
- [preinstalled_extensions.json](audit_evidence/preinstalled_extensions.json)：两个已有 Python 环境的扩展路径、Python 绑定文本、文件哈希。未替换这些安装副本。

历史结果仍归历史实现；新目录 `logs/dara_audited/…/strict_v1_<配置哈希>/` 才是严格版。后续实验性改进必须另设版本，不可覆盖此标识。严格版关闭两门控的 baseline 仍采用修正后的 support、统一归一化与 50% 语义筛选，**不等于原 LUDVIG/legacy baseline**。

## 3. 模块一致性总表

代码行号指本次工作树；旧实现相关分支仍保留在对应文件中。

| 算法模块 | 论文预期行为 | 实际代码位置 | 历史实现状态 | 严格版状态 | 证据 | 存在问题/限制 |
|---|---|---|---|---|---|---|
| Rendering Contribution | `w=T*alpha`；保持原 alpha compositing | `cuda_rasterizer/apply_weights.cu:314–364,451–515`；原 `forward.cu` | 正确实现且已验证（本地历史分支测试；历史安装二进制来源另议） | 正确实现且已验证 | CUDA oracle；真实 RGB 前后逐位相同 | 实际渲染含 alpha 截断、低 alpha 丢弃、透射率提前终止；不是无限连续射线 |
| Ray Gate | `w>=tau_r*max(w)` 且 `w>=tau_a`，可多个通过 | 同文件 `analyzeCUDA_apply_weights:255,378`、`renderCUDA_apply_weights:388,467` | 已实现但存在错误；其中绝对阈值为缺失实现 | 正确实现且已验证 | 后方最大值、301 个贡献者跨 CUDA 批次、多个通过、等号边界、绝对阈值测试 | legacy 在通过主阈值的贡献者不足 5 时回退到相对阈值 0.05；这不是绝对阈值 |
| Core Gate | 投影平方马氏距离核心区域，等价 `rho>=1-kappa` | 同文件 `computeCov2D_apply_weights:69`、conic `193–201`、`power:451`、strict `470` | 已实现但存在错误 | 正确实现且已验证 | 旋转各向异性、偏轴投影、核心很小仍不能回退测试 | legacy 每 Gaussian-view 核心有效像素不足 6 就完全关闭 Core |
| Dual-Axis | 原始 `w` 乘两个二值门控，拒绝不影响后续 T | 同文件 `467–480,515` | 已实现但存在错误 | 正确实现且已验证 | 四模式 oracle、真实运行数量、冗余边界 | legacy 联合的是回退门控；strict 联合固定门控 |
| Feature Aggregation | 每 Gaussian 按有效贡献累加特征及 support，安全 L2 | `utils/solver.py:8`；`utils/dara_gate.py:50,64`；CUDA `475–480` | 已实现但存在错误 | 正确实现且已验证 | 通道不变 support、多视角参考、零 support、有穷输出 | legacy `cnt` 在通道循环内累加，等于 `C*sum(w_eff)`；DINO 默认不在 uplift 后 L2 |
| Support Filtering | 图优化前按可靠支持度筛最低 50%，原渲染集合不变 | legacy `utils/solver.py:93–103`；strict `utils/dara_gate.py:39`、`utils/dara_semantics.py:29` | 已实现但存在错误 | 正确实现且已验证（合成图管线/真实索引数量） | 奇数数量、并列、全零、小集合、几何不变测试 | legacy 有 400k 门槛、600k 定额/分位配置差异，且原地裁剪 Gaussian；strict 保留 `ceil(N/2)`，并列偏好较小原 ID |
| Graph Refinement | 统一 Gaussian 索引，使用可靠语义特征 | `diffusion/clip.py:15,60,91`；`script/eval_dara_strict.py:28,61` | 已实现但存在错误（Z 默认为重新调用另一组门控） | 正确实现且已验证（合成端到端） | 实际 `GraphDiffusionCLIP`、kNN、扩散、形状和有穷检查 | 正式真实 CLIP/DINO 图质量证据不足，尚未确认 |
| 下游评估 | 使用本次特征，完整原场景遮挡，明确协议 | legacy `ludvig_clip.py:85,137,295`；strict `script/eval_dara_strict.py:44,47,56` | 证据不足，尚未确认（历史结果缺二进制/索引 provenance） | 渲染及索引路径正确实现且已验证；正式精度证据不足，尚未确认 | 合成 evaluator render 与 full-scene 参考逐位一致 | 尚无严格版正式 mIoU；ScanNet 旧脚本未迁移为 strict 评估器 |

状态“代码存在但未实际生效”的实际例子：`ludvig_uplift.py` 记录的 `support_fallback/ray_min_support/ray_floor/core_min_support` 配置值并未作为可调参数传到 CUDA，实际是 CUDA 常量。另，字符串 `feature` 直接重载缓存，整条 uplifting/门控都不执行。strict 对此直接报错，禁止给历史缓存改标签。

## 4. 从入口逐层追踪（存在性、运行调用、形状、公式、默认值、覆盖、测试）

### 4.1 配置和入口

真实旧路径：`script/lerf_uplift.sh` → `python ludvig_uplift.py` → `LUDVIGBase.__init__` → `utils.config.Config(yaml.safe_load)` → `LUDVIGUplift.__init__/uplift/save`。

旧脚本默认 `dual, tau_r=.10, kappa=.80`；两个 LERF YAML 同样 `.10/.80`。Python/CUDA 的未显式覆盖默认是 `.30/.40`。ScanNet 当前 YAML 两门控均为 false。CLI `--dara_mode/--ray_threshold/--core_coverage` 覆盖 YAML；历史浮点参数乘 100 后取整作为目录名，会发生细粒度配置目录碰撞。旧 grid 脚本缓存检测目录未包含当前 `_sp` 后缀，不能据此认定复用了对应特征。

严格入口仍支持上述 CLI，并新增 `--dara_implementation strict_v1`、`--ray_absolute`。独立配置 `configs/dara_strict_{dinov2,clip,eval}.yaml`；`utils/dara_gate.strict_config` 验证阈值范围和有限性，低层继承历史 `tau_r=.30,kappa=.40`；严格 YAML 模板沿用现有 LERF 的 `.10/.80`，双门控开启、丢弃比例 .50。仓库没有 tau_a 的既定值，**严格入口及所有严格公开 API 要求显式给定 ray_absolute**。上一轮 .01 仅留在有明确来源的历史诊断记录及合成测试中，不再作为隐式生产默认。严格输出名用完整配置 JSON 的哈希避免两位小数碰撞。

`script/run_dara_strict.sh` 令两种特征都从原始 PLY 提取，不传 `--load_ply`；随后调用独立严格评估器。严禁向旧 `lerf_uplift.sh` 直接追加 strict 参数后假定路径和 CLIP 输入仍正确，因为旧脚本仍拼接 `_sp` 并加载裁剪 PLY。

验证：配置哈希/非法参数单元测试；管线测试从 Config 动态实例化 `tests.audit_dataset.AuditDataset`，真正运行 `LUDVIGUplift.uplift/save`。

### 4.2 运行二进制与渲染贡献

审计时 `ludvig` 环境实际导入 `/remote-home/yxy/ludvig/…/diff_gaussian_rasterization`（另一个仓库）；`dara_env` 导入其 site-packages 副本。因而历史日志没有保存扩展路径/哈希时，无法追认执行了当前源码。

本次将当前源码用 CUDA 11.8 + PyTorch 2.5.1+cu118、sm_89 在本仓库 `build_ext --inplace`；所有验证显式设置本地扩展优先的 PYTHONPATH。严格 API 要求新符号 `apply_weights_v2`，旧安装不支持时 fail fast，不回退。新 `audit.json` 保存扩展路径和哈希。构建日志见 [cuda_build.txt.gz](audit_evidence/cuda_build.txt.gz)。

调用链：`utils.solver.uplifting` → strict helper → `GaussianModel.apply_weights` (`gaussian_model.py:673`) → `camera2rasterizer` → Python `GaussianRasterizer.apply_weights` (`diff_gaussian_rasterization/__init__.py:311`) → `_C.apply_weights_v2` → `applyWeightsGaussiansV2CUDA` (`rasterize_points.cu:176`) → `Rasterizer::apply_weights` (`rasterizer_impl.cu:343`) → `APPLY_WEIGHTS::preprocess/render`。

投影使用同一套 3D covariance、相机 Jacobian、二维协方差 +0.3 对角低通项和逆 conic；预处理将 Gaussian 按 tile/depth 排序。像素的 `rho=exp(power)`，`alpha=min(.99,opacity*rho)`，跳过 `alpha<1/255`；若 `T*(1-alpha)<1e-4` 则该候选不被累计，终止该射线。这与当前 RGB forward 的离散规则一致。**完整射线最大值指实际被 renderer 累计的有效贡献列表**，不是已被截断的无限高斯尾部。

形状：几何 `[N,3]`，opacity `[N,1]`，rotation `[N,4]`，投影 center `[N,2]`，conic+opacity `[N,4]`；像素特征连续 float32 `[C,H,W]`，输出累加器 `[N,C]`，support `[N,1]`，统计 int64 `[6]`。严格 API 校验关键缓冲形状、dtype、CUDA、连续性、支持的通道数与相机尺寸；不同视角通道数变化或非有限输入直接报错。

### 4.3 Ray 与 Core

分析 pass 遍历渲染贡献、完成整条射线后写入 cutoff。strict 为 `max(tau_r*top1,tau_a)`，第二 pass 才做语义累加，因此没有“用当前前缀最大值当最终最大值”的问题。历史 pass 也使用完整最大值，其错误是 top5 支持不足时改用 `.05*top1`，并缺 `tau_a`。允许多于一个 Gaussian 同时通过，两者相等都保留。

Core 直接用未乘 opacity 的空间响应 `density=exp(-d²/2)>=1-kappa`，包括 conic 的交叉项，非固定欧氏像素半径。实际采用 renderer 的投影协方差（含低通），不是未滤波的另一个椭圆。strict 不读 legacy core fallback 的结果进行判定。`kappa=1` 接受所有实际可渲染关联；kappa→0 只保留中心附近，不自动放宽。

两项判定后，仅将原始 `alpha*T` 写入累加器；无论通过与否都在公共路径执行 `T=test_T`，也不对 3DGS 参数写入。分析 pass 与累加 pass 的原始贡献计算保持一致。

### 4.4 聚合、归一化及零支持

strict `numerator[i,c] += w_eff*pixel[c]`；`support[i] += w_eff` 在通道循环外；全部视角共用原始 Gaussian ID。最终 `numerator/(support+1e-8)` 后沿 dim=1 安全 L2，零向量保持零。上层可选额外 L2 不会重新引入旧特征。空 loader、非有限特征及通道变化显式拒绝。

legacy 两分支的 `atomicAdd(cnt,contribution)` 均在通道循环内，输出是预期加权均值约 `1/C`。L2 可消去主要尺度差，故**不能据此推断旧 mIoU 一定下降**；但 support 数值不再是规范中的 support，跨模态 C 不同不可直接比较，DINO 未开启 normalize 时均值公式不符。C=3 与 C=1 的实际 CUDA 测试确认此问题；旧行为留作对照。

### 4.5 支持度筛选和索引

legacy 只有配置 prune 且 `N>400000` 时才裁剪。LERF DINO 保留 600,000 个；CLIP 无 prune；ScanNet 使用 .50 分位但门控关闭。float 分支严格 `support>quantile`，并列可能保留少于 50%；int 分支可能重排 ID。调用 `gaussian.prune_points_noopt` 原地修改模型，旧 shell 又把该 PLY 传给 CLIP，后续贡献及遮挡均基于裁剪场景。原始磁盘输入 PLY 通常未被覆盖，但这不等于后续渲染场景不变。

strict 所有特征始终在完整场景提取。`select_support` 不使用 400k 限制；按 support 降序稳定排名，丢弃 floor(N/2)，并列较小原 ID 优先，再按原 ID 排序；保存 `semantic_indices.npy`。全零仍按同样规则保留一半零特征，这符合数量规范，但不代表这些节点获得了可靠观测。3 个视角的诊断多数节点确实无观测，不应用它评估完整语义任务。

`features.npy` 和 `support.npy` 保持完整 N 行；`gaussians.ply` 保持原始集合。严格评估器校验 geometry hash（含顺序）、camera hash、配置、support 一致性，然后统一以 DINO support 的一组 keep 选择 CLIP/DINO。相同相机/几何/门控在理论上与通道数无关；原子加法允许微小浮点差，比较容差 rtol=2e-4, atol=2e-5。不分别筛完后按“数组长度相同”推断索引相同。

### 4.6 Graph Refinement 与最终评估

旧路径：`script/lerf_eval.sh` → `LUDVIGCLIP.compute_relevancies` 读 CLIP 文件 → `run_diffusion` → `GraphDiffusionCLIP.precompute_weights` 读 DINO → kNN/扩散 → `evaluate_lerf/evaluate_relevancy`。路径由脚本/参数决定，类名不证明数据由门控生成。旧 `compute_Z` 重新 `gaussian.apply_weights`，不传实验门控配置，因此默认启用 `.30/.40` 历史双门控；包括“baseline”评估也可能如此，且在已经裁剪的模型上统计。Z 用于 logreg sample_weight。

strict 的 `GraphDiffusionCLIP` 接收已筛选的 `dino_features` 和 `reliable_support`；Z 等于 gated support / 视角数，不重新统计或回退。图仅看到 semantic_copy，原对象保留给 render。最终 relevance 根据原 ID scatter 回 N 行，其余值为零，仍使用**全部原 opacity 和几何**渲染。被语义筛掉的 Gaussian 仍参与遮挡。可视化保存也避免调用旧 `save_features` 重载未选索引的缓存。

验证覆盖实际 kNN、图权重、稀疏扩散和严格 evaluator 的 render；没有运行真正的 CLIP 文本编码+完整 LERF 标注评分。历史 GraphDiffusion 的常量 relevance、空阈值集合、退化 logistic seeds 仍可能失败，严格 evaluator 对非有限最终输出报错，不伪造分数。本次未改变图算法。

ScanNet `script/eval_scannet.py:214` 按原 PLY/标签和路径读特征，并另做 opacity<.1 屏蔽；它不是此处的 LERF 图管线，不能将 LERF strict 兼容验证外推成 ScanNet 已验证。

## 5. 门控数学重叠：理论、单元测试、真实统计

opacity∈[0,1]、T∈[0,1] 且 `alpha=min(.99,opacity*rho)<=rho`，故 `w=T*alpha<=rho`。若 Ray 开启且 `tau_a>=1-kappa`，则 Ray 通过 ⇒ `rho>=1-kappa` ⇒ Core 通过。即使 tau_r 改变，此蕴含仍成立；当 Ray 关闭时，不应用此结论。kappa 是理想连续二维高斯椭圆内的概率质量，不是离散可见权重保留率。

- CPU 随机 10,000 组合法 T/opacity/rho 验证蕴含。
- CUDA 同时测试非冗余与冗余参数，记录 `ray_pass_core_reject`。
- 真实场景四模式及冗余配置使用同一几何、相机、探针。各模式分母都是 3,445,367 个原始有效关联，证明语义选择没有改变候选渲染过程。

| 模式 | tau_r | tau_a | kappa | Ray 通过 | Core 通过 | 联合通过 | Ray 通过但 Core 拒绝 | 总 support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strict baseline（均关闭） | .30 | .01 | .40 | 3,445,367 | 3,445,367 | 3,445,367 | 0 | 36,851.211 |
| ray | .30 | .01 | .40 | 191,313 | 3,445,367 | 191,313 | 0 | 19,976.998 |
| core | .30 | .01 | .40 | 3,445,367 | 356,881 | 356,881 | 3,088,486 | 10,409.466 |
| dual | .30 | .01 | .40 | 191,313 | 356,881 | 55,903 | 135,410 | 7,625.748 |
| 冗余边界 dual | .30 | .60 | .40 | 1,414 | 356,881 | 1,414 | **0** | 1,030.675 |

关闭的门控统计为恒真。所有运行的 `weight_exceeds_rho` 为 0；输出均 finite，零 support 的特征为零；均返回 307,255 个语义索引；几何 hash 不变，前后 RGB 完全相同。dual 的额外拒绝并非精度提高的充分证据。

原始证据：[real_scene.json](audit_evidence/real_scene.json)、[real_scene_run.txt](audit_evidence/real_scene_run.txt)。场景 PLY SHA-256 `0cbf033e4cd85d8a4ccec95542a648dfdf915d3ade039bb2f0f2814d33d430ea`；三个视角为 frame_00001/2/3。扩展 SHA-256 `04ed39fe260e584a2bf72f5dcffbec8ec26f7c51c9541879d0e53a4e0657601c`。

## 6. 最小复现命令与测试清单

在仓库根目录，环境可自行替换；本次使用 GPU 3（CUDA_VISIBLE_DEVICES 后是进程内 GPU 0），未停止其他 GPU 任务。

```bash
# 本地构建，不 pip install 到其他环境
(cd gaussiansplatting/submodules/diff-gaussian-rasterization && \
 CUDA_HOME=/usr/local/cuda-11.8 MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.9 \
 /root/miniconda3/envs/dara_env/bin/python setup.py build_ext --inplace)

export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD"
CUDA_VISIBLE_DEVICES=3 /root/miniconda3/envs/dara_env/bin/python \
 -m unittest discover -s tests -p 'test_dara*.py' -v

CUDA_VISIBLE_DEVICES=3 /root/miniconda3/envs/dara_env/bin/python \
 script/audit_dara_runtime.py --views 3 --height 96 --width 128
```

[all_tests.txt](audit_evidence/all_tests.txt)：14 tests / OK。包括：支持度稳定排序并列/小集合；归一化和非有限防护；配置身份；重叠定理；四模式与各向异性；early termination/alpha cutoff；301 贡献者跨批次完整 max；偏轴投影协方差；核心不回退/重叠边界；多贡献者及绝对阈值等号；多视角 solver/零支持/不改几何；通道不变性及历史 bug 对照；历史 Ray/Core 回退与严格版分离测试；配置→动态 loader→真实 CUDA→保存重载→语义索引→实际 graph→最终原场景渲染的集成测试。

合成 oracle 独立用 NumPy 投影 covariance/Jacobian、逐像素逐深度循环计算，不调用被测门控函数生成预期结果。测试中的图语义分数为诊断输入，不是模型实验结果。

正式实验入口（**已准备但按用户要求暂停；参数及协议必须显式给定**）：

```bash
CUDA_VISIBLE_DEVICES=3 DARA_PYTHON=/root/miniconda3/envs/dara_env/bin/python \
 bash script/run_dara_strict.sh "$SCENE" "$MODE" "$TAU_R" "$TAU_A" "$KAPPA" "$PROTOCOL"
# 将第二参数改为 baseline / ray / core / dual，其他配置及协议保持一致。
```

该命令分别重提 DINO/CLIP（原始全场景）、保存可靠 support/索引/配置/二进制证据，随后仅执行调用者明确指定的 LERF 2D 或 3D protocol（runner 不自动选定协议），无 SAM。完整 N×512 CLIP 特征和 DINO 模型会占用较多显存；本轮没有把低分辨率诊断或已有历史特征挪作正式结果。

## 7. 后续实验放行条件与尚未完成事项

1. 核心固定门控机制已获得数值、真实 CUDA 与真实几何统计证据，可开始明确协议下的新特征重提取；不能据此追认历史结果。
2. 按用户要求暂停正式阶段；已调查并记录项目真实场景、划分、分辨率、指标及历史网格，详见 [现有配置清单](dara_gate_current_experiment_inventory.md)。实验矩阵及参数范围在审计后再确定。
3. 同一实验中保留 50% 的规则、全场景渲染、基础特征提取方法及 graph 参数保持一致；对比 legacy 另列一组，不能把多个实现修正造成的差异全部归因于 gating。
4. 正式报告记录 support 分布、Ray/Core/联合关联数、零支持率及 core 额外拒绝量，并在 `tau_a>=1-kappa` 区域明确标记数学冗余。
5. 真实基础模型端到端精度、全数据集统计、参数敏感性和性能优化 **未完成，结论待实验**。ScanNet strict 评估兼容性未宣称完成。

已保留旧代码分支、旧安装环境与历史结果；未把发现的研究假设写成实验结论。

## 8. 第一阶段补充：Core 的条件删除数量与贡献质量

本节按用户最新要求补充；**不开展正式精度消融**。本次只用现有 figurines 与 ScanNet 当前评估默认 scene0140_00，各两个已有视角，诊断尺寸 96×128，完整原 Gaussian 集合、单通道常数特征。tau_r=.10、kappa=.80 读取各自原 YAML；tau_a=0 为显式诊断选择（停用绝对筛选以隔离已有相对阈值配置），另用理论边界 tau_a=1-kappa 检查冗余。ScanNet 原 YAML 默认门控关闭，本诊断显式分别打开各 gate 以验证机制，并未改动原 YAML。

令 A_R 为 Ray 通过集合、A_D=A_R∩A_C。分别统计：

- 关联删除比例：`(|A_R|-|A_D|)/|A_R|`。
- 渲染贡献删除比例：`(sum_{A_R}w-sum_{A_D}w)/sum_{A_R}w`。

分母均为 **Ray 通过部分**，不是全部原关联；全部数值在 Support Filtering 之前计算，使用原始 `w=T*alpha`。贡献质量由同几何/相机/参数的 Ray-only 和 Dual 的 support 求和得到，CUDA float32 原子累计后用 float64 reduction。不是对归一化 feature 求和，也不是按关联数量近似质量。空分母返回 null；逐视角和总量加权 pooled 分别保存，不把百分比直接平均。

| 数据/视角 | Ray 关联数 | Core 额外删除数 | 额外删除关联比例 | Ray 贡献质量 | 删除贡献质量 | 删除贡献比例 |
|---|---:|---:|---:|---:|---:|---:|
| figurines / frame_00001 | 181,573 | 82,495 | 45.43% | 9579.849 | 2546.377 | 26.58% |
| figurines / frame_00002 | 185,984 | 85,251 | 45.84% | 9590.515 | 2585.208 | 26.96% |
| figurines / pooled | 367,557 | 167,746 | **45.64%** | 19170.363 | 5131.585 | **26.77%** |
| scene0140_00 / 0 | 128,833 | 71,248 | 55.30% | 10441.561 | 3706.914 | 35.50% |
| scene0140_00 / 20 | 127,869 | 70,511 | 55.14% | 10449.694 | 3680.083 | 35.22% |
| scene0140_00 / pooled | 256,702 | 141,759 | **55.22%** | 20891.255 | 7386.996 | **35.36%** |

两个场景在冗余边界下均为 **0 个额外删除关联**；质量差仅有浮点原子舍入残差，pooled 相对残差分别约 -1.32e-8 和 -1.90e-10，并非实际负删除。JSON 保留带符号原始残差，不隐藏为精确零。所有四模式原贡献关联总数相同，几何 hash 和逐视角 RGB 逐位不变。首次运行曾用不合理的 numerator/support bitwise 相等断言；独立原子序列出现最大相对误差 2.81e-7，诊断检查改为数值容差，保留 [首次日志](audit_evidence/incremental_first_attempt.txt)，没有修改门控算法。

证据：[LERF 逐视角及 pooled](audit_evidence/incremental_lerf.json)、[ScanNet 逐视角及 pooled](audit_evidence/incremental_scannet.json)、[最终 17 项测试](audit_evidence/stage1_tests.txt)。新增脚本 `script/audit_dara_incremental.py` 复用本仓库 CUDA；ScanNet 复用 `readCamerasFromTransforms`，临时 JSON 仅限取前两个训练帧，不修改数据源或正式划分。

复现本节（诊断值不等于正式推荐值）：

```bash
export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD"
CUDA_VISIBLE_DEVICES=3 /root/miniconda3/envs/dara_env/bin/python script/audit_dara_incremental.py \
 --scene dataset/lerf_ovs/figurines --config configs/lerf_clip.yaml --ray_absolute 0 \
 --views 2 --height 96 --width 128 --out reports/audit_evidence/incremental_lerf.json
CUDA_VISIBLE_DEVICES=3 /root/miniconda3/envs/dara_env/bin/python script/audit_dara_incremental.py \
 --scene dataset/scannet/scene0140_00 --config configs/opengaussian_scannet.yaml --ray_absolute 0 \
 --views 2 --height 96 --width 128 --out reports/audit_evidence/incremental_scannet.json
/root/miniconda3/envs/dara_env/bin/python script/audit_dara_inventory.py
```

## 9. 完成第一阶段后的五项答复

1. **是否完整正确实现？** 历史默认 legacy 不符合固定门控规范。独立 strict_v1 核心固定门控、有效贡献聚合、50% 语义筛选已通过数值与真实 CUDA 验证；图/最终渲染为合成端到端证据。不能宣称所有旧入口及所有数据集下游评估都已严格实现。
2. **两个门控是否真正生效？** 是：strict CUDA 累加器受两个判定控制；合成验证一路到保存重载、图与最终 render；两类真实场景均记录 Core 的非零额外删除数/质量。原 ScanNet baseline 配置本就关闭 gates，不能据名称认为默认启用。
3. **冗余与代码错误？** tau_a≥1-kappa 的冗余已理论/单元/真实运行三重验证。已证实历史 fallback、缺绝对阈值、support×C、裁剪改变遮挡等偏差；新发现十个现有 ScanNet 场景的 50% 筛选全部被 400k 门槛跳过。
4. **修复及待解决项？** strict 修复保留旧分支；本轮撤销无既定来源的隐式 tau_a，要求显式协议。待解决的是正式 ScanNet 筛选后评估策略/原索引回填、图退化边界、真实基础模型全量精度、Matched-Retention 的定义与实现，以及0/25/75%比例贯通；本次未擅自改其研究设计。
5. **下一步需要哪些配置？** 详见 [现有数据与配置清单](dara_gate_current_experiment_inventory.md) 第4节：现有场景子集/划分、协议、tau_a、扫描范围、对照的保留量单位/范围、支持度比例贯通、固定模型与图参数、种子/重复数/输出 provenance。用户明确第二阶段暂停，因此未执行这些实验。

正式实验仍暂停；本节全部小规模数据只用于机制诊断，不能作为论文性能结果。

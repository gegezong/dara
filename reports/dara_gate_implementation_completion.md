# DARA-Gate 严格版工程补全与真实数据验收

日期：2026-11-10。本轮开始 HEAD：`dee05fa09af77e0821f2b65d20c8d09549e18ed2`。承接[原一致性审计](dara_gate_implementation_audit.md)及[实际配置清单](dara_gate_current_experiment_inventory.md)，历史结论按其发生版本保留。

2026-11-11完成交付核对：最终分块版本2D/3D均通过，记录在 `completion_evidence/runs/lerf_final_2d` 与 `lerf_final_3d`。修复strict配置保存的Python对象标签，改为普通安全YAML，并在管线测试实际重载断言；早期smoke的原配置文件保留原样，复现可用统一脚本保存的普通输入YAML和audit中的参数。

## 1. 结论及验证范围

**独立 `strict_v1` 已具备完整门控、可靠聚合、可配置语义筛选、保存重载和真实数据评估链路。历史默认 `legacy` 保留，不能把所有旧实验笼统称为严格 DARA-Gate。** 本轮未重新实现已验证的 CUDA 核心，未新增门控或修改 RGB compositing。

- **预期设计**：完整有效射线最大贡献的 Ray Gate、renderer 投影椭圆的 Core Gate、原贡献乘双二值门控、可靠 support 聚合/L2/筛选。
- **实际实现**：严格入口使用本仓库 `apply_weights_v2`；二维缓存命中后仍重做 CUDA 聚合。最终 LERF 图及 ScanNet 分类使用这批输出。
- **实验验证**：26项测试通过；真实 figurines CLIP/DINOv2 和 scene0140_00 已完成小规模端到端 smoke test。验证形状、索引、有限数值、完整遮挡及评分分母。**诊断不证明精度提升，不是正式消融或论文性能结果。**

LERF 的2D定位和3D物体选择分别运行、分别保存，使用两uplift视角、一原尺寸标注视角。ScanNet使用现有二维语言特征及19类文本特征，没有冒称重新执行其二维模型特征预处理。

## 2. 已有核心和本轮补全

| 模块 | 实际文件与函数 | 本轮处理、状态及证据 |
|---|---|---|
| Contribution / Ray / Core / Dual | `gaussiansplatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/apply_weights.cu` 的 analyze/render | **保持已验证核心不变**。正确实现且已验证：完整射线、多贡献者、跨批次、各向异性、边界、RGB测试 |
| 聚合/L2/support通道独立 | `utils/dara_gate.py` 的 normalize_aggregate/uplifting_strict；`utils/solver.py` | 保持公式，传入新筛选比例。正确实现且已验证：零支持、多视角、通道不变测试 |
| 模式与支持度筛选 | `utils/dara_gate.py` 的 strict_config/select_support；`ludvig_uplift.py` | 新接通absolute及可配置比例；五模式×四比例实际CUDA测试、20个配置标识互异 |
| 扩展来源与缓存 | `utils/dara_artifacts.py` 的 local_extension_info/input_manifest/PixelCache；`script/build_dara_strict.sh` | 新增本地路径、源码/二进制哈希及Torch/CUDA构建检查；错源、过期、缓存破坏均拒绝 |
| 原场景与相机 | `ludvig_uplift.py` 的 init_gaussians；`utils/dara_cameras.py` | strict原PLY只读加载、复用原相机变换，解决ScanNet误入训练Scene初始化的失败 |
| 真实基础特征 | `predictors/dino.py`、`predictors/clip.py`、`clip_utils/openclip_encoder.py` | strict DINO显式eval与零方差保护；CLIP本地checkpoint及分批编码；legacy默认保留 |
| 保存重载与映射 | `utils/dara_artifacts.py` 的 save_bundle；`utils/dara_semantics.py` | strict_bundle_v2：全N行features/support、显式原ID、keep、完整PLY及哈希；拒绝旧无来源bundle |
| 图优化 | `diffusion/clip.py` 的 compute_Z/precompute_weights/construct/precompute_similarities | 真DINO及gated support；Z除以uplift视角数；边界保护和等价分块距离；正常图参数不变 |
| LERF评估 | `script/eval_dara_strict.py` 的 init_gaussians/render/run_diffusion/evaluate | 两模态共用DINO可靠support索引，scatter回原全场景；真实2D/3D、原ID选择导出 |
| ScanNet评估 | `utils/dara_scannet.py`、`script/eval_scannet_strict.py` | 新全顶点评估、精确xyz顺序校验、未预测弃权计错、原19类及opacity约定 |
| 运行脚本 | `script/run_dara_pipeline.py`、`script/run_dara_strict.sh`、`script/run_scannet_strict.sh` | 真实运行、命令日志、唯一tag、完成标记；已存在结果拒绝覆盖 |

### 数学对应

离散有效贡献为 `alpha=min(.99,opacity*exp(power))`、`w=T*alpha`，保留renderer的 `alpha<1/255` 跳过及原提前终止规则。`power=-d²/2`使用实际投影conic，包含交叉项与协方差低通。分析pass完成完整有效射线后计算 `max(tau_r*max(w),tau_a)`；累加pass判定 `w>=cutoff` 和 `exp(power)>=1-kappa`，允许多个Gaussian通过。

仅通过的关联把**原w**写入分子及support，support在通道循环外；拒绝不改变共同路径上的T更新。最终 `[N,C]` 为 `L2(sum(w_eff*f)/(sum(w_eff)+1e-8))`，零支持保持零。本轮CUDA与原RGB forward无改动。

`tau_a>=1-kappa`冗余保留并明确发出警告，不偷偷调阈值。理论、CUDA及真实几何贡献质量证据见[原审计第8节](dara_gate_implementation_audit.md#8-第一阶段补充core-的条件删除数量与贡献质量)：96×128探针中Core在Ray后额外删除 figurines 45.64%关联/26.77%贡献，ScanNet 55.22%关联/35.36%贡献；冗余边界额外删除关联为0。这些视角及分辨率与本轮smoke不同，不能混算。

本轮192×256真实特征dual也记录实际筛选：figurines Ray通过1,575,735、Core追加拒绝604,013；scene0140_00 Ray通过950,099、Core追加拒绝503,744。CLIP/DINO关联统计相同，`weight_exceeds_rho=0`。这不是语义错误率。

### 支持度、索引和图边界策略

丢弃 `floor(N*fraction)`，默认.5，可设0/.25/.5/.75及合法区间内其他值。按gated support稳定降序，并列偏好较小原ID，再按原ID排列keep；无400k门槛。全零仍遵循数量规则，保留不表示已有可靠观测。完整渲染模型不被原地裁剪。

CLIP/DINO均在原N个Gaussian提取。评估校验几何、相机、门控及support近似一致（原子加法舍入容差），统一使用DINO keep，避免分别排名后的行错位。图接收 `[K,40]` DINO与 `[K]` support；Z除以**uplift**视角数，不重算legacy support。

strict对常量relevance、无种子、有效回归样本只有一类、空/单节点显式处理。单一有效回归类别保留已观测二值种子、未支持节点为0，记录 `degenerate_queries`；空集合跳过图、回填零并按原GT评分。这是边界策略，不是精度提升结论。

共享GPU显存故障定位到原图的 `N×K×C` 距离临时张量。strict改为每4096节点计算相同范数，仍输出完整 `[N,K]`，未减少节点、邻居或迭代。跨块边界逐位等价测试通过；最终真实运行通过。legacy仍用原计算。

## 3. ScanNet评估协议

独立标识：`strict_full_scene_abstain_v1`。原 `script/eval_scannet.py` 内容与历史入口保持不变。

1. 原PLY xyz与原GT逐元素、逐行必须相同；同长度但乱序拒绝。未来不同顺序数据必须提供可验证映射，不能取消断言。
2. 保留原19类 `1,2,3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36`，复用原calculate_metrics；保留 `opacity<.1` GT屏蔽及非目标类忽略。
3. 固定输出 `[N]`。被筛除、零support或零特征为label0（未预测），不让零向量argmax成为第一类。**不按keep/support再屏蔽GT**；有效GT上的未预测点进入FN及总体准确率分母。
4. scene0140_00共372,941点；dual/.5保留186,471，absolute/.75保留93,236；两次有效GT分母都是220,993，未预测有效GT分别209,063/207,324。只取两个视角，不能推断全视角性能。
5. legacy零特征argmax和strict弃权是明确协议差异，隔离记录、不可混报。这两次模式及比例不同的smoke不是公平性能比较。

证据：[dual元数据](completion_evidence/scannet_dual_evaluation.json)、[absolute元数据](completion_evidence/scannet_absolute_evaluation.json)、[运行日志](completion_evidence/scannet_eval.txt)、[统一入口](completion_evidence/scannet_runner.txt)。测试覆盖弃权不缩分母、空选择、opacity原规则与乱序拒绝。

## 4. 真实数据端到端证据

| 诊断 | 输入规模 | 结果及证据 |
|---|---|---|
| figurines真实特征 | 原614,510点；frame_00041/frame_00105；本地DINOv2 ViT-g/14+PCA40、CLIP ViT-B/16 512维；uplift192×256 | 全N行、307,255共同语义节点；[DINO提取](completion_evidence/lerf_dino_uplift.txt)、[CLIP提取](completion_evidence/lerf_clip_uplift.txt) |
| LERF 2D | frame_00041原728×986、17查询；原图64邻居/200迭代/logreg=.001 | 图、文本、原渲染及原metric真实执行；finite、RGB逐位不变；[日志](completion_evidence/lerf_eval_2d.txt)、[原始指标](completion_evidence/lerf_2d_metrics.json) |
| LERF 3D | 同真实bundle，独立先3D阈值再渲染协议 | [日志](completion_evidence/lerf_eval_3d.txt)、[原始记录](completion_evidence/lerf_3d_metrics.json)；不与2D合并 |
| ScanNet | 原372,941点；相机0、100；现有_s.npy/_f.npy；uplift192×256 | `[372941,512]`有限、GT原顺序精确匹配、全顶点回填评分完成 |
| 最终统一入口 | ScanNet absolute/.75；LERF dual/.5（同真实二维cache再执行门控） | ScanNet及最终分块LERF均完成；[LERF最终日志](completion_evidence/lerf_chunked_runner.txt)，准确命令/产物见运行manifest |

dual用原严格模板tau_r=.10、kappa=.80和**显式诊断tau_a=0**；absolute的.01也仅为接口诊断，均非正式推荐值。二维基础模型在原图提取，192×256是uplift投影/插值尺寸；最终LERF使用原标注尺寸。

四场景路径及全部标注相机实际加载：figurines614,510点、ramen583,990点、teatime1,964,241点、waldo_kitchen1,670,589点。见[兼容性JSON](completion_evidence/lerf_scene_compatibility.json)及[加载日志](completion_evidence/scene_compatibility.txt)。后三场景未做完整特征/图/评分，不把相机检查称为四场景端到端验证。

smoke指标仅保留作可执行输出，没有据此优化参数或写论文性能结论。

## 5. 测试、失败和原功能保护

[测试日志](completion_evidence/tests.txt)：26项通过，实际CUDA未跳过。覆盖原机制测试及模式/比例、缓存、扩展、弃权分母、图边界、SAM重复和分块等价。QSG-Cut在合成图实际执行两次，输出有限。

保留的失败记录：

- [首次ScanNet失败](completion_evidence/scannet_initial_load_failure.txt)：旧Scene试写训练模型目录；strict改为只读原PLY及原相机加载，没有修改标签。
- [3D重跑OOM](completion_evidence/lerf_final_3d.txt)：共享GPU其他进程约18GiB，原图临时分配约2.98GiB失败。无分块统一入口重跑也保留失败日志；后续等价分块真实运行通过。未终止他人进程或降低图参数。
- 本地数据磁盘0可用空间，大型本轮产物移入 `/tmp`并保留链接；新增可选artifact_root。未清理历史数据。

QSG、提取、编辑、palette等12个原文件哈希与开始一致，见[保护校验](completion_evidence/protected_sources_check.json)。新增严格评估可调原QSG，选择导出原场景ID。**旧应用不会自动理解strict bundle**；调用时使用原接口/原ID，不能把subset行号当原ID。本轮未做完整编辑UI/颜色视觉回归，证据为源码不变及QSG合成执行。

SAM保留原逐次评估取平均：默认3次，strict显式 `--sam`并要求原SAM配置；3D+SAM仍拒绝，无SAM一次。重复次数/均值测试通过；**真实SAM模型端到端未运行**，与无SAM验证分开。

## 6. 配置、脚本及复现

本机已验证Python3.11、Torch2.5.1+cu118、CUDA11.8。构建默认sm_89适用本机；其他GPU需显式设置TORCH_CUDA_ARCH_LIST并重新构建。

```bash
export DARA_PYTHON=/root/miniconda3/envs/dara_env/bin/python
export CUDA_HOME=/usr/local/cuda-11.8
bash script/build_dara_strict.sh
export PYTHONPATH="$PWD/gaussiansplatting/submodules/diff-gaussian-rasterization:$PWD"
CUDA_VISIBLE_DEVICES=1 "$DARA_PYTHON" -m unittest discover -s tests -p 'test_dara*.py'

# 诊断复现；选择空闲GPU和新tag，不覆盖已存在结果。
CUDA_VISIBLE_DEVICES=1 bash script/run_dara_strict.sh \
 figurines dual .10 0 .80 2d review_smoke_001 --smoke \
 --support_drop_fraction .5 --pixel_cache logs/dara_completion_pixel_cache \
 --artifact_root /tmp/dara_review_artifacts
CUDA_VISIBLE_DEVICES=1 bash script/run_scannet_strict.sh \
 scene0140_00 dual 0 review_scannet_001 --smoke --support_drop_fraction .5 \
 --artifact_root /tmp/dara_review_artifacts
```

- 五模式为baseline/ray/core/dual/absolute；uplift用 `--dara_mode`，统一脚本用 `--mode`，YAML用 `dara.mode`，CLI优先。absolute设置tau_r=0、关闭Core。
- `configs/dara_strict_examples/`提供五模式×四比例20个ScanNet YAML；相同dara块可用于CLIP/DINO。正式模板不补造tau_a默认值，必须显式传入。
- 模板tau_r=.10、kappa=.80、drop=.50；低层继承默认仍.30/.40。正式调用应明确配置。默认50%不是最优结论。
- `--protocol 2d/3d`明确区分；QSG需 `--qsg_cut --eval_config configs/lerf_eval_qsg.yaml`；SAM需原SAM配置且只限2D。本轮未展开这些正式对照。
- `--smoke`限制两uplift、一LERF标注视角、192×256uplift；移除会启动全量，本轮未执行。
- 像素缓存键包含源图/ScanNet特征、checkpoint/config、相机投影、提取源码、种子。缓存只保存2D输入，门控每次实际计算。
- 结果键包含像素身份、几何、完整门控/筛选配置与扩展哈希；另用唯一tag及协议隔离。bundle记录原ID、support、keep、dtype/shape/hash、输入/源码/扩展；audit.json最后写入作为完成标记。
- `logs/dara_pipeline/<scene>/<run_tag>/commands.json`记录准确命令；所有阶段成功才生成complete.json。评估记录协议、源码哈希和bundle审计哈希。开发早期与后来加mode字段的配置hash不同，原元数据保持原样。

## 7. 版本和产物保全

开始时用户已有未提交改动，保存于[状态](completion_evidence/pre_completion_status.txt)、[tracked补丁](completion_evidence/pre_completion.patch.gz)、[基线](completion_evidence/baseline.json)。只提交本轮修改/测试/报告，用户原修改、删除及原未跟踪应用源码不纳入本轮提交；不push。

原ludvig_clip.py的QSG接口和未跟踪diffusion/qsg_cut.py是当前入口依赖。**仅checkout本轮commit不能自动恢复用户此前全部本地功能。** 已保存[现有依赖源码快照](completion_evidence/required_existing_sources.tar.gz)与[校验](completion_evidence/reproduction_snapshot.json)，在独立checkout恢复这些依赖、现有数据/权重并重新构建即可复现当前来源；不要覆盖工作目录。原完整审计快照也保留在archive/audit。

大型数组、模型、数据不入Git。[artifact_locations.json](completion_evidence/artifact_locations.json)记录移动路径和哈希；最终 `/tmp/dara_completion_final` 产物另登记于[运行manifest](completion_evidence/run_manifest.json)。**/tmp不是持久归档**，长期保存须迁入足够空间的持久磁盘。源码、命令、测试、小型元数据与运行摘要进入版本控制。

## 8. 正式实验条件与未决项

核心、五模式、四比例、缓存身份、两类真实数据和全GT评估接口已有工程基础；**正式实验方案尚未锁定，本轮停止，不自动进入消融**。仍需确定：

1. 从现有LERF四场景/ScanNet十场景选择范围和全视角设置；不重划数据。原ScanNet train/test图像重合仍需正式协议说明。
2. LERF2D/3D/SAM分别采用的原配置和重复次数；QSG是否另列，禁止混合协议。
3. tau_a及tau_r/kappa范围，明确冗余区域，不依据smoke指标选值。
4. Matched-Retention匹配单位/范围、并列/随机策略尚未定义实现；absolute不等于公平匹配。
5. 固定模型、像素输入、种子、图及评价设置，正式执行各比例；本轮没有完整精度消融。
6. 百万级全视角的显存、时间、磁盘预算和持久输出；小视角通过不保证所有全量场景资源足够。
7. 新ScanNet弃权与图退化策略应随结果明确记录；真实SAM和完整应用视觉回归尚未验证。

**回答原问题：strict_v1的Ray/Core确实作用于最终语义输出且经真实路径验证；历史实验必须逐个核验配置、二进制和产物来源，不能追认为strict。数学冗余如实报告，旧偏差保留为legacy对照；性能收益仍是研究假设。**

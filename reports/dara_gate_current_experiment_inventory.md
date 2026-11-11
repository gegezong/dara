# DARA-Gate：现有数据、配置和正式实验待定项

> 后续工程化更新（2026-11-10）：下文保留审计当时结论。真实 CLIP/DINO 端到端验证、ScanNet 严格评估、可配置筛选和缓存来源校验的最新状态见 [实现补全报告](dara_gate_implementation_completion.md)。

本清单来自仓库文件及本地数据的只读调查，不是新制定的实验矩阵。按用户最新指令，正式消融、参数扫描和支持度比例扫描均暂停。机器可读证据：[project_inventory.json](audit_evidence/project_inventory.json)。

## 1. LERF-OVS 实际配置

本地场景与 `script/dual_grid_search.sh` 的已有场景列表一致；以下没有补造场景。`CamScene` 调用 `Colmap_hw(...,eval=False)`，提特征使用全部按 image_name 排序的 COLMAP 相机；评估遍历 label JSON 中的视图。此调用链没有启用每八张留一张的分割，不能把未启用的 reader 参数当成实际划分。

| 场景 | 现有脚本 H×W | 实际标注视图数 |
|---|---:|---:|
| figurines | 728×986 | 4 |
| ramen | 731×988 | 7 |
| teatime | 730×988 | 6 |
| waldo_kitchen | 725×985 | 5 |

配置与评估实况：

- `configs/lerf_{clip,dinov2}.yaml` 和 `script/lerf_uplift.sh`：双门控，tau_r=.10、kappa=.80；没有 tau_a。Python/CUDA 低层历史默认 .30/.40 与脚本不同。
- DINO 使用已有 vitg14 checkpoint，PCA=40；CLIP=512 维、现有滑窗提取。DINO 旧配置保留最多 600,000 个 Gaussian；CLIP 旧配置不另裁剪。
- `configs/lerf_eval.yaml`：kNN=64，迭代=200，feature_bandwidth=.5，reg_bandwidth=2，logreg=.001；direct cutoff=.5、smooth=5；diffusion cutoff=0、smooth 未设置（函数默认 None）。
- `ludvig_clip.py:evaluate_lerf`：平均 query-mask IoU、框内最大响应定位准确率，以及 IoU **严格大于** .25 的比例 Acc@0.25，均以百分数输出。该 Acc@0.25 不是 ScanNet 的平均类别准确率。默认 Otsu；zero relevance 分支记 IoU=0。
- `script/lerf_eval.sh` 默认不传 `--eval_3d`，即原有 2D 渲染后阈值协议；3D object-selection 是显式可选分支，在渲染前先对逐 Gaussian relevance 二值化。两者不能混报。
- SAM 由另一个 YAML 启用：`lerf_eval_sam.yaml` 实际 kNN=32、reg_bandwidth=.025、direct cutoff=.93、diffusion cutoff=.01，已经不只是打开 SAM。旧 shell 传 n_runs=5；无 SAM 分支并不重复五次独立精度评估。
- 本次不选定 2D/3D/SAM 为新的论文协议。严格 runner 已取消默认强制 `--eval_3d`，必须显式选择协议且结果目录包含协议名。

## 2. ScanNet 本地数据与索引核验

下面 10 个场景来自 README:271 的已有列表，且全部在 `dataset/scannet` 实际存在。`script/eval_scannet.py` 当前真正默认仅为 scene0140_00；help 字符串仍写 scene0062_00，属于文档与默认不一致。不能把注释中的十场景列表当成默认全部执行。

| 场景 | Gaussian / 标签顶点数 | train 帧数 | test 帧数 | 共同图像数 | 原 PLY xyz 与 GT 顺序 | 旧 50% 筛选生效？ |
|---|---:|---:|---:|---:|---|---|
| scene0000_00 | 81,369 / 81,369 | 279 | 279 | 279 | 逐元素完全一致 | 否：N≤400000 |
| scene0062_00 | 51,610 / 51,610 | 37 | 37 | 37 | 逐元素完全一致 | 否：N≤400000 |
| scene0070_00 | 109,380 / 109,380 | 67 | 67 | 67 | 逐元素完全一致 | 否：N≤400000 |
| scene0097_00 | 72,007 / 72,007 | 38 | 38 | 38 | 逐元素完全一致 | 否：N≤400000 |
| scene0140_00 | 372,941 / 372,941 | 215 | 215 | 215 | 逐元素完全一致 | 否：N≤400000 |
| scene0200_00 | 83,291 / 83,291 | 56 | 56 | 56 | 逐元素完全一致 | 否：N≤400000 |
| scene0347_00 | 67,984 / 67,984 | 54 | 54 | 54 | 逐元素完全一致 | 否：N≤400000 |
| scene0400_00 | 155,959 / 155,959 | 64 | 64 | 64 | 逐元素完全一致 | 否：N≤400000 |
| scene0590_00 | 222,957 / 222,957 | 135 | 135 | 135 | 逐元素完全一致 | 否：N≤400000 |
| scene0645_00 | 352,477 / 352,477 | 226 | 226 | 226 | 逐元素完全一致 | 否：N≤400000 |

已确认的事实及边界：

- 原始 PLY 与 GT 的三个坐标数组在十场景均逐元素相同（最大误差 0），支持当前未裁剪原索引对应。**不能将该证明延伸到被排序/裁剪后的 features.npy**，旧评估没有读取保留索引。
- 所有 train/test JSON 的图像集合完全重合；记录现状，不自行修改，也不据此直接断言既有传导式/重建式任务违规。它不构成独立留出相机协议。
- `LUDVIGBase.init_gaussians` 对这些非 COLMAP 场景调用 `Scene(...eval=True)`，使用 transforms_train；Scene 默认 shuffle。提取与统计重现要记录种子和实际相机顺序。本次诊断明确取原 JSON 前两帧，并复用原 `readCamerasFromTransforms` 坐标变换。
- 现有十场景均 N≤400000，因此 `utils/solver.py` 的 `N>min_gaussians` 条件跳过裁剪，`prune_gaussians:.50` **代码存在但未实际生效**。此结论同时有实际点数与条件分支证据，非单纯静态猜测。
- `configs/opengaussian_scannet.yaml` 双门控关闭，tau_r=.10/kappa=.80；`script/scannet.sh` H×W=968×1296。旧 eval CLI 用 .30/.40 只拼接目录名，启用 gate 评估时不显式传参可能找错目录。
- `predictors/scannet.ScanNetDataset` 从 language_features 读取现有分割 `_s.npy` 的第 0 层与 `_f.npy` 的 512 维向量，-1 区域输出零向量。当前关联 support 仍累加这些像素的渲染贡献；这不是非零特征计数。应在正式实验中明确 valid-pixel mask 政策，本次没有擅自加新 gate。
- 现有评估直接文本余弦相似度 argmax，19 类 NYU40 子集 `[1,2,3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36]`，把 opacity<.1 的 GT 置零并忽略，计算当前场景实际存在 GT 类的 mean IoU、mean class accuracy，最后各场景等权平均。打印的 Average Acc 是 mAcc，不是总体点准确率；未走 LERF graph refinement。
- 没有从文件夹名称单独认证数据集发行版本为 ScanNet-v2；这里只确认 README 列表、现有变换与标签文件，不新增版本或划分声明。

## 3. 已存在的扫描脚本：只记录，不启动

| 脚本 | 实际扫描值/行为 |
|---|---|
| `script/ray_ablation.sh` | tau_r=[0,.05,.10,.20,.30,.40,.50,.60]，固定 kappa=.80，实际调用 **dual**，不是 Ray-only |
| `script/core_ablation.sh` | kappa=[.30,.40,.50,.60,.70,.80,.90,1]，固定 tau_r=.10，实际调用 **dual**，不是 Core-only |
| `script/dual_grid_search.sh` | 默认 tau_r=[0,.05,.10,.15,.20,.25,.30,.35,.40]；kappa=[.20,.30,.40,.50,.60,.80,1]，环境变量可覆盖；包含基于指标选最佳参数的 oracle 逻辑 |

这些是历史扫描范围，**不是批准的后续范围**。这些脚本存在 `_sp` 缓存路径不一致问题；本轮未执行或改写其实验结论。

## 4. 正式阶段必须确定的配置（暂不执行）

| 待开展项 | 当前实现/资料 | 正式阶段需要明确的选择 |
|---|---|---|
| Baseline / Ray-only / Core-only / Dual | strict_v1 能切换四模式；legacy 是独立对照 | 相同特征、相机、筛选比例、graph、评价协议；严格 baseline 与历史 baseline 区分 |
| Simple Threshold | 公式上可令 tau_r=0、Ray 开、Core 关实现绝对阈值；尚无正式独立命名配置 | 阈值定义/范围与命名；不可拿历史相对阈值 fallback 冒充 |
| Matched-Retention | 未实现新的公平对照，也未运行 | 按关联数还是贡献质量匹配；逐射线/视角/场景或全局；并列、抽样种子；禁止看测试指标调匹配 |
| Ray/Core 参数敏感性 | 记录已有脚本范围，未采用其结果 | tau_a 的来源和值/范围；tau_r、kappa 范围；预先标记 tau_a≥1-kappa 冗余区 |
| 支持度过滤 0/25/50/75% | strict_v1 管线目前固定50%，低层排序函数可传 fraction | 后续将比例贯通配置、保留索引、图/评价；不将尚未接通的配置声称有效 |
| 场景/协议 | 上述实际 LERF/ScanNet 文件与脚本 | 从现有列表确定正式子集；2D/3D/SAM；ScanNet 筛选点如何评价、是否在原索引回填；不暗中改变指标分母 |
| 复现与计算 | 已存原代码快照、CUDA 哈希、诊断日志 | 冻结 checkpoint、代码与特征 provenance；种子、重复次数、显存计划、输出目录及失败处理 |

本次已撤销上一轮新增的隐式 tau_a=.01。严格配置/API 缺少 tau_a 时直接报错；严格模板中的 tau_r/kappa 回到现有 LERF YAML 的 .10/.80。诊断脚本显式给 tau_a=0 以隔离既有相对门控，再用推导值 1-kappa 检查冗余，二者都不是正式推荐值。

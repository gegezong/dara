# DARA-Gate 数学与实现审计

日期：2026-11-11；代码基线：`ef39d160353ac549bfe1ce71c417da1db204d7b1`。本报告只审计 strict_v1 与保留的 legacy 分支，不把类名或历史结果当作算法已生效的证据。

## 已确认正确

1. `apply_weights_v2` 的有效贡献沿当前 rasterizer 的深度排序累加，保留 alpha 截断、低 alpha 跳过和透射率提前终止。strict 分析 pass 完成同一射线的实际候选后计算最大贡献，累加 pass 使用同一排序和原始 `w=T*alpha`。
2. Ray Gate 是 `w >= tau_r*max_ray_w` 且 `w >= tau_a`，允许多个 Gaussian 通过；CUDA 测试覆盖等号、多贡献者及跨批次最大值。
3. Core Gate 使用实际投影 conic 的平方马氏距离，等价于 `rho >= 1-kappa`，不是固定像素半径；旋转、各向异性和偏轴测试已通过。
4. 门控只控制语义累加，拒绝候选仍执行原透射率更新；RGB 前后逐位相同，几何 hash 不变。
5. support 在通道循环外累加，特征按 `sum(w_eff*f)/(support+eps)` 后安全 L2；零 support 不产生 NaN/Inf。
6. support filtering 按门控后 support 排序，stable tie-break 采用较小原 Gaussian ID；只生成语义子集，不裁剪完整渲染模型。

## 数学冗余

在 `0<=T,opacity<=1`、`alpha<=rho` 时 `w<=rho`。所以若 `tau_a >= 1-kappa`，Ray 通过必然 Core 通过。实际 strict CUDA 在 `tau_r=.1,kappa=.8,tau_a=.2` 验证 `ray_pass_core_reject=0`；浮点质量差仅为原子累加舍入。该条件由 `strict_config` 警告，不自动修改阈值。

## 已发现的问题

- legacy 仍保留历史 fallback、缺少正式 tau_a、support 按通道累加和隐式过滤门槛；这些历史结果不能追认为 strict_v1。
- strict 的真实下游图扩散曾一次性分配 `N*K*C` 临时张量，在 614k Gaussian 上可能 OOM；已改为数学等价的 4096 节点分块距离计算，并有逐位等价测试。
- ScanNet 的 strict 评估使用全原顶点回填，未预测点 label 0 并计入有效 GT 分母；这与 legacy 零向量 argmax 的协议不同，已独立命名。

## 需要实验验证

- Core 删除的关联是否是错误的语义对应，不能由删除比例本身证明。
- Ray、Core、Dual 对真实 LERF/ScanNet 指标的独立贡献及稳定性。
- 默认 `.1/.8/.0` 与 50% support filtering 是否合理；这些不是理论结论。
- 细小物体、遮挡和边界是否受益；现有标签不足以直接给出 pixel–Gaussian correspondence accuracy。

## 当前无法判断

- 仅凭现有 smoke 不能判断论文级精度收益、跨场景普适性、Matched-Retention 公平对照或 SAM 分支收益。
- 不能从 Core 的高删除率推出其对语义是正向的；需要固定输入、完整协议和分离场景的正式实验。

证据：`reports/audit_evidence/incremental_lerf.json`、`incremental_scannet.json`、`reports/completion_evidence/tests.txt`、`reports/dara_gate_implementation_audit.md`。

# 系统架构设计（DESIGN）

## 1. 背景与工程目标

多效制糖蒸发站通常由 5 个串联蒸发效罐（`E1`–`E5`）组成，每个效罐内部包含多组并联加热管束（`tube-a` 至 `tube-d`）。蔗汁在逐效浓缩过程中，管壁钙盐与胶体沉积会导致传热系数（HTC）下降、出料锤度（°Bx）偏离设定锚点并伴随转化糖异常升高。

在线预测结垢热阻增量时，现场采样面临四类典型工程约束：

1. 上游采集与边缘分片策略不固定，同一时间窗数据可能以单条流、小微批、整批、乱序或按加热管束分片并行到达。
2. 传感器读数可能叠加高基准偏置，且存在洗罐（CIP）停机期、固定批量补齐填充槽与缺失哨兵值。
3. 转化糖突增时原始风险打分跨度可达数百量级，常规指数加权易触发溢出或下溢零除。
4. 规则参数（锚点、学习率、裁剪阈值、转化糖告警上限）需要在线热切换，并在异常发生时支持迟到批次撤回或版本回滚，且不能污染既有状态。

## 2. 模块分层与无环依赖（DAG）

系统划分为 7 个物理隔离的子包，跨模块仅允许导入公开门面 `types.py`、`api.py` 与 `__init__.py`：

```text
Layer 0 (无内部依赖)
  ├── evap_version_db       SQLite WAL 规则版本、幂等账本与快照持久化
  └── pan_stream_loader     因果水位围栏、洗罐/填充/哨兵零贡献掩码与规范排序

Layer 1
  ├── syrup_brix_norm       依赖: pan_stream_loader.types, evap_version_db.types
  └── invert_bias_gate      依赖: pan_stream_loader.types, evap_version_db.types

Layer 2
  └── calandria_merge       依赖: syrup_brix_norm.types, invert_bias_gate.types, evap_version_db.types

Layer 3
  └── fouling_grad_sched    依赖: calandria_merge.types, evap_version_db.types

Layer 4
  └── brix_invariant_bench  依赖: 上述 6 个模块的公开门面

Top-Level Coordination
  └── orchestrator.py -> http_api.py / cli.py
```

## 3. 数值对齐核心机制

### 3.1 中心化整数微缩放矩归约

直接累加浮点和与平方和在重排或高基准偏置下会产生舍入漂移与相消误差。`syrup_brix_norm` 与 `calandria_merge` 统一采用基于活跃规则锚点（`brix_anchor`、`htc_anchor`）的十进制精确平移与整数微缩放（`10^9` 缩放一阶偏移，`10^12` 缩放加权梯度）：

- 单条有效采样映射为 `ScaledMomentTuple` 整数元组，所有字段仅依赖该采样本身及当前生效 `RuleVersion`。
- 合并运算 `merge_scaled_tuples` 对整数分量执行精确加法，天然满足结合律与交换律。
- 方差通过任意精度整数表达式 `n * sum_sq_q - sum_q * sum_q` 计算，避免高偏置平方差相消，且在常量流或单样本下触发 `std_floor` 零方差兜底。
- 撤回运算 `subtract_scaled_tuples` 对已落盘批次整数增量执行逆向减法，撤回后状态与未接收该批次前完全一致。

### 3.2 极端风险分防溢出权重

`invert_bias_gate.stable_exp_weights` 对输入得分先减去最大有限值，再对差值下限截断后求指数，并采用 `math.fsum` 计算分母。无论得分位于 `+1200` 还是 `-1200` 量级，权重均有限、非负且总和为 `1.0`。

### 3.3 跨模块规则版本传播与状态隔离

`EvaporatorOrchestrator` 在初始化、注册新版本与回滚时，统一向 `SyrupBrixNormalizer`、`InvertBiasGate`、`CalandriaMerger` 和 `FoulingGradScheduler` 四个下游模块传播最新 `RuleVersion`：

- `CalandriaMerger` 与 `FoulingGradScheduler` 按 `rule_version` 分桶隔离内存状态，并拒绝任何携带过时版本号的增量或中间矩。
- `EvapVersionStore` 使用 `BEGIN IMMEDIATE` 写事务与 `lock_rev` 乐观锁防止并发覆盖，通过 `pan_ledger(batch_key)` 主键实现重复提交幂等去重。

### 3.4 有界流式内存模型

`CalandriaMerger` 仅维护按效罐键控的固定大小 `ScaledMomentTuple` 累加器（空间复杂度 `O(E)`，典型 `E = 5`），不保留历史原始采样明细，确保长流处理下峰值内存随单批规模稳定受控。

## 4. Phase-2 演进预留挂钩

1. **混合动态微批打包对齐**：在 `PanStreamLoader.slice_micro_batches` 已有 `pad_to_multiple` 基础上，后续可扩展多效罐异构采样率联合打包策略，仍复用同一零贡献掩码契约。
2. **灰度双版本影子回滚隔离**：`CalandriaMerger` 与 `FoulingGradScheduler` 已具备按 `version_id` 隔离的双槽字典，后续可在 `EvaporatorOrchestrator` 中挂载影子分支，并行评估候选规则版本而无需改动持久化表结构。
3. **离群管束自适应降权与增量对账快照**：`InvertBiasGate` 输出的 `TubeWeightEntry` 与 `EvapVersionStore.fouling_snapshots` 的摘要字段已预留管束粒度元数据，后续可接入滑动衰减降权与增量 Merkle 摘要导出。

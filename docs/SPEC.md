# 接口与数据契约规范（SPEC）

## 1. 核心数据对象

### 1.1 采样记录 `PanReading`

| 字段 | 类型 | 约束与语义 |
| --- | --- | --- |
| `reading_id` | `str` | 采样唯一标识 |
| `effect_id` | `str` | 蒸发效罐编号（如 `E1`–`E5`） |
| `tube_shard_id` | `str` | 加热管束分片标识（如 `tube-a`–`tube-d`） |
| `event_ts` | `float` | 传感器事件时间戳（秒），受因果水位约束 |
| `brix_deg` | `float` | 蔗汁锤度（°Bx），`<= -900.0` 或非有限值视作缺失哨兵 |
| `steam_kpa` | `float` | 加热蒸汽压力（kPa） |
| `htc_wm2k` | `float` | 传热系数（W/m²·K） |
| `invert_pct` | `float` | 转化糖含量百分比（%），超 `invert_spike_limit` 触发隔离 |
| `is_washout` | `bool` | 洗罐停机（CIP）标志，`True` 时零权重掩码 |
| `is_padding` | `bool` | 微批补齐填充标志，`True` 时零权重掩码 |

### 1.2 规则版本 `RuleVersion`

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `version_id` | `"evap-r1"` | 规则版本主键 |
| `brix_anchor` | `65.0` | 锤度中心化基准锚点 |
| `htc_anchor` | `2400.0` | 传热系数中心化基准锚点 |
| `fouling_lr` | `0.08` | 结垢热阻基础更新步长 |
| `decay_factor` | `0.02` | 步长衰减与参数衰减系数 |
| `clip_norm` | `4.5` | 全局梯度 L2 范数裁剪上限 |
| `brix_weight` | `0.62` | 锤度偏移对结垢梯度的权重 |
| `htc_weight` | `0.38` | 传热系数下降对结垢梯度的权重 |
| `invert_spike_limit` | `3.2` | 转化糖异常离群隔离阈值 |
| `std_floor` | `1e-6` | 零方差保护最小标准差下限 |
| `lock_rev` | `1` | 单调递增乐观锁修订号 |

## 2. 数值与一致性不变量

1. **跨切批与乱序等价**：对同一批有限采样及相同 `watermark_ts`，单条流（`batch_size=1`）、微批（`batch_size=3/7`）、含填充微批、随机打乱顺序、按 `tube_shard_id` 分片合并五种路径产出的 `brix_mean`、`brix_std`、`htc_mean`、`htc_std`、`weighted_fouling_grad` 与 `theta_by_effect` 最大绝对偏差须严格 `<= 1e-12`。
2. **因果水位不泄漏**：所有 `event_ts > watermark_ts` 的采样必须被过滤并记录于 `MaskReport.future_fenced_ids`，禁止进入统计矩或梯度累加。
3. **掩码零贡献**：`is_washout=True`、`is_padding=True` 或含缺失哨兵/NaN/Inf 的行对计数、一二阶矩、梯度与管束治理状态的贡献必须严格为 `0`。
4. **高偏置与退化流安全**：即使输入叠加 `10^8` 量级直流偏置、全常值零方差或某效罐全被掩码形成空桶，输出不得出现 `NaN`、`Inf` 或负方差。
5. **极端得分稳定**：`stable_exp_weights` 对 `[+1200, -1200]` 任意极端输入须保持有限、非负且权重和为 `1.0 ± 1e-12`。
6. **幂等与并发安全**：重复提交相同 `batch_key` 返回既有摘要且不重复累加；携带过期 `expected_lock_rev` 返回 `409 Conflict`（`OptimisticLockError`）；编排器以可重入锁串行化跨模块临界区，多批并发重放与顺序提交对账一致。
7. **撤回与回滚隔离**：撤回某批次后状态比特级还原；回滚至历史规则版本后立即恢复该版本最近快照并隔离废弃版本的暂存累加器。
8. **管束治理双验收**：持续异常管束经治理后，各效 `htc_mean` 与 `theta_by_effect` 相对清洁基准的偏差须同时落入裁定容差（默认 `120.0` W/m²·K 与 `0.008`），且酸解预警延迟不超过预算（默认 `6` 条读数）；强压策略须保持估值达标但允许暴露预警延误，轻压策略须保持预警及时但允许暴露估值偏离，裁定结果与全部候选指标须留据可查。
9. **治理退化条件对齐**：在高底噪（大直流偏置）、洗罐空批与零波动常值流下，启用治理的拆批路径与整批路径产出严格一致（最大偏差 `<= 1e-12`），且治理对健康流为零扰动（与未治理整批输出完全一致）。
10. **断流续跑一致**：治理状态随每批提交/撤回同事务落盘；进程重开后从最近快照恢复的管束治理状态、效罐矩与 `theta_by_effect` 须与断流前完全一致。

## 3. SQLite WAL 持久化表结构

- `evap_rule_versions`：存储规则参数、`is_active` 激活标志及 `lock_rev`。
- `pan_ledger`：以 `batch_key` 为主键，记录 `rule_version`、`watermark_ts`、`status`（`COMMITTED`/`RETRACTED`）、精确整数 `delta_json` 与 SHA-256 截断摘要 `digest`。
- `fouling_snapshots`：记录每次提交、撤回后的效罐整数矩快照与 `theta_by_effect`，供版本回滚恢复。
- `governance_snapshots`：与批次提交/撤回同事务写入的管束治理状态（`governance_json`），供断流续跑精确恢复。
- `governance_adjudications`：压制策略裁定留据（`record_json` 含全部候选评估、判定理由与容差），按 `digest` 幂等去重。

## 4. CLI 与 HTTP 错误码约定

- CLI：`demo`、`bench`、`fault-replay`（别名 `fuzz`）、`govern`（管束治理裁定与对账）、`serve`。验证失败返回非零退出码。
- HTTP：`200 OK`、`201 Created`（版本创建）、`400 Bad Request`（非法 JSON 或缺失必填字段）、`404 Not Found`（未知路径/版本/批次）、`409 Conflict`（乐观锁修订冲突）。治理端点：`GET /api/v1/evaporator/governance`（治理状态、告警-结垢联动与裁定留据查询）、`POST /api/v1/evaporator/governance/adjudicate`（执行裁定并留据）。

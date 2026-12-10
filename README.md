> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# cane_brix_accum — 制糖蒸发罐蔗汁锤度结垢微批梯度累积与数值对齐

基于纯 Python 3.11 标准库实现的制糖多效蒸发罐（E1–E5）蔗汁锤度与传热系数结垢热阻微批梯度累积引擎。系统确保单条流式、任意微批、合批、乱序输入、多加热管束分片归约以及含洗罐/填充掩码输入在数值上严格等价，并通过 SQLite WAL 规则版本库向各计算模块传播生效参数、支持迟到批次精确撤回与版本回滚隔离。

## 快速开始（纯 Python 本地运行）

本项目零第三方依赖，仅使用 Python 3.11 标准库即可直接执行全量测试与命令行工具：

```bash
# 运行全量单元测试（纯标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接执行
pytest -q

# 运行多效蒸发罐微批对齐演示（输出结构化 JSON 诊断摘要）
PYTHONPATH=src python3 -m cane_brix_accum.cli demo --items 80

# 运行吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m cane_brix_accum.cli bench --items 400 --batch-size 25

# 运行跨切批/乱序/分片/高偏置/撤回/回滚故障回放验证
PYTHONPATH=src python3 -m cane_brix_accum.cli fault-replay --items 75

# 运行加热管束治理裁定（强压/轻压/均衡三候选评估、留据与退化条件对账）
PYTHONPATH=src python3 -m cane_brix_accum.cli govern

# 启动本地 HTTP 对齐服务（默认监听 127.0.0.1:8000）
PYTHONPATH=src python3 -m cane_brix_accum.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与独立业务模块

核心源码位于 `src/cane_brix_accum/`，由顶层编排器 `orchestrator.py`、`cli.py`、`http_api.py` 与 8 个严格无环（DAG）的独立子包组成，各子包统一通过 `types.py` + `api.py` 门面暴露公共契约：

- `pan_stream_loader`：多效蒸发罐锤度、蒸汽压、传热系数与转化糖采样流接入；强制因果水位拦截未来时间戳，识别洗罐停机（CIP）、微批填充槽位及传感器缺失哨兵值并施加零贡献掩码。
- `syrup_brix_norm`：基于活跃规则锚点执行高偏置糖浆锤度与传热系数中心化整数微缩放统计，杜绝大偏置相消误差，并提供零方差常值流与空效桶保护。
- `invert_bias_gate`：转化糖异常水解波动监测；采用最大值平移指数归一化计算效应权重以防范极端得分上下溢，并对超限离群加热管采样进行零权重隔离与告警记录。
- `tube_governance`：加热管束治理；对持续性亚阈转化糖漂移按管束分片执行因果自适应降权（`STABLE→WATCH→SUPPRESSED`），联动酸解预警与结垢对账，并对强压/轻压/均衡候选压制策略执行双验收裁定与留据。
- `calandria_merge`：多加热管束分片归约核心；以精确整数微缩放二阶矩与加权梯度元组（配合 `math.fsum` 最终投影）实现逐条、微批、合批、乱序与多管束分片树归约比特级等价合并，并支持迟到效罐批次精确逆向撤回。
- `fouling_grad_sched`：结垢热阻微批梯度累积调度器；执行全局 L2 范数确定性裁剪、学习率衰减与规则版本围栏隔离，拒绝跨版本脏累加器混入。
- `evap_version_db`：SQLite WAL 规则版本库，维护 `evap_rule_versions`、`pan_ledger`、`fouling_snapshots`、`governance_snapshots` 与 `governance_adjudications` 五张表；基于 `BEGIN IMMEDIATE` 事务提供乐观锁版本校验、幂等批次去重、撤回落盘、历史版本快照回滚、治理状态断流续跑恢复与裁定留据幂等持久化。
- `brix_invariant_bench`：确定性多效蒸发罐合成流发生器、跨切批/乱序/分片/掩码/撤回数值对拍套件、管束治理校准流与裁定评估、退化条件治理对拍、`tracemalloc` O(N) 内存扩展性与治理开销对照基准模块。

## HTTP 接口说明

服务启动后暴露纯标准库 `ThreadingHTTPServer` JSON API（域前缀 `/api/v1/evaporator/`）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活与当前生效规则版本、乐观锁修订号检查 |
| `GET` | `/routes` | 返回全部已注册路由清单 |
| `POST` | `/api/v1/evaporator/batches` | 提交蒸发罐采样批（支持 `batch_key` 幂等去重与 `watermark_ts`） |
| `GET` | `/api/v1/evaporator/status` | 查询当前各效罐累计矩、热阻参数 `theta` 与水位状态 |
| `GET` | `/api/v1/evaporator/reconcile` | 执行在线跨切批数值等价对拍并返回最大偏差诊断 |
| `POST` | `/api/v1/evaporator/retract` | 按 `batch_key` 精确撤回已提交迟到或故障批次 |
| `POST` | `/api/v1/evaporator/versions` | 注册并激活新的蒸发罐规则版本并向下游传播 |
| `POST` | `/api/v1/evaporator/rollback` | 回滚至指定历史规则版本、恢复干净快照并隔离旧版累加器 |
| `GET` | `/api/v1/evaporator/governance` | 查询管束治理状态、告警-结垢联动视图与裁定留据 |
| `POST` | `/api/v1/evaporator/governance/adjudicate` | 执行压制策略双验收裁定并幂等留据 |

## 后续扩展预留（Phase-2）

详细设计见 `docs/DESIGN.md` 与 `docs/SPEC.md`，v1 已自然预留三项演进挂钩：

1. 混合动态微批打包对齐（多效罐变长采样窗口联合零贡献填充）。
2. 灰度双版本影子回滚隔离（在线对比新旧规则版本热阻梯度漂移）。
3. ~~离群管束自适应降权与增量对账快照~~（已由 `tube_governance` 实现降权、裁定留据与治理快照对账；增量 Merkle 校验证明导出仍预留）。

## 容器化部署（可选）

如需以单容器方式运行 HTTP 服务，可使用仓库根目录配置（映射宿主机端口 `18453` 至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18453/healthz
```

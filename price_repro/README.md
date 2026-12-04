# PRICE · 跨数据库基数估计复现

本项目用 PyTorch 实现了 PRICE 从 SQL 和数据库统计量到估计行数的完整流程。压缩包包含作者发布的预训练权重、4 个留出库的统计量与标注工作负载，可以在 CPU 上离线重跑零样本实验。模型、SQL 解析、特征构造、训练和评估的源码均在 `price/`。论文和原始资产来自 Zeng 等人的 PVLDB 工作。[论文](https://www.vldb.org/pvldb/vol18/p637-zhu.pdf) · [固定提交的原始仓库](https://github.com/StCarmen/PRICE/tree/487f8d8669b5592b537ce294b6902378a500c256)

当前修复方案为 [WSP-Card](../price.md)，代码位于 `wsp_card/`。官方 PRICE 权重、统计量及 PostgreSQL 审计组件继续使用。前一方案的实验与在线计时产物见[归档清单](../.archive/cardest-doctor-v1/manifest.json)。旧框架的[历史实施说明](cardest_doctor/README.md)记录了共用数据库和审计组件的来源。

### WSP-Card Day 1

Day 1 已通过。正式切分在裁判运行前签名封存，包含 600 条 Hockey 高复杂度支持样本、600 条 Baseball A 验证样本、600 条 Baseball B 冻结盲测样本，以及 500 条 Hockey 同域和 200 条 IMDB 跨域 Golden 样本。冻结盲测保持加密。复核验证了签名、两个正式批次的输入摘要和其他分片的逻辑子图互斥。[正式切分](../.runtime/wsp-card/day1/formal/manifest.json) · [独立复核](../.runtime/wsp-card/day1/formal-verification.json)

基线和候选共用 PostgreSQL 的单表 `Plan Rows`，多表连接使用冻结的 PRICE 估计。真实基数只用于真值臂。正式裁判在 PostgreSQL 13.1 上通过 `EXPLAIN` 生成每条查询的 P-error 和计划哈希，两种连接模式逐条结果一致。计时从连接就绪到批次结果生成。[独立子查询回执](../.runtime/wsp-card/day1/pg/formal-baseball-A-val-subquery-600-v6-r2-audit.json) · [父查询回执](../.runtime/wsp-card/day1/pg/formal-baseball-A-val-root-600-v6-r2-audit.json)

| Baseball A 验证批次 | 完成 | 超时 | 单连接 | 四连接 |
|---|---:|---:|---:|---:|
| 独立子查询 | 600/600 | 0 | 5.78 秒 | 2.36 秒 |
| 父查询 | 600/600 | 0 | 10.95 秒 | 4.56 秒 |

最后一条独立子查询需要在同一次真值重算中复现并行聚合和 Merge Join 内侧的 `Materialize` 节点。通过回归的 8 条样本来自原先的失败集合。父查询的计划哈希与真值重算成本和 v5 正式结果逐条一致。[回归回执](../.runtime/wsp-card/day1/pg/formal-replay-parallel-fixture/v6-r2-material-audit.json) · [原生重放说明](cardest_doctor/integration/pg13/README.md#replaying-a-partial-aggregate-with-merge-inner-materialization)

#### 开发记录

Baseball 和 Hockey 的原始表已在隔离 PostgreSQL 13.1 实例中核验。逻辑子查询真值按固定快照离线计算，两库分别有 2,195 和 2,725 条根查询取得完整真值。原生规划器键及辅助估计由只读 `EXPLAIN` 取得。IMDB 微调语料提供了 300 条根标签复算一致的跨域 Golden 候选。[Baseball 真值覆盖](../.runtime/wsp-card/day1/truth-sports/baseball.json) · [Hockey 真值覆盖](../.runtime/wsp-card/day1/truth-sports/hockey.json) · [IMDB 真值覆盖](../.runtime/wsp-card/day1/truth-imdb/coverage.json)

原版 PRICE 的单表估计触发了上界门禁。全量检查两库去重后的 5–7 表训练查询，Baseball 有 1/9,254 条、Hockey 有 4/5,138 条通过全部逻辑单表检查，均低于单个高复杂度组的 600 条。Hockey 开发区筛得 134 条高估候选和 74 对特征碰撞候选，均为预筛结果。[Baseball 上界检查](../.runtime/wsp-card/day1/baseball-singleton-capacity.json) · [Hockey 上界检查](../.runtime/wsp-card/day1/hockey-singleton-capacity.json) · [开发区对照预筛](../.runtime/wsp-card/day1/truth-sports/hockey-control-screening.json)

600 条独立子查询的 `EXPLAIN` 工程计时为单连接 4.43 秒、四个并行连接 1.85 秒，两次逐项计划哈希和成本一致，零超时。600 条父查询对应耗时为 8.33 秒和 3.56 秒。工程计时在两组估计中使用共享的精确单表基数，独立子查询选自已有完整原生向量的开发样本。[独立子查询计时](../.runtime/wsp-card/day1/pg/hockey-engineering-standalone-600-audit.json) · [父查询计时](../.runtime/wsp-card/day1/pg/hockey-engineering-600-audit.json)

共享 PostgreSQL 单表估计的开发对照中，Baseball A 和 Hockey 高复杂度区分别有 783 和 818 条候选通过数值门禁。Hockey 同域和 IMDB 跨域 Golden 分别有 1,145 和 275 条符合固定 P10–P70 区间。Hockey 开发区的多表子查询筛得 134 条高估候选和 67 对碰撞候选。[区域容量](../.runtime/wsp-card/day1/pg/shared-pg-singleton-capacity.json) · [IMDB 原生覆盖](../.runtime/wsp-card/day1/truth-imdb/shared-pg-native-capacity.json) · [多表对照预筛](../.runtime/wsp-card/day1/truth-sports/hockey-join-control-screening.json)

共享 PostgreSQL 单表估计的 v4 开发诊断中，父查询 594/600 条、独立子查询 599/600 条通过固定物理计划重放。失败样本使用了不同的外表等值条件作为内侧索引查找参数，导致 `Index Cond` 与 `Join Filter` 在重放时改变。[v4 父查询诊断](../.runtime/wsp-card/day1/pg/hockey-shared-pg-root-600-diagnostics.json) · [v4 独立子查询诊断](../.runtime/wsp-card/day1/pg/hockey-shared-pg-subquery-600-diagnostics.json)

v5 在真值重算时按原计划约束内侧索引路径的外表依赖，沿用 PostgreSQL 原生成本函数和完整物理计划比对。原 7 条失败查询全部通过回归，7 条通过对照在两版得到相同的计划哈希和成本。原样复跑后，两组开发查询各 600 条全部通过、零超时。独立子查询单连接 4.44 秒、四连接 1.87 秒，父查询分别为 8.36 秒、3.66 秒。[原生重放说明](cardest_doctor/integration/pg13/README.md#replaying-a-parameterized-inner-index-scan) · [父查询复跑](../.runtime/wsp-card/pg13-index-replay/hockey-shared-pg-root-600-audit.json) · [独立子查询复跑](../.runtime/wsp-card/pg13-index-replay/hockey-shared-pg-subquery-600-audit.json)

### WSP-Card Day 2

首轮手工验刀未通过。阴性组的 67 个样本全部命中特征碰撞并拒诊。封存阳性组的 99 条中，2 条缺少两条合格的干净对照。单层手术仅用配对齐全且获准的 97 条拟合。这组的两层宽激活中最高 `E5` 为 99.98%，在 PRICE 的第三个虚拟节点得到 52.23% 的中位因果恢复率。[体检证据](../.runtime/wsp-card/day2/gate1-20261204-supported-ridge/diagnostics.json)

静态补丁合并到 `final_linear2`，体积为 5,737 字节。实测候选在 17,637 条多表支持样本中零数值越界。收缩强度根据支持集选择，未中心化保护矩阵覆盖 2,615 个不同的 Golden 中间子查询，按它们在各父查询中的 4,120 次出现加权。AdamW 在独立模型副本上用相同支持集训练 1 轮。以下指标为 Q-error。[拟合回执](../.runtime/wsp-card/day2/gate1-20261204-supported-ridge/fit.json)

| 指标 | PRICE | WSP 候选 | AdamW |
|---|---:|---:|---:|
| 封存阳性组 P99 | 447.18 | 85.98 | 100.47 |
| Baseball 验证父查询 P99 | 331.45 | 1,980.73 | 549.12 |
| Baseball 验证独立子查询 P99 | 363.53 | 576.36 | 552.02 |
| Golden 计划回退数 | 0/700 | 2/700 | 2/700 |

Baseball 的 600 条父查询和 600 条独立子查询都完成了固定计划 P-error 审计。两种候选的 Golden 计划回退率均为 0.286%，WSP 未取得预定优势。IMDB Golden 有 4 条未能按原位置重放 Nested Loop 外侧的 Gather，因此缺少固定计划 P-error。逐条重复比对确认这 4 条在候选和基线中选中相同的完整物理计划，回退数据此覆盖了全部 700 条 Golden。候选权重已回滚，官方检查点校验值一致，冻结盲测保持加密。[验收回执](../.runtime/wsp-card/day2/gate1-20261204-supported-ridge/report.json) · [回退数独立复核](../.runtime/wsp-card/day2/gate1-20261204-supported-ridge/golden-regression-verification.json)

实测候选的单次 float64 协方差、投影和闭式注入在 RTX 5060 Ti 上预热中位耗时为 43.08 ms。GPU 复算和正式审计用的 CPU 补丁之间，float32 权重的最大绝对差为 `1.23e-7`。静态合并前后交替执行 9 组批次，测得每条推理耗时差的中位数为 `-0.00017 ms`。[算子和推理复核](../.runtime/wsp-card/day2/gate1-20261204-supported-ridge/kernel-verification.json)

#### Day 2 局部手术复查

按逻辑连接子图固定留出 3,514 条多表支持查询，包含 18 条封存阳性和 1,133 条基线预测准确样本。使用其余 14,123 条支持查询，在最后一个过滤 FFN 对比秩上限为 4 的键值注入和方向切除。Golden 继续提供未中心化保护矩阵，额外的零残差锚点只取自拟合侧。拟合侧选择的唯一候选进入留出检查。[筛查入口](wsp_card/runs/gate1_local_surgery.py)

留出阳性 P99 从 414.37 降到 22.76，完整支持集的 17,637 条多表查询零数值越界。留出正常组 P99 从 1.343 升到 1.390，超过工程预筛的 1% 容差，重度低估组 P95 从 55.61 升到 56.47。预览已回滚，筛查未生成可提交补丁。正式验证和冻结盲测继续沿用原封存方式。[局部手术筛查回执](../.runtime/wsp-card/day2/local-ffn-protected-screen/report.json) · [旧输出层补丁副作用复核](../.runtime/wsp-card/day2/gate1-20261204-supported-ridge/head-collateral-diagnostic.json)

#### Day 2 预测区间约束

在最后一个过滤 FFN，以有限差分把秩 4 的权重方向映射到 PRICE 原始预测分数。求解时把正常和重度低估查询的误差上限转换为预测区间，已有碰撞端点使用原始分数零位移约束。求解器复核线性化约束，合并权重后的真实前向负责验收分位数和基数上界。候选参数只由拟合侧选择。[约束求解器](wsp_card/core/prediction_constraints.py) · [筛查入口](wsp_card/runs/gate1_constrained_surgery.py)

零边界修复后，结构折 0 和折 1 都得到可行的非零预览。折 0 的正常组 P99 上升 1.42%，折 1 在扩大拟合结构覆盖后上升 1.21%，均超过 1% 容差。两轮的留出阳性 P99 和重度低估 P95 均下降，完整支持集均零数值越界。预览已恢复原权重。[结构折 0 回执](../.runtime/wsp-card/day2/constrained-ffn-v2/report.json) · [结构折 1 回执](../.runtime/wsp-card/day2/constrained-ffn-v3/report.json)

#### Day 2 正式验收

第一关通过。拟合侧从保留至少一半最佳对数 P99 改善的候选中选取权重改动最小的一个。独立结构折 2 的 3,335 条支持查询全部通过预筛。阳性 P99 从 66.84 降到 63.19，正常组 P99 和重度低估组 P95 均略降。17,637 条完整支持集查询零数值越界，秩 4 静态补丁体积 42,789 字节。[支持集验收](../.runtime/wsp-card/day2/constrained-ffn-v4-minimum-edit/report.json)

| 正式指标 | 原 PRICE | 约束 WSP | 原 AdamW |
|---|---:|---:|---:|
| Baseball 父查询 Q-error P99 | 331.45 | 331.07 | 549.12 |
| Baseball 独立子查询 Q-error P99 | 363.53 | 362.47 | 552.02 |
| Baseball 独立子查询 P-error P99 | 4.493 | 4.493 | 6.772 |
| Golden 根查询 Q-error P50 | 1.58546 | 1.58499 | 1.48610 |
| Golden 计划回退数 | 0/700 | 0/700 | 2/700 |

同一只读数据快照上完成 600 条 Baseball 父查询、600 条 Baseball 独立子查询及 700 条 Golden 根查询的精确成本审计，零超时。IMDB 每个对照的 4 条缺失成本均已补齐。无重放设置时，两版裁判的 600 个原生选择逐一一致，原先通过的 196 条固定计划成本也逐一一致。验收补丁独立存放，官方权重与冻结盲测校验值均保持一致。[正式回执](../.runtime/wsp-card/day2/constrained-ffn-v4-minimum-edit-judge/report.json) · [IMDB 新旧裁判比对](../.runtime/wsp-card/day2/constrained-ffn-v4-minimum-edit-judge/imdb-v7-parity.json)

已选规格在 GPU 上预热后的单次预测区间求解中位时间为 248.57 ms，超过方案的 30 ms 目标。复算所得 float32 增量与已审计补丁一致。合并前后交替执行 9 对批量前向，每条查询延迟差的中位数为 +0.00282 ms。[耗时复核](../.runtime/wsp-card/day2/constrained-ffn-v4-minimum-edit-judge/constrained-timing.json)

#### Day 2 求解加速复验

快速求解器利用激活键和有限差分敏感度的乘积结构构造行 Gram 矩阵，先保护近零边界，再最多三轮处理限制最紧的约束。每个保留的解都用全部预测区间和原目标函数复核。最终补丁的同一组 GPU 驻留输入包含 513 条拟合方程和 1,209 条保护约束。预热后各测 9 次，原求解中位耗时为 261.30 ms，快速求解为 **27.06 ms**，P90 为 **27.17 ms**。最大区间违反量约为 `5e-9`，低于 `1e-8` 容差，复算所得 float32 增量和验收补丁逐位一致。[同矩阵耗时复核](../.runtime/wsp-card/day2/constrained-ffn-fast-fold3-judge/fast-solver-timing.json)

快速求解产生的新补丁独立通过 3,734 条支持留出样本检查，重新通过 Baseball、Hockey 与 IMDB 的固定计划审计。Baseball 独立子查询 Q-error P99 为 362.90，原 PRICE 为 363.53。父查询 Q-error P99 为 332.18，原 PRICE 为 331.45。Golden 计划回退为 0/700，同一 AdamW 对照为 2/700；1,900 条审计查询的精确成本均已核验，零超时。新补丁体积 42,789 字节，由正式回执绑定。之前通过验收的补丁继续保存在各自回执目录中。[高速候选验收](../.runtime/wsp-card/day2/constrained-ffn-fast-fold3-judge/report.json) · [独立支持检查](../.runtime/wsp-card/day2/constrained-ffn-fast-fold3/report.json)

### WSP-Card Day 3–4

本地沙盒提供 `forward_capture`、`run_python`、`preview_hook` 和 `apply_patch_and_judge`。每 1,024 条前向样本计 1 单位，每轮会话上限 30 单位。数值脚本使用本地 `STORE`，限时 30 秒。Baseball 验证标签和 Golden 真值由本地裁判持有，工具返回句柄和不超过 3,000 字节的摘要。[沙盒](wsp_card/agent/sandbox.py) · [裁判](wsp_card/agent/judge_session.py)

本地记录核验了非法 `.backward()` 的拦截、门禁失败后的逐位回滚及成功提交。临时 Hook 使用 13 个前向单位预览了 12,468 条 Baseball 验证样本，预览前后权重逐位一致。合格补丁的 Baseball 独立子查询 Q-error P99 为 362.89，原 PRICE 为 363.53。裁判试验各完成 1,900 条查询，合格补丁的 Golden 计划回退为 0/700。[本机验收回执](../.runtime/wsp-card/day34/native-smoke/verification.json)

### WSP-Card Day 5 本地预检

预检会核验签名支持集、Day 2 手术授权及原生 PostgreSQL 裁判回执，并生成两组各 256 条的数据清单。在 `price_repro` 目录使用新的输出目录运行。[预检入口](wsp_card/runs/gate2_3_run_doctor.py)

```bash
python -m wsp_card.runs.gate2_3_run_doctor --prepare-day5 \
  --day1 ../.runtime/wsp-card/day1 \
  --checkpoint artifacts/official/results/model_params.pth \
  --sports-runtime ../.runtime/wsp-card/pg13-parallel-replay-r2 \
  --imdb-runtime ../.runtime/wsp-card/day2/imdb-replay-r2 \
  --approval ../.runtime/wsp-card/day2/constrained-ffn-fast-fold3-judge \
  --output ../.runtime/wsp-card/day5/preflight-example
```

本地使用真实 PRICE 核验了支持集配对替换、中心差分和全量 Golden 协方差。协方差覆盖 2,615 条 Golden 中间子查询的 26,615 次有效 token 加权出现。阳性前向检查共消耗 7 个单位，模型权重逐位一致。[本地预检回执](../.runtime/wsp-card/day5/preflight/report.json) · [本地前向回执](../.runtime/wsp-card/day5/local-forward-smoke.json) · [离线轨迹验收](wsp_card/runs/gate2_assessment.py)

### Day 5 DeepSeek 接入

使用 DeepSeek V4.1 Flash，接口型号为 `deepseek-flash`。客户端访问 DeepSeek 官方 Chat Completions 端点。思考模式要求回传每轮原始推理字段，该字段留在运行内存。工具结果仍使用本地句柄和有长度上限的摘要。[DeepSeek 型号文档](https://api-docs.deepseek.com/quick_start/pricing/) · [思考模式文档](https://api-docs.deepseek.com/guides/thinking_mode/)

直连请求复用通过证书校验的 TLS 连接。临时断线会关闭旧连接，然后重发相同的会话历史。每次模型请求最多重试一次，每轮试验累计最多三次，等待间隔依次为 1、2、4 秒。回执记录重试原因，最终失败时也记录所在阶段。

数值脚本可以直接使用声明的别名，也可通过 `STORE` 读取别名或其对应的句柄 ID。用 `publish` 交接行索引、结构 ID 和中间结果，用 `print` 返回形状和汇总值。支持集查询可直接用结构 ID 句柄获取冲突结构的表名和过滤列名。脚本拒绝时会返回固定原因和修改提示。

在 `price_repro` 目录执行下面的命令。第一条命令在终端隐藏密钥输入，并保存到 `.runtime/wsp-card/deepseek-api-key`，文件权限为 `0600`。也可通过 `DEEPSEEK_API_KEY` 提供密钥。第二条使用合成数据验证两轮工具调用。

```bash
python -m wsp_card.runs.gate2_3_run_doctor --save-deepseek-key
python -m wsp_card.runs.gate2_3_run_doctor --check-deepseek
```

使用同一组签名数据与裁判参数，把本地预检命令的 `--prepare-day5` 换成 `--run-deepseek`，并指定新的输出目录，即可启动两轮盲测。正式入口在发出请求前核验两套原生 PostgreSQL 13.1 实例及三库快照。

## 复验四个数据库

在解压后的 `price_repro/` 目录运行。已有 PyTorch 和 NumPy 的 Python 3.10+ 环境可直接执行第二行。安装依赖时，保留适合本机的 CPU 或 CUDA 版 PyTorch。

```bash
python -m pip install -e .
python -m benchmarks.zero_shot --offline --output results.json
```

只跑 IMDB 可加 `--db imdb`。逐条输出可加 `--predictions-dir scores`。默认 CPU，也支持 `--device cuda`。程序会校验所选资产的 SHA-256。以下是本次 CPU 实测的 **Q-error**，每一行统计一个库的完整测试工作负载，包含优化器枚举的多表子查询。

| 测试库 | 查询数 | P50 | P95 | P99 | Mean | Max |
|---|---:|---:|---:|---:|---:|---:|
| IMDB | 766 | 1.7771 | 15.4516 | 70.8889 | 5.48 | 235.15 |
| STATS | 2,749 | 1.8709 | 35.5512 | 579.6716 | 145.15 | 74,742.76 |
| ErgastF1 | 1,422 | 1.4315 | 14.3196 | 67.9744 | 5.03 | 830.43 |
| Visual Genome | 2,302 | 1.6545 | 15.6698 | 114.4227 | 6.41 | 457.79 |

在同一份权重下，对 7,239 条 SQL 分别执行本项目和作者原版的特征构造与前向传播。两版原始模型输出 `1 + log1p(cardinality)` 的绝对差最大为 `3.815e-6`，各库的中位绝对差均为 0。论文表 2 给出的 ErgastF1 P95 为 14.57，Visual Genome P99 为 115.61。公开权重跑出的对应值为 14.32 和 114.42，与作者仓库的示例相符。每个库的实测值、原文数值及运行环境见 [结果 JSON](benchmarks/zero_shot_results.json)。[论文表 2](https://www.vldb.org/pvldb/vol18/p637-zhu.pdf) · [作者运行示例](https://github.com/StCarmen/PRICE/tree/487f8d8669b5592b537ce294b6902378a500c256#evaluation)

## 对自己的数据库做预测

**输入。** 每个关系表保存为带表头的 UTF-8 CSV，文件名去掉 `.csv` 后是物理表名。工作负载按 JSONL 保存，每行一条。下面的 `pg_estimate` 表示 PostgreSQL 对连接和过滤完成后输出行数的估计。训练和评估还需要数值字段 `cardinality`，预测只需 SQL 与 `pg_estimate`。

```json
{"id":"q1","sql":"SELECT COUNT(*) FROM orders o JOIN customers c ON o.customer_id = c.id WHERE c.region = 'North' AND o.amount > 50","pg_estimate":320}
```

**统计与预测。** 将两个表放入 `mydb/tables/`，将工作负载保存为 `mydb/queries.jsonl`。第一步从原表统计连接键、双向 fanout 和谓词列的分布。后续查询可复用统计文件。加入新的连接键组合或更新数据后，应重新生成统计量。

```bash
python -m price stats --tables mydb/tables --workload mydb/queries.jsonl \
  --bins 40 --out mydb/stats.json
python -m price predict --checkpoint artifacts/official/results/model_params.pth \
  --data mydb/stats.json mydb/queries.jsonl
```

返回的 JSONL 保留查询 ID 与输入顺序，`estimate` 为估计行数。数值连接键可直接使用，文本连接键需在两侧使用同一套数值编码。字符串列支持等值过滤，数值列支持双侧区间及等值条件。对于用整数表示类别的列，可在统计时加 `--categorical customers.region_id`。支持带别名的逗号连接及显式 `INNER JOIN ... ON`，并识别 `=`、`<`、`<=`、`>`、`>=` 与 `BETWEEN`。论文评估范围是多表等值内连接，本实现对非等值连接、外连接、自连接、OR 及嵌套查询会报告错误。[论文 §2](https://www.vldb.org/pvldb/vol18/p637-zhu.pdf)

若仅有 SQL，可用附带脚本向自己的 PostgreSQL 收集辅助估计。它对同一 FROM/JOIN/WHERE 执行 `EXPLAIN (FORMAT JSON) SELECT 1 ...`，从根节点读取 `Plan Rows`，从而避免把 `COUNT(*)` 聚合节点输出的一行当作估计。加 `--with-cardinality` 会执行计数生成训练标签，此操作可能耗时。

```bash
python -m pip install 'psycopg[binary]'
python -m examples.postgres_workload --dsn 'dbname=mydb' \
  --input mydb/sql_only.jsonl --output mydb/queries.jsonl
```

## 训练和微调

下面的离线示例从零生成两套不同的关系表，用 SQLite 执行 SQL 得到真值，然后完成源库训练、跨库预测和目标库微调。辅助估计在此示例中使用单列边际选择度的独立性近似。四库正式实验使用作者随 SQL 发布的 PostgreSQL 估计。演示的微调、测试和无标签预测使用互不重叠的查询。

```bash
python examples/demo.py --out runs/demo --seed 42
```

在自己的机器上可用 `train` 从头训练，或用 `finetune` 载入权重。默认模型与官方权重均为 40 桶、256 维、8 个注意力头，每阶段 6 层，共 10,709,330 个参数。使用多个源库训练时可重复指定 `--data STATS WORKLOAD`。目标库微调和测试须使用独立工作负载。

```bash
python -m price finetune --checkpoint artifacts/official/results/model_params.pth \
  --data mydb/stats.json mydb/train.jsonl --epochs 100 --lr 1e-5 \
  --batch-size 64 --device cuda --out runs/mydb.pt
python -m price evaluate --checkpoint runs/mydb.pt --data mydb/stats.json mydb/test.jsonl
```

完整的 26 库训练配方、四库微调及 PostgreSQL / PilotScope 的 P-error 和执行时间评测接入见[实验说明](benchmarks/README.md)。本次执行了四库零样本评测与小规模训练验证。另取官方 Visual Genome 微调集的 8 条查询训练一轮，重新加载权重后在其独立测试集的 2,302 条查询上完成评估。26 库全量从头预训练、论文规模的微调和 PostgreSQL 端到端实验未重跑。作者发布的 IMDB 微调统计缺少部分列和连接边，实验说明中给出了从原表补建的命令。

## 实现定位

| 入口 | 作用 |
|---|---|
| `price/sql.py`、`price/workload.py` | 把 SQL 转为物理表、连接和过滤条件，读取 JSONL 或作者的 `SQL\|\|true\|\|PG` 工作负载 |
| `price/stats.py`、`price/features.py` | 构建等宽直方图、类别频次摘要和双向 fanout。编码四组变长 token，以及表级 AVI、MinSel、EBO |
| `price/model.py` | 第一阶段对连接键和 fanout 做注意力编码，第二阶段加入表和过滤 token，最后融合 PG 估计和笛卡尔积规模 |
| `price/data.py`、`price/engine.py` | 按批填充、掩码、对数空间 MSE、预训练、微调、权重读写与评估 |
| `benchmarks/zero_shot.py` | 校验官方权重与输入，逐库输出分位数、均值、最大值及作者参考值 |

官方工作负载沿用作者的编码约定，包括把已作为连接键的列从过滤 token 中排除。自有 CSV 的默认路径会保留这些过滤条件，并对同一列的全部范围取交集。作者采用加一版 Q-error，即 `max((est+1)/(true+1), (true+1)/(est+1))`。若要与通常将基数截到 1 的实现对齐，评估自有工作负载时可使用 `--qerror standard`。

可运行下面的命令验证回归测试。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

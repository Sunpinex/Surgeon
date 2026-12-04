# CardEst-Doctor 的 PRICE / IMDB 实验

本页记录 CardEst-Doctor 的历史实验。当前方案和共用组件见[主项目说明](../README.md)。若需复跑下列旧命令，先按[归档清单](../../.archive/cardest-doctor-v1/manifest.json)恢复对应输入与产物。

## 1. 确定数据版本

作者的模型、查询文件和统计文件均以 SHA-256 固定。IMDB 微调文件中有 50,000 条 SQL，其中 44,361 条因公开元数据或直方图不全而无法编码。再去除语义重复以及与最终父查询的重叠，留下 5,475 条。按物理表集合预留 8 个盲测模板，随机种子为 42。从其余模板抽取 600 条支持查询及 600 条 Golden 查询；Golden 的原始 Q-error 在可见池的 P10 至 P70 范围内。盲测裁判只向诊断器返回 500 条的聚合指标。每条 Q-error 使用作者的 +1 平滑。

```bash
python -m cardest_doctor verify
python -m cardest_doctor baseline
```

程序已将本机真实 JOB 原表从独立的 PostgreSQL 17.12 副本导出到 `../.runtime/imdb_csv/`，并装入专用 PilotScope PostgreSQL 13.1。导出清单 SHA-256 为 `50a100c4d64d14714ae53420a7ec5863bf91898f0c5edce52246474933b0ed25`。21 张表中 19 张行数与 PRICE 的统计一致，`movie_info` 多 9 行，`person_info` 多 32 行。行数相同的表也不能凭行数证明内容逐行一致。

| 分区 | 已核对真值 | 与官方标签完全相同 | 本机真值较大 |
|---|---:|---:|---:|
| 支持集 | 600 | 525 | 75 |
| Golden | 600 | 515 | 85 |
| 模板盲测 | 500 | 430 | 70 |

上述 1,700 条均用真实原表按连接键的过滤后频数精确求和。另用数据库原生 `COUNT(*)` 复核了 8 条一致查询和 4 条有差异的查询。有差异的查询最大相对偏差是 0.001992%。Q-error 使用官方标签，实际计划审计使用本机快照的真基数；审计凭据同时保存两者。可复核[分区真值对照](../doctor_runs/imdb/data_reconciliation.json)、[原表来源与校验和](../doctor_runs/imdb/raw_source.json)和[数据库复核样例](../doctor_runs/imdb/row_drift_probes.json)。

## 2. 诊断并冻结候选

本次使用终端 Coding Agent 模式。先在支持集做梯度归因、输入干预、激活钩子和 SVD，再试验三类补丁。共调用 12 次工具，预算为 30 次。PG 输入的双侧扰动在 8 条尾部查询上给出 0.84 的中位弹性。试验对比使用同一份基线权重和切分，修复只使用支持集监督，Golden 提供保持原预测的锚点。全参 AdamW 使用 600 条支持查询、1 个 epoch、19 次参数更新，学习率为 0.00001。此次运行使用 CPU。

| 模型 | 盲测 P95 | 盲测 P99 | Golden P50 |
|---|---:|---:|---:|
| 原版 PRICE | 75.929 | 2,799.07 | 1.5861 |
| L1 闭式修正 | 55.107 | 3,671.85 | 1.6087 |
| L2 门控残差 | 45.577 | 4,566.88 | 1.5754 |
| L3 激活钳制 | 75.929 | 2,407.13 | 1.5861 |
| 全参 AdamW | 20.563 | 1,130.69 | 1.8607 |

本轮预先指定的目标是盲测 P95 改善，Golden P50 上升最多 2%。L2 的 P95 优先级最高，P99 却恶化。AdamW 的 P95 和 P99 都更低，Golden 中位误差上升约 17.3%。候选的权重、成本、原始指标和调用记录可在[实验报告](../../.archive/cardest-doctor-v1/price_repro/doctor_runs/imdb/session_01/report.json)及[诊断轨迹](../../.archive/cardest-doctor-v1/price_repro/doctor_runs/imdb/session_01/trace.jsonl)核对。

CPU 上 L1 构造耗时 2.76 秒，L2 耗时 5.23 秒。按本实现计入账本的序列化补丁分别为 15,261 和 54,368 字节。L2 的训练时间满足 120 秒预算，其序列化大小超过方案的 50 KB 目标。L1 的端到端构造时间也超过方案给出的 50 毫秒目标。本机测到的延迟随线程调度变化，运行日志给出 5 次配对测量；这些数据不能直接推断显卡表现。

同一诊断会话在同一已提交快照上重试同层 L1 时，可以复用支持集和 Golden 集的激活与局部雅可比。缓存最多保留 64 MiB，同层回滚后可继续使用，提交候选或更换目标层时重新采集。性能验收应分别计量首次构造和复用后的重试。

```bash
python -m cardest_doctor run --controller stdio --run-dir doctor_runs/imdb/new_session
```

上面的命令通过 JSONL 读取终端指令。`--controller local` 可运行本地固定策略。每次实验使用新的目录，`--max-steps` 可指定工具步数，上限为 30。

```bash
python -m cardest_doctor dossier --live-audit-manifest ../.runtime/imdb_csv/manifest.json
```

该命令在本地预览发给决策器的档案。它用支持集统计连接图、谓词数、连接键角色和分组尾部误差，用 Golden 集提供基线指标。连接键角色按 JOB 基准中的公共电影键归类，另行报告快照导出约束实际声明的角色。

```bash
python -m cardest_doctor run --controller local --run-dir doctor_runs/imdb/new_session \
  --audit-dir ../.runtime/pg13-ops/new-session-audit \
  --live-audit-manifest ../.runtime/imdb_csv/manifest.json \
  --factorized-cache ../.runtime/imdb_counter
```

审计绑定指定清单的 SHA-256，复用与请求一致的凭据，并将新的逐查询证据写在本机。计数缓存默认位于审计目录的 `counts.sqlite`，也可通过 `--live-audit-cache` 指定。分析工具可从声明的本地张量句柄读取输入，执行受限的 Python 数值表达式，返回至多 3,500 字符的统计输出。脚本在独立进程运行，限时 30 秒。

如要验证 L3 的过滤后基数上界，在上面的命令中加入 `--filtered-bounds`。该选项先取得每个表应用本表谓词后的精确行数，再把这些行数相乘。单表行数来自同一快照的缓存、已核验的本地投影或本机 PostgreSQL 的只读计数。新护栏要求每条推理输入都有相应上界。已有整表上界补丁沿用原格式。

重新生成审计请求或执行 `promote` 时，使用同一份清单、计数缓存与 `--filtered-bounds`。在线估计器从审计凭据读取根查询及多表子查询的上界，计时前核验覆盖情况。计时期间直接使用凭据中的数值。

## 3. 实测计划回退与 P-error

PG13.1 配置 21 个主键和 23 个 JOB 次级索引。在同一版本、数据、配置与索引下，依次注入原版估计、候选估计和真基数。比对物理树含扫描方式、索引、连接顺序及连接方法；仅在真值重估与选定计划匹配时记录该成本。Golden 回退定义为换计划后，真值成本相对原计划增加超过 5%。600 条中最多允许 5 条回退。盲测 P-error 的分母是在真值输入下该优化器选中的计划成本。

实际的两表例子枚举出 3 个子查询。注入 17、17、400 时保留的物理计划形状相同。另一次故意使优化器选错哈希构建侧，固定原计划重估成本为 35.36，真值重选得到 21.50，P-error 为 1.64465。实际计划哈希和输出见[PG13.1 验证](../doctor_runs/pg13_smoke.json)。

全量审计使用三个可复现的原生改动。第一处处理哈希连接批次数变化带来的外侧扫描投影差异，第二处禁止正向 `HashJoin` 提示在审计事务中扩大哈希内存预算，第三处允许 Merge Join 按原计划保留内侧物化，并由优化器计算物化成本。在 64 kB 压力样例上，原提示把成本从 4,090.87 压低为 3,110.87；保留原预算后，固定计划重估和普通 PostgreSQL 的真值成本都为 4,090.87。收据记录实际可执行文件、扩展和源码补丁的哈希。这三个改动属于本次固定计划审计实现。[双向溢写对照](../doctor_runs/pg13_hash_spill.json) · [补丁说明](integration/pg13/README.md)

本机实例的启动、运行 psql 和重建方法见[数据库使用说明](../tools/POSTGRES_JOB.md)。启动后在同一 shell 中设置连接环境，从冻结补丁重跑审计。以下命令会在私有目录写入可断点继续的逐查询证据。

```bash
eval "$(python tools/postgres_job.py --runtime ../.runtime env)"
export DOCTOR_PG_ENGINE_MANIFEST="$PWD/../.runtime/pg13-ops/replay-engine.json"
run=doctor_runs/imdb/session_01
candidate=3a091c178609485d71e0c3fd2ef82f72cd488f871b911736582956a89c58fe99
tools/audit_doctor_candidate.sh "$run" "$candidate" ../.runtime/imdb_csv ../.runtime/imdb_counter ../.runtime/pg13-ops/receipts-v3
```

原表、私有查询及逐查询的计划都留在本机。计数器对支持的等值星形连接计算精确值，其他查询回退到数据库执行。数据库的数据和统计需固定。如果使用另一个数据快照、物理设计或软件版本，应使用新的审计目录。[审计输入说明](integration/AUDIT_INPUTS.md)

## 4. 最终比较与跨模型验证

只有通过完整门禁的冻结候选才能进入 `promote`，随后 `final` 比较原版 PRICE、已冻结的全参 AdamW 和最终补丁。一次性凭据位于 `artifacts/job_light_final_access.json`。本次开发从作者的测试工作负载中预留了 70 条顶层查询。此前 PRICE 基线复现曾评估含子计划的全部 766 条，另一次回滚数值检查曾使用其中 8 条缓存特征。因此这 70 条只对本次修复选型实施封存，不能作为历史上从未接触的外部盲测。论文复现中的 P95 15.45 对应 766 条工作负载记录，与 70 条父查询的分位数口径不同。

最终审计在第三版原生固定计划实现上从零重新采集 1,100 条查询。600 条 Golden 中 20 条换计划，1 条的真值成本上升超过 5%，回退率为 0.1667%。500 条模板盲测的 P-error 如下；每一项都使用相同的本机快照与优化器配置。候选标识为 `3a091c178609485d71e0c3fd2ef82f72cd488f871b911736582956a89c58fe99`。[计划审计汇总](../../.archive/cardest-doctor-v1/price_repro/doctor_runs/imdb/session_01/pg13_audit.json) · [冻结候选与完整门禁](../../.archive/cardest-doctor-v1/price_repro/doctor_runs/imdb/session_01/release.json)

| 模板盲测 P-error | 原版 PRICE | L2 门控残差 |
|---|---:|---:|
| P90 | 1.2040 | 1.1776 |
| P95 | 1.5122 | 1.5097 |
| P99 | 2.8139 | 2.4225 |

候选冻结后只执行一次本轮最终比较。70 条 JOB-light 顶层查询的 Q-error 如下，越低越好。

| 最终模型 | P50 | P90 | P95 | P99 | 最大值 |
|---|---:|---:|---:|---:|---:|
| 原版 PRICE | 4.024 | 60.251 | 75.673 | 186.038 | 235.148 |
| 全参 AdamW | 2.552 | 10.264 | 17.710 | 40.032 | 41.155 |
| L2 门控残差 | 3.080 | 35.589 | 45.264 | 104.748 | 125.881 |

L2 相对原版在这 70 条上的 P95、P99 分别下降 40.19%、43.70%。AdamW 的绝对误差更低，它在 Golden 上超过了中位误差保护门限。模板盲测与最终查询得出的 P99 趋势不同，两组结果均已保留。[最终一次性评测](../../.archive/cardest-doctor-v1/price_repro/doctor_runs/imdb/session_01/final.json) · [独立回载五个快照的开发集对照](../../.archive/cardest-doctor-v1/price_repro/doctor_runs/imdb/session_01/development_comparison.json)

第二个适配器采用 MSCN 架构。它使用本机 6 张表每表 1,000 行的采样位图，以 600 条支持集标签训练 60 轮，再调用相同的 `DoctorSession` 和 `Judge`。500 条模板盲测的 Q-error P95 从 46.05 降至 45.66。初次运行因缺少自己的计划审计凭据而回滚。详见[首轮 MSCN 实验报告](../../.archive/cardest-doctor-v1/price_repro/doctor_runs/imdb/mscn_01/report.json)。

MSCN 可加载首轮冻结的基线权重，并对同一快照运行计划审计。根查询使用请求中固定的估计，单表子查询使用两端共享的本地精确计数，多表子查询由 MSCN 的原生位图编码和两端模型估计。使用已启动的 [PostgreSQL 13.1 重放 v4](integration/pg13/README.md#postgresql-131-replay-v4) 和本地连接环境执行以下命令。重试时指定新的输出目录，并复用同版本审计目录。

```bash
python -m cardest_doctor.integration.mscn_imdb --cache ../.runtime/imdb_counter \
  --baseline-checkpoint doctor_runs/imdb/mscn_01/mscn.pt \
  --live-audit-manifest ../.runtime/imdb_csv/manifest.json \
  --audit-dir ../.runtime/pg13-v4-example/mscn-audit \
  --out doctor_runs/imdb/mscn_audit_01 --controller stdio <<'JSONL'
{"tool":"apply_repair_and_judge","arguments":{"level":"L2_residual","config":{"steps":8,"seconds":15}}}
{"tool":"checkpoint_op","arguments":{"action":"commit","reason":"通过开发集门禁"}}
{"stop":"结束 MSCN 复核"}
JSONL
```

冻结的 MSCN L2 候选已在 v4 上完成 1,100 条审计。600 条 Golden 查询中有 2 条改变计划，1 条回退，回退率为 0.1667%。模板盲测 Q-error P95 从 46.0504 降至 45.6598，P-error P95 从 1.6848 变为 1.6853。候选通过开发集门禁并提交到开发会话。v3 已核验的 1,098 条在 v4 上得到相同的选定计划及真实基数重算代价。

MSCN 在线验收使用审计目录下匹配的私有请求和凭据。用 `runtime_estimation verify-mscn` 从冻结的权重和位图投影重算两端基数向量。用 `runtime_benchmark --model mscn --estimator-mode online` 在同一 PostgreSQL 13.1 部署上计时。两条命令都通过 `--checkpoint`、`--patches`、`--data-dir` 和 `--factorized-cache` 绑定输入。基数向量重算覆盖全部已审计查询，数据库计时范围由运行阶段决定。

本机交付时还从新的 shell 环境实际启动了已导入的数据目录，核对 21 张表行数、44 个有效索引、服务程序和扩展的 SHA-256 后正常关闭。可从[重启验收记录](../doctor_runs/pg13_restart.json)核对，日常使用从数据库说明中的 `start` 命令开始。

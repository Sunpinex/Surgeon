# 生成 PostgreSQL 计划审计的子查询输入

在项目根目录运行。所选候选的补丁链和基线权重须与本地审计请求中的 SHA-256 一致。数据快照、数据库统计、PostgreSQL 优化器参数在采集期间保持固定。IMDB 的正式估计输入和最终计划选择均使用 PilotScope 版 PG 13.1。只读取已分配给本次审计的 Golden 和模板盲测查询。

先用 `python -m cardest_doctor audit-request` 导出本次候选的本地 `request.json`。下例中的环境变量分别指向数据快照标识、PRICE 统计目录、预训练权重、候选补丁文件。可以使用表数据导出 manifest 的 SHA-256 作为 `SNAPSHOT`。所有命令使用同一套环境设置。

```bash
umask 077
python -m cardest_doctor.framework.pg_audit \
  --request request.json --snapshot "$SNAPSHOT" --discover discover.json

python -m cardest_doctor.integration.audit_inputs \
  --request request.json --discovered discover.json --snapshot "$SNAPSHOT" \
  --stats "$PRICE_STATS" --baseline "$PRICE_WEIGHTS" --candidate-patches "$CANDIDATE_PATCHES" \
  --cache private/subquery_counts.sqlite --output private/subcards.json --timeout-ms 120000

python -m cardest_doctor.framework.pg_audit \
  --request request.json --snapshot "$SNAPSHOT" --subcards private/subcards.json \
  --audit-dir private/audits
```

默认通过 libpq 的 `PGHOST`、`PGPORT`、`PGDATABASE`、`PGUSER` 等设置连接规划数据库。设置 `DOCTOR_TRUTH_DSN` 可将实际 COUNT 放在数据相同的只读副本。无套接字的独立副本可使用 `--truth-clone /private/pgdata --truth-postgres /path/to/postgres --database imdb`。独立模式会启动并关闭 PostgreSQL 后端，仅用于闲置的专用克隆。只读事务内执行 COUNT 仍可能需要长时间；一条语句超时可以提高 `--timeout-ms` 后重跑。每次成功的 COUNT 独立提交至 SQLite，跨查询、候选和进程重启复用。同一个快照标识必须始终对应完全相同的数据。

| 子查询 | 注入的真值 | 基线和候选的估计 |
|---|---|---|
| 完整查询 | 实际 COUNT，并与请求中的真值核对 | 采用绑定审计请求时两组快照的原始批量推理值 |
| 单表子查询 | 实际 COUNT | 两者均用实测真值，遵循 PRICE 评测约定 |
| 其余多表子查询 | 实际 COUNT | 对该子查询执行 `EXPLAIN (FORMAT JSON) SELECT 1 FROM ...` 取得行数，再分别送入两个 PRICE 模型 |

程序使用解析后的内等值连接、过滤条件和等值列的传递关系来识别原始查询。输出保留 PilotScope 精确返回的 SQL 字典键。发现丢失完整查询、特征缺失、模型 SHA-256 不符或实际根行数和标签不一致时，采集停止，同一快照下已完成的真值可继续使用。

已有独立核验的真值文件可选传入 `--verified-truth verified.json --truth-sha256 "$TRUSTED_SHA"`。格式为 `{"schema":1,"snapshot_id":"…","rows":[{"sql":"SELECT COUNT(*) FROM ...","truth":42}]}`。摘要应来自该次测量的可靠记录。普通训练标签及其他快照的结果不能作为这份材料。输出文件含本地盲测 SQL 和分项结果，仅聚合验收指标可进入 Agent 会话。

在相同快照上构建并校验 JOB 的数值列缓存后，可加 `--factorized-cache /private/imdb_counter`。适用星形等值连接的真值由原始数据的键频数乘积精确求和，其他查询回退到 PostgreSQL COUNT。运行计数器分别给出实际 COUNT 次数、精确频数计算次数与缓存命中次数。默认严格模式下，根查询仍要通过同一真值核对。

## 按本地数据变体进行补充审计

若本地数据导出与官方表行数有已确认差异，可显式使用 `--allow-local-plan-truth`。先在导出请求时将本地数据 manifest 的 SHA-256 写入 `local_plan_snapshot_id`，子查询准备与后续验收也必须显式启用本地模式并给出相同快照。重复使用严格模式的请求、错误的快照或缺少授权标记时，采集失败。

在此模式下，Q-error 仍使用原工作负载标签；规划和重计价使用该数据快照的实际根行数和所有子查询真值。每行证据同时绑定参考标签与实测行数。审计单独报告差异条数和幅度；结果表述限定为该本地变体。默认严格模式仍要求每行实测根基数与官方标签完全相同。

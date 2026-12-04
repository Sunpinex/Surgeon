# 在本机重启和复验 IMDB 实例

以下命令从 `price_repro/` 执行。需要 Linux、Python 3.10+ 和当前用户对实例目录的访问权限。已有实例的数据位于 `../.runtime/pg13-data/`，服务程序位于 `../.runtime/pg13/bin/`，原始导出位于 `../.runtime/imdb_csv/`。实例只监听本机 IPv4 地址。凭据从私有的 libpq passfile 读取。

## 使用已有数据

```bash
python tools/postgres_job.py --runtime ../.runtime start
python tools/postgres_job.py --runtime ../.runtime psql 'SELECT version()'
python tools/postgres_job.py --runtime ../.runtime psql 'SHOW shared_preload_libraries'
python tools/postgres_job.py --runtime ../.runtime psql
```

最后一行进入交互式 psql。其他本地客户端可通过下面的命令获取同一实例的连接环境，输出只包含连接地址、用户名、库名和 passfile 的路径。

```bash
eval "$(python tools/postgres_job.py --runtime ../.runtime env)"
psql -X -c "EXPLAIN SELECT 1 FROM title t JOIN movie_keyword mk ON mk.movie_id=t.id WHERE mk.keyword_id=1234"
python tools/postgres_job.py --runtime ../.runtime status
python tools/postgres_job.py --runtime ../.runtime stop
```

如果工作模式中的实验还在运行，需要在同一网络命名空间访问其服务。等该实例完成审计并正常关闭后，就能在本机 shell 使用同一份 PGDATA。

## 从导出重建

在一台新机器上，将原表导出复制到数据库服务器能读取的本地目录。导出格式是 21 份带表头的 UTF-8 PostgreSQL CSV、`tables.sql`（建表）、`indexes.sql`（21 个主键）和 `counts.csv`（两列 `tbl,n`）。只加载来源可信的导出，因为加载器会执行其中的两份 DDL。下面的构建脚本安装固定版本的 PilotScope PostgreSQL 13.1 与 pg_hint_plan 1.3.9。

```bash
bash tools/provision_pilotscope.sh ./my-pg 55431
python tools/postgres_job.py --runtime ./my-pg load --csv /path/to/imdb_csv
python tools/postgres_job.py --runtime ./my-pg psql 'SELECT count(*) FROM public.title'
```

加载器在一个事务里执行建表、21 次 COPY、21 个主键和 23 个 B-tree 次级索引的创建。提交前执行 `ANALYZE`，随后核对每张表的实际行数、索引总数，并安装 pg_hint_plan。已有加载回执的实例会复用现有规划器统计，只重新核对行数与索引。只想使用现有统计运行审计时直接执行 `start`。

本项目实例实测共 74,190,187 行和 44 个索引。次级索引依据 Join Order Benchmark 发布的外键列索引清单，固定提交 `a39603662e023e449cb2121997a5034df9e02ebf` 的 `fkindexes.sql`。这是本次计划实验采用的物理设计。完整的本机核对结果见 `../.runtime/pg13-ops/loaded_counts.csv`、`version.csv` 与 `validation.json`。[JOB 索引清单](https://github.com/gregrahn/join-order-benchmark/blob/a39603662e023e449cb2121997a5034df9e02ebf/fkindexes.sql)

## 固定物理计划重算成本

本机正式审计使用独立的 `../.runtime/pg13-replay/` 程序与共享库，沿用同一份 PGDATA 和统计。未修改的 PilotScope 安装保留在 `../.runtime/pg13/`。启动工具根据 `pg13-ops/replay-engine.json` 核对服务器程序与 pg_hint_plan 模块的 SHA-256，随后使用对应版本。补丁的默认行为沿用上游设置，只有固定计划重算的会话显式启用重放选项。

前一节的干净构建默认装入原版 PilotScope。需要复验正式计划审计时，可在已有 `my-pg` 环境中构建同样的隔离版本，然后切换服务程序。请先结束正在使用该数据库的查询。

```bash
bash tools/build_pg13_replay.sh ./my-pg
python tools/postgres_job.py --runtime ./my-pg stop
python tools/postgres_job.py --runtime ./my-pg start
python tools/postgres_job.py --runtime ./my-pg psql 'SHOW pg_hint_plan.cardest_preserve_hash_mem'
```

最后一条在普通会话中应返回 `off`。构建脚本依次把哈希连接外表投影和归并连接内表 Materialize 的重放补丁用于 PostgreSQL，再把哈希内存补丁用于 pg_hint_plan，记录三份补丁与产物的 SHA-256。已有实例重新启动时还会核对活动 postmaster 路径及模块加载状态。重放程序逐条核对优化器的物理计划，再读取由真实基数重算的成本。[投影重放补丁](../cardest_doctor/integration/pg13/hash_outer_replay.patch) · [归并连接重放补丁](../cardest_doctor/integration/pg13/merge_inner_replay.patch) · [哈希内存补丁](../cardest_doctor/integration/pg13/preserve_hash_mem.patch)

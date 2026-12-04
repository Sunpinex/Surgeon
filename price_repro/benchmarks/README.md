# 复现 PRICE 实验

以下命令在本项目根目录运行。数据库名沿用作者仓库，`genome` 表示 Visual Genome。

## 四个未见数据库上的零样本基数估计

```bash
python -m benchmarks.zero_shot --artifact-dir artifacts/official --offline --output my_results.json
```

压缩包中的 `artifacts/official/` 包含固定版本的官方权重、四个数据库的统计量和标注 SQL，共 25 个文件，约 50.84 MiB。每个文件都校验 SHA-256。整个过程可以在 CPU 上运行，无需安装 PostgreSQL。使用单独源码时，去掉 `--offline` 可下载缺少的文件。已有对应版本的作者仓库时，也可将 `--artifact-dir` 指向该仓库。可用 `--db imdb` 单独评估一个数据库，或用 `--device cuda --batch-size 64` 在 GPU 上运行。

报告包含每个库的总行数、按作者规则过滤的行数、实际参与评估的条数、MSE 和 Q-error 分位数。测试包含原始多表 SQL 和优化器产生的多表子查询。MSE 在 `1 + log1p(cardinality)` 空间计算。官方 Q-error 将预测、真实基数分别加 1，再取两个比值的最大值。`--predictions-dir scores` 还会逐库保存 `scores/<db>.npz`，包含原工作负载的查询标签 `query_id` 及模型原始输出 `prediction_log`，后者用 `expm1(prediction_log - 1)` 恢复估计基数。

`zero_shot_results.json` 是本项目用官方权重实测的结果。`artifact_readme` 来自官方仓库运行示例，`paper_table_2` 来自论文表 2。两者在部分分位数上有差异，例如 ErgastF1 的 P95 分别为 14.3196、14.57，Visual Genome 的 P99 分别为 114.4227、115.61，核对实测值时应分别比较。[论文表 2](https://www.vldb.org/pvldb/vol18/p637-zhu.pdf) · [固定版本官方运行示例](https://github.com/StCarmen/PRICE/blob/487f8d8669b5592b537ce294b6902378a500c256/README.md)

## 从头预训练与目标库微调

作者的实验划分包含 26 个预训练库和 4 个未见库。复用作者的标注 SQL 和统计量即可训练。需要重新采集统计量或执行数据库实验时，再下载约 17 GB 的原表。[官方原表](https://drive.google.com/file/d/1-sSihVzjgrFbO_LoiwbjI2sVOPxO7N2G/view?usp=sharing)

完整训练资源位于作者仓库，和上面的轻量测试下载分开获取。以下 Bash 命令将源码及数据固定在与权重对应的提交。

```bash
git clone https://github.com/StCarmen/PRICE.git official-price
git -C official-price checkout --detach 487f8d8669b5592b537ce294b6902378a500c256
upstream="$(pwd)/official-price"
```

全量预训练会将各库特征载入主机内存。下面使用作者的特征生成器逐库准备数据，随后用本项目的训练入口运行 150 个 epoch。特征生成器需要作者列出的 SQLGlot 版本，可单独安装在环境中。

```bash
python -m pip install 'sqlglot==18.17.0'
train_dbs=(accidents airline baseball basketball carcinogenesis ccs chembl consumer credit employee financial fnhk grants hepatitis hockey legalacts movielens sakila sap seznam ssb talkingdata telstra tournament tpc_h tubepricing)
train_inputs=()
for db in "${train_dbs[@]}"; do
  python "$upstream/setup/features_generate.py" --db "$db" --usage pretrain --bin_size 40 || exit 1
  train_inputs+=(--features "$upstream/setup/features/pretrain/$db/features40.pkl")
done
python -m price train "${train_inputs[@]}" --epochs 150 --seed 42 \
  --lr 2.85e-5 --device cuda --batch-size 64 --out results/pretrained.pt
```

本项目的训练入口使用单设备，按当前 minibatch 的大小填充输入。示例 batch size 64 适用于尝试单卡训练，显存占用随查询规模变化。减小 batch size 会改变每轮参数更新次数和训练轨迹。严格采用作者报告的 batch size 15000 时，其 README 给出的最低总显存为 160 GB，原训练脚本将 batch 分到 8 个 GPU。可在作者环境中，沿用上面生成的特征运行以下命令。[作者的环境与训练参数](https://github.com/StCarmen/PRICE/blob/487f8d8669b5592b537ce294b6902378a500c256/README.md)

```bash
(cd "$upstream" && python pretrain.py --query_hidden_dim 512 --final_hidden_dim 1024 \
  --n_embd 256 --n_layers 6 --n_heads 8 --dropout_rate 0.2 --batch_size 15000 --lr 2.85e-5)
```

已抽查 26 个预训练库各自的前 32 条工作负载，共 832 条，全部通过 SQL 解析和特征构造。Visual Genome 微调集的 50,000 条 SQL 也全部完成特征提取。若使用本项目的 SQL 特征实现从头训练，可在上面的 Bash 环境中直接传入各源库。

```bash
inputs=()
for db in "${train_dbs[@]}"; do
  inputs+=(--data "$upstream/datas/statistics/pretrain/$db" "$upstream/datas/workloads/pretrain/$db/workloads.sql")
done
python -m price train "${inputs[@]}" --device cuda --batch-size 64 --epochs 150 --out results/pretrained_native.pt
```

以 Visual Genome 为例，在目标库的 `finetune` 划分训练，并在独立的 `test` 划分评估。

```bash
db=genome
python -m price finetune --checkpoint "$upstream/results/model_params.pth" \
  --data "$upstream/datas/statistics/finetune/$db" "$upstream/datas/workloads/finetune/$db/workloads.sql" \
  --epochs 100 --lr 1e-5 --device cuda --batch-size 64 --out "results/${db}_finetuned.pt"
python -m price evaluate --checkpoint "results/${db}_finetuned.pt" \
  --data "$upstream/datas/statistics/test/$db" "$upstream/datas/workloads/test/$db/workloads.sql"
```

### IMDB 微调集的已知缺项

固定版本的四库零样本资源齐全。另行下载的 IMDB **微调** 统计文件只覆盖了部分列与连接边。在官方微调工作负载的前 32 条查询中，作者原版和本项目均有 27 条因缺少统计量无法编码。例如，首条查询用到了发布统计中缺失的 `complete_cast.movie_id`。只保留能编码的查询会改变微调工作负载。

要使用完整微调集，请从同一版本的原始 IMDB 表生成统计量。准备带表头的 CSV，每个关系使用物理表名作为文件名，包含微调 SQL 用到的列。下面的命令针对作者的竖线分隔、反斜杠转义格式。数字类别列的语义要按对应数据库指定，示例保留了发布的 IMDB 列类型标记。对于作者元数据中缺失的列，本项目默认给数值列建立直方图并给文本列建立频次摘要。补建的统计对应这一明确的编码选择，无法从发布物还原作者未公开的完整 IMDB 微调元数据。

```bash
imdb_tune="$upstream/datas/workloads/finetune/imdb/workloads.sql"
python -m price stats --tables raw/imdb --delimiter '|' --escapechar '\' \
  --workload "$imdb_tune" --bins 40 --out results/imdb_finetune_stats.json \
  --categorical cast_info.role_id --categorical movie_companies.company_type_id \
  --categorical movie_companies.company_id --categorical movie_info.info_type_id \
  --categorical movie_info_idx.info_type_id --categorical movie_keyword.keyword_id \
  --categorical title.kind_id
python -m price finetune --checkpoint artifacts/official/results/model_params.pth \
  --data results/imdb_finetune_stats.json "$imdb_tune" --artifact-compat \
  --device cuda --batch-size 64 --out results/imdb_finetuned.pt
```

## PostgreSQL 计划质量与端到端耗时

P-error 和执行耗时需要加载相同版本的关系表、安装带基数注入功能的 PilotScope，并配置其 PostgreSQL 实例。以下步骤将 PRICE 对测试查询的预测整理成作者的计划评估程序输入。全量子查询文件 `workloads_all.sql` 含作者用于计划评估的单表子查询。[PilotScope 安装说明](https://woodybryant.github.io/PilotScopeDoc.io/) · [作者的计划评估代码](https://github.com/StCarmen/PRICE/tree/487f8d8669b5592b537ce294b6902378a500c256/benchmark)

```bash
db=genome
python -m price predict --checkpoint "$upstream/results/model_params.pth" \
  --data "$upstream/datas/statistics/test/$db" "$upstream/datas/workloads/test/$db/workloads.sql" \
  > "${db}_predictions.jsonl"
python benchmarks/export_plans.py --predictions "${db}_predictions.jsonl" \
  --workload-all "$upstream/datas/workloads/test/$db/workloads_all.sql" --out "${db}_perror_input.sql"
```

在已配置 PilotScope 的 Python 环境中执行下面的示例。`PGDATABASE` 应对应所选数据库，`PGHOST`、`PGPORT`、`PGUSER`、`PGPASSWORD` 使用该实例的连接信息。作者的脚本会重新执行原始查询，组合子查询真值与模型估计，分别计算 P-error 和总执行时间。对仅含一个表、没有模型估计的子查询，按作者的实验约定提供真实基数。

```bash
export PGDATABASE="$db"
PYTHONPATH="$upstream/benchmark" python - <<'PY'
import os
from e2e import get_test_set_e2e_time
from perror import calc_percentile_list, calc_test_set_p_error

db = os.environ["PGDATABASE"]
conn = dict(db_host=os.environ["PGHOST"], db_port=int(os.environ["PGPORT"]),
            db_user=os.environ["PGUSER"], db_user_pwd=os.environ["PGPASSWORD"])
path = f"{db}_perror_input.sql"
errors = calc_test_set_p_error(path, db, "model", **conn)
print("P-error P50/P80/P90/P95/P99", calc_percentile_list(errors, [50, 80, 90, 95, 99]))
times = get_test_set_e2e_time(path, db, "model", **conn)
print("Total execution time reported by PilotScope", sum(times))
PY
```

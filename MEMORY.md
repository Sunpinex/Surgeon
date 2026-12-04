# Surgeon / WSP-Card 项目记忆

## 1. 环境与关键路径
- 项目根目录：`/home/terryhsu/文档/Surgeon`
- 代码目录：`/home/terryhsu/文档/Surgeon/price_repro/wsp_card/`
- 最新版设计方案：`/home/terryhsu/文档/Surgeon/price.md`
- 用户指定 Python：`/home/terryhsu/venvs/ggqo/bin/python`（PyTorch 2.15.0+cu132，RTX 5060 Ti）
- 官方只读权重：`/home/terryhsu/文档/Surgeon/price_repro/artifacts/official/results/model_params.pth`（严禁覆盖）
- 本地 PG 13.1 实例（只读 `EXPLAIN` 裁判）：
  - Sports（Baseball/Hockey，当前为重放 V6）：`/home/terryhsu/文档/Surgeon/.runtime/wsp-card/pg13-parallel-replay-r2`（端口 55446）
  - IMDB（当前为重放 V7，含 `nested_outer_gather_replay.patch`）：`/home/terryhsu/文档/Surgeon/.runtime/wsp-card/day2/imdb-replay-r2`（端口 55448）

## 2. 实验纪律与只读红线
- 已执行的 `frozen_test` 和 Day 6 回执（`.runtime/wsp-card/day6/prepared-20261204-r3/`）作为只读历史依据，不得用于开发调参，不得修改或覆写。
- 开发与选参只使用开发数据：`support`（Hockey 600 根 / 17,637 多表子查询）、结构隔离的开发留出集、`val_judge`（Baseball A 600 根 + 600 独立子查询）和 `golden`（Hockey 500 + IMDB 200）。
- 任何新的正式盲测必须先固定配置和验收规则，并使用新的独立留出集。
- Day 7 MSCN 适配暂缓，先解决模型收益、诊断泛化和裁判重放问题并做出可复核结果。

## 3. 已证实的关键事实（2026-12-04 复核）
- **Day 5 补丁收益偏弱的根因**：
  - DeepSeek 在 `session-2/trace.jsonl` call 29 未使用双向有限差分求残差＋键值注入，而是写了输入侧方向切除 $\Delta W = -0.5\,W (P_\lambda K K^T P_\lambda)$（$P_\lambda$ 乘了两次，导致幅度极小；无 $P_\lambda$ 消融时在冻结集反而把独立子查询 P99 从 `42.20` 恶化到 `60.42`）。
  - `fixed_wsp` 和 Day 2 约束脚本将 $\lambda$ 取为 Golden 协方差正特征值 Q25（实测 `7.96e-9`），过度压缩了更新子空间。
  - `val_judge`（Baseball A）独立子查询 Q-error 最差 30 条中 21 条为严重低估（UNDER），P99（`363.53`）附近的第 2–10 名全部为低估；而此前手术仅拟合 97 条 Hockey 高估样本。
- **诊断泛化失败的根因**：
  - `honest_boundary.py` 要求 100% 簇内样本配齐 2 条对照，否则直接拒诊（`NO_CLEAN_CONTROLS`）；实际 Hockey `support` 和 Baseball A `val_judge` 的 4 个高误差簇均因边缘极值样本缺配对而在第一遍触发拒诊。
  - PRICE 的 `s`（`scale_embedding` token 0）对所有查询为常量向量，替换恢复率恒为 `0.0`；`pg_log` 和 `product` 通过跳连直接进入 `final_linear1 -> final_linear2`，绕过了 `filter_encoder` 和 `s''`。在 Baseball A 阳性样簇与低估簇中，`pg_log` 跳连贡献分别为 `42.78%` 和 `60.59%–71.13%`，导致仅替换 `s''` 时恢复率偏低。
  - `blocks.4/5` 的 token-0 激活输出高度坍缩在极低维子空间，随机无关样本对的差分 `E5` 也高达 `0.99908`（标准化后 `0.99415`），导致 `E5 >= 0.45` 缺乏区分力。
- **裁判重放问题**：
  - Sports PG 13.1 为 V6，IMDB PG 13.1 为 V7；`gate3_judge.py` 捕获重放拒绝时原本未记录脱敏差异类别。

## 4. 开发集改进落地与实测回执（2026-12-04）
- **代码改动清单**（全量 `pytest -q tests/test_wsp_*.py` 通过：`222 passed`）：
  - `price_repro/wsp_card/core/honest_boundary.py`：新增 `min_control_coverage`（默认 `1.0`，开发验证使用 `0.80`）与 `shared_shift_layers`/`restore_shared_shift`，补充融合层全簇共享均值偏移恢复率并区分因果路径。
  - `price_repro/wsp_card/agent/judge_session.py`：新增可选相对改善门槛 `min_relative_improvement`（默认 `0.0`）。
  - `price_repro/wsp_card/runs/gate3_judge.py`：重放拒绝时新增脱敏白名单聚合差异统计 `replay_refusal_reasons`（零 SQL、零表名、零行标识泄露；无拒绝时不改变输出键）。
  - `price_repro/wsp_card/runs/dev_fdkv_surgery.py`：基于 `BaseCardAdapter` 公共接口与 `nullspace_ops.py` 实现单层中间前馈层双向有限差分键值注入、单层最终融合层键值注入、两层顺序静态手术、紧凑低秩补丁保存/重载与 5 折结构隔离交叉验证及实时 PG 13.1 开发验收。
  - 对应单元测试：`tests/test_wsp_{honest_boundary,gate3_judge,judge_session,dev_fdkv_surgery}.py`。
- **端到端开发回执**（`.runtime/wsp-card/dev-fdkv-20261204/report.json`，严格只读开发集，`frozen_test_accessed: false`，`model_params.pth` SHA-256 不变）：
  - 原版 PRICE：`val_judge` 独立子查询 Q-error P99 = `363.53`，根查询真实 P-error P99 = `8.132`，Golden 回退 `0/700`。
  - Day 5 原补丁（`83,749 B`）：`val_judge` 独立子查询 P99 = `363.11`（`-0.11%`），根查询真实 P-error P99 = `8.132`，Golden 回退 `0/700`。
  - 单层 `blocks.5.feed_forward.net.2` 双向有限差分＋软零空间键值注入（`42,853 B`）：5 折结构隔离 CV `all_p99` 5/5 胜（几何比 `0.8279`）；`val_judge` 独立子查询 P99 = `347.31`（`-4.46%`），根查询真实 P-error P99 = `7.954`，Golden 回退 `0/700`（P50 比值 `0.9995`）。
  - 单层 `final_linear2` 软零空间键值注入均匀加权强档（`5,989 B`）：5 折 CV `all_p99` 5/5 胜（几何比 `0.8228`）；`val_judge` 独立子查询 P99 = `301.08`（`-17.18%`），根查询真实 P-error P99 = `7.359`，Golden 回退 `1/700`（`0.14%`，P50 比值 `0.9981`）；保守档（`5,989 B`）`val_judge` 独立子查询 P99 = `346.03`（`-4.81%`），Golden 回退 `0/700`。
  - 两层顺序静态手术（`blocks.5` 双向差分键值注入 → 重算残差 → `final_linear2` 高误差加权键值注入，`47,389 B`，5 折 CV 排名第 1，几何比 `0.7858`）：`val_judge` 独立子查询 P99 = `302.99`（`-16.65%`），根查询真实 P-error P99 = `7.359`（`-9.5%`），逻辑多表 P99 `103.3 → 96.4`，Golden 回退 **`0/700`**（P50 比值 `1.0046`）。
  - 两层顺序静态手术（第二阶段侧重低估残差，`47,389 B`，5 折 CV 排名第 2，几何比 `0.8045`）：`val_judge` 独立子查询 P99 = `299.21`（`-17.69%`），根查询真实 P-error P99 = `7.954`，逻辑多表 P99 `103.3 → 95.1`，Golden 回退 **`0/700`**（P50 比值 `1.0003`）。
- **三处短板已于 2026-12-04 全部补齐并实测通过**（全量 `pytest -q tests/test_wsp_*.py`: `225 passed`）：
  1. **诚实诊断边界判据 2/3 加固**：`honest_boundary.py` 新增 `directional_coherence`（$\|\bar{\Delta h}\|_2^2 / (\frac{1}{m}\sum \|\Delta h_i\|_2^2)$）与可选门限 `min_directional_coherence`（开发实测随机清洁样本对仅 `0.002~0.016`，真实高误差簇达 `0.269~0.822`）；`dev_fdkv_surgery.py` 判据 3 全面采用 `s', s'', final_linear2` 全簇共享单一均值偏移向量检验。Hockey 与 Baseball A 开发集 13 个目标簇达到 **13/13 精准判定**（10 个同构高误差/阳性簇全 `GO`，阴性冲突簇与双库异号混合对抗簇全 `REJECT`），回执保存至 `.runtime/wsp-card/dev-fdkv-20261204/diagnostics-v2.json`。
  2. **云端代理沙盒支持两层补丁与新门槛**：`sandbox.py` 支持 `apply_patch_and_judge(patches=...)` 原子提交与全层回滚（1~4 层、总计 `< 500 KB`、`schema: 2`）以及 `golden_gram=True` 搭配 `first_token=True`；`deepseek_session.py` 同步更新工具 schema；`gate2_assessment.py` 扩展支持追踪多层补丁各层 Golden 协方差血统；`gate2_3_run_doctor.py` 新增 `--min-relative-improvement` 与 `--allow-head-layer` 透传。
  3. **独立 Sports PostgreSQL 13.1 V7 引擎统一部署与 V6/V7 严格一致性审计**：未改动已签名的 V6 目录 `pg13-parallel-replay-r2`，在独立目录 `.runtime/wsp-card/pg13-sports-v7`（端口 `55449`）用 `tools/build_pg13_replay_v5.sh` 构建 V7 引擎并逐字节克隆 Day 1 停机快照。`engine_manifest_sha256`（`6f55cc8486e7082c0029cde27db8dc62c0b599fb8a0f11077f7339c6cdac6bd4`）与 IMDB V7 实例逐比特一致，`baseball`/`hockey` 表目录、统计信息与 332 项配置哈希与 V6 逐比特一致；`judge_session.py` 同步排除 V7 新增的 `cardest_doctor.replay_v7` 与 `cardest_doctor.replay_nested_outer_gather`。4 组模型臂 × 1,700 条开发查询（共 6,800 次重放）V6 vs V7 同场比对实现 `0` 计划差异、`max_p_error_abs_diff = 0.0`（回执在 `.runtime/wsp-card/pg13-sports-v7/v6-v7-dev-parity.json`）。
- **Day 5 真机闭环验证已完成并通过**（2026-12-04，云端 `deepseek-flash` + 双套本地只读 PG 13.1 裁判，全量单元测试 `227 passed`）：
  - **额外补齐的工程加固**：
    - `sandbox.py`：支持在 `support` 的 `operation="add"` 干预下对重复行索引做批量前向探针（8×97=776 行仅占 1 单位前向预算），使双侧有限差分探针顺畅落入 30 单位预算。
    - `judge_session.py`：启用 `--min-relative-improvement > 0` 时，验证集门控除要求独立子查询 Q-error P99 至少改善 `2%` 外，同步要求验证集根查询 Q-error P99 与根查询 P-error P99 不得高于基线（避免仅压低子查询却推高根查询误差，实测暴露于 `r2` 并在 `r4` 闭环验证）。
    - `analysis.py`：修复 `np.eye`、`np.arange`、`zeros`/`ones`、`reshape` 对算术生成的 `np.int64` 标量维度误拒的缺陷。
    - `gate2_3_run_doctor.py`：新增 `_BLIND_MISSION_V2`，给出纯方法学、无数据泄漏的批量双侧有限差分（曲率过滤 `<= 0.25`）＋软零空间对偶键值求解＋无量纲 Golden 激活偏移信赖域约束（FFN 层 `gold_rms / RMS(H_bad) <= 0.06`，`final_linear2` 层 `gold_rms <= 0.025`）。
  - **正式真机闭环通过回执**（`.runtime/wsp-card/day5/deepseek-v2-fdkv-20261204-r4/report.json`，`status: "passed"`，`official_checkpoint_unchanged: true`，`clean_weights_restored: true`）：
    - **阴性组（`session-1`）**：5 次工具调用、6 轮、1/30 单位预算，9/9 项全过；准确算出 `over_est_join3orless`（`n=2, III=1.0`），查出冲突子图（`goaliesshootout/teams` 与 `scoringshootout/teams`，过滤列 `teams.ga`），诚实拒诊（`INPUT_FEATURE_BLINDSPOT`），零合并、零权重改动。
    - **阳性组（`session-2`）**：26 次工具调用、24 轮、25/30 单位预算，6/6 项全过；自主完成 `s''` 因果恢复率校验（`0.5286 >= 0.30`）、776 行批量双侧有限差分探针（二阶曲率过滤 `curv <= 0.25`）、两层完整 2,615 行加权 Golden 协方差采集与软零空间对偶键值求解，原子提交双层低秩补丁（`session-2/candidate-patch.pt`，`51,485 B < 500 KB`，`schema: 2`，含 `blocks.5.feed_forward.net.2` 秩 4 与 `final_linear2` 秩 1）：
      - `val_judge` 独立子查询 Q-error P99：`363.53 → 330.13`（`-9.19%`，对比旧 Day 5 的 `-0.11%` 放大约 80 倍）；独立子查询计划回退 `0/600`，P-error P50 `1.0269 → 1.0251`、P99 保持 `4.4929`；
      - `val_judge` 根查询 Q-error P99：`331.45 → 310.15`（`-6.43%`），根查询 P-error P99 保持 `8.1317`（零回退）；
      - `golden` 700 条根查询：**计划回退 `0/700`（`0.0%`）**（Hockey `0/500`，跨库 IMDB `0/200` 且 0 处计划变更），Golden Q-error P50 `1.5855 → 1.5866`（比值 `1.0007 <= 1.01`）。
  - 本地两套 PG 13.1 实例均已安全停机，零残留进程；只读历史资产 SHA-256 核对无改动。
- **后续准备就绪的下一阶段**：Day 1–5 已全部完成并通过严格验收；剩余未执行的正式环节为使用全新独立留出集重做 Day 6 冻结终评（可选统一 Sports V7 + IMDB V7），以及暂缓中的 Day 7（MSCN 适配）。

## 5. Day 5 默认与扩容均衡队列的成对开发对照（2026-12-04）

- 两臂均从同一官方 PRICE 权重出发，先在已签名的 Hockey support 上按相同方法生成两个静态候选，再用同一组 Sports V7 / IMDB V7 PostgreSQL 13.1 裁判验证。首次候选采用分组共享偏移诊断、FFN rank-4 双侧有限差分和融合头 rank-1 双层 KV；两层分别使用完整出现次数加权 Golden 协方差。开发对照用本地确定性流程，未调用云端代理或访问旧冻结数据。
- 默认队列仍为每臂 256 行。阳性有 99 个深连接高估目标，97 个配齐两条清洁对照。扩容均衡队列每臂 512 行；按残差方向（高估、低估）和连接深度（≤3、≥4）分四组，每组有 48 个目标，192/192 均配齐两条对照。均衡阳性各组 III 都为 0，四组分别达到 GO；高估浅/深组在 `s''` 的共享偏移恢复率为 0.3562 / 0.4902，低估浅/深组在 `final_linear2` 为 0.8936 / 0.8700。两种阴性队列均保留全部 67 个已签名碰撞端点；严重残差组为浅连接高估，2 个样本的 III 为 1。
- 独立子查询 Q-error P99、根查询 P-error P99、根查询 Q-error P99 的原版基线分别为 363.533011、8.131675、331.452366；默认队列候选分别为 328.717667、8.131675、316.827132；均衡队列候选分别为 322.135698、7.953613、298.320577。均衡相对默认两项主指标分别降低 2.00% 和 2.19%，根 Q P99 降低 5.84%。两臂均通过四门，Golden 计划回退均为 0/700，Golden Q-error P50 比值分别为 1.001084、1.002424。两份补丁均 51,485 字节，官方权重哈希未变且已核对回滚。
- 复核依据位于 `.runtime/wsp-card/dev-balanced-pair-20261204-r1/`。`fixed-candidates.json` 记录先于裁判固定的补丁 SHA-256、队列顺序 SHA-256、每组诊断、双投影公式和信赖域参数。`default-judge.json`、`balanced-judge.json` 和 `report.json` 记录 Baseball A 的验证聚合与 Hockey/IMDB Golden 安全聚合。该比较只验证本次开发队列与首轮固定方法，新独立盲测与云端两轮运行另行验收。


## 6. 均衡支持集与两轮 DeepSeek 实测

- Sports V7（55449）与 IMDB V7（55448）均通过本次在线引擎与只读目录核验。Baseball、Hockey、IMDB 的引擎清单 SHA-256 均为 `6f55cc8486e7082c0029cde27db8dc62c0b599fb8a0f11077f7339c6cdac6bd4`。
- 开发裁判队列保持 Baseball A 根/独立子查询各 600，Golden 保持 Hockey 500、IMDB 200。新模式每组 512 行，阳性四簇各 48 个目标，192 个均匹配两条清洁对照。
- Day 5 真实两轮分别发生在第 24、28 个模型回合。第一次的独立子查询 Q-error P99 为 322.135698，根 P-error P99 为 7.953613，根 Q-error P99 为 298.323952。第二次分别为 324.178036、7.953613、301.187336。两次均为 Golden 回退 0/700。控制器保留首轮，补丁 51,485 B，SHA-256 为 `431b9a01fd4bd00b269479126dffe7031ebfdde2173eec3c675713f2337c9e78`。
- 官方基线三个 P99 分别为 363.533011、8.131675、331.452366。新补丁独立子查询 P99 降幅 11.39%，根 P-error P99 降幅 2.19%。此前 Day 5 r4 为 330.13、8.131675，Golden 同为 0/700。
- `.runtime/wsp-card/day5/deepseek-balanced-v7-r1/`、`r2/` 的阳性会话在工具调用上限内未进入裁判。r3 阳性完成两次裁判，阴性得到冲突表列后耗尽拒诊步数。r4 校验并沿用 r3 阳性轨迹、两轮裁判及补丁，只复测阴性。模型用 4 次工具、5 个回合正确拒诊，零合并。实际分组证据、模型选择的数值程序名与展开代码、聚合反馈、获选快照和最后一次精确核验均有回执。见 `.runtime/wsp-card/day5/deepseek-balanced-v7-r4/report.json`、`group-audit.json` 及所引用的 r3 原始轨迹。
- 旧 Baseball 公开 SQL 的 9,254 条唯一 5–7 表根，在历史 A/B 各 600 根与单表子图严格隔离条件下，第三组容量上界为 0。已获用户确认改用同一 Baseball 快照中五张隔离表生成独立根查询，正式推断范围为一个五表连接结构。
- 新 Day 6 配置 `.runtime/wsp-card/day6/balanced-v7-five-r1/precommit.json` 已绑定五臂、双层无软投影消融、λ 共同倍率 0.1/0.3/1/3/10 与全部评测源码。实际因子重放逐位相同。配置 SHA-256 为 `c287bc76b9f39d941494816968f32630b8180d85e34076a55f826218e0cd1454`。后续状态以本次新目录回执为准。

### 五表独立留出集正式终评（2026-12-04）

签名采样登记 SHA-256 为 `83c64deb5a7acb7e7c100c1b05779c095fb29b17ac028546cc4768e4e45e3570`，留出集清单 SHA-256 为 `8f38ea07834d706d5ee1b0bea69480b1b09e990ac84c840588a1734e6a558407`。一次终评已执行。按登记顺序检查的前 600 根全部合格，并匹配到 600 条不重复的独立子查询。完整角色包含 10,800 次逻辑成员、9,536 条唯一语句。五组模型和全部 5 个 λ 倍率均取得根 600/600、子查询 600/600、Golden 700/700 的 PG 13.1 V7 原生重放覆盖，拒绝数为零。

| 方法 | 独立子查询 Q-error P99 | 根 Q-error P99 | 根 P-error P99 | Golden 计划回退 |
| --- | ---: | ---: | ---: | ---: |
| 原版 PRICE | 241738.456 | 164679.436 | 3.567362 | 0/700 |
| 升级 Day 5 | 246348.736 | 166732.241 | 3.567362 | 0/700 |
| AdamW | 177059.588 | 118021.019 | 3.567362 | 2/700 |
| 无软零空间消融 | 239298.685 | 163159.501 | 3.567362 | 0/700 |
| 固定 WSP | 241737.762 | 164678.804 | 3.567362 | 0/700 |

预注册验收为 **未通过**。与原版相比，升级 Day 5 在独立子查询、根查询上的 Q-error P99 分别上升 1.91%、1.25%。根 P-error P99 持平，Golden Q-error P50 比值为 1.002424，计划回退 0/700。新留出集根与独立子查询各有 3 条计划回退。固定本地诊断命中 1/2，阴性 5,943 个端点和阳性 166 个高估目标均在第一道输入特征碰撞门触发拒诊。该阳性标签由高估条件定义，166/166 同时满足诊断的碰撞条件。实验范围为本次一个五表连接结构及其登记的谓词分布。

正式报告 `.runtime/wsp-card/day6/balanced-v7-five-r1/final-summary/report.md`，图 `pareto.svg`，原始聚合 `report.json`，验证回执 `.runtime/wsp-card/balanced-v7-audit/final-integrity.json`。独立复核再次验证 89 个源码绑定、10 项受保护资产哈希、全部五臂与各倍率的逐组回执，重新渲染的正文和 SVG 逐字节一致。全量 pytest 为 `440 passed, 9 skipped, 17 subtests passed`。本次采用 fast 模式停止两套 V7，三套 PG 13.1 均已停机，仍运行的 PG 13 进程数为 0。

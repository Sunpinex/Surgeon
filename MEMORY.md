# Surgeon / WSP-Card 项目记忆

## 当前有效状态（2026-12-05）

本表汇总当前执行状态。后文保留各阶段实验记录，历史安排按本表更新。

| 项目 | 当前状态 |
| --- | --- |
| 当前执行方案 | `wsp_card_12_05.md`，SHA-256 `68e29a3acf7cc4b6c2abf7e4f41c3d7c758bbba903d95be43c34504a476f3a36` |
| Git 分支与阶段标签 | `experiment/wsp-card-p1`；本次阶段基线标签 `v3-p1-collision-mscn-ready` |
| 本阶段源码起点 | Step 1 提交 `22026d0`，标签绑定同一提交；工作区当时干净 |
| 最新完整测试 | Gather 修复与完整复跑停机后 `881 passed, 17 subtests passed in 40.47s`，零跳过 |
| 测试回执 | `.runtime/wsp-card/sales-five-plan-r2/pytest-final-after-shutdown.log` |
| 当前优先任务 | 512 根/1536 成本核验已闭环；敏感根仅4/512，需定位4改善与5回退，并推进分级门槛 |
| 正式门控源码基线 | `ebe70d3`；Golden 中位 Q-error 比值 ≤1.01、Golden 零回退；双轮为 45 单位和两次裁判 |
| 全半径候选模块 | 接口与专项测试通过，P1 双边校准未通过，正式入口待统一接入 |
| 新可预测性探针 | 已按用户确认登记五折树探针，R₁D≥0.50 准入候选、≤0.10 拒诊候选，其他状态单列 |
| 固定 TPC-DS 支持队列 | 512 条 SQL、四组各 48 目标、192 组原配对保留，补丁拟合待诊断通过 |
| 新 Day 6 五表终评 | 已执行，严格验收未通过，目录 `day6/balanced-v7-five-r1` 封存 |
| 旧 Day 6 终评 | 已执行，目录 `day6/prepared-20261204-r3` 封存 |
| 历史阴性校准 | Hockey 67 与旧 Baseball 131 签名端点已用于校准；后续独立终评需新样本 |
| MSCN | 联合29表编码及两份真实基线已冻结；验证尾部误差较大，手术与计划收益待实测 |
| 逐条验证根回退 | 旧 Day 5 r4 为 28/600；均衡版入选补丁为 18/600；两者 Golden 均为 0/700 |
| 后续门控调整 | 新方案提出中位容忍 1.03–1.05、Golden 回退率 <0.5%，待登记后实施 |

本次复跑使用可访问 GPU 的执行环境和现有 V7 引擎。PG 专项测试创建独立临时库。正式研究快照沿用只读资产。

Step 2 的 TPC-DS 阳性四组 R₁D 为 0.992493、0.983912、0.989267、0.976822。原阴性四组为 0.999973、0.924052、0.982360、0.971425，均为准入候选，双边验收继续待补齐阴性证据。历史 Hockey 67 与 Baseball 131 均因训练容量不足返回证据不足。该评分仍需后续方向集中度与因果检查。

此前 26 个浅层高估碰撞目标的描述性 R₁D 为 0.993718。当前输入可预测性证据需用于更新原盲区假设。原 192 个阳性、48 个阴性和配对保留，新清单另存。20 布局、100 折的来源隔离已独立核验；2,634 条重训预测最大绝对差为 0。详细回执为 `.runtime/wsp-card/plan-20261205-step2-r1/report.md`。

Step 2 输入核验发现旧 `p1-sales-independent-neighbors-r1/sampling-retry.log` 与原空文件指纹不同，现为 24 字节进度记录。其余 762 个登记文件匹配。该日志保留原样并排除出训练输入，差异见本轮 `source-audit.json`。

后续按已提出的六份文件范围与联合词表方案继续。新增混合数值/类别采样器及测试、MSCN 联合编码及测试、独立基线训练及测试。WSP core/agent 源码保持原指纹。

新 TPC-DS 阴性开发挑战测量190条SQL，独立重建得295对完整输入相同的跨来源冲突，涉及86端点，78个端点有双独立见证。遗漏的连接键谓词不同，完整PG输入与PRICE预测相同。86端点R₁D=0.0481427019，按原阈值拒诊。190真值均与独立FK投影一致。这是开发校准，独立验收需新样本。

Hockey新参考1953条，保留既有127参考后总2080，原67目标有41个折外预测、26个容量不足。Baseball固定3904条新参考与原131目标合计4035，89个原目标可评分、42个不足。完整两组R为null，保留原分母；可评分子集描述性R分别0.630646、0.842022。Baseball后段用精确加权连接计数补1082条，2822条原生前缀全部核验一致，720例SQLite对照通过。原候选与阈值保持固定。回执 `.runtime/wsp-card/plan-20261205-step2-sampling-r1/report.md`。

MSCN联合编码覆盖TPC-DS23表87列与IMDB6表26列，37连接，输入维数1029/119/37。独立train4830、baseline_validation800、保护身份102639；角色SQL/UID/父来源交集为零，受保护记录没有基数字段。32条原生COUNT与投影一致。固定60轮与240轮候选分别冻结，原生/适配/重载预测差均0，逐位回滚通过。两版TPC-DS验证Q99为26639.87/30957.48，IMDB为3308467.92/5932350.38；训练误差下降，验证尾部仍有泛化问题。两候选各800条独立CPU前向通过，分位数最大相对差分别9.51714e-7/7.79774e-6，符合预登记rtol1e-5、atol1e-6。回执 `.runtime/wsp-card/mscn-joint-baseline-r1/report.md`。

五个V7真值单键重放拒绝在原快照5/5复现。200次既有尝试中，最佳强制回放已恢复聚合与连接布局，最后差异为14个Hash Join的Inner Unique true→false。原客户端只保留普通分支的best差异，旧摘要因此停留在较早失败。该捕获时点的源码与引擎保持原指纹，私有回执 `.runtime/wsp-card/replay-five-private-r1/report.md` 保留。

用户随后批准pilot_client.py及两份相关测试。最近差异现覆盖强制分支，私有记录绑定设置。原生最小案例和供应源码确认pg_hint_plan强制SeqScan会清空indexlist，导致PG13唯一性证明丢失；成本200.62→310.76。新增候选仅省略已证明unique的Inner Hash Join内侧直接SeqScan提示，其余提示保留，完整物理比较继续生效。原V7最终measure五例5/5通过，差异0，历史基线成本及原候选SHA逐例一致。新增五例成本+0.0743%～+0.1606%，>5%改善0、>5%回退0。原91例加新5例合计96/96，成本下降>5%仍4/96，回退>5%为0/96。原引擎和历史资产未改，10个登记项目实例均fast/wait核验停机。回执 `.runtime/wsp-card/replay-repair-20261205-r1/report.md`，私有诊断目录 `.runtime/wsp-card/replay-five-diagnostics-r1/` 已封存。全量675项测试和17个子测试通过，零跳过。

采样与MSCN六文件批次已提交b563dfd，两个目录final-integrity.json分别绑定76与198个文件，复算差异0。三文件重放修复已提交bb35ca0。随后按确认范围新增联合真值诊断，实测见下段；分级门控仍按确认流程分批推进。

用户“继续”确认联合真值诊断两新增文件：tools/wsp_joint_oracle_probe.py和tests/test_wsp_joint_oracle_probe.py。以原support-cost-v7-r2的48个开发根为固定范围，reference/probe各24，五表/六表各24。高误差规则为abs(ln(max(base,10))-ln(max(truth,10)))>2；联合臂替换全部符合阈值的严格多表中间native键，根和单表估计保留。1056个proper槽位中218个入选，高/低估各109；真值零108、非零110，分布13根，另35根保留为空操作。四类向量共240次登记（48baseline、96single、48joint、48fulltruth），登记SHA699692576dc8d7186ad782506d6983abdb83d016c8aca89ae36f90001aca3f28。

原V7实测240/240核验，拒绝/缺失0，复用已有查询真值；只读快照核验沿用24物理表COUNT。根P-error P99原版1.0858161315→joint1.0559219765（-2.75315%），中位均1.000003166。joint计划变化12/48，成本改善>5%为3/48，回退>5%为0/48。single改善4/96，落在3个根，与joint改善集合完全重合，新增/失去均0。fulltruth成本改善>5%为4/48，P-error按定义1。原版仅4/48根P-error>1.05，当前负载计划收益空间偏小。13个有效干预根的P99为1.0858161315→1.0605913908，中位1.0007512363→1.0029676253；35空操作根计划与成本均原样。reference/probe的joint改善分别2/24、1/24。

本轮逐root保存完整cached selected/repeat/recost及cardhash。独立重建240向量、检查253原生事件、复算216主要分位数通过；另一份审阅逐值核对公开聚合、fold/width与配对分层。P-error分母为PG完整真值输入所选参考计划的重估成本，工具保留<1值；本轮该值观测0。成本供计划诊断，真实耗时待同库候选确定后测量。十个项目实例fast/wait停机，702项全量测试与17子测试通过，零跳过。报告 `.runtime/wsp-card/joint-oracle-48-r1/report.md`。

下一批需要先固定新开发负载的生成/筛选规则，再测联合计划敏感度。全新留出继续封存。分级门槛当前散布7个消费者，需统一登记policy后同步；中位上限1.03–1.05尚需选定数值，验证根逐条回退上限或净改善规则也需确定，详见本轮method-review.json。现行源码门槛保持原版。

用户随后明确确认两新增文件tools/wsp_plan_sensitive_workload.py、tests/test_wsp_plan_sensitive_workload.py，以及敏感资格base根P-error>1.05且joint成本<.95base的严格登记规则。本轮保留原512行/192配对，251三表按既有4FK补五表，261原五表SQL原样；语义去重后512父根、349上级sourcegroups/组件。register a7c55b7eb77d08d3e3b2e456b2d47d1550a95ad4a834aa0b9afd6432e48f5851，panel fe3d982206f9738769a4daabf41b02e81db50e093d07df1f8f7c2a24cf562a50。仅5表support缓存与原7表support允许域，其他role表域交集0。

完整evidence为8422不同SQL/10240 native槽，10个预锁COUNT实返值全等于exact projection；512根全部finite/bounded，194根含2444个higherror proper keys、318根noop。counter补singleton/fact-only/所有许可比较/NULL/FK/money cents。26列21670146 cells与原SQL单位缓存逐值等，93061 NULL同位。CUDA无梯度纯前向，vectors SHA 3a3b0c99e74d2149c8dbdbad733eab74d67348787900b98424e6c638128a50f1。

512根3臂共1536次实测，1521 verified、15 refused，5根三臂全拒绝/cache空；每臂507verified+5refused，完整512分位数all_registered=null。当前507已核验根joint成本>5%改善4、>5%回退5，P99 1.0481301485→1.0558188232（+0.733561%）；fulltruth>5%改善5、回退0。登记敏感资格已知4个根/4来源组，完整512的资格范围暂4～9。原3表来源251根=247verified+4refused（joint改善2/回退1），原5表261根=260verified+1refused（改善2/回退4）。独立重建1536vectors/1710原生events/全部公开聚合一致，主分母保持512。

原192配对原样保留，派生父根资格以本轮重新核验为准。三表来源96组三端truth仍相等69组、双control Q<exp(.3)34组、两项交集20组；五表来源96组均保持两项，合计交集116/192。三表target truth变化17/96、control变化29/192；派生target仍higherror186/192且truth均>0。原配对、512成本根与完整分母均按原登记保留。详见parent-pair-review.json。

5拒绝根匿名索引76/180/396/448/500，私有capture定位target为SimpleAggregate→三层串行Inner HashJoin外侧链→NestedLoop→outer Gather(2workers)→parallel SeqScan。当前parallel_outer_gather_replay.outer_gather_replay_selector只认Aggregate直接连接NestedLoop，漏掉深层路径。原V7原生引擎已支持；runtime隔离提供原选择器后，两种保守hint变体均5/5完整_physical差异0，真值成本逐例相等；full scans仍3处InnerUnique差异并拒绝。原SOURCE/引擎/原results未修改。私有capture独立登记与封存于sales-five-plan-r1/refusal-capture-r1，原15拒绝继续保留。

最小后续修复范围为cardest_doctor/framework/parallel_outer_gather_replay.py与tests/test_pg13_outer_gather_replay.py，需按用户多文件修改前确认流程另批同意。建议识别串行Inner HashJoin外侧祖先链并保持唯一Gather/并行baseSeqScan/别名/父子关系与完整物理核验；原直接路径兼容。确认后新目录重新登记并全量复跑1536次，核对原507根计划和成本逐项一致，补齐5缺失。原runtime与旧回执封存保留。

本批新工具/测试已冻结，85专项通过；停机后787全量与17subtests通过，零跳过。10个项目实例均fast/wait核验停止。官方weights、原512/配对、原V7指纹保持。当前报告 `.runtime/wsp-card/sales-five-plan-r1/report.md`；完整面板成本核验待上述5根补齐，正式新留出继续封存。

用户“下一步”续推已提交的两文件Gather修复范围：cardest_doctor/framework/parallel_outer_gather_replay.py与tests/test_pg13_outer_gather_replay.py。识别器沿serial Inner HashJoin的合法Outer祖先链迭代下行至Inner NestedLoop→Outer Gather→direct parallel SeqScan；保留0层路径、唯一Gather/parallel scan/alias、worker整数范围与父子关系，实际tested depths0/1/3/5，独立审阅至64。producer与_audit_row继续共用selector，_physical全字段比较、pilot_client、原C/引擎均保持。helper SHA27cc82e3e0835be7cd66b5e440f5e7e4ed0efcb177d36ba5ad884e8a4216a2b8；test SHAc0e085136caa24ea4cfd810dce2b74e3d315108b443f806e4fdb898e8a904b33。

新登记sales-five-plan-r2全量重跑，register31fd2a31c385c3b469324b90f3e989788d691c05f1f75d059069f775e34e3549，vectorsbd41dbfd6dfc7e9b1cdfff2a08cfcabe6516a9fb4a936f13fbcbe20afa7ca825，results700b71e3e19f263a1ddb696a558570c4abe67bd90923a1b35b230b8b2281b200。旧19输入/原512行与192配对/349source/8422观察及1536候选向量逐值相同，27登记源码仅helper hash变化。原507根1521病例的整份measured记录（计划digest/真值成本/Q/P）完全一致；旧5根15病例全部补齐，512/512根、1536/1536核验，拒绝/非法/缺失0。r1封存572文件hash仍无差异。

完整512结果：baseline根P-error P50=1.0001818716、P95=1.0183680935、P99=1.0479867222；joint P50=1.0000578030、P95=1.0116559582、P99=1.0555868682（P99+0.725214%），计划变化184/512、成本>5%改善4、>5%回退5。fulltruth计划变化460/512、>5%改善5、回退0、Perror按定义1。敏感资格确定4/512（0.78125%，4来源组），新补5根baseP仅1.0072～1.0202，均低于1.05且无新增>5%改善，所以总体结论保持。所有Perror<1观测0。

独立重审1730完整原生events与1536病例/全部公开聚合一致，原507成本计划逐项parity0差异。原派生父根配对资格116/192继续按输入完全一致诊断保留，成本分母512。完整成本结果供计划诊断，当前面板高敏感数量有限。深层Gather专项96项与相关146项测试通过；最终全量881项+17subtests通过，零跳过。10个项目实例fast/wait停机，官方weights/引擎/快照登记保持。报告 `.runtime/wsp-card/sales-five-plan-r2/report.md`。

下一步候选是支持区成本改善4根与回退5根的逐键/留一干预，先只读预检、不增加新测量。两集合无重叠，共9根/9来源组；每根14个proper键全是higherror低估且truth>0，共126键。全single-key126+joint留一126+三参照27=279逻辑病例；候选无重复，按int truth/float fulltruth分开hash预计288 native measure cache键。该下一批须另列两新文件范围并确认，原512参照、阈值与新留出封存继续保留。Step3分级门槛与正式负载验收仍待推进。

## 1. 环境与关键路径
- 项目根目录：`/home/terryhsu/文档/Surgeon`
- 代码目录：`/home/terryhsu/文档/Surgeon/price_repro/wsp_card/`
- 原始设计方案：`/home/terryhsu/文档/Surgeon/price.md`；当前执行方案为 `/home/terryhsu/文档/Surgeon/wsp_card_12_05.md`
- 用户指定 Python：`/home/terryhsu/venvs/ggqo/bin/python`（PyTorch 2.15.0+cu132，RTX 5060 Ti）
- 官方只读权重：`/home/terryhsu/文档/Surgeon/price_repro/artifacts/official/results/model_params.pth`（严禁覆盖）
- 本地 PG 13.1 实例（只读 `EXPLAIN` 裁判）：
  - Sports 历史 V6（只读保留）：`/home/terryhsu/文档/Surgeon/.runtime/wsp-card/pg13-parallel-replay-r2`（端口 55446）
  - Sports V7：`/home/terryhsu/文档/Surgeon/.runtime/wsp-card/pg13-sports-v7`（端口 55449）
  - IMDB（当前为重放 V7，含 `nested_outer_gather_replay.patch`）：`/home/terryhsu/文档/Surgeon/.runtime/wsp-card/day2/imdb-replay-r2`（端口 55448）

## 2. 实验纪律与只读红线
- 已执行的 `frozen_test` 和两轮 Day 6 回执（`.runtime/wsp-card/day6/prepared-20261204-r3/`、`.runtime/wsp-card/day6/balanced-v7-five-r1/`）作为只读历史依据，不得用于开发调参，不得修改或覆写。
- 开发与选参只使用开发数据：`support`（Hockey 600 根 / 17,637 多表子查询）、结构隔离的开发留出集、`val_judge`（Baseball A 600 根 + 600 独立子查询）和 `golden`（Hockey 500 + IMDB 200）。
- 任何新的正式盲测必须先固定配置和验收规则，并使用新的独立留出集。
- 当前按新方案并行准备 MSCN 的 TPC-DS 编码与冻结基线。冻结后的手术继续使用纯前向路径。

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
      - `val_judge` 根查询 Q-error P99：`331.45 → 310.15`（`-6.43%`），根查询 P-error P99 保持 `8.1317`；逐条计划回退为 `28/600`；
      - `golden` 700 条根查询：**计划回退 `0/700`（`0.0%`）**（Hockey `0/500`，跨库 IMDB `0/200` 且 0 处计划变更），Golden Q-error P50 `1.5855 → 1.5866`（比值 `1.0007 <= 1.01`）。
  - 本地两套 PG 13.1 实例均已安全停机，零残留进程；只读历史资产 SHA-256 核对无改动。
- **本节记录时的阶段验收**：Day 1–5 已通过当时验收。后续五表 Day 6 已执行并未通过严格终评；MSCN 已通过适配验证，当前真实实验准备见顶部状态表。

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


### catalog_sales 固定目标正常对照补采（2026-12-05）

本轮锁定 794 个原有稳定目标，只在 TPC-DS SF1 的 catalog_sales 开发支持区补采。目标和两个正常对照要求连接图、过滤列、输入布局和整数真值完全相同，三者来源两两独立。9,180 次定向采样新增 24,015 条唯一 SQL，合并池共 52,571 条。局部近邻规则下配齐的目标从 1 个增到 308 个，高估浅层、深层各 18/185、27/225，低估浅层、深层各 133/214、130/170。按每组 48 个封顶，共覆盖 141/192 个名额，正式 512 行阳性队列仍未通过。

高估目标中 352 个真实行数为零。新旧池 11,567 条零行查询的 PRICE 最低估计为 4.5394 行，正常阈值为严格小于 1.34986 行。独立实现对 794 个目标和 308 组实际配对复核一致。原 P1 碰撞门在合并池中对四组全部 14,009 条高误差查询检出见证。全量 pytest 通过 529 项，另有 17 个子测试通过，TPC-DS V7 已 fast/wait 停机。

本轮回执为 `.runtime/wsp-card/p1-sales-targeted-r1/report.md`，逐目标明细为同目录 `targeted-match.json`，带 SQL 的配对为 `verified-triplets.json`。目标登记 SHA-256 为 `002f92612b2a3fca55b76584a8187d9d64241c1d4ec887f8311842912be99dee`。


### catalog_sales 非零高估目标与原碰撞门（2026-12-05）

本轮仅使用 TPC-DS SF1 的 catalog_sales 开发支持区。固定上一轮 794 个目标，308 个历史配对在扩大后的 71,041 条 SQL 中仍全部有效。6 种布局的 1,152 个新来源共生成 18,470 条新 SQL。真值大于零、局部稳定且能配到同结构同整数真值的两个独立正常对照的新增高估中心，浅层 315 个（262 个独立来源），深层 277 个（201 个独立来源）。每个新来源最多计一次，从中选出浅层 30 个和深层 21 个。512 行候选队列已落盘，含四组各 48 个目标、278 条不同的配对对照及 42 条正常背景。入选的低估目标及旧高估目标均沿用原配对。

原登记碰撞门未通过。完整开发支持池的 22,299 条高误差 SQL 全部具有碰撞见证，四组碰撞指数均为 1.000，准入上限为 0.25。独立核验了 4,089 个目标或对照的见证距离与真值差。仅在 512 行内重算，四组分别有 41/48、48/48、48/48、48/48 个目标触发碰撞。正式 P1 的阻塞项为原碰撞门，四组配对名额已满足。回执目录为 `.runtime/wsp-card/p1-sales-nonzero-high-r1/`，明细见 `report.md`、`selected-queries.json`、`match.json` 和 `crosscheck.json`。


### catalog_sales 固定 512 行的碰撞门双边复核（2026-12-05）

锁定上一轮 512 条 SQL 的成员与顺序、192 组目标/对照。逐条复算 4,089 条旧全池见证及 497 条队列内旧见证，均仅因剔除恒定维度就移出平均 L1 的 0.03 半径。穷举队列内的 6,495 对原门见证，6,375 对（98.15%）由旧分母稀释造成越界。固定 192 个目标到 71,041 条开发支持 SQL 的旧有向见证为 887,285 条，删除恒定维度后剩 315 条，167 个目标清除全部旧见证，25 个仍有见证。

在完整开发池上按活跃维 L∞ < 0.03、最多 5 近邻、冲突占比至少 40% 的登记规则，高估浅/深及低估浅/深的全池 III 分别为 109/7,856、145/10,433、22/2,425、6/1,585，均低于 0.25。固定的 192 个目标共有 0 个局部碰撞，192 组三端有覆盖且均未触发。目标的所有近邻均来自各自同源查询，跨来源覆盖为 0/192，单独用 512 行时目标覆盖也为 0/192。历史阴性按同一规则为 Hockey 0/67、旧 Baseball 0/131、catalog_returns 深高组 0/31，原门均全中。双边验收未通过，正式 P1 仍停在碰撞准入。已有项目相关测试通过 47 项。完整回执在 .runtime/wsp-card/p1-sales-collision-audit-r1/report.md。


### catalog_sales 独立来源近邻双边复核（2026-12-05）

保持固定 512 行和 192 组原配对。锁定活跃维极差至少 10⁻⁶、L∞ 严格小于 0.03、最近最多 5 个邻居、真值自然对数差严格大于 2、冲突占比至少 40%。同一采样器分别为 192 个阳性及 48 个阴性锚点补采两个独立种子面板，每个锚点 48 个槽位。11,520 个槽位得到 11,145 条新 SQL，阳性 8,979 条、阴性 2,166 条。V7 与独立位图逐条核对真值，54 条分层原生 COUNT 和五表 SQLite 都一致，V7 已 fast/wait 停机。

合并面板中 192/192 个阳性目标各有至少 5 个独立来源近邻。高估浅/深、低估浅/深四组 III 分别为 4/48、0/48、0/48、0/48，均低于 0.25。以扩充后的全池复核，190/192 组原配对的三个端点仍均有局部覆盖且不触发碰撞，另外两个浅层高估目标触发碰撞。48 个新阴性锚点在 A、B 与合并面板均 48/48 具备 5 个近邻，III 却均为 0/48。全半径有冲突的锚点分别为 11/48、12/48、13/48，合并共 62 条跨来源真值冲突边；每锚点前五最多一条冲突。旧 71,041 池的 3,433 条高误差严格半径内冲突关系均来自重合来源。双边验收仍未通过，实验只做诊断，没有拟合。完整报告与签名回执位于 .runtime/wsp-card/p1-sales-independent-neighbors-r1/。


### catalog_sales 阴性定向近邻复查（2026-12-05）

保留原 512 行及 192 组配对，按上轮同一活跃维 L∞ 0.03、最邻近 5 个和冲突比例 40% 复算。上一轮 62 条严格跨来源冲突的合并排名中位数为 33，只有 3 条进入前五，另 59 条严格远于第五邻居。真值 ln 差为 2.1401–4.8363，覆盖的 75 条唯一 SQL 从五张原始表逐条 COUNT 一致。

冻结两批独立种子和相同候选预算，以 13 个阴性锚点的 31 条旧冲突为导向，各批独立补采，并给全部阳性、阴性锚点登记新槽位。5,760 个槽得到 5,432 条唯一 SQL，含阳性 4,423、阴性 1,009。阳性 C/D 四组均低于 0.25，合并四组为 4/48、0/48、0/48、0/48，192/192 个目标有至少 5 个独立来源近邻。87,618 条完整开发池复核中，192/192 组原配对三端均有近邻且未标记碰撞。

固定 48 个阴性锚点 C、D 和合并 III 为 11/48、10/48、5/48，均低于稳定拒诊所需的严格高于 0.25。有 10 个锚点两批单独均触发，合并重排后 5 个锚点的前五冲突降为至多一个。合并全半径仍有 198 条冲突，涉及 13/48。深层高估组单列为 8/12、7/12、5/12。两套实现对 240 锚点 × 5 范围完全一致；106 条原生与原表计数一致，V7 已停机。正式 P1 双边验收仍未通过，只作诊断推理。回执在 .runtime/wsp-card/p1-sales-directed-neighbors-r1/report.md。


### 12 月 5 日修复计划首批实施

用户确认新增全半径碰撞模块及专项测试、MSCN 适配器及专项测试，并修改适配器导出，共五份源码。候选规则固定71,041条开发输入的活跃维与量程，要求两个与目标及彼此来源集合均不相交的冲突见证。原始半径0.03下阴性C/D/合并均13/48，阳性合并浅高26/48，未通过双边门。量程半径0.05/0.075/0.10下阴性为11/13/13，阳性浅高24/26/26。720项最小见证距离审计显示当前固定量程下，三面板共同需要r>0.07239898且r<=0.02040610，可行区间为空。35个原无见证阴性第二独立冲突最小距离0.1171309。

按新文档授权，旧Baseball131端点再次以校准用途受限读取，仅输出聚合；与Hockey67共同按父根集合核验独立性。量程三个半径下两者命中均0，原生近邻母体分别为131端点与17637条Hockey多表支持。历史端点已作本轮校准。512条SQL及原192配对保留；初始登记额外加入的正常对照跨来源近邻覆盖门已纠正为附加诊断。

独立实现复核3840项评分及96项距离一致，公开碰撞模块2880项真实判断一致。MSCN适配器复用原生模型，纯前向捕获、三路池化干预、多层补丁和回滚已通过公共沙盒测试。真实归档IMDB权重四种无标签合成输入原生/适配预测差0，权重逐位回滚。TPC-DS编码、冻结MSCN基线及真实裁判收益仍待实施。

测试全量554项通过、17个子测试通过，两项原生PG13测试单独补齐，共556项，新增27项。P1校准未通过，正式碰撞入口尚待统一接入；本轮固定512行尚未拟合补丁。回执为 `.runtime/wsp-card/p1-full-radius-preflight-r1/report.md`，含尺度、可行区间、历史聚合、真实MSCN权重和测试日志。


### 26 个浅层高估目标槽位与历史邻居总数

按固定量程半径0.075、C/D合并，提取26目标与52登记见证的完整槽位差，并附全部126冲突对。52对各7–15个不同槽，共571个槽，独立按原生float32编码重建均一致。差异类型涉及谓词上下界、单列选择率、表内派生选择率和归一化PG；直方图、扇出、表规模差异0。Hockey/Baseball按固定目标→跨源邻居有向关系计数，raw0.03为2/22，range0.05为0/16，range0.075为0/18，range0.10为3/18。range0.075的Baseball18条关系对应9个无向对，覆盖18个目标且各只有一个邻居，冲突边0。回执为 `.runtime/wsp-card/p1-full-radius-details-r1/report.md`，包含26目标逐槽位值及独立核验。

### 12 月 5 日项目现状复核与回退统计澄清

旧 Day 5 `deepseek-v2-fdkv-20261204-r4/session-2/trace.jsonl` 第 27 行记录验证根查询计划回退 28/600、独立子查询 0/600、Golden 0/700。前文根 P-error P99 持平后的“零回退”应按这三个分组分别解释。分位数持平与逐条查询计划回退是两个指标。

均衡版 r4 获选补丁的独立精确重放绑定同一 SHA-256 `431b9a01fd4bd00b269479126dffe7031ebfdde2173eec3c675713f2337c9e78`。其验证根查询计划回退为 18/600，独立子查询为 0/600。证据为 `day6/balanced-v7-five-r1/rehearsal-parts/day5.json` 第 15、62 行。根 P-error P99 降低 2.19% 与这 18 条回退同时存在。

本次核对 `p1-full-radius-preflight-r1/final-integrity.json` 的 22 个文件及 5 份源码，另核对 `p1-full-radius-details-r1/final-integrity.json` 的 10 个文件，SHA-256 均与回执一致。官方 PRICE 权重哈希仍为登记值。完整测试沿用最新 554 项全量加 2 项原生 PG 测试、17 个子测试的日志，本次只核查回执。

早期 PRICE vs L2 在线实验已归档到 `.archive/cardest-doctor-v1/`。归档报告 `price_repro/doctor_runs/imdb/runtime/report.md` 记载 1,100/1,100 条查询、1,233/1,233 对正式计时、零超时，`ft-42153` 已补齐。L2 在线端到端配对中位变化为 +0.10%（+0.45 ms）。两份 SQLite 位于归档下 `.runtime/pg13-ops/runtime-online/` 与 `runtime-online-numeric-supplement/`。

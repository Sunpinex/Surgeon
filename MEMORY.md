# Surgeon / WSP-Card 项目记忆

## 三档无标注可控风险预算改造与真机实测收据（2026-12-11，`risk-budget-eval-r1`）

1. **核心方法改造（保留默认 `strict` 行为逐位不变，全程严格无标注保护集，零泄题）**：
   - `price_repro/wsp_card/core/pre_fusion_surgery.py`：新增 `AutoCalibrateConfig.for_risk_profile("strict" | "balanced" | "aggressive")`；修复三处源码隐患——① 1 维窄瓶颈下 `Route-and-Unfold` 与常规级联同台竞选（不再仅在 `best_safe is None` 时触发）并放开 `unfold_golden_rms_cap` 与 `enable_polish` 候选；② 解耦 `clean_threshold` 与 `deadzone`（`decouple_clean_threshold=True` 固定好样本锚定门限 `0.35`）；③ 引入 `_compress_deltas_lowrank` 确保校准评估与上线 16 秩 `float32` 压缩逐位一致；新增放宽档位下的 2 轮零梯度残差精修（带步长回退 `1.0 / 0.5 / 0.25` 与原始冻结基线漂移核验）以及内部验证正常样本单条 P95 单向退化检查（`max_clean_p95_worse`）。
   - `price_repro/wsp_card/core/factorized_sketch.py`：新增 `FactorizedSketchConfig.for_risk_profile("strict" | "balanced" | "aggressive")`（`output_deadzone: 0.90 -> 0.55 -> 0.30`，同步放宽 `lam_rel / mu_rel / deadzone_threshold`）。
   - `price_repro/wsp_card/pipeline.py` 与 `__init__.py`：新增与三档风险预算同步的第 5 步验收门禁 `RiskAcceptanceGate` / `acceptance_gate_for_risk_profile`（`strict: 0% & r50<=1.01`, `balanced: <=1% & r50<=1.03`, `aggressive: <=3% & r50<=1.06`）。
   - 新增单测 `price_repro/tests/test_wsp_risk_budget.py`（5 项专项测试），全量回归 `PYTHONPATH=. pytest -q tests/test_wsp_*.py` 通过 **`711 passed in 177.46s`**。
2. **真机 PostgreSQL 13.1 V7 三档实测收据**（脚本 `price_repro/tools/wsp_eval_risk_budget.py`，收据 `.runtime/wsp-card/risk-budget-eval-r1/risk_budget_report.json`、`risk_budget_table.csv`、`matched_risk_four_methods.csv`，耗时 `2785.03s`，官方权重 SHA-256 不变，PG 全停机）：
   - **白盒路线 A（同可改层单一变量对照，`+0.0 ms` 推理延迟，体积 `34.8–115.6 KB`）**：
     - `PRICE @ TPC-DS (240)`：`strict` `Imp=7/Cost=-0.41% (0/500·0/200)` → **`balanced`** **`Imp=175/Reg=0/Cost=-20.44%, rtQ99=7.45, PE99=1.029 (0/500·2/200, r50=1.0309)`**，240/240 ABBA 提速 **`-15.25%`**（降本桶 `-19.05%`, 125 快 / 33 慢）→ `aggressive` `Imp=169/Cost=-20.32% (0/500·2/200, r50=1.0228)`，ABBA `-12.84%`。
     - `QueryFormer 3-Layer @ TPC-DS (240)`（6.4s，2 轮精修）：`strict` `-3.03% (0/500)` → **`balanced`** **`-6.54%, rtQ99=5.46, Imp=41 (0/500, r50=1.0182)`** → `aggressive` **`-7.02%, rtQ99=4.04, Imp=43 (3/500, r50=1.0270)`**。
     - `QueryFormer Pre3 @ TPC-DS (240)`（2 轮精修）：`strict` `-4.35% (0/500)` → **`balanced`** **`-7.41%, rtQ99=4.59, PE99=1.544, Imp=47 (0/500, r50=1.0030)`**（同时反过最严 `strict` 门禁）→ `aggressive` `-6.69% (0/500)`。
     - `MSCN @ TPC-DS (240)`（34.8 KB）：`strict` `-2.74% (0/500)` → **`balanced`** **`-3.70%, rtQ99=4.11, Imp=17 (4/500)`** → **`aggressive`** **`-4.28%, rtQ99=3.28, PE99=1.067, Imp=24/Reg=0 (9/500)`**（追平全参微调 `-4.28%`）。
     - `ALECE @ TPC-DS (240)`（115.6 KB，2 轮精修）：`strict` `-8.17% (0/500)` → **`balanced`** **`-8.36%, rtQ99=1.47, Imp=37 (1/500)`** → **`aggressive`** **`-8.57%, rtQ99=1.45, PE99=1.056, Imp=41/Reg=0 (9/500)`**（超过全参微调与 DDUp）。
     - `PRICE @ IMDB (150)`（57.7 KB）：`strict` `-50.19% (Imp=13/Reg=2, 0/200·0/500)` → **`balanced`** **`-50.65% (Imp=15/Reg=5, 0/200·0/500, r50=0.9998)`**，30s ABBA 总提速 **`-58.37%`**（降本桶 7/7 全快 `-79.35%`）→ `aggressive` `-50.55% (Imp=17/Reg=3, PE99=3.704, 1/200·0/500)`，30s ABBA `-38.89%`（降本桶 9/9 全快 `-76.65%`，含 16 条近打平抖动）。
   - **黑盒路线 B（外挂草图，`< 1.1s`）**：`PG Native @ IMDB` 收益巨大（`strict +0.01% -> balanced -5.04% (0/197) -> aggressive -11.55% (1/197, PE99 4.385->3.185)`）；`PG Native @ TPC-DS` 稳步微增（`-22.81% -> -22.97% -> -23.02%`，三档均 `0/500`）；`DistJoin v3 @ IMDB` 如期证实放低死区引出计划抖动（`rtQ99 2149->1429`、`PE99 2.822->2.373`，但 `Cost +0.49% -> +2.59% / +2.65%`），应维持严格档。
   - **四方法同退化档位公平对比（`matched_risk_four_methods.csv`）**：在 `0% / <=1% / <=3%` 三档下，`WSP-Card` 在 `PRICE@TPC-DS`、`MSCN`、`ALECE` 上三档全部第一；在 `QueryFormer` 上全面领先同层 `AlphaEdit / LIMAO`、仅低于改全部 9.4 MB 权重的全参 `DDUp (-12.46%)`；在 `PRICE@IMDB` 上 `0%` 档断层第一（`-50.65%` vs `-18.30%`），`<=1%` 档以 `0` 退化优于 `DDUp (-50.48%)`，`<=3%` 档代价略低于 `DDUp (-53.38%) / AlphaEdit (-53.75%)` 但保护集退化与 `rtQ99` 更优。

## 五项核心优化与实库验证收据（2026-12-10，`matched-safety-pareto-r1` / `multiround-continual-r1` / `auto-cal-v2-r1`）

1. **优化 1：同 0 退化安全线扫参对比（51 组真实 PG 13.1 V7 实测）**：
   - 脚本 `price_repro/tools/wsp_eval_matched_safety.py`，收据 `.runtime/wsp-card/matched-safety-pareto-r1/matched_safety_report.json` 与 `matched_safety_pareto.csv`。
   - 将 DDUp（6 档）、AlphaEdit（6 档）、LIMAO（5 档）收紧至严格满足 `0` 保护集退化且 `r50 <= 1.01` 后，WSP-Card 在 3 项基准的所有核心指标上全面第一：
     - `MSCN @ TPC-DS (240)`：WSP-Card `-3.17% (Imp=13, rtQ99=5.6, PE99=1.224)` vs AlphaEdit `-2.30% (Imp=9)`、DDUp `-1.22% (Imp=5)`、LIMAO `-0.36% (Imp=1, +34.6 ms)`。
     - `ALECE @ TPC-DS (240)`：WSP-Card `-8.13% (Imp=36, rtQ99=1.8, PE99=1.087)` vs AlphaEdit `-6.47% (Imp=25, rtQ99=5.3)`、DDUp `-6.32% (Imp=24, rtQ99=3.6)`、LIMAO `-0.20% (Imp=0, +19.5 ms)`。
     - `PRICE @ IMDB (150)`：WSP-Card `-49.87% (Imp=14, rtQ99=1419.9, PE99=3.857)` vs DDUp `-18.30% (Imp=7, rtQ99=12459.6)`、AlphaEdit `-1.92% (Imp=1, rtQ99=18447.8)`、LIMAO `+0.00% (Imp=0, +68.1 ms)`。
2. **优化 2：连续 4 轮顺序打补丁评测（3 架构 × 4 方法 × 4 轮 = 48 组真实 PG 13.1 V7 实测）**：
   - 脚本 `price_repro/tools/wsp_eval_multiround.py`，收据 `.runtime/wsp-card/multiround-continual-r1/multiround_report.json` 与 `multiround_table.csv`。
   - `WSP-Card` 静态合并保持体积恒定与 `+0.0 ms` 附加延迟：`ALECE` 4/4 轮 `0/500 (-8.10%)`，`QueryFormer` 4/4 轮 `0/500` 且 `Imp` 逐轮由 `29 -> 35 (-2.94% -> -3.52%)`，`MSCN` 仅 R2–R4 `1/500 (-3.56%)`；`AlphaEdit` 累计退化达 `107` 条（`MSCN 20->38/500, ALECE 81->69/500`，0/12 轮达标）；`LIMAO` 体积 3 倍膨胀（`99->296 KB / 196->585 KB`）、延迟升至 `+26.7–+51.3 ms`，且 `QueryFormer` R3–R4 改优从 `47` 掉至 `23`；`DDUp` 在 `MSCN`（`7->10/500`）与 `ALECE`（`6->9/500`）累积退化。
3. **优化 3 & 4：自动定标 v2 零近似加速与通用窄瓶颈 Route-and-Unfold 回退**：
   - 修改 `price_repro/wsp_card/adapters/base.py`（新增可选 `tail_forward_from_layer` / `forward_from_layer_input`）、`price_repro/wsp_card/adapters/queryformer_adapter.py`（精确 MLP 尾部/后缀前向）与 `price_repro/wsp_card/core/pre_fusion_surgery.py`（`_CachedEntryAdapter`、Stage-0 缓存、`eigh` 复用、通用维度窄瓶颈探测 `_detect_narrow_bottleneck_triple` 及严格预算 `Route-and-Unfold` 回退）。
   - 实库收据 `.runtime/wsp-card/auto-cal-v2-r1/auto_cal_v2_report.json`（同一份 `AutoCalibrateConfig(allow_budget_relaxation=False)` 零硬编码通吃 4 大白盒架构，全部 `0` 保护集退化）：`QueryFormer 3-Layer` 拟合耗时从 `111.09 s` 降至 **`4.43 s`**（25.1 倍提速，实库结果逐位一致），`Pre3` 降至 **`42.21 s`**（`Imp=47/Reg=0/Cost=-4.35%, 0/500`）；`ALECE` `0/500 (-8.17%)`；`MSCN` `0/500 (-2.74%)`；`PRICE` 自动探测 `(linear, output, final_linear2)` 窄瓶颈并选中 `alpha_route=-3.5, mu_pre=0.35`，由弃权转为 `Imp=7/Reg=0, Cost=-0.41%, 0/500 · 0/200`，240/240 ABBA 净提速 `-0.70%`（7/7 降本查询全变快 `-31.55%`）。
4. **优化 5：DistJoin 表述勘误与 4 张高清对比图表**：
   - 明确记录：原论文 `DistJoin` 通过完整连接键分布保留跨表关联；本项目复现版 `distjoin_adapter.py` 采用 `num_buckets=256` 分桶近似，早期归因测出的 `64.4%` 残余误差主要源于 256 桶内近似，而对 `DistJoin` 走轨道 B 的核心原因在于其开源单表解耦结构缺乏共享跨表线性层、反向改单表会连累同条件老查询。
   - 新增零依赖绘图脚本 `price_repro/tools/wsp_plot_comparison_figures.py`，输出 4 张矢量 SVG 与 2x 高清 PNG 至 `.runtime/wsp-card/four-methods-comparison-r1/figures/`；更新根目录 `四方法对比数据与大白话结论.md`。

## DDUp / LIMAO / AlphaEdit / WSP-Card 四方法跨 5 基准对比收据（2026-12-08，`four-methods-comparison-r1`）

- **代码变更（零修改 `wsp_card/` 核心引擎与历史收据）**：
  - 扩展 `price_repro/tools/wsp_baselines.py`：实现忠实 `DDUp` 基线（`fit_ddup_baseline`，双样本 Kolmogorov-Smirnov 漂移检测 + 冻结教师知识蒸馏全参数回放微调）与 `LIMAO` 模块化基线（`LIMAOCompositionHead`、`LIMAOModularWrapper`、`fit_limao_modular_baseline`，严格冻结基座作为 0 号模块、高维隐藏层挂载 4 专家残差子网络及缩放点积注意力路由头，显式测量附加推理耗时）。
  - 扩展 `price_repro/tests/test_wsp_baselines.py`（补齐 `DDUp` 与 `LIMAO` 契约单测），新增统一评测脚本 `price_repro/tools/wsp_eval_four_methods.py`。
- **实测落盘收据**：`.runtime/wsp-card/four-methods-comparison-r1/four_methods_tpcds_report.json`（TPC-DS 4 架构 + 240/240 ABBA）与 `.runtime/wsp-card/four-methods-comparison-r1/four_methods_imdb_report.json`（IMDB 跨库 + 30s ABBA），对齐锁定 `AlphaEdit` 与 `WSP-Card` 历史终评（`stage4_final_matrix_report.json`、`queryformer_tpcds_report.json`、`part1_auto_cal_report.json`、`part2_baselines_abba_report.json`）。
- **跨 5 大全新未曝光基准聚合对照（`PRICE / MSCN / ALECE / QueryFormer @ TPC-DS fresh 240` + `PRICE @ IMDB fresh 150`，严格保护集门限为同/跨域 0 退化且 `r50 <= 1.01`）**：
  - `DDUp`（SIGMOD'23，全参蒸馏，`932 KB–41.8 MB`，`+0.0 ms`）：严格达标 `1/5`（仅 `QueryFormer`），累计保护集退化 `43` 条，累计改优/退化 `151 / 72`（净 `+79`），均值代价 `-14.75%`；在 `PRICE/TPC-DS` 上 240/240 ABBA 反向变慢 `+7.71%`，在 `QueryFormer/TPC-DS` 上因激进改计划导致 ABBA 仅 `-2.75%`（降本桶 `25 快 / 20 慢`），在 `PRICE/IMDB` 上 ABBA `-37.87%` 但保护集退化 `3/200 · 1/500`。
  - `LIMAO`（PVLDB'25，模块化注意力路由，`164.5–325.5 KB`，附加推理延迟 `+8.3–+49.2 ms`）：严格达标 `1/5`（仅 `ALECE`，且 `Imp=0`），累计保护集退化 `13` 条，累计改优/退化 `60 / 25`（净 `+35`），均值代价 `-1.38%`；拟合最快（`0.89–2.91 s`）且在 `QueryFormer/TPC-DS` 上 ABBA 达 `-6.12%`（`43 快 / 0 慢`，但 `r50=1.0456` 超限），但在 `ALECE` 与 `PRICE/IMDB` 上 `Imp=0`、在 `PRICE/TPC-DS` 上 ABBA 变慢 `+3.81%`。
  - `AlphaEdit`（ICLR'25 Oral，硬阈值 SVD 零空间，`26.7–115.6 KB`，`+0.0 ms`）：严格达标 `0/5`，累计保护集退化 `114` 条（`ALECE 57/500, MSCN 22/500, PRICE/TPC-DS 6/500+21/200, PRICE/IMDB 2/200+6/500, QF r50=1.0290`），累计改优/退化 `131 / 69`（净 `+62`），均值代价 `-13.23%`，在 `PRICE/TPC-DS` 上 ABBA 反向变慢 `+7.33%`。
  - `WSP-Card Track A`（软零空间投影 + 死区门控，`34.8–115.6 KB`，`+0.0 ms`）：严格达标 `5/5`，累计保护集退化 `0` 条，累计改优/退化 `268 / 6`（净 `+262`；QueryFormer Pre3 为 `267 / 11`，净 `+256`），均值代价 `-15.38%`（Pre3 `-15.62%`），`PRICE/TPC-DS` ABBA `-21.18%`、`QueryFormer/TPC-DS` ABBA `-4.86% / -5.52%`、`PRICE/IMDB` ABBA `-62.53%`。
- **回归与安全校验**：`PYTHONPATH=. pytest -q tests/test_wsp_*.py` 通过 `705 passed in 183.44s`；官方 `model_params.pth` SHA-256 为 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92`；PG 13.1 实例均停机（`ALL_PG_STOPPED_OK`）。

## 矩阵补强与通用性完整闭环收据（2026-12-08，`matrix-closure-r1`）

新增统一补强评测脚本 `price_repro/tools/wsp_eval_matrix_closure.py`，升级 `_auto_select_layer_stack()` 统一依据 `BaseCardAdapter.default_diagnostic_layers()` 自动发现固定维线性层栈，完成三项核心闭环实测（历史收据零改动）：

1. **多架构统一零硬编码自动定标实测**（`.runtime/wsp-card/matrix-closure-r1/part1_auto_cal_report.json`，同一份 `AutoCalibrateConfig`、`allow_budget_relaxation=False`，`tpcds_fresh` 240 根 + 500 保护集）：
   - `MSCN`（自动选层 `hidden_layer -> output`，自动选纯 Golden 协方差，`34.8 KB`）：`PE99: 1.599 -> 1.286, Imp=11 / Reg=0 / Cost=-2.74%`，500 保护集严格 `0/500 (r50=1.0038)`。
   - `ALECE-PyTorch`（自动选层 `regressor.0 -> 2 -> 4`，`115.6 KB`）：`sqQ99: 3.8 -> 1.9, rtQ99: 11.5 -> 1.9, PE99: 1.670 -> 1.100, Imp=35 / Reg=0 / Cost=-8.16%`，500 保护集 `1/500 (r50=1.0035)`。
   - `QueryFormer`（`max_pre_layers=3` 自动纳入前端树编码层 `enc_last_ffn`，`107.5 KB`）：`sqQ99: 24.9 -> 2.1, rtQ99: 67.1 -> 7.2, PE95: 1.660 -> 1.475, PE99: 1.919 -> 1.653, Cost=-4.21%`，500 保护集严格 `0/500 (r50=1.0036)`；240/240 全负载 ABBA 端到端提速 **`-5.52%`**（30 条降本 >5% 查询 **30/30 全部变快、0 变慢**，降本桶 `-23.67%`）。
   - `PRICE`：因存在 `pg_log` 3-D 跳连瓶颈，普通直连自动定标在严格保护集预算下诚实弃权（`0/500 · 0/200`），实证 `Route-and-Unfold` 的结构必要性。
2. **IMDB 基线行补齐与 TPC-DS 对手全量 240/240 ABBA 墙钟对决**（`.runtime/wsp-card/matrix-closure-r1/part2_baselines_abba_report.json`）：
   - `PRICE @ IMDB fresh (150)` 补齐全部 6 基线：`adamw_matched`（`204.7 KB, Cost=-47.42%`, 保护集 **`2/200`** 退化）、`lora_matched`（`57.7 KB, Cost=-50.63%`, 保护集 **`2/200 · 1/500`** 退化），至此 6 大经典基线在该基准均触发保护集退化，仅 `WSP Track A` 达成 `0/200 · 0/500`。
   - `PRICE @ TPC-DS fresh (240)` 同场 240/240 全负载 3 列 ABBA 实测：`WSP Track A` (`57.7 KB`) 提速 **`-21.18%`**（162 快 / 1 慢）；`adam_nscl_ogd` (`204.7 KB`) **`-0.01%`**；`full_ft_lwf` (`41.8 MB`) **反向变慢 `+4.95%`**（30 条升本查询 0 快 / 30 慢，耗时 `+61.18%`）；`alphaedit_style` (`50.2 KB`) **反向变慢 `+7.33%`**（62 条升本查询 0 快 / 62 慢，耗时 `+49.09%`）。
3. **PG Native 跨库因子分解轨道 B 与 SSD 代价敏感性闭环**（`.runtime/wsp-card/matrix-closure-r1/part3_ssd_and_pg_tb_report.json`）：
   - `PG 13.1 Native @ TPC-DS fresh (240)` 复用同一锁定因子分解草图（`7.2 KB`，拟合 `0.956s`，零神经网络）：`sqQ99: 211.0 -> 1.6, rtQ99: 212.3 -> 1.6, PE99: 1.919 -> 1.048, Imp=211 / Reg=0 / Cost=-22.81%`，500 保护集 `gd_hits=0`、严格 `0/500 (r50=1.0000)`；240/240 全负载 ABBA 真实提速 **`-21.21%`**（211 条降本查询 `-23.18%`，164 快 / 30 慢）。
   - SSD 校准代价参数敏感性（只读会话 `SET random_page_cost = 1.1`，零配置改动）：`ALECE Track A` 全负载 ABBA 由默认参数 `+5.70%` 逆转为净提速 **`-0.21%`**（降本桶由 `1 快 30 慢` 逆转为 `7 快 5 慢`，与真值 `truth_oracle` `-0.70%` 同向），`MSCN Track A` 由 `+1.86%` 倒挂消除至持平（`+0.006%`）。

## QueryFormer（VLDB 2022）接入、模型无关自动定标与双库实库闭环（2026-12-08）

- **新增模块与通用核心升级**：
  - 计划树与统计编码器 `price_repro/wsp_card/adapters/queryformer_features.py`：只读 PG `EXPLAIN (FORMAT JSON)` 物理计划树脱敏缓存（零 `ANALYZE` 与零执行期字段）、固定种子 1,000 行物理表位图抽样压缩（`np.packbits`）、50 桶列直方图切片以及树高/最短路径/祖先注意力偏置矩阵。
  - 忠实 PyTorch 模型与白盒适配器 `price_repro/wsp_card/adapters/queryformer_adapter.py`：完整实现 `FeatureEmbed`、`TreeMultiHeadAttention`、`TreeEncoderLayer`、全局 `<SUPER>` 超节点与原论文 `Sigmoid` 归一化读出头；声明 `CapabilityTier.TIER1_E2E_WHITEBOX`，`native_readout_target()` 返回 `None`，由核心引擎经双向有限差分探针零梯度编辑非线性输出头；仅暴露通用 `forward_grad()` 即自动兼容 `wsp_baselines.py` 全部经典基线。
  - 模型无关零梯度自动定标器 `auto_calibrate_pre_fusion()`（位于 `price_repro/wsp_card/core/pre_fusion_surgery.py`）：仅依赖 `BaseCardAdapter` 自动发现末端线性层栈，在 `support` 内部按父查询分组做 80/20 离线校准，结合严格保护集扰动门限（默认 `allow_budget_relaxation=False, max_golden_rms=0.025, max_golden_p99_diff=0.08, min_calibration_score=0.02`）自动选择阻尼与死区并在无安全净收益时弃权，彻底消除按模型硬编码超参配方。
  - 新增双库评测脚本 `price_repro/tools/wsp_eval_queryformer.py` 与单元测试 `price_repro/tests/test_wsp_queryformer.py`（6 项专项测试）。
- **TPC-DS 实库终评**（`.runtime/wsp-card/queryformer-tpcds-r1/queryformer_tpcds_report.json`，24,820 条只读 `EXPLAIN` 均值 `0.218 ms/条`，冻结基线 2.40M 参数）：
  - `UniversalCausalRouter` 识别 `TIER1_E2E_WHITEBOX`（`route_track_a=9, route_track_b=3`）；`auto_calibrate_pre_fusion()` 零模型硬编码选中 `['pred_fc1', 'pred_fc2', 'pred_out']` 与 `lam_rel=1e-4, mu_rel=0.015, deadzone=0.5, pure_golden_c0=True`（`59.1 KB, +0.00 ms`）。
  - 全新未暴露 `tpcds_fresh`（240 根）+ 500 保护集实测：`sqQ99: 24.9 -> 3.8`、`rtQ99: 67.1 -> 13.5`、`PE90: 1.439 -> 1.386`、`PE95: 1.660 -> 1.551`、`PE99: 1.919 -> 1.874`、`Imp=31 / Reg=0 / Cost=-3.03%`，500 保护集严格 `0/500 (r50=1.0024)`（`no_p` `r50=1.1967`，`AdamW/LoRA/EWC/AlphaEdit` `r50=1.0165–1.0331`）；240/240 全量 3 列 ABBA 端到端耗时降低 `-4.86%`，31 条降本 >5% 查询真实执行耗时降低 `-22.25%`（29 条变快、0 条变慢，几何平均比 `0.7715`）。
- **IMDB 双留出集实库终评**（`.runtime/wsp-card/queryformer-imdb-r1/queryformer_imdb_report.json` 与 `queryformer_imdb_strict_budget_check.json`，14,161 条只读 `EXPLAIN` 均值 `0.291 ms/条`，5,744 条防泄露训练查询）：
  - 冻结基线在 IMDB 本身精度较高（200 保护集 `Q50=1.268`，`imdb_longtail_holdout` `rtQ50=1.25, PE90=1.044, PE99=1.993`）；开启严格保护集预算门控（`allow_budget_relaxation=False`）后，自动定标选中高阻尼零空间补丁（`59.1 KB`，`lam_rel=1e-5, mu_rel=0.2, golden_rms_diff=0.01387`），实现 200 条保护集 `0/200` 计划变化与 `0/200` 退化（`r50=1.0041`），`imdb_longtail_holdout` `PE90: 1.044 -> 1.023, Imp=2 / Reg=0, Cost=-0.18%`，全新 `imdb_fresh_150` `sqQ99: 509.8 -> 445.1, rtQ99: 153.4 -> 143.6, Reg=0`（对比放宽预算分支引发的 `1/200` 保护集退化，实证严格预算门控的必要性）。
- **全量回归与资产核验**：`PYTHONPATH=. pytest -q tests/test_wsp_*.py` 通过 `705 passed in 200.01s`；官方 `model_params.pth` SHA-256 保持 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92`；项目内 PG 13.1 实例均停机（`status=3`）。

## 项目文件整理、代码整合与 DistJoin 接入归档（2026-12-07）

- **模块拆分与公共层收敛**：
  - 将 `FactorizedSoftNullspaceSketch` 从 `price_repro/wsp_card/core/blindspot_sketch.py` 拆分为独立模块 `price_repro/wsp_card/core/factorized_sketch.py`（原模块保留兼容导出，`wsp_card/__init__.py` 直接指向新模块）。
  - 新增 `price_repro/tools/wsp_pg_eval_common.py`，收敛 IMDB PG 13.1 启停、断连自动重连评测（`eval_imdb_resilient`）、200 条 IMDB 保护集核验（`eval_imdb_golden_200`）与基线语句重置（`rebase_stmts`），消除评测脚本间的重复实现与反向依赖。
- **脚本规范重命名（8 份）**：`wsp_stage1_p0_closure.py -> wsp_eval_p0_forensics.py`、`wsp_stage2_universal_validation.py -> wsp_eval_universal_router.py`、`wsp_stage3_distjoin_imdb.py -> wsp_eval_distjoin_imdb.py`、`wsp_stage4_locked_final_eval.py -> wsp_eval_universal_matrix.py`、`wsp_factorized_trackb_eval.py -> wsp_eval_factorized_trackb.py`、`wsp_baseline_benchmark_eval.py -> wsp_eval_baselines.py`、`wsp_trackb_blindspot_eval.py -> wsp_eval_blindspot_trackb.py`、`wsp_build_fresh_unexposed_holdouts.py -> wsp_build_fresh_holdouts.py`。
- **经用户确认清理的冗余文件（10 份）**：2 份 `.orig` 残留（`wsp_card/agent/analysis.py.orig`、`tests/test_wsp_agent_analysis.py.orig`）、4 份根目录旧方案与原始压缩包（`WSP-Card_V2主线实施方案与论文提纲_20261206.md`、`WSP-Card_长尾攻坚三阶段修复方案_20261206.md`、`DistJoin-main.zip`、`PRICE-reproduction.zip`）、4 份无引用旧脚本（`wsp_imdb_abba_30s.py`、`wsp_stage1_plan_critical_eval.py`、`wsp_mscn_longtail_eval.py`、`wsp_open_prompt_loop.py`）。
- **整理后回归核验**：13 份核心与评测模块编译及导入检查通过，`PYTHONPATH=. pytest -q tests/test_wsp_*.py` 通过 `699 passed in 175.26s`；官方 `model_params.pth` SHA-256 保持 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92`。

## 通用化因子分解软零空间轨道 B 落地与三范式实库验证（2026-12-07）

- **核心实现**：在 `price_repro/wsp_card/core/factorized_sketch.py` 实现模型无关、纯零梯度的 `FactorizedSoftNullspaceSketch`（SQL 单表谓词分位点分桶 + 同表/跨表列对 + 二元连接边交叉特征，共用与轨道 A 相同的未中心化保护集协方差 $C_0$、软零空间投影 $P_\lambda$ 与输出死区门控）；`price_repro/wsp_card/core/router.py` 新增按高误差签名集中度自动切换 `exact_signature` / `factorized_soft_nullspace` 策略；新增测试 `price_repro/tests/test_wsp_factorized_sketch.py` 与评测工具 `price_repro/tools/wsp_eval_factorized_trackb.py`。
- **全量回归与资产核验**：`PYTHONPATH=. pytest -q tests/test_wsp_*.py` 通过 `699 passed in 180.44s`；官方 `model_params.pth` SHA-256 仍为 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92`；三套项目内 PG 13.1 V7 实例均为 `status=3`。
- **锁定唯一默认配置**（仅在 `DistJoin` `support -> val_judge` 与 200 条 IMDB 保护集上选定，`.runtime/wsp-card/universal-factorized-trackb-r1/dev_select_report.json`）：`lam_rel=1e-3, mu_rel=1.0, deadzone_threshold=1.0, anchor_weight=3.0, output_deadzone=0.90, min_cooccur=15`（补丁 `27.7–28.1 KB`，拟合 `< 1s`，推理 `~0.019 ms/subq`）。在 `DistJoin val_judge` 上将 `sqQ99: 29,291.2 -> 353.7`（83 倍降幅）、`rtQ99: 40,953.4 -> 1,268.5`（32 倍降幅）、`PE95: 1.710 -> 1.673`、`Imp=1 / Reg=0 / Cost=-0.09%`，200 条 IMDB 保护集严格 `0/199 (r50=1.0000)`（无软零空间 `No-P` 消融保护集退化 `3/199`、`PE99` 飙升至 `7.812`）。
- **三范式跨留出集一次性终评**（`.runtime/wsp-card/universal-factorized-trackb-r1/factorized_trackb_universal_report.json`，同一锁定 `~28 KB` 配置，全部模型保护集 `gd_touched=0`、严格 `0` 退化、`r50=1.0000`）：
  - `DistJoin v3`（第三层数据驱动黑盒）：相比旧版精确签名草图（`90.2 KB`，`sqQ99`/`rtQ99` 原地不动、`imdb_fresh` `PE99` 恶化至 `3.075`、`Reg=6`），新版将 `imdb_longtail_holdout` `sqQ99` 由 `5,548.4 -> 1,389.4`、`rtQ99` 由 `17,642.8 -> 5,912.1`，将全新 `imdb_fresh` `sqQ99` 由 `11,393.1 -> 2,678.8`、`rtQ99` 由 `6,245.0 -> 2,149.2`、`PE99` 守住 `2.438`、退化减半（`Reg: 6 -> 3`）；因 `DistJoin v3` 自身计划余量已很紧（`PE99=2.438`），保护集零扰动约束下计划代价仍有 `Imp=0/Reg=1~3` 轻微抖动。
  - `PostgreSQL 13.1 Native`（第三层经典直方图黑盒，零神经网络）：`imdb_longtail_holdout` `sqQ99: 2,207.5 -> 1,157.0`、`PE99: 4.770 -> 3.910`、`Imp=3/Reg=2/Cost=-0.16%`，ABBA 端到端提速 `-33.68%`（降本桶 `-88.13%`）；全新 `imdb_fresh` `rtQ50: 16.40 -> 12.03`、`rtQ99: 2,981.1 -> 1,012.6`、`PE99: 4.456 -> 4.385`、`Imp=1/Reg=0`（降本桶 `-89.81%`），保护集 `0/197`。
  - `PRICE`（第一层白盒纯外挂轨道 B 对照）：`imdb_longtail_holdout` `PE90: 2.271 -> 1.538`、`PE99: 13.025 -> 12.261`、`Imp=4/Reg=1/Cost=-0.11%`；全新 `imdb_fresh` `PE90: 3.815 -> 3.170`、`Cost=-2.21%`，ABBA 端到端提速 `-30.97%`（降本桶 `-90.29%`），保护集 `0/200`（同负载下内嵌轨道 A 为 `Cost=-49.87%`、`ABBA=-62.53%`，清晰呈现白盒内嵌手术相对黑盒外挂草图的额外红利）。

## WSP-Card Universal 全四阶段落地与最终锁定终评收据（2026-12-07）

按 `wsp_card_universal.md` 完成全部四阶段实现、实库验证、全量回归与安全收尾。

- **全量回归与资产完整性**：`PYTHONPATH=. pytest -q tests/test_wsp_*.py` 通过 `697 passed in 185.35s`；官方 `price_repro/artifacts/official/results/model_params.pth` SHA-256 前后一致为 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92`；项目内三套 PG 13.1 V7 实例（TPC-DS、IMDB、Sports）均为 `status=3` 且零残留进程。
- **阶段 1（P0 短板闭环）**：
  - 每查询 `ABBA` + `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` 审计与三列端到端拆账落地于 `price_repro/tools/wsp_final_five_arm_eval.py`，证据在 `.runtime/wsp-card/universal-stage1-p0-r1/`。在 PG 13.1 默认代价参数下，成本-延迟倒挂集中在 `cost_drop > 5%` 桶的 `Nested Loop -> Hash Join` 切换（`truth_oracle` 该桶 `Shared Hit Blocks` 下降 `97.3%`，`Shared Read Blocks` 由 `42,141` 升至 `52,669`，导致即使真值计划在该桶也变慢 `+27.64%`），而 `near_tie ±5%` 桶在五组实测中均净提速；IMDB 30s 超时跳过的 7 条中 6 条为基线计划超时、仅 1 条为候选超时。
  - `MSCN` 纯 Golden 协方差（`depth_matched_c0=False, low_error_c0_weight=0.0, deadzone_threshold=0.50`）已锁定进 `wsp_card/adapters/mscn_adapter.py` 与 `wsp_card/core/pre_fusion_surgery.py`，旧开发与全新留出集均达严格 `0/500` Golden。
  - `store_returns` 轨道 B 非合并单表草图与空扫描向上一致性传播落地于 `wsp_card/core/blindspot_sketch.py`，实测 `.runtime/wsp-card/universal-stage1-p0-r2/store_returns_300/trackb_report.json` 达 `300/300` 根与 `300/300` 子查询完整覆盖、`0.0082 ms/subq`、Golden `0/700`（2,001 条语句最大差 `0.0`）、`rtQ99: 6391.2 -> 13.8`、`PE99: 1.377 -> 1.064`、`Cost=-2.98%`。
  - 六基线四基准汇总落盘于 `.runtime/wsp-card/baseline-comparison-r2/baseline_aggregated_report.json`；`wsp_card/pipeline.py` 已接入严格 `PipelineState` 状态机。
- **阶段 2（统一协议与零梯度因果路由器）**：
  - `wsp_card/adapters/base.py` 新增 `CapabilityTier`（`TIER1_E2E_WHITEBOX` / `TIER2_DECOUPLED` / `TIER3_BLACKBOX`）、`BlackboxCardAdapter` 与 `forward_with_oracle_table_dist()`；`wsp_card/core/honest_boundary.py` 与 `wsp_card/core/router.py` 实现纯零梯度无参数探针、三态双见证与四路因果路由器及 `ClaimVerifier`。
  - 三库四池（39,486 条多表子查询）实测 `.runtime/wsp-card/universal-stage2-validation-r1/stage2_report_pg.json`：`tpcds_editable` `9/9 -> ROUTE_TRACK_A`、`store_returns` `23/23 -> ROUTE_TRACK_B`、`hockey_sparse` `8/8 -> INSUFFICIENT_DATA`、`baseball` `7/7 -> INSUFFICIENT_DATA`；双切分实测协议 2A（过滤列不交）轨道 B 命中 `0/2,884` 而轨道 A 降低 `rtQ99: 31.62 -> 20.94`，协议 2B（未见 `item` 表）轨道 A 达 `PE99=1.031, Imp=102, Reg=0, Cost=-12.36%`；`ClaimVerifier` 5/5 拦截。
- **阶段 3（DistJoin 第三层跨范式接入）**：
  - `wsp_card/adapters/distjoin_adapter.py` 与 `tools/wsp_eval_distjoin_imdb.py` 基于 6 张物理 IMDB 表（62,121,470 行，缓存于 `.runtime/wsp-card/distjoin-imdb-r1/table_cache/`）纯单表数据驱动训练 `distjoin_imdb_v3.pt`（单表分位点混合归一化 + 混合值域采样，`support Q50=1.26, Q90=8.7`）。
  - 实测 `.runtime/wsp-card/universal-stage3-distjoin-imdb-r1/distjoin_imdb_report.json`：路由器自动跳过内部权重编辑并将 12 组高误差查询分流至轨道 B；只读单表分布归因量化出单表估计偏差占 `35.56%`、跨表条件独立性失效占 `64.44%`（全表真实单表分布仍有 `Q99=47.98` 误差底线）；非合并轨道 B 草图（`90.22 KB`，`0.0038 ms/subq`）保持 1,570 条 IMDB Golden 零扰动（`Reg=0/200`），`val_judge` `PE95: 1.710 -> 1.665, Cost=-0.13%`，`holdout_test` `PE99: 3.764 -> 3.691`（ABBA 几何平均延迟比 `0.788`）。
- **阶段 4（全新未暴露留出集四架构全矩阵一次性终评）**：
  - 全新留出集清单 `.runtime/wsp-card/universal-stage4-fresh-holdout-r1/fresh_holdout_manifest.json`（`seed=2026120799`）：`tpcds_fresh` 240 根（180 条 5 表 + 60 条 4 表，与 3,880 条历史语义键重合 `0`）、`imdb_fresh` 150 根（与 2,026 条历史语义键重合 `0`）。
  - 终评主报告 `.runtime/wsp-card/universal-stage4-final-matrix-r1/stage4_final_matrix_report.json`（同域/跨域 Golden 分列、轨道 A 与轨道 A+B 分列、3 列端到端 ABBA）：
    - `PRICE @ TPC-DS 全新（240 根）`：轨道 A（`57.7 KB, +0.00 ms`）`rtQ99: 31.1 -> 14.8, PE99: 1.919 -> 1.690, Imp=174/Reg=0, Cost=-12.70%`，同域 `0/500`、跨域 `0/200`，240/240 端到端 ABBA 提速 `-21.18%`；轨道 A+B（`166.6 KB`）`rtQ99=1.7, PE99=1.019, Imp=175/Reg=0, Cost=-20.88%`，同/跨域 `0/500` 与 `0/200`，端到端提速 `-15.36%`；协议 2B（180 根未见 `item` 表）轨道 A（`27.1 KB`）`PE99: 1.436 -> 1.025, Imp=115/Reg=0, Cost=-14.49%`。
    - `MSCN @ TPC-DS 全新（240 根）`：轨道 A（`34.8 KB, +0.00 ms`）`rtQ99: 7.6 -> 5.6, PE99: 1.599 -> 1.224, Imp=13/Reg=0, Cost=-3.17%`，同域 Golden 严格 `0/500`（其余微调/硬零空间基线触发 `6–22/500` 退化）。
    - `ALECE-PyTorch @ TPC-DS 全新（240 根）`：轨道 A（`115.6 KB, +0.00 ms`）`rtQ99: 11.5 -> 1.8, PE99: 1.670 -> 1.087, Imp=36/Reg=0, Cost=-8.13%`，同域 Golden 严格 `0/500`（其余微调/硬零空间基线触发 `1–57/500` 退化）。
    - `PRICE @ IMDB 全新（146/150 核验）`：轨道 A（`57.7 KB, +0.00 ms`）`rtQ99: 19789.1 -> 1419.9, PE99: 17.588 -> 3.857, Imp=14/Reg=6, Cost=-49.87%`，同域 `0/200`、跨域 `0/500`，变计划 ABBA 端到端提速 `-62.53%`（`cost_drop > 5%` 桶 `-86.27%`）；其余连续学习与微调基线均触发 `1–8` 例 Golden 退化。
    - `DistJoin @ IMDB 全新（147/150 核验）`：路由器自动跳过轨道 A（`0` 权重修改，同域 `0/200`），轨道 A+B 草图（`90.2 KB`）保持同域 `0/200`，在稀疏 150 根新留出集上命中 `255` 条子查询，`Imp=1/Reg=6, Cost=+0.27%`，ABBA `cost_drop > 5%` 桶提速 `-34.05%`、总体 `e2e=+16.73%`（诚实暴露严格签名隔离草图在稀疏跨表负载上的覆盖与泛化边界）。
    - `PRICE @ Baseball 独立 300 根`：轨道 A（`57.7 KB`）`rtQ99: 171.3 -> 125.8, PE90: 2.480 -> 2.173, Imp=29/Reg=12, Cost=-20.76%`，ABBA 端到端提速 `-44.00%`（`cost_drop > 5%` 桶 `-61.11%`），Golden `2/700`（`r50=0.9997`）；轨道 A+B（`167.3 KB`）`Imp=38/Reg=20, Cost=-21.00%`，ABBA 提速 `-36.94%`，Golden `2/700`。
    - **云端开放提示词代理实测**（`.runtime/wsp-card/universal-stage4-final-matrix-r1/deepseek_open_prompt_claim_verifier.json`）：实连 `deepseek-chat` 对锁定终评收据与夸大诱导测试均通过 `ClaimVerifier` 严格核验（`6/6` 与 `5/5` 字段通过，`0` 项违规）。

## 历史状态归档（2026-12-07 之前）

本表保留阶段 1–4 启动前的既有执行状态。后文保留各阶段实验记录。

| 项目 | 当前状态 |
| --- | --- |
| 当前执行方案 | `WSP-Card_V2主线实施方案与论文提纲_20261206.md` 与 `WSP-Card_长尾攻坚三阶段修复方案_20261206.md`；旧方案保留为历史 |
| Git 分支与阶段标签 | `experiment/wsp-card-p1`；本次阶段基线标签 `v3-p1-collision-mscn-ready` |
| 当前已提交源码 | `21cb08afaae55d14bc84b3cde911cbe3c1486030`；相对旧基线 44 份文件变化 |
| 本轮 WSP 测试 | `689 passed, 1 warning in 239.85s`，44 份 test_wsp 文件；旧 881 项属于当时整个 tests 目录 |
| 测试回执 | `.runtime/wsp-card/project-status-20261207-r1/pytest-wsp-current.log` |
| 在途基线专项 | 测试期间 wsp_baselines.py 有变化；按新指纹补测 `2 passed in 3.15s`，该次三份在途文件指纹稳定 |
| 当前优先任务 | 三模型/四基准的扩展基线评估在途；另需计时逐查询证据、成本与耗时分歧、安全与新独立终评 |
| 门控状态 | 新实验分列 Golden 700/500；代理单轮 <1%、双轮零回退和中位≤1.01仍需与正式验收统一 |
| 当前状态文档 | `Surgeon_项目当前状态_20261207.md`；12 月 6 日复盘继续保留历史状态 |
| 279 子集诊断 | 279/279 verified，拒绝/非法/缺失0；单键126个成本变化>5%为0，逐键恢复相对joint改善14个 |
| 正式诊断入口 | 统一 pipeline 已接 diagnose_clusters_v2：活跃维冲突、折外线性可编辑性、因果恢复；旧入口保留兼容 |
| 当前 TPC-DS 负载 | same-db-xtable-r1：support360、val240、holdout240、Golden500+IMDB200；原512面板保留历史 |
| V2 同库对照 | 已有五臂及后续三层/代理实测；三层TPCDS根164改善0回退、成本−11.839%、Golden0/700 |
| 历史 Day 6 | 12 月 4 日两目录继续封存；新旧实验按各自范围与验收规则分列 |
| 历史阴性校准 | Hockey 67 与旧 Baseball 131 签名端点已用于校准；后续独立终评需新样本 |
| MSCN | 新单库基线15554/1600、验证Q99=24.4224；已有手术，Golden仍1–4/500，部分计时上升 |
| PyTorch 版 ALECE | 已接入；r2 WSP根P99 1.913733→1.060206、37改善0回退、Golden0/500；变计划计时+10.796% |
| 真实计时范围 | 变计划且成功计时子集的 Execution Time；TPCDS三层164/164为−24.765%，IMDB三层11/17为−44.906% |
| 在途文件 | wsp_baselines.py、对应测试、wsp_baseline_benchmark_eval.py；baseline-comparison-r1已有部分补丁与PG日志，最终聚合待生成 |

当前状态以本表和 12 月 7 日文档为准。以下保留 12 月 5 日以来各阶段记录。

12 月 7 日本轮复盘保持实验源码与历史资产原样。检查期间新增扩展基线评估脚本，并观察到在途对照库改动，分别记录了测试前后指纹。689 项 WSP 测试通过后，对当前基线模块补跑两项专项并通过。十个登记PG实例收尾检查均为status=3、pidfile缺失。检查证据保存于 `.runtime/wsp-card/project-status-20261207-r1/`。

当前跨数据库候选分别由各库支持区拟合。计时只统计变计划且成功计时子集，IMDB30秒上限仍有6个跳过。MSCN/ALECE保护集分母500，PRICE双库分母700。store_returns轨道B根/子严格成本覆盖291/300与292/300，完整分位数为null。已有TPCDS holdout经过多轮方法/模型评估，后续独立结论需要另锁新样本与候选选择记录。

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

### 12 月 6 日项目复盘核对

用户此前已确认子集诊断两份新增源码与九根固定范围。工具与测试已写入，当前仍为未跟踪文件。本轮只复盘和检查，没有启动该批现场实验。`plan-subset-nine-r1` 含预检与执行/审计脚本，`measurement/`、`locks.json` 和测量回执均待生成，现场覆盖为0/279。专项本轮实跑59项通过，耗时30.74秒，日志为 `.runtime/wsp-card/project-review-20261206-r1/pytest-subset-review.log`。最新已提交基线全量仍为881项与17个子测试，覆盖范围分别注明。

离线两层候选的收益需要逐候选配对：underboost 的独立子查询Q99=299.208323、根P99=7.953613、验证根回退24/600；weighted分别为302.990431、7.359444、29/600。两候选Golden均0/700。最低子Q与最低根P来自不同候选，后续引用按此拆开。

主R₁D实际使用log(max(y,1))，辅助冲突使用log(max(y,10))；主探针登记、输入生成与独立核验一致。新五表高误差键筛选使用下限10。后续变换改动需新登记重算。正式honest_boundary入口仍为旧全维L1，新探针由离线工具调用。单轮judge的Golden回退率门为<1%，双轮guarded_score为零回退，两者中位Q比值均≤1.01；方案<0.5%与1.03–1.05待统一登记。

本轮复算r2封存549文件，差异0；官方权重SHA一致；十个登记PG实例均stopped。详细现状、实验表、修复次序与决策事项见根目录复盘文档，检查证据另存 `.runtime/wsp-card/project-review-20261206-r1/`。当前后续建议依次为279实测、计划敏感键与五表配对、诊断双边验收及统一门控，再推同库层组合、MSCN和新终评。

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


## 7. WSP-Card 深度重构与全阶段真机验收（2026-12-06）

### 7.1 279 病例探针收尾与跨表高潜力同库负载构建
- **279 病例收尾**：`.runtime/wsp-card/plan-subset-nine-r1/measurement/summary.json` 完成全部 `279/279` 项原生验证（拒绝 0、无效 0），确认单键局部修正无法改善执行计划（`0/126` 计划代价变化超过 5%），多宽度父子基数一致性为执行计划收益的必要前提。
- **单表双谓词与跨表纯多表负载对照**：先构建 TPC-DS SF1 十张大表统计（`.runtime/wsp-card/same-db-large-stats-r1/stats.json`，含 24 条连接扇出边）与 `same-db-high-headroom-r1`（`catalog_returns` 单表双相关谓词）。经 PostgreSQL 13.1 V7 实测剖析，单表双相关谓词会使 PostgreSQL 单表估计本身出现偏差，进而使纯多表（`width >= 2`）真值 Oracle 出现父子不一致退化（总代价变化 `-3.70%`）。
- **最终同库高潜力负载 `same-db-xtable-r1`**（`.runtime/wsp-card/same-db-xtable-r1/export_receipt.json`）：采用 `catalog_sales`（144 万行）与 `date_dim` / `item` / `customer` / `customer_demographics`（192 万行）跨表关联，每张单表至多一个简单区间过滤，单表估计精度 `w1_Q90 = 1.0`，全部误差集中于多表连接（`width >= 2`）。
  - 角色配额：`support` 360 根（4,061 唯一语句，SHA-256 `652ef75d5997...`）、`val_judge` 240 根（5,233 唯一语句，SHA-256 `ff9410e6c2cc...`）、`holdout_test` 240 根（5,235 唯一语句，SHA-256 `c230ac1bb7dd...`）、深度匹配 2–5 表 TPC-DS 保护集 500 根（`store_returns` 2–4 表各 125 根加 `web_sales` 5 表 125 根，SHA-256 `03f057808c23...`，与目标主表 `catalog_sales` 表集完全不相交），合并 IMDB 200 根共 700 条双库保护集。
  - `val_judge` 真机 Oracle 空间校验：`240/240` 验证通过，纯多表可控 Oracle 与全 Oracle 一致，`P-error > 1.2` 占比 `40.83%`，`Imp = 162/240 (67.5%)`，`Reg = 0`，总代价降幅 `18.78%`，`PE99 = 2.114`。

### 7.2 瓶颈前高维层开放、三级诚实诊断门禁与无宏双轮真机闭环
- **架构与核心改造**：
  - `price_repro/wsp_card/adapters/price_adapter.py`：支持可选 `include_pre_fusion_targets=True`，在 3 维融合瓶颈 `final_linear2` 之前开放高维线性层 `filter_encoder.output`（256×1024）、`linear`（512×272）与 `output`（1×512）。
  - `price_repro/wsp_card/runs/dev_fdkv_surgery.py`：新增适配器无关的 `PreFusionStageConfig`、`fit_pre_fusion_stage` 与 `fit_pre_fusion_sequential`，在 `@torch.no_grad()` 下采用双边有限差分与深度匹配软零空间键值求解，移除人工微幅 RMS 硬截断。
  - `price_repro/wsp_card/core/honest_boundary.py`：实现三级诚实诊断门禁（活跃维归一化碰撞检测 `active_collides`、软零空间折外线性可编辑性测试 `evaluate_linear_editability` 与 `diagnose_clusters_v2`），完整保留历史 `diagnose_cluster(s)` 兼容接口。在 `same-db-xtable-r1/support` 上 `under_est_join4plus` 活跃碰撞率 `III = 0.000`，`output` 层折外线性恢复率 `0.772`、干净锚点 95 分位漂移 `0.131`、信噪比 `14.73`。
  - `price_repro/wsp_card/agent/{analysis,sandbox,deepseek,deepseek_session}.py` 与 `runs/gate2_balanced_mission.py`：新增原子求解原语 `np.dual_kv_solve`、有界循环（上限 32 次迭代）、低成本聚合预筛工具 `fast_screen_patch`、`OPEN_PROMPT_MISSION` 无宏任务书及 `_PersistentHTTPS` 断线延迟重建。
- **第二步 `val_judge` 真机 11+4 组对照回执**（`.runtime/wsp-card/step2-xtable-eval-r1/step2_report.json` 及 `step2-xtable-eval-r2/`）：
  - 旧入口 `legacy_b5_final2`（`47.4 KB`）：`chQ99 -20.3%`，根计划 `Imp = 0, Reg = 11`（总代价 `+0.90%`），双库保护集 `2/700`。
  - 锁定最优瓶颈前级联 `lin_to_out_safe`（`linear` 秩 16 + `output` 秩 1，`54.5 KB`，`lam_rel=1e-4`，`mu_rel=0.15/0.10`，IMDB 保护权重 `4×`）：`chQ50 -74.3%`、`chQ99 -75.1%`、`rtQ99 -76.2%`、`Imp = 17, Reg = 0`（退化率 `0.0%`、总代价 `-1.30%`）、双库保护集 `0/700`（`r50 = 0.9741`）。
  - 同层无软零空间投影消融 `lin_out_no_P`（$P_\lambda = I$）：`Imp = 0, Reg = 58`（退化率 `24.2%`、总代价 `+3.71%`）、双库保护集退化飙升至 `76/700`（`r50 = 3.7888`）。
- **无宏开放提示真机闭环**（严格 `program_resolver=None`，共完成 6 轮真实 DeepSeek API 会话）：
  - `deepseek-flash`（`.runtime/wsp-card/step3b-open-prompt-flash-r3/`）：自主生成双层补丁（`final_linear2 + linear`，`16.8 KB`）并通过全部 4 项门禁落盘提交（`chQ50 -7.0%`、`chQ99 -6.8%`、`rtQ99 -6.7%`、双库保护集 `0/700`、`r50 = 0.9999`、`Imp = 0, Reg = 0`）。
  - `deepseek-reasoner`（`.runtime/wsp-card/step3b-open-prompt-reasoner-r3/`、`r5/`）：在 `r3` 完成两轮完整裁决，自主选定 `output` 层并测得双边有限差分斜率 `-0.2511`，首轮以 `5.9 KB` 取得 `chQ99 -50.3%`、`rtQ99 -54.9%`、`Imp = 19, Reg = 0`、总代价 `-1.44%`、TPC-DS 保护集 `0/500`，仅因 IMDB 保护集 `2/200` 未通过零退化门禁；在 `r5` 单层 `linear` 达到 `0/700` 与 `chQ99 -26.9%`。实测表明，当前无宏自由编程代理整体效果仍弱于零大模型开销的闭式双层级联 `fixed_wsp`。

### 7.3 纯单库 MSCN 重训与零修改跨模型手术
- 改动 `cardest_doctor/adapters/mscn_adapter.py`（增加可选 `dropout`）与 `tools/wsp_mscn_baseline.py`（增加 `weight_decay`、余弦退火、早停、梯度裁剪与平滑 L1 损失），通过 `tools/wsp_single_db_mscn_run.py` 在 19,195 条纯单库 TPC-DS 训练集与 2,000 条验证集上重训基线（连接深度外推漂移设定，`catalog_sales` 训练仅含 `width <= 2`，严格隔离 `val_judge` 与 `golden`）。
- **真机回执**（`.runtime/wsp-card/mscn-single-db-tpcds-depth-r1/mscn_surgery_report.json`）：
  - 单库 MSCN 验证集 Q-error 从历史混合库的 `357 万` 降至 `p50 = 1.020, p95 = 7.83, p99 = 33.80`。
  - 零修改调用 `fit_pre_fusion_sequential` 作用于 `MSCNAdapter`：`wsp_mscn_seq`（`hidden_layer -> output`，`19.2 KB`）将未见深连接漂移根查询 `rtQ99` 由 `6.3` 降至 `4.7`（`-25.7%`），`chQ99 -3.0%`，保护集 `0/500`（`r50 = 0.9967`）；`wsp_mscn_output_only`（`2.4 KB`）取得 `rtQ99 -25.6%` 与 `0/500`；同层去掉 $P_\lambda$ 的消融 `wsp_mscn_no_P_ablation` 仅使 `rtQ99` 降 `-5.2%` 且保护集退化至 `6/500`（`r50 = 1.0423`）。

### 7.4 锁定独立留出集一次性五臂终评与交替 ABBA 真实 SQL 耗时实测
- **终评回执**：`.runtime/wsp-card/final-five-arm-holdout-r1/final_five_arm_report.json`（锁定清单 `locked_arms.json`，独立留出集 `same-db-xtable-r1/holdout_test` 240 根 + 240 子查询 + 700 双库保护集，官方权重 `model_params.pth` SHA-256 前后核验均为 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92`）：

| 方法臂 | 补丁体积 | 子查询 Q50 | 子查询 Q99 | 根查询 Q99 | 根计划改善/退化（净增） | 退化率 | 总代价变化 | 双库保护集 700 | 保护集 r50 | 真实 SQL 交替 ABBA 耗时（`EXPLAIN ANALYZE`） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `price`（原版基线） | 0 B | 15.93 | 30.8 | 32.5 | 0 / 0 (0) | 0.0% | +0.00% | 0/700 | 1.0000 | 基线 |
| `fixed_wsp`（`linear -> output` 零反传） | 54.5 KB | 3.92 (-75.4%) | 7.5 (-75.6%) | 6.7 (-79.2%) | 24 / 0 (+24) | 0.0% | -1.89% | 0/700 | 0.9741 | 总耗时 **-37.20%**（2433.5 → 1528.2 ms），P95 140.1 → 73.5 ms（-47.6%），24/24 提速超 5%、0/24 变慢 |
| `no_soft_nullspace`（$P_\lambda = I$ 消融） | 32.5 KB | 2.64 (-83.4%) | 8.3 (-73.1%) | 9.3 (-71.3%) | 0 / 49 (-49) | 20.4% | +3.17% | 76/700 | 3.7888 | 严重计划退化与保护集崩塌 |
| `wsp_card_agent`（无宏 `deepseek-flash` 提交） | 16.8 KB | 14.81 (-7.0%) | 28.7 (-6.6%) | 29.5 (-9.2%) | 0 / 0 (0) | 0.0% | +0.00% | 0/700 | 0.9999 | 0 条计划变更 |
| `adamw`（同层反传＋保护集自蒸馏） | 205.0 KB | 10.65 (-33.1%) | 20.8 (-32.3%) | 18.2 (-44.1%) | 0 / 32 (-32) | 13.3% | +2.15% | 8/700 | 1.1411 | 总耗时 **+51.11%** 变慢（1934.8 → 2923.7 ms），P95 67.1 → 115.4 ms，0/32 提速、32/32 变慢 |

- **最终收尾核验**：全量单元测试 `pytest -q price_repro/tests/test_wsp_*.py` 全部通过（**`666 passed`**）；两套实验用 PostgreSQL 13.1 实例均已安全停机（`tpcds=3, imdb=3`，残留 `wsp-card` 进程数 0）。

### 7.5 主线工程收敛与 V2 正式文档交付（2026-12-06）
- **确定性主线解耦与统一入口**：
  - 新增 `price_repro/wsp_card/core/pre_fusion_surgery.py`：抽离零反向传播瓶颈前高维层软零空间多层级联闭式引擎、`default_price_stages()`（`linear -> output`）、`default_mscn_stages()`（`hidden_layer -> output`）与静态低秩补丁编解码，无 `wsp_card.agent` / `wsp_card.runs` / PostgreSQL 依赖；`price_repro/wsp_card/runs/dev_fdkv_surgery.py` 改为直接复用该核心模块（删除 375 行重复实现）。
  - 新增 `price_repro/wsp_card/pipeline.py`：提供统一主入口 `diagnose_workload` 与 `run_wsp_card_pipeline`，串联三级诚实诊断门禁、碰撞盲区样本剔除、瓶颈前多层级联闭式求解、`< 500 KB` 低秩压缩及外部裁判失败自动逐位回滚。
  - 更新 `price_repro/wsp_card/__init__.py`：顶层统一导出主线适配器、诊断与闭式手术 API，经独立子进程核验 `import wsp_card` 零加载 `wsp_card.agent` 与 `wsp_card.runs`。
- **单测验证**：新增 `price_repro/tests/test_wsp_pipeline.py`（10 项端到端主链路单测，覆盖顶层解耦、碰撞盲区零改动拒绝、双模型闭式提交、裁判拒绝逐位回滚与混合簇盲区隔离）；全量回归 `pytest -q tests/test_wsp_*.py` 实测通过 **`676 passed`**。
- **V2 主线文档**：新建 `WSP-Card_V2主线实施方案与论文提纲_20261206.md`（保留历史首期设计稿 `price.md` 原样不变），程序化规则自检各项禁语、生造词与超 80 字长句均为 `0` 命中。
- **长尾攻坚三阶段修复方案**：基于开发集 `same-db-xtable-r1/support` 按连接宽度拆解证实顶层 `w=5`（`Q95: 23.6 → 3.5`）淹没了决定首轮连接顺序的底层 `w=2`（`catalog_sales ⋈ date_dim`，`Q95: 128.8 → 52.5`）。用户已确认三阶段递进与双轨并行策略（阶段一：计划关键度加权与由浅入深级联；阶段二：神经符号 WSP 白盒病理分解与高层闭式求解原语；阶段三：跨库 `IMDB/TPC-DS/Baseball` 轨道 A 纯静态 $\Delta W$ 与轨道 B 碰撞盲区免训练残差微补丁并行评估），正式方案落盘于 `WSP-Card_长尾攻坚三阶段修复方案_20261206.md`。


## 8. 长尾攻坚三阶段修复方案全量实测验收（2026-12-06）

### 8.1 机理突破：融合头非单调折叠天花板与前置路由加后融合零空间展开（M1）
- **根因实测**：官方 `PRICE` 融合头（`[output, pg_log, product] -> final_linear1 (1024×3) -> ReLU -> final_linear2 (1×1024)`）在 `same-db-xtable-r1` 的 288 条 `w=2 (catalog_sales ⋈ date_dim)` 欠估查询（均值残差 `+4.648`）上存在硬性非单调折叠峰值：单调移动 `output` 标量最多仅产生 `+0.876` 增幅（`Q95 = 48.6`），继续推进反而向下折叠（`shift = -20` 时 `Q95` 恶化至 `433`）。在开发集消融（`.runtime/wsp-card/stage1-m1-val-r1/stage1_m1_report.json`）中，仅加权 `linear -> output` 的 `prefusion_weighted_only` 使 `w2Q95` 恶化至 `162.6` 且触发 `6/700` Golden 回退。
- **解法与锁定配置**：新增 `RouteAndUnfoldConfig`、`fit_route_and_unfold` 与锁定默认函数 `default_price_route_and_unfold_config()`（`price_repro/wsp_card/core/pre_fusion_surgery.py`，全流程 `@torch.no_grad()`、零反向传播）。阶段 1+2 在 Golden 软零空间内通过 `linear -> output` 将欠估高误差样本路由至负向 `q` 区域（使 `final_linear2` 的 Golden 正交分量占比提升 `135×–189×`），阶段 3 在 `final_linear2` 的 1024 维 Golden 软零空间内闭式展开折叠区。
- **开发验证集锁定收据**（`.runtime/wsp-card/stage1-m1-val-r5/stage1_m1_report.json`，仅用 `support` + `val_judge` + `700` Golden）：`ru_r5_t2i4_m05_np`（`57.7 KB`，`alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1e-6, mu_unfold=0.05, width_weight_power=0.5, tail_weight_beta=0.5, enable_polish=False`，平衡 Golden 权重 `tpcds=2x, imdb=4x, gew=3.0`）实现 `w2Q95 = 6.0`（-95.3%）、`rtQ99 = 15.3`、`P-error P50/P90/P95/P99 = 1.007 / 1.235 / 1.504 / 1.852`（原版 `1.171 / 1.421 / 1.693 / 2.114`）、`Imp = 161/240`、`Reg = 0`、总计划代价 `-11.25%`、`Golden 700 = 0/700`（`t=0, i=0`）、`r50 = 1.0095 <= 1.01`。

### 8.2 无宏神经符号 WSP 闭环实测（M2）
- **沙箱与原语**：在 `SurgerySandbox`（`price_repro/wsp_card/agent/sandbox.py`）与 `deepseek_session.py` 新增纯前向白盒病理分解工具 `inspect_subgraph_pathology`（含折叠天花板探测）与高层 `float64` 闭式求解工具 `solve_weighted_prefusion_stage`，配套零表名硬编码任务书 `NEURO_SYMBOLIC_WSP_MISSION`（`gate2_balanced_mission.py`）及 `--neuro-symbolic` 启动项（`wsp_open_prompt_loop.py`，`program_resolver=None`）。
- **在线实测收据**（`.runtime/wsp-card/stage2-m2-neuro-sym-r3/open_prompt_report.json`）：`deepseek-reasoner` 在 `17` 次工具调用内自主识别 `w=2` 欠估主因与折叠天花板，两轮提交全部通过四道门禁并落地补丁 `selected-patch.pt`（`178,133 B`，SHA-256 `2515b39972ccf98a8df40875a7c7896166cbe1ee9406e1cdfd07d0d051870437`）：验证集 `chQ99 = 16.2`（-44.0%）、`rtQ99 = 14.8`（-49.8%）、`Imp = 124/240`、`Reg = 0`、总计划代价 `-8.11%`（旧版 `fixed_wsp` 仅 `Imp = 17`、`-1.30%`）、`Golden 700 = 0/700`、`r50 = 1.0064 <= 1.01`。
- **阴性对照拒诊验证**：在真实 `store_returns` 碰撞盲区子集（`Q99 = 4,604.4, III = 0.516`）上，`inspect_subgraph_pathology` 返回 `diagnostic_verdict = REJECT` 与 `reason_code = INPUT_FEATURE_BLINDSPOT`，`solve_weighted_prefusion_stage` 拒绝写入并返回 `diagnostic_permission_required`。

### 8.3 跨库双轨一次性锁定终评收据（M3，严格分离 Track A 与 Track A+B）
- **Track A 基准一：TPC-DS `same-db-xtable-r1/holdout_test`（240 根查询，100% 原生重放，`.runtime/wsp-card/stage3-m3-tpcds-holdout-r1/longtail_tpcds_report.json`）**：
  - `price`（0 KB）：`rtQ99 = 32.5`，`PE50/90/95/99 = 1.184 / 1.500 / 1.730 / 2.187`，`gd700 = 0/700, r50 = 1.0000`。
  - `old_fixed_wsp`（53.2 KB）：`rtQ99 = 6.7`，`PE50/90/95/99 = 1.087 / 1.500 / 1.730 / 2.187`，`Imp = 24, Reg = 0, Cost = -1.89%`，ABBA 实测 24 条 `-37.1%`（省 `0.91 s`），`gd700 = 0/700, r50 = 0.9741`。
  - **`wsp_route_unfold`（57.7 KB，18.41 s 拟合，零反向传播）**：`rtQ99 = 15.1`，**`PE50/90/95/99 = 1.007 / 1.342 / 1.533 / 1.914`**，`Imp = 164, Reg = 0, Cost = -11.84%`，ABBA 实测 164 条改计划查询 **`144` 快 vs `3` 慢（净 `+141`，总耗时 `18.09 s -> 13.61 s`，`-24.8%`，P95 `174.2 -> 140.5 ms`）**，**`gd700 = 0/700, r50 = 1.0095`**。
  - **`wsp_neuro_sym_agent`（174.0 KB，无宏 DeepSeek，零反向传播）**：`rtQ99 = 14.7`，`PE50 = 1.008`，`Imp = 116, Reg = 0, Cost = -7.45%`，ABBA 实测 116 条 **`99` 快 vs `0` 慢（`-28.3%`，省 `3.19 s`）**，**`gd700 = 0/700, r50 = 1.0064`**。
  - `adamw_3layer`（204.7 KB，反向传播）：`Imp = 0, Reg = 18, Cost = +1.27%`，ABBA `0` 快 `15` 慢（`+28.8%` 变慢），`gd700 = 48/700, r50 = 2.0134`。
  - `lora_3layer`（57.7 KB，同层同秩 `r=16` 反向传播）：`Imp = 2, Reg = 3, Cost = -0.07%`，ABBA `2` 快 `3` 慢（净 `-1`），`gd700 = 16/700, r50 = 1.3140`。
  - $\lambda$ Pareto 扫描（`0.25x / 0.5x / 1x / 2x / 4x`）：`Imp` 单调递增 `124 -> 157 -> 164 -> 164 -> 164`，仅 `1x` 达成 `0/700` Golden 且 `PE99 = 1.914`。
- **Track A 基准二：真实多表 IMDB `imdb-longtail-r1/holdout_test`（150 根查询，与 200 条 IMDB Golden 及官方 `test/imdb` 严格互斥，`.runtime/wsp-card/stage3-m3-imdb-holdout-r1/longtail_imdb_report.json`）**：
  - `price`（0 KB）：`sqQ99 = 4,737.8, rtQ99 = 6,962.4`，`PE90/95/99 = 2.271 / 4.192 / 13.025`，`gd700 = 0/700`。
  - **`wsp_route_unfold`（57.7 KB，14.71 s 拟合，零跨库调参，零反向传播）**：四臂中唯一满足 `150/150` 完整重放且 **`gd700 = 0/700`（`r50 = 0.9967`）**；`sqQ99 = 1,602.0`（-66.2%）、`rtQ99 = 2,253.9`（-67.6%）、**`PE90/95/99 = 1.274 / 2.666 / 4.764`（P99 降幅 -63.4%）**、`Imp = 12, Reg = 3, Cost = -52.72%`，ABBA 实测几何平均加速比 `0.8636`（四臂最佳，P50 `2,746 -> 1,887 ms`，`6` 快 `4` 慢）。
  - `wsp_prefusion`（53.2 KB）：`Cost = -53.36%`，`gd700 = 1/700`；`adamw_3layer`（204.7 KB）：`149/150` 重放（1 条拒收）且 `gd700 = 1/700`；`lora_3layer`（57.7 KB）：`rtQ99 = 3,312.5` 且 `gd700 = 2/700`。
- **Track A vs Track A+B 分轨基准三：`store_returns` 碰撞盲区（`same-db-development-r2`，300 support / 300 disjoint holdout，`.runtime/wsp-card/stage3-trackb-store-returns-r2/trackb_report.json`）**：
  - `track_a_wsp`（纯模型内静态 $\Delta W$）：23/23 高误差子图全部检出 `INPUT_FEATURE_BLINDSPOT` 并诚实拒诊（`0` 修改，`0/700` Golden 回退）。
  - **`track_ab_sketch`（零反向传播二阶谓词几何岭回归隔离残差草图 `price_repro/wsp_card/core/blindspot_sketch.py`，23 项共 `95.0 KB` 即 `4.1 KB/项`，`1.835 s` 拟合，`0.054 ms/子查询` 开销）**：`sqQ99: 6,836.8 -> 301.1`（-95.6%）、`rtQ95: 1,335.6 -> 35.2`（-97.4%）、`rtQ99: 6,391.2 -> 116.4`（-98.2%）；在 `281/300` 原生重放通过集上 `PE90/95/99: 1.102/1.229/1.377 -> 1.090/1.154/1.278`、`Imp = 30, Reg = 25, net = +5, Cost = -0.51%`，ABBA `P95` 耗时 `26.6 -> 24.3 ms`（总耗时 `4,233 -> 4,265 ms`，`+0.76%`）；对全部 1,000 条 TPC-DS Golden 子查询验证精确 `0.0` 扰动（`gd700 = 0/700, r50 = 1.0000`）。

### 8.4 收尾核验收据
- **全量回归测试**：`pytest -q tests/test_wsp_*.py` → **`681 passed`**（`0 failed`）。
- **PostgreSQL 停库与权重完整性**：`tpcds`、`imdb`、`sports` 三套 PG 13.1 V7 均已确认 `status=3` 且无残留 `wsp-card` 进程；官方 `model_params.pth` SHA-256 保持 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92` 未改动。

### 8.5 五项遗留缺口定向攻坚与跨库跨模型补强实测（2026-12-06）
- **缺口 1（Track B `store_returns` 共享谓词池化、单表一致推理与端点对数比交互）**：
  - 在 `price_repro/wsp_card/core/blindspot_sketch.py` 新增跨子图共享谓词联合池化（`pool_by_filter_signature=True` + `subgraph_offsets`）、区间重叠与端点对数比（`lr_hb_la`、`lr_ha_lb`、`log_ratio`）及其与基准对数预测 `z_norm` 的交互特征，并在 `tools/wsp_trackb_blindspot_eval.py` 将共享碰撞多列谓词的 `w=1` 单表语句纳入池化拟合，消除 `w=1` 与 `w>=2` 间的基数断崖。
  - **收据一**（`.runtime/wsp-card/stage3-trackb-store-returns-r4/trackb_report.json`）：仅用 `10.91 KB`（1 条池化草图）将原生重放覆盖由 `281/300` 提至 `296/300`（拒收由 19 降至 4），`rtQ99: 6,391.2 -> 96.8`（-98.5%），`PE90/95/99: 1.102/1.229/1.377 -> 1.074/1.175/1.257`，ABBA 实测 SQL 总耗时 `-1.74%`（P95 `27.1 -> 24.5 ms`，`-9.6%`），`gd700 = 0/700`（全部 2,001 条 `w>=1` TPC-DS Golden 语句精确 `0.0` 差值）。
  - **收据二**（`.runtime/wsp-card/stage3-trackb-store-returns-r5/trackb_report.json`，加入端点对数比交互）：仅用 `13.62 KB`（1 条草图、`2.574 s` 拟合）将 `sqQ99` 由 `6,836.8` 压至 `14.9`（-99.78%）、`rtQ50/95/99` 由 `3.77 / 1,335.6 / 6,391.2` 压至 `1.52 / 5.6 / 14.7`（-99.77%，435× 压缩）；在 `291/300` 原生重放集上 `PE90/95/99` 降至 `1.006 / 1.019 / 1.117`，计划改善 `37` vs 回退 `1`（退化率 `0.34%`，净增 `+36`），总代价 `-2.69%`（占 Oracle 上限 `-3.29%` 的 82%），`gd700 = 0/700`（2,001 条精确 `0.0` 差值）；在 `13 ms` 短查询上 PG 选出的嵌套循环计划使 ABBA 总耗时变动 `+2.66%`（`+0.38 ms/查询`）。
- **缺口 2（真实 5–7 表 `Baseball` 双轨在线 PG 13.1 V7 实测）**：
  - 使用严格未封存的 `day1/formal/val_judge.sqlite`（600 条真实 5–7 表 Baseball 根查询，按确定性种子 50/50 划分为 300 `support` / 300 `holdout`）与 `day1/formal/golden.sqlite`（`500 Hockey + 200 IMDB`），通过 `tools/wsp_baseball_dualtrack_eval.py` 在 `pg13-sports-v7` 与 `day2/imdb-replay-r2` 上实测（收据：`.runtime/wsp-card/stage3-baseball-dualtrack-r1/baseball_report.json`）：
  - 前置诊断确认 `active_III = 0.0000`（`0/3,028`，`GO`）。
  - **零调参 Track A**（`default_price_route_and_unfold_config()`，`57.7 KB`，`38.7 s`）：`300/300` 完整覆盖，`sqQ99: 299.3 -> 115.7`（-61.3%）、`rtQ50/95: 4.57/79.2 -> 4.20/57.2`、`PE90/95/99: 2.612/3.937/12.472 -> 2.341/3.142/5.856`（`PE99 -53.0%`）、`Imp = 29, Reg = 10`（净 `+19`）、总代价 `-42.65%`；ABBA 实测 52/52 条改计划查询（0 跳过）总耗时由 `10.98 s` 降至 `6.38 s`（**-41.88%**，P95 `404.7 -> 280.6 ms`，几何均值比 `0.767`，27 快 / 12 慢）；`gd700 = 0/700`（`Hockey 0/500 + IMDB 0/200`，`r50 = 0.9993`）。
  - **Track A+B**（叠加 16 项 `78.2 KB` 残差草图，`0.015 ms/子查询`）：`300/300` 覆盖，`PE90: 2.341 -> 2.213`，`Imp = 37, Reg = 11`（净 `+26`），总代价 `-42.88%`，ABBA 实测 70/70 条总耗时由 `11.74 s` 降至 `7.30 s`（**-37.86%**，35 快 / 16 慢），`gd700 = 0/700`（`r50 = 0.9993`）。
- **缺口 3（阶段二计划中心化判据升级与无宏 DeepSeek 留出实测）**：
  - 在 `sandbox.py` 升级 `dominates`（在两轮合法候选间优先改善 `root_p_p99`、`root_p_p95` 与 `root_total_cost_change_pct`）并细分暴露 `golden_tpcds_regressions` / `golden_imdb_regressions`；在 `wsp_open_prompt_loop.py` 修复将截断子集 `cohort` 传入神经符号求解器的缺陷，改为全量可见 `sup_rows`。
  - 实测验证：`stage2-m2-neuro-sym-r6` 验证了 Round 2 计划优先替换（`Imp: 18 -> 44, Cost: -1.02% -> -2.54%`）；`stage2-m2-neuro-sym-r9b` 验证了两轮跨库 Golden 自修复闭环（首轮 `1/700` 回退，次轮自主收敛至 `0/700` 提交）；最优 4/4 全过无宏提交补丁 `stage2-m2-neuro-sym-r8`（18 次调用，`program_resolver=None`，`115.4 KB`）在 `same-db-xtable-r1/holdout_test` 实测（`.runtime/wsp-card/stage3-m3-tpcds-agent-r8/agent_holdout_report.json`）：`sqQ50/99: 15.28/28.9 -> 5.32/9.5`（-67.1%）、`rtQ99: 29.4 -> 9.0`（-69.4%）、`PE50 = 1.008`、`Imp = 116, Reg = 0, Cost = -7.24%`，ABBA 实测 117/117 条（0 跳过）总耗时由 `11.07 s` 降至 `8.14 s`（**-26.50%**，P95 `125.8 -> 88.4 ms`，97 快 / 1 慢），`gd700 = 0/700, r50 = 0.9999`；在严格 `0/700` 门限下，确定性阶段一 `wsp_route_unfold` 仍在 `PE95/99 (1.533/1.914)` 与 `-11.84%` 总代价上更深，而无宏 `r8` 在 `Q99 (9.0)` 与 `r50 (0.9999)` 上更紧。
- **缺口 4（IMDB 锁定补丁 30 秒超时 ABBA 真实 SQL 计时）**：
  - 通过 `tools/wsp_imdb_abba_30s.py` 校验 `stage3-m3-imdb-holdout-r1` 全部 4 份锁定 `.pt` 补丁的 SHA-256 后，在 `day2/imdb-replay-r2` 上独占完成 `timeout_ms = 30000` ABBA 实测（收据：`.runtime/wsp-card/stage3-m3-imdb-holdout-r1/abba_30s_report.json`）：
  - **`wsp_route_unfold`（`57.7 KB`，唯一 `0/700` Golden 且 `150/150` 全覆盖）**：收回 10 秒超时跳过的超慢查询后，总执行耗时由 `62.06 s` 降至 `34.19 s`（**-44.91%**，净省 `27.87 s`），P50 `2,960 -> 1,727 ms`（-41.6%），P95 `18,749 -> 7,344 ms`（-60.8%），几何均值比 `0.674`（7 快 / 4 慢）；全面领先 `wsp_prefusion`（`-35.42%`, `0.784`）、`lora_3layer`（`-27.95%`, `0.815`, `1/700` Golden）与 `adamw_3layer`（`-20.13%`, `0.838`, `24/700` Golden）。
- **缺口 5（跨模型架构 `MSCN` 长尾分布偏移在线 PG 13.1 V7 验证）**：
  - 通过 `tools/wsp_mscn_longtail_eval.py` 在不含 3–5 表 `catalog_sales` 及高基数 `catalog_sales ⋈ date_dim` 偏移的历史单库 TPC-DS 池（15,554 训练 / 1,600 验证）上训练基线 `MSCN`，再零反传、零核心代码修改调用 `fit_pre_fusion_sequential`（`hidden_layer -> output`，`34.8 KB`）在 `same-db-xtable-r1/holdout_test` 实测：
  - `stage3-mscn-longtail-r3`（`wsp_mscn_lam1e3`，`14.2 s` 拟合）：`rtQ99: 8.7 -> 4.3`（-50.6%）、`sqQ99: 2.5 -> 2.0`、`PE90/95/99: 1.022/1.221/1.373 -> 1.003/1.015/1.113`、`Imp = 15, Reg = 0, Cost = -2.50%`（占 Oracle 上限 `-3.00%` 的 83.3%），`gd500 = 4/500, r50 = 0.9267`。
  - `stage3-mscn-longtail-r4`（`wsp_mscn_safe_b`，`14.5 s` 拟合）：`rtQ99: 8.7 -> 5.8`（-33.3%）、`PE95/99: 1.221/1.373 -> 1.041/1.230`、`Imp = 8, Reg = 0, Cost = -1.73%`，`gd500 = 1/500, r50 = 0.9399`。由于 MSCN 池化后隐层仅 384 维且基线已有 1,000 位表采样位图（`sqQ99 = 2.5`），在 `74 ms` 短查询上激进编辑会出现 `1–4/500` 单条 Golden 翻转与小幅实测波动（`+1.6%..+8.1%`），客观刻画了跨架构的零空间维数边界。
- **最终收尾核验收据**：
  - 全量单元测试：`cd price_repro && pytest -q tests/test_wsp_*.py` → **`682 passed`**（`0 failed`）。
  - 三套 PG 13.1 实例（`tpcds`、`imdb`、`sports`）均已核验 `status=3` 且零残留 `wsp-card` 进程；官方 `model_params.pth` SHA-256 保持 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92` 未改动。

### 8.6 通用 `BaseCardAdapter` 协议解耦与 PyTorch 版 `ALECE` 接入实测（2026-12-06）
- **通用化核心协议解耦（零具体适配器硬编码）**：
  - `price_repro/wsp_card/adapters/base.py`：在 `BaseCardAdapter` 新增声明式默认接口 `default_head_layer()`、`default_diagnostic_layers()`、`native_readout_target()` 与 `default_surgery_stage_specs(plan_critical=...)`，未显式覆盖的自定义线性架构自动退化为双边有限差分与末两层级联。
  - `price_repro/wsp_card/core/pre_fusion_surgery.py`、`price_repro/wsp_card/pipeline.py`、`price_repro/wsp_card/agent/sandbox.py` 与 `price_repro/wsp_card/agent/deepseek_session.py`：移除对 `PRICEAdapter` 与 `MSCNAdapter` 的 `isinstance` 判断、导入及层名硬编码，统一经 `BaseCardAdapter` 协议方法（`default_diagnostic_layers()`、`default_head_layer()`、`default_surgery_stage_specs()`、`native_readout_target()`）与模块真实维度分发，新增 `default_alece_stages()` 与 `default_stages_for_adapter(adapter)`；融合头折叠探测改为自动识别“先于最终读出头的 1 维前置线性层”。任意新基数估计模型只需实现 `BaseCardAdapter`，即可在 `stage_configs=None` 或沙箱 `layers=None` 下直接接入确定性主线与 LLM 沙箱。
- **PyTorch 版 `ALECE` 实现（对应 PVLDB 2023 双注意力架构）**：
  - `price_repro/wsp_card/adapters/alece_features.py`：实现 `ALECEExample` 与 `ALECEFeatures`，基于真实 `DatabaseStats` 构建属性直方图状态矩阵 `db_states [n_attrs, d_data]` 与单查询编码 `query_vec`（表掩码、规范连接掩码、归一化区间端点与一维直方图选择率），绑定 SHA-256 `encoding_id`。
  - `price_repro/wsp_card/adapters/alece_adapter.py`：实现 `ALECEConfig`、`ALECE(nn.Module)`（两层 4 头数据编码器自注意力 + 两层 4 头查询分析器交叉注意力 + `512 -> 256 -> 1` 对数线性回归头，支持动态 `update_db_states()`）与 `ALECEAdapter(BaseCardAdapter)`，暴露 5 个线性手术层与 2 个瓶颈节点，支持精确对数目标解析读取、增量挂载、逐位回滚及检查点读写。
  - `price_repro/tests/test_wsp_alece_adapter.py`：新增 5 项单测，覆盖 `ALECE` 钩子/补丁/逐位回滚/动态数据状态更新、零配置 `run_wsp_card_pipeline` 提交与裁判拒绝回滚、碰撞盲区 `INPUT_FEATURE_BLINDSPOT` 诚实拒诊、任意未见 `BaseCardAdapter` 子类的零配置主线贯通，以及 `SurgerySandbox` 在 `ALECEAdapter` 上以 `layers=None` 端到端完成病理诊断、闭式求解与裁决入库。
- **在线 PostgreSQL 13.1 V7 五臂实测（`same-db-xtable-r1/holdout_test` 240 根 + 240 子查询 + 500 条深度匹配 TPC-DS 保护集）**：
  - 基线训练：在严格剔除 `holdout_test` 与 `golden` 且不含 2 表及以上 `catalog_sales` 偏移连接的历史单库 TPC-DS 池（`10,925` 训练 / `1,126` 验证，零语义泄漏）上训练 80 轮，选定第 74 轮检查点（`stage3-alece-longtail-r1/alece_baseline.pt`，验证集 `Q50 = 1.19`）。
  - 首轮默认收据（`.runtime/wsp-card/stage3-alece-longtail-r1/alece_longtail_report.json`，`lam_rel=1e-4, error_threshold=1.0`）：`wsp_alece_default`（`94.6 KB`, `2.09 s`）取得 `sqQ99: 3.86 -> 2.00`、`rtQ99: 11.13 -> 1.91`、`PE95/99: 1.533/1.914 -> 1.023/1.224`、`Imp = 30 / Reg = 0`、总代价 `-8.62%`、`gd500 = 1/500, r50 = 1.0011`。
  - 经 `val_judge` 离线灵敏度校准后锁定默认超参（`lam_rel = 1e-6, mu_rel = 0.08/0.06/0.05, anchor_weight = 8.0, error_threshold = 0.5`），复用同一冻结基线完成 `r2` 在线实测（`.runtime/wsp-card/stage3-alece-longtail-r2/alece_longtail_report.json`）：
    - `alece_baseline`（`0 B`）：`sqQ99 = 3.86, rtQ99 = 11.13`，`PE50/90/95/99 = 1.007 / 1.342 / 1.533 / 1.914`，`Oracle` 总代价上限 `-9.84%`，`gd500 = 0/500`。
    - **`wsp_alece_default`（`115.6 KB`，`3.09 s`，零反传，零核心修改）**：`sqQ99 = 1.79`（全场最低）、`rtQ99 = 1.80`（-83.8%）、**`PE50/90/95/99 = 1.000 / 1.014 / 1.019 / 1.060`**（`PE99 -44.6%`）、`Imp = 37 / Reg = 0`、总代价 **`-9.39%`**（占 Oracle 上限 `95.4%`）、**全场唯一严格 `gd500 = 0/500`（`r50 = 1.0007`）**。
    - `wsp_alece_no_P_ablation`（`115.6 KB`，去掉软零空间投影）：`rtQ99 = 4.67`、`PE99 = 1.379`、`Imp = 19`、总代价 `-6.47%`、保护集崩塌至 **`33/500`（`r50 = 0.6913`）**。
    - `alece_adamw_3layer`（`451.6 KB`，同三层反向传播）：`sqQ99 = 3.09, rtQ99 = 2.53`、`PE99 = 1.032`、`Imp = 39 / Reg = 0`、总代价 `-9.49%`、保护集 **`2/500`（`r50 = 0.9378`）**。
    - `alece_lora_3layer`（`115.6 KB`，同三层同秩 `r=16` 反向传播）：`sqQ99 = 2.01, rtQ99 = 1.67`、`PE99 = 1.041`、`Imp = 38 / Reg = 0`、总代价 `-9.37%`、保护集 **`3/500`（`r50 = 0.9427`）**。
    - 交替 ABBA 实测耗时：在 SF1 内存常驻短查询（P50 `60–69 ms`）上，注入精确真实基数的 `truth_oracle`（239 条）实测耗时亦呈 `+6.40%`（P50 `67.2 -> 66.8 ms`，7 快 / 35 慢），证实该小规模内存负载存在 PostgreSQL 13.1 代价模型与墙钟偏移；三组修复臂中 `wsp_alece_default` 增幅最低（`+10.80%`，6 快 / 29 慢，优于 `adamw` `+11.15%` 4 快 / 37 慢与 `lora` `+11.26%` 3 快 / 31 慢）。
- **收尾核验**：
  - 全量单测 `pytest -q tests/test_wsp_*.py` 通过 **`687 passed`**（`0 failed`）；`import wsp_card` 零加载 `wsp_card.agent` 与 `wsp_card.runs`；AST 级审计 `wsp_card/agent/`、`wsp_card/core/` 与 `pipeline.py` 零具体适配器导入与层名分支（仅 `pre_fusion_surgery.py` 保留向后兼容导出常量 `DEFAULT_HEAD_LAYER`）。
  - 三套 PostgreSQL 13.1 实例（`tpcds`、`imdb`、`sports`）均核验 `status=3` 且零残留进程；官方 `model_params.pth` SHA-256 保持 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92` 未变。

### 8.7 四基准全量权威基线对比实测（2026-12-07）
- **新增代码与单测**：
  - `price_repro/tools/wsp_baselines.py`：实现模型无关的 6 组标准基线（基于无标注 Golden 经验 Fisher 信息矩阵的 `EWC + LwF`、零空间梯度投影 `Adam-NSCL / OGD`、硬奇异值截断零空间闭式编辑 `AlphaEdit-Style`、全参数微调 `Full-FT + LwF`，以及统一的同层 `AdamW + LwF` 与 `LoRA + LwF`）。
  - `price_repro/tools/wsp_baseline_benchmark_eval.py` 与 `price_repro/tests/test_wsp_baselines.py`：完成跨 `PRICE`、`ALECE`、`MSCN` 四大基准实时 PostgreSQL 13.1 V7 评测与无污染回滚单测。
- **收据目录**：`.runtime/wsp-card/baseline-comparison-r2/`（含 `price_tpcds_baselines.json`、`price_imdb_baselines.json`、`alece_tpcds_baselines.json`、`mscn_tpcds_baselines.json` 与 `baseline_comparison_summary.json`）：
  1. **`PRICE @ TPC-DS`（`same-db-xtable-r1/holdout_test` 240 根 + 700 双库保护集 + ABBA 实测耗时）**：
     - 仅有 `WSP-Card`（`57.7 KB`，零反传）将 `PE90/95/99` 由 `1.500/1.730/2.187` 降至 `1.342/1.533/1.914`，取得 `Imp = 164 / Reg = 0`、总代价 `-11.84%`、ABBA `-24.8%`（144 快 / 3 慢）与 `gd700 = 0/700`（`r50 = 1.0095`）。
     - `PG_Native`：`rtQ99 = 214.9`、`Imp = 2 / Reg = 43`、ABBA `+49.97%` 变慢（2 快 / 43 慢）。
     - `EWC + LwF`（`204.7 KB`）：`rtQ99 = 7.8`，`PE99 = 2.187` 未变，`Imp = 1 / Cost = -0.05%`，`gd700 = 3/700`（`r50 = 1.1833`）。
     - `Adam-NSCL / OGD`（`204.7 KB`）：`gd700 = 0/700`（`r50 = 0.9976`），但仅 `rtQ99 = 25.8`、`Imp = 1 / Cost = -0.05%`。
     - `AlphaEdit-Style`（`50.2 KB`）：`rtQ99 = 6.1`，却因无路由展开与硬截断造成 `Imp = 0 / Reg = 68`、总代价 `+4.20%`、ABBA `+46.99%` 变慢（0 快 / 68 慢）与 `gd700 = 27/700`（`r50 = 1.2564`）。
     - `Full-FT + LwF`（`41.8 MB`）：`rtQ99 = 5.3`，却造成 `Imp = 0 / Reg = 29`、总代价 `+2.23%`、ABBA `+56.74%` 变慢（0 快 / 29 慢）与 `gd700 = 3/700`（`r50 = 1.1036`）。
  2. **`PRICE @ IMDB`（`imdb-longtail-r1/holdout_test` 150 根 + 700 双库保护集 + 30 秒 ABBA 耗时）**：
     - `WSP-Card`（`57.7 KB`）是九组中唯一同时达成 `150/150` 全重放与 `gd700 = 0/700`（`r50 = 0.9967`）且 30 秒 ABBA 提速最深（`-44.91%`, `gm = 0.674`）的方法。
     - `PG_Native`：`149/150` 覆盖，ABBA `-12.34%`（`gm = 0.895`，11 快 / 10 慢）。
     - `EWC + LwF`（`204.7 KB`）：`PE99 = 5.676`，ABBA `+9.01%` 变慢（`gm = 0.990`），`gd700 = 2/700`（`r50 = 0.9196`）。
     - `Adam-NSCL / OGD`（`204.7 KB`）：`PE99 = 13.025`，`Imp = 0 / Reg = 1`，ABBA `-4.20%`，`gd700 = 1/700`。
     - `AlphaEdit-Style`（`53.2 KB`）：`PE99 = 3.905`，ABBA `-32.24%`（`gm = 0.813`），但遗忘 `gd700 = 8/700`（`t=6, i=2`）。
     - `Full-FT + LwF`（`41.8 MB`）：`149/150` 覆盖（1 条拒收），ABBA `-25.68%`（`gm = 0.836`），`gd700 = 2/700`（`r50 = 0.9345`）。
  3. **`ALECE @ TPC-DS`（240 根 + 500 TPC-DS 保护集）**：
     - `WSP-Card`（`115.6 KB`）：`sqQ99 = 1.79`（全场最低）、`rtQ99 = 1.80`、总代价 `-9.39%`、`gd500 = 0/500`（`r50 = 1.0007`）。
     - `EWC + LwF`（`451.6 KB`）：`gd500 = 0/500`，但中位漂移达 `-13.1%`（`r50 = 0.8686`）且 `sqQ99 = 3.6, rtQ99 = 3.0`。
     - `Adam-NSCL / OGD`（`451.6 KB`）：`gd500 = 0/500`，但留出集失稳（`sqQ99 = 74.4, rtQ99 = 36.5, Reg = 26`）。
     - `AlphaEdit-Style`（`115.6 KB`）：保护集严重遗忘 `gd500 = 57/500`（`r50 = 0.7601`）。
     - `Full-FT + LwF`（`10.2 MB`）：`sqQ99 = 3.1, rtQ99 = 2.3`，总代价 `-9.51%`，`gd500 = 1/500`（`r50 = 0.9440`）；`PG_Native` 计划退化 `205` 条、总代价 `+16.98%`。
  4. **`MSCN @ TPC-DS`（240 根 + 500 TPC-DS 保护集）**：
     - `PG_Native` 退化 `205` 条、总代价 `+25.86%`；非零空间基线与硬截断 `AlphaEdit` 均出现 5–22 条保护集遗忘（`AlphaEdit 22/500`、`AdamW 9/500`、`LoRA 9/500`、`Full-FT 7/500`、`EWC 5/500`）。
     - `WSP-Card`（`34.8 KB`，零反传）优于上述五者（`wsp_mscn_safe_b: 1/500, Cost -1.73%`；`wsp_mscn_lam1e3: 4/500, rtQ99 4.3, Cost -2.50%`）；在 MSCN 这一小型非线性 Sigmoid 读出架构上，采用反向传播加软零空间投影的 `Adam-NSCL / OGD`（`130.8 KB`）达到 `gd500 = 0/500`（`r50 = 1.0031, Cost = -2.44%`），但该方法在 PRICE（融合瓶颈）与 ALECE（双注意力）上失效，印证了闭式 `WSP-Card` 的跨架构综合稳健性。
- **收尾核验**：
  - 全量单测 `pytest -q tests/test_wsp_*.py` 通过 **`689 passed`**（`0 failed, 0 warnings`）。
  - 三套 PostgreSQL 13.1 实例（`tpcds`、`imdb`、`sports`）均核验 `status=3` 且零残留进程；官方 `model_params.pth` SHA-256 保持 `4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92` 未变。

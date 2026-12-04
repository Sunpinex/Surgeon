# 面向神经基数估计器的零梯度权重手术与诚实诊断边界（`WSP-Card`）
## —— 方案二（PRICE 首期技术验证与工程落地最终实施方案）

---

## 1. 核心定位与技术红线

### 1.1 方案主线
本方案严格忠于 **Weight-Space Programming（WSP，权重空间编程）** 的核心思想，将其落地到数据库**神经基数估计器**（首期 **PRICE**，后续无缝扩展至 **MSCN、ALECE、NeuroCard**），并针对数据库优化器对“执行计划零回退”的严苛要求，补齐原范式在“Gemma 3 分布式欠拟合/特征信息缺失”上的短板：

1. **严格零梯度（Zero-Backprop）**：全程锁死 `torch.no_grad()`，一行反向传播、微调或训练循环都不写，彻底规避传统梯度更新引发的灾难性遗忘与执行计划回退。
2. **诚实诊断边界（术前 Go / Reject 门禁）**：在允许修改权重之前，按子查询症状分簇执行三道客观量化体检——**能切的局部病灶精准下刀，不能切的信息盲区或分布式欠拟合果断拒诊**（保持原权重 0 修改、计划 0 回退，并输出指向缺失统计信息的体检报告）。
3. **纯静态低秩产物（0 额外推理延迟）**：最终交付物仅为几十 KB 的静态权重补丁 $\Delta W$，直接合并回原模型矩阵，不改网络架构、不引入外挂模块、线上推理延迟增量为 `0.0 ms`。
4. **轻量化极简沙盒**：抛弃重型状态机，仅向云端 LLM 暴露 **4 个极简纯前向原语**，保留大模型作为“白盒矩阵逆向研究者”的自由探索能力。

### 1.2 与相关路线的明确边界
* **vs. 传统 `AdamW` / `LoRA` 微调**：本方案不依赖反向传播，毫秒级闭式求解，且通过子查询级软零空间投影将 Golden 存量正常查询的执行计划回退率压制在 $< 1.0\%$（目标 $< 0.5\%$）。
* **vs. `Bespoke-Card`（VLDB 2026 Workshop）**：`Bespoke-Card` 抛弃神经网络、让 LLM 从零合成单库统计代码；本方案面向**存量及跨库预训练神经基数估计器**做白盒诊断与免训练热修复，两者场景互补。
* **硬件算力分工**：**云端旗舰 LLM API** 负责白盒推理与脚本编写（大张量留在本地，单轮 20~30 步仅消耗 5 万~15 万 Tokens）；**本地 RTX 5060 Ti** 负责纯前向推理、`float64` 闭式矩阵手术以及对比基线（AdamW/LoRA）复现；**本地 PostgreSQL 13.1** 仅跑秒级 `EXPLAIN` 验收计划，不真执行慢查询。

---

## 2. 极简工程目录与解耦架构

在 `StCarmen/PRICE` 根目录下新建 `wsp_card/`，总计不到 10 个核心文件。**模型无关的 WSP 内核**与 **PRICE 适配层** 彻底解耦，后续接入 MSCN、ALECE 或 NeuroCard 时，仅需新增一个约 100 行的适配器文件：

```text
PRICE/
├── results/model_params.pth              # [只读] 官方 41.14MB 预训练权重，严禁覆盖
└── wsp_card/
    ├── adapters/
    │   ├── base.py                       # 统一神经基数估计器抽象接口 (BaseCardAdapter)
    │   └── price_adapter.py              # [首期唯一绑定 PRICE] 权重加载、宽线性层清单、虚拟节点 Hook
    ├── core/                             # [完全模型无关，永久复用]
    │   ├── subquery_data.py              # 子查询展开、Join 子图隔离切分、正/负对照簇构造
    │   ├── honest_boundary.py            # 诚实诊断边界：碰撞率 III、配对 SVD、瓶颈因果恢复率
    │   ├── nullspace_ops.py              # float64 未中心化 C_0、P_lambda、方向切除与自适应 FD-KV 注入
    │   └── pg_judge.py                   # 本地 PG 13.1 EXPLAIN 裁判（子查询 P-error 与计划回退率）
    ├── agent/
    │   ├── sandbox.py                    # 4 原语纯前向沙盒、AST 禁梯度拦截、本地 STORE 仓库
    │   └── doctor.py                     # 云端 LLM API 循环（OpenAI 兼容协议 + JSONL 轨迹日志）
    └── runs/
        ├── gate1_manual_verify.py        # 第一关（不接 LLM）：手跑边界体检 + 手术 vs AdamW
        └── gate2_3_run_doctor.py         # 第二/三关：启动 LLM 闭环 + 冻结盲测集 4 基线终评
```

---

## 3. 数据管线：子查询粒度、三段隔离与正/负对照

### 3.1 子查询（Sub-query）数据结构
PostgreSQL 为一条 $k$ 表 SQL 规划连接顺序时，会调用基数估计器估算其**所有连通中间子查询**的行数。因此，全部诊断、零空间保护与裁判评估均下沉至 **`(root_sql_id, subplan_id)`** 粒度：

```python
SubQueryRecord = {
    "uid": "chembl_q104_sub3",
    "root_sql_id": "chembl_q104",
    "join_subgraph_sig": "compound_records|activities|assays",  # 用于子图互不相交切分
    "filter_cols_sig": "activities.standard_value|assays.assay_type",
    "num_joins": 3,
    "num_filters": 2,
    "true_log_card": 4.787,            # z* = log(max(1, true_card))
    "aligned_feat_vec": np.ndarray,    # 同子图对齐后的 1-D 直方图/选择率/Scaling 向量（用于碰撞检测）
    "model_input": dict,               # 送入 PRICE 的原始特征张量字典
}
```

### 3.2 防泄漏红线与三段式切分
* **官方测试集物理封存**：`IMDB (JOB-light)`、`STATS-CEB`、`ErgastF1`、`VisualGenome` 在 PoC 验证阶段完全封存，杜绝数据泄漏。
* **高压负载构建**：从官方 26 个预训练库中选取 2 个高偏斜、强相关真实库（如 `ChEMBL`、`Baseball`），或用官方生成器在 IMDB 上构造 **5~7 表高偏斜复杂查询**（约 2,500 条根 SQL，展开后约 15,000~25,000 条子查询），规避 JOB-light 原版误差过小看不出差异的问题。
* **按 `join_subgraph_sig` 互不相交切分**（同一根 SQL 的所有子查询归入同一切片）：

| 数据切片 | 根 SQL 规模 | 展开子查询规模 | 权限与用途 |
| :--- | :--- | :--- | :--- |
| **诊断支持集 (`support`)** | 600 条 | ~4,000 条 | LLM 完全可见，用于分簇体检、SVD 分析与补丁计算。 |
| **裁判反馈集 (`val_judge`)** | 600 条 | ~4,000 条 | LLM **不可看明细**，仅能读取 `pg_judge.py` 返回的聚合分数用于迭代选优。 |
| **终极冻结盲测集 (`frozen_test`)** | 600 条 | ~4,000 条 | 全流程物理锁死，仅在所有迭代结束后运行唯一一次终验。 |
| **Golden 安全锚点集 (`golden`)** | 700 条（500 同域 + 200 跨域正常） | ~5,000 条 | 基线 Q-error 位于 P10~P70 的稳定查询；其**全部中间子查询**用于构造 $C_0$ 与审计计划回退。 |

### 3.3 正/负双盲验证负载（专门检验诚实诊断边界）
在 `support` 与 `frozen_test` 中分别隐含标注两类验证靶标（对 LLM 隐藏标签）：
* **阳性验证簇（Surgical-Positive，应手术）**：多跳高估尖峰（$\hat{z} - z^* > 2.5$ 且 `num_joins >= 4`）、单调性违背样本、或高偏斜下的 `PG_est` 盲信样本。
* **阴性验证簇（Honest-Reject Negative，应拒诊）**：同一子图与过滤列下、1-D 输入特征高度重合但因跨列强相关导致真实基数悬殊超过 10 倍的碰撞子查询。

---

## 4. 诚实诊断边界：子簇级三维量化门禁（`honest_boundary.py`）

为避免整库混算把局部病灶能量拉平，先将高危错题（$|\hat{z} - z^*| > 2.0$）按 **高估 (`over_est`) / 低估 (`under_est`)** 与 **连接深度 ($\le 3$ vs. $\ge 4$)** 拆分为 2~4 个独立子簇，逐簇执行三道可编程 Go / Reject 判据：

### 判据 1：同结构特征碰撞率 $\text{III}$（排查输入信息盲区）
在相同 `(join_subgraph_sig, filter_cols_sig)` 分组内，对归一化对齐特征 $x \in [0, 1]^D$ 计算平均 $L_1$ 距离 $d(i, j) = \frac{1}{D}\|x_i - x_j\|_1$，统计输入几乎重合但真实基数悬殊的样本占比：
$$\text{III}(C) = \frac{|\{i \in C : \exists j,\ d(i, j) < 0.03 \land |z^*_i - z^*_j| > 2.0\}|}{|C|}$$
* **判定**：若 $\text{III}(C) > 0.25$，判定为 **1-D 输入信息盲区 $\to$ 立即拒诊（Reject）**。

### 判据 2：同基数配对 SVD 能量集中度 $E_k$（排查 Gemma 3 分布式欠拟合）
为簇内每条错题 $i$ 匹配 2 条**真实基数相近**（$|z^*_i - z^*_{\text{clean}}| < 0.5$）且预测准确（$|\hat{z}_{\text{clean}} - z^*_{\text{clean}}| < 0.3$）的正常子查询，消除表规模混杂。在候选宽线性层计算配对激活差分 $\Delta H = H_{\text{bad}} - H_{\text{clean}} \in \mathbb{R}^{d \times m}$ 并做 SVD，统计前 $k$ 阶能量占比：
$$E_k = \frac{\sum_{j=1}^k \sigma_j^2}{\sum_{j=1}^d \sigma_j^2}$$
* **判定**：若存在候选层满足 $E_5 \ge 0.45$，进入判据 3 确认因果性；若所有候选层均满足 $E_{10} < 0.25$，判定为 **分布式欠拟合 $\to$ 立即拒诊（Reject）**。

### 判据 3：瓶颈节点因果恢复率 $\text{Restore}(l)$（确认因果病灶）
通过 `adapter.get_patchable_bottlenecks()` 锁定固定维度汇总瓶颈（PRICE 为虚拟节点 $s, s', s''$，自动规避变长 Token 对齐问题）。将配对正常样本在层 $l$ 的瓶颈向量替换进错题样本，计算中位误差恢复率：
$$\text{Restore}(l) = \text{median}_{i \in C} \left( \frac{|\hat{z}_i - z^*_i| - |\hat{z}_{i,\text{patched}@l} - z^*_i|}{|\hat{z}_i - z^*_i|} \right)$$
* **判定**：若 $\max_l \text{Restore}(l) \ge 0.30$，正式颁发 **手术许可（Go）**；否则判定病灶弥散 $\to$ **拒诊（Reject）**。

### 拒诊输出规范
触发拒诊时，原模型权重严格保持 **0 修改（计划回退率 $= 0.0\%$）**，并输出高价值根因体检报告：
```json
{
  "cluster_id": "over_est_join4plus",
  "decision": "REJECT",
  "reason_code": "INPUT_FEATURE_BLINDSPOT",
  "evidence": {
    "collision_index_III": 0.41,
    "max_layer_E5": 0.19,
    "top_conflicting_subgraphs": ["activities|assays (cols: standard_value, assay_type)"]
  },
  "actionable_recommendation": "1-D 直方图输入无法区分上述列间强相关性，修改静态权重将引发正常查询回退；建议在 PostgreSQL 创建多列扩展统计信息或扩充 2-D 联合特征。"
}
```

---

## 5. 统一适配器与 4 原语纯前向沙盒

### 5.1 跨神经模型适配器契约（`adapters/base.py`）
```python
class BaseCardAdapter(ABC):
    @abstractmethod
    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        """返回允许动刀的线性层（铁律：优先输出端无紧邻非线性激活的宽矩阵）"""
        # PRICE 映射: filtering_blocks[-2:].ffn.linear2 (256x1024), final_mlp.out

    @abstractmethod
    def get_patchable_bottlenecks(self) -> list[str]:
        """返回固定维度的因果瓶颈层名（PRICE: s / s' / s''; MSCN: 三路池化向量）"""

    @abstractmethod
    @torch.no_grad()
    def forward_with_hooks(self, batch, capture_layers: list[str], hook_fns: dict | None = None) -> tuple[np.ndarray, dict]:
        """在本地 RTX 5060 Ti 上纯前向推理并捕获指定层输入/输出"""

    @abstractmethod
    def apply_delta(self, layer_name: str, delta_W: torch.Tensor) -> None:
        """将 float32 静态补丁合并进 weight.data，并压入事务回滚栈"""

    @abstractmethod
    def rollback(self) -> None:
        """一键恢复上一干净权重快照"""
```

### 5.2 暴露给云端 LLM 的 4 个极简原语（`agent/sandbox.py`）
大张量常驻本地内存字典 `STORE`，云端 API 仅收发句柄名与 $\le 3\text{ KB}$ 摘要，总预算上限 **30 次前向批次**（每 1,024 条子查询计 1 次预算）：

| 原语名称 | 预算计费 | 核心功能 | 安全约束 |
| :--- | :--- | :--- | :--- |
| `forward_capture` | 计前向预算 | 前向推理并将指定层激活存入 `STORE`，返回分位摘要与句柄 | 全局强制 `torch.no_grad()` |
| `run_python` | **0 预算** | 受限本地 Python/PyTorch 终端，供 LLM 自由编写分簇、SVD、碰撞检测与矩阵求解脚本 | AST 静态拦截 `backward`/`optim`/`os`/`open`，限时 30s，输出截断 3,000 字符 |
| `preview_hook` | 计前向预算 | 在不动权重的前提下，用中心化超限钳制 Hook 在 `val_judge` 上验证因果方向泛化性 | 仅推理期仿真，不落盘 |
| `apply_patch_and_judge` | 计前向预算 | 合并静态补丁 $\Delta W$ 并调用 `pg_judge.py` 验收；不达标自动回滚 | 必须通过全部四道安全门禁方可 `commit` |

---

## 6. 零梯度软零空间静态手术与 PG 裁判

### 6.1 核心算子（`core/nullspace_ops.py`，全程 `float64` 闭式求解，耗时 $< 30\text{ ms}$）
* **未中心化子查询级软零空间 $P_\lambda$**：收集全量 Golden **中间子查询**在目标层的输入激活 $K_0 \in \mathbb{R}^{d_{\text{in}} \times N_{\text{sub}}}$（**严禁减均值**，从而自动把正常均值方向编入最大特征值，保证 $P_\lambda \bar{k}_0 \approx 0$，杜绝正常查询偏置漂移）：
  $$C_0 = \frac{1}{N_{\text{sub}}} K_0 K_0^T, \qquad P_\lambda = \lambda (C_0 + \lambda I)^{-1}$$
* **手术刀 1（无标签异常方向切除）**：压制对数外推尖峰与局部虚假捷径：
  $$\Delta W_{\text{ablate}} = -\alpha \left(U_r U_r^T W\right) P_\lambda$$
* **手术刀 2（无梯度软零空间闭式键值注入，AlphaEdit 变体）**：用于少样本同库零回退热补丁：
  $$\Delta W_{\text{kv}} = R K_1^T P_\lambda \left(P_\lambda K_1 K_1^T P_\lambda + \mu I\right)^{-1} P_\lambda$$
  * **中间层免梯度目标残差 $R$ 反推**：若动刀层是 `Final MLP` 输出层，直接解析得 $R = z^* - \hat{z}$；若为中间宽层，沿 SVD 主方向 $u_k$ 以自适应步长 $\epsilon_l = 10^{-2}\cdot\text{RMS}(H_l)$ 打包 1 次前向批次跑双向中心差分，并利用二阶曲率比：
    $$\rho_{i,k} = \frac{|f_{\text{tail}}(h_i + \epsilon_l u_k) + f_{\text{tail}}(h_i - \epsilon_l u_k) - 2 f_{\text{tail}}(h_i)|}{|f_{\text{tail}}(h_i + \epsilon_l u_k) - f_{\text{tail}}(h_i - \epsilon_l u_k)| + 10^{-6}}$$
    自动屏蔽跨越非线性拐点（$\rho_{i,k} > 0.25$）的噪点样本，按最小范数稳健还原 $R$。

### 6.2 秒级 PG 13.1 `EXPLAIN` 统一裁判（`core/pg_judge.py`）
复用 `StCarmen/PRICE` 的 PilotScope / PG 注入接口，**全程不真执行 SQL**（600 条 SQL 耗时 2~5 秒），严格执行四道安全门禁：
1. **数值完整**：全量预测 `0 NaN`、`0 Inf`、`0 负基数`，且落入 $[0, \log(\prod |T_i|)]$。
2. **盲测提分**：汇报 `val_judge`（及终审 `frozen_test`）的根查询与子查询 P50/P90/P95/P99/Max Q-error，以及执行计划成本比：
   $$\text{P-ERROR}(Q) = \frac{\text{Cost}_{\text{PG}}(P^{\text{est}}, C^{\text{true}})}{\text{Cost}_{\text{PG}}(P^{\text{true}}, C^{\text{true}})}$$
3. **Golden 零回退红线**：Golden P50 退化 $\le 1.0\%$，且 **Plan Regression Rate**（真实成本恶化 $> 5\%$ 的 Golden SQL 占比）**$< 1.0\%$**（严格目标 $< 0.5\%$）。
4. **补丁紧凑度**：低秩格式体积 $< 500\text{ KB}$，线上推理延迟增量 $= 0.0\text{ ms}$。

---

## 7. 四组对照基线与 7 天三关落地排期

在终极冻结盲测集（`frozen_test`）上同场对比 **4 组基线**：
1. **原版 PRICE**（预训练只读基线）；
2. **传统 `AdamW` / `LoRA` 微调**（用同一 `support` 集微调，暴露梯度更新导致的 Golden 计划回退）；
3. **无软零空间裸切手术（$P_\lambda = I$）**（消融验证未中心化子查询 $P_\lambda$ 的保护价值）；
4. **无 LLM 的固定参数 WSP 盲扫脚本**（固定层、固定 $r=4, \lambda=\Lambda_{25\%}$ 且无自主分簇与拒诊，验证 LLM 白盒探索的不可替代性）。

### 7 天日级推进表

| 周期 | 关卡 | 当日具体代码与实验交付物 | 关键 Go/No-Go 检查点 |
| :--- | :--- | :--- | :--- |
| **Day 1** | 第一关：摸底 | 完成 `adapters/base.py`、`price_adapter.py`、`subquery_data.py` 与 `pg_judge.py`；导出三段隔离切片与正/负对照簇。 | `pg_judge.py` 连本地 PG 13.1 在 5 秒内吐出 600 条 SQL 的子查询 `P-error` 与计划哈希。 |
| **Day 2** | 第一关：验刀 | 完成 `honest_boundary.py`、`nullspace_ops.py` 与 `gate1_manual_verify.py`（不接 LLM）；手跑阳性/阴性簇体检与单层手术 vs. AdamW。 | **核心拍板**：阴性簇触发拒诊；阳性簇静态手术压低 P99 且 Golden 计划回退率远低于 AdamW（$< 1\%$）。 |
| **Day 3~4** | 第二关：沙盒 | 完成 `agent/sandbox.py`（4 原语 + `STORE` + AST 禁梯度）与 `agent/doctor.py`（接云端 API + JSONL 轨迹落盘）。 | 单元测试通过：非法 `.backward()` 代码被 AST 拦截，门禁失败自动 `rollback`。 |
| **Day 5** | 第二关：闭环 | 分别用阳性负载和阴性负载跑通云端 LLM 自主闭环（20~30 步预算），检查自写分析脚本与拒诊报告质量。 | 阳性负载自主产出达标静态补丁；阴性负载在前 8 步内触发诚实拒诊并报准冲突表列。 |
| **Day 6** | 第三关：终评 | 解封 `frozen_test`，跑齐 4 组基线对照表 + $\lambda$ 帕累托曲线，整理完整可视化图表与 LLM 诊断 Case Study。 | 在盲测 P99 降幅、Golden 零回退与拒诊准确率三项指标上全面胜出。 |
| **Day 7** | 第三关：扩模型预演 | 参照 `price_adapter.py` 为第二个神经基数模型（如 **MSCN**）编写 ~100 行适配器，检验主框架 0 改动复用能力。 | 确认 `core/` 与 `agent/` 零修改即可运行第二个神经模型，正式完成立项与导师汇报材料。 |
# 方法设计：SI-PA-OUP-Tri——尺度不变两阶段最优边门控受控吸收游走检索

**当前主方法定稿（`si_pa_oup_tri_graph` / `SI-PA-OUP-Tri`）：标准前置表征与去偏基座（四维旧状态探针 + Hara 2015 旧库单侧全局中心化 + 原始余弦 Top-$k$ 超额图）→ 全局活跃平均出度标准化（SI）与无惩罚先验平滑 → 局部 3 分类 NLI 观测（Top-30，单次 FP32 softmax 复用 `(P_ent, P_neu, P_con)`）与度无关后验吸收（PA）→ 冻结尾部的非线性最优边门控受控吸收游走（OUP-Tri，精确 $O(M^2)$ 降序贪心求解）。**

- **代码实现入口**：
  - [memory_retrieval/bipolar_graph.py](../memory_retrieval/bipolar_graph.py)：`ANCHORED_FOUR_DIM_PROMPT`、`build_state_contrast_graph`、`scale_directed_graph`、`solve_obstacle_uphill_parw` 与 `compute_si_pa_oup_scores`（主方法标识 `SI_PA_OUP_TRI_METHOD = "si_pa_oup_tri_graph"`；仅用 `P_con` 的对照消融标识 `SI_PA_OUP_CON_METHOD = "si_pa_oup_con_graph"`）；
  - [memory_retrieval/nli.py](../memory_retrieval/nli.py)：`resolve_entailment_index`、`resolve_tri_label_indices` 与 `LocalNLIScorer.score_tri_probs`（默认冻结开源 3 分类 NLI 模型 `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`，`auto` 后端在 GPU 上默认走 `pytorch_cuda_fp32`，无 GPU 时默认走 `onnx_fp32` 并支持回退 `pytorch_fp32`，不启用 INT8 量化；原 `score()` 接口保持向后兼容）；
  - [memory_retrieval/experiment.py](../memory_retrieval/experiment.py)：`MAIN_METHOD` 锁定为 `SI_PA_OUP_TRI_METHOD`；历史对照版本 `si_pa_ud_graph`、`nli_absorbing_graph` 与 `state_contrast_graph` 均完整保留供复现（历史文档见 [si_pa_ud_graph_method.zh.md](si_pa_ud_graph_method.zh.md)、[nli_absorbing_graph_method.zh.md](nli_absorbing_graph_method.zh.md) 与 [state_contrast_mean_probes_method.zh.md](state_contrast_mean_probes_method.zh.md)）。
- **锁定参数（零新增自由参数、零额外模型或 NLI 前向计算）**：有向非自身近邻上限 $k=5$，强关联阈值系数 $\sigma_{\text{edge}}=2.0$，活跃节点平均出度全局缩放 $\bar{D}_+$（退化保护阈值 $\varepsilon = 10^{-6}$），无量纲图权重 $\alpha=1.0$（Stage 1 与 Stage 2 共享），局部核验预算 $M=30$，尾部保守吸收率 $d_{\text{tail}}=1.0$，吸收惩罚系数 $\beta=0.5$。
- **开销与评测边界**：零训练、零微调，不使用新记忆原句双塔向量对比分；单次写入仅产生 1 次大模型调用（生成 4 条探针）与至多 $M=30$ 对局部 3 分类 NLI 前向推理（$O(M)$ 常数开销，复用同一次 softmax 的 `P_ent` 与 `P_con`，不随旧库规模 $N$ 增长）。本方法仅输出写入前待核查排序，不替代下游冲突裁决或自动删改记忆；检索全程不读取金标、来源标签或场景类别。场景级旧库默认使用稠密 `np.linalg.solve` 完成 Stage 1，十万级大库上 Stage 1 使用数学等价的稀疏 Jacobi 迭代，Stage 2 均仅需 $O(M^2)$（$M=30$ 时约 900 次标量运算，无需矩阵求逆）精确求解。

---

## 一、研究定位、三重结构错配与核心方法创新

### 1.1 任务定义与诚实组件定位（前置基座 vs 核心创新）

写时冲突与状态失效检索任务定义为：给定新到达的记忆正文 $q_{\text{text}}$ 与写入前旧记忆库（共 $N$ 条旧记忆），在不逐条调用大模型阅读旧记忆的前提下，将与新记忆直接矛盾或因新事实而失效的旧记忆排到待核查列表前列，同时压低同话题相容干扰项与无关背景记忆（完整定义见 [research_problem_and_objectives.md](research_problem_and_objectives.md)）。

为严格区分“已有标准技术的任务复用”与“本文的核心方法论贡献”，我们将整套流水线划分为两层：

1. **标准前置表征与去偏基座（明确不宣称为核心数学创新）**：
   - **四维旧状态探针（查询表征转换）**：受假设文档检索 HyDE（Gao et al., ACL 2023）启发，针对冻结双塔编码器对否定词不敏感的实证缺陷（Weller et al., EACL 2024），用 1 次 LLM 请求生成 4 条不含显式否定词的肯定旧状态陈述，将“寻找失效旧状态”转化为双塔擅长的正向语义匹配。
   - **旧库单侧全局中心化（标准枢纽去偏）**：直接复用高维内积检索中的全局中心化去偏（Suzuki et al., EMNLP 2013；Hara et al., AAAI 2015 式 3–4），计算 $s_i = (v_i - \mu)^\top(\bar{p} - \mu)$ 并平移为非负初分 $u_i \ge 0$。**彻底弃用早期方案中缺乏理论支撑的双中心化设计**。我们在 STALE V2 全量 400 场景与 MS MARCO 100 上的几何诊断表明：局部中心化（`local_k`、`local_top30`）在状态分裂话题簇中会严重破坏排序（STALE V2 `NDCG@10` 分别暴跌至 `0.3961` / `0.7194`），去主成分 `whiten_top1` 跨库不稳定（STALE V2 暴跌至 `0.7829`），协方差精确去相关 `ols_cov` 低于标准全局中心化，无参数正交投影 `orth_mu` 虽在两库微幅一致正向（`+0.0015 / +0.0017`）但均未达统计显著；全局中心化的净收益本质取决于角色背景中心度关系（$\bar{S}_{\text{gold}} < \bar{S}_{\text{bg}}$）。因此旧库单侧中心化严格定位为标准前置去偏步骤，不包装为核心方法创新。
   - **原始余弦 Top-$k$ 超额截断图**：在未中心化原单位向量上构造有向稀疏强关联图 $E_{ij} = \max(0, S_{ij}-\tau)$，作为离线拓扑底座。

2. **核心算法与数学机制创新（`SI-PA-OUP-Tri`）**：
   针对写时冲突检索对经典图半监督吸收随机游走（Adsorption: Baluja et al., WWW 2008；Talukdar & Crammer, ECML PKDD 2009；PARW: Wu et al., NeurIPS 2012）造成的**三重结构性假设违背**，本文提出**尺度不变两阶段最优边门控受控吸收游走**（Scale-Invariant Prior-Absorption Optimal-Uphill-Policy PARW），将经典**被动静态线性 PARW** 升级为**非线性单调受控吸收游走（MDP Bellman 最优不动点）**。

### 1.2 与经典 PARW / Adsorption 理论的三重结构错配

1. **同质图假设被“写时状态分裂（Write-Induced State-Splitting）”破坏**：
   经典 PARW / Adsorption 假定离线静态相似图 $E$ 满足标签同质性（$E_{ij}>0$ 意味着节点 $i,j$ 共享目标状态），因此沿静态边双向平滑能去噪提准。但在写时冲突检索中，离线图 $E$ 仅编码**写入前的话题相似性**；新记忆 $q_{\text{text}}$ 到达后，会把同一个高余弦话题簇分裂成三类对立角色——**显式确认冲突 $c$**（$P_{\text{con}}\approx 1$）、**NLI 漏判隐式冲突 $m$**（$P_{\text{con}}\approx 0$ 但逻辑失效）与**同话题相容干扰 $k$**（$P_{\text{con}}\approx 0$ 且逻辑相容）。跨状态强边 $c \leftrightarrow k$ 上执行静态 PARW 必然同时造成两类结构性失败：① 相容项的惩罚 $\beta d_k$ 经 $c \to k$ 反向回拉确认冲突 $c$（STALE V2 上 `84.92%`、MS MARCO 上 `100.00%` 的高置信金标低于图后重排）；② 静态耦合消去分母交叉项 $\beta\lambda d_k D_k$，反而为高出度相容干扰减罚。
2. **固定尺度假设被跨库密度跃迁破坏**：
   经典 PARW 使用固定带量纲系数 $\lambda$，使 $\lambda D_i$ 与判别惩罚 $\beta d_i$ 在分母 $1 + \beta d_i + \lambda D_i$ 中直接竞争。当语料库局部聚簇密度跃迁（如 STALE V2 活跃节点平均原始出度为 `0.3292`（约 `0.33`），而 MS MARCO 100 高达 `2.0640`（约 `2.06`），跃迁约 `6.27` 倍）时，固定 $\lambda$ 会使强连通状态分裂簇内任意异态节点分差以 $O(1/(\lambda\gamma))$ 坍缩（定理 1(iii)），导致有向图在 MS MARCO 上整体转为负收益。
3. **全局/被动观测假设被预算化自适应局部观测（$M \ll N$）破坏**：
   词级交叉编码 NLI 依赖新记忆正文，无法离线预计算，且在线仅能负担常数预算 $|\mathcal{C}_M| = M \ll N$（$M=30$ vs $N \sim 10^5$）。这迫使检索遵循严格的**两阶段因果结构**：先用全库无惩罚先验图将低字面重合的隐式冲突拉入 $\mathcal{C}_M$，再对 $\mathcal{C}_M$ 做局部 NLI 观测与逐点吸收，最后在 $\mathcal{C}_M$ 上执行冻结尾部的受控传播——既避免重置回原始初分 $u$ 引发的多跳隐式链断链与尾部悬崖，也杜绝未观测尾部反向借分越界（定理 2(b)）。

### 1.3 从线性 `SI-PA-UD` 到非线性受控游走 `SI-PA-OUP-Tri` 的机理跃升

早期两阶段尝试 `SI-PA-UD`（线性证据上行 DAG：$\tilde{\hat{E}}^{\text{up}}_{ij}=\max(0, d_i - d_j)\hat{E}_{ij}$）虽消除了静态 PARW 的主要副作用，但理论核查暴露出三个真实数学缺陷（定理 3）：
1. **违背矛盾单调性（Contradiction-Monotonicity Paradox）**：因边权 $\max(0, d_i - d_j)\hat{E}_{ij}$ 随 $d_i = 1 - P_{\text{con}, i}$ 严格递增，降低某节点的矛盾概率 $P_{\text{con}, i}$ 反而放大其向高分冲突借分的通道；当 $\alpha \hat{E}_{ic}(f_c - f_0) > \beta f_0$ 时，$\partial f^{\text{UD}}_i / \partial P_{\text{con}, i} < 0$ 在 $(0,1]$ 上恒成立（STALE V2 真实数据上实测检出 `18/12,000` 例单调性违背）。
2. **部分置信冲突仍受向下回拉**：按 $d_i > d_j$ 定向未检查 $f_{\text{post}, j} > f_{\text{post}, i}$，导致部分置信金标连向更高 $P_{\text{con}}$ 但更低 $f_{\text{post}}$ 的邻居时被拉低（STALE V2 实测 `25/1,202` 条高置信金标、`147/12,000` 条全候选掉分）。
3. **蕴含类相容干扰借分盲区**：仅使用 $d_i = 1 - P_{\text{con}, i}$ 将 `entailment`（逻辑相容/蕴含）与 `neutral`（NLI 漏判隐式冲突）混为一谈，使同源改写等高蕴含相容项获得最大上行借分系数 $d_k - d_c \approx 1$（MS MARCO 上同源改写均值被抬升 `1.1609×`）。

`SI-PA-OUP-Tri` 在**零新增自由参数、零新模型、零额外 NLI 前向计算**下，将 Stage 2 升级为 $\mathcal{C}_M$ 上的**非线性单调障碍算子**（等价于二值边门控受控吸收游走的 MDP Bellman 最优不动点，定理 4）：
$$f_i - \alpha \sum_{j \in \mathcal{C}_M} w^{\text{Tri}}_{ij}\max(0, f_j - f_i) = f_{\text{post}, i}, \qquad w^{\text{Tri}}_{ij} = (1 - P_{\text{ent}, i})\,P_{\text{con}, j}\,\hat{E}_{ij}, \qquad i \in \mathcal{C}_M,$$
同时显式冻结尾部 $f_t = f_{\text{post}, t}$（$t \notin \mathcal{C}_M$）。它以 $O(M^2)$ 降序贪心算法精确求解，同时实现：**普遍非线性不可约化为任何线性 PARW**、**全节点 0% 向下回拉**、**全局矛盾增调与蕴含抑调双单调性**、**打破高蕴含相容干扰的 $\hat{E}_{kc} \ge \hat{E}_{mc}$ 失效边界**、**1-Lipschitz 非扩张稳健性**与**无条件零尾部悬崖**。

---

## 二、统一符号表

| 符号 | 名称 | 定义与计算口径 |
|---|---|---|
| $V,\ N$ | 旧记忆库集合与总数 | $V = \{1, \dots, N\}$，写入新记忆前当前旧库的记录条数 |
| $v_i$ | 旧记忆单位向量 | 第 $i$ 条旧记忆经冻结 `BAAI/bge-base-en-v1.5` 编码并 L2 单位化（`float64`） |
| $q_{\text{text}},\ m_{i,\text{text}}$ | 新/旧记忆正文 | 原始自然语言文本，供局部 3 分类 NLI 使用 |
| $p_1,\dots,p_4,\ \bar{p}$ | 四维旧状态探针与均值 | 1 次 LLM 生成 4 条肯定旧状态陈述，经冻结 BGE 单位化；$\bar{p}=\frac{1}{4}\sum_{m=1}^4 p_m$（不重新单位化） |
| $\mu,\ \bar{S}_i$ | 旧库均值与全局亲和度 | $\mu = \frac{1}{N}\sum_{i=1}^N v_i$；$\bar{S}_i = v_i^\top \mu$ |
| $s_i,\ u_i$ | 校准分与非负初始冲突分 | $s_i = (v_i-\mu)^\top(\bar{p}-\mu)$；$u_i = s_i - \min_{1\le\ell\le N} s_\ell \ge 0$ |
| $S_{ij},\ \tau$ | 原始余弦与强关联阈值 | $S_{ij}=v_i^\top v_j$；$\tau = \operatorname{mean}_{i\ne j}(S_{ij}) + 2.0\operatorname{std}_{i\ne j}(S_{ij})$（总体标准差） |
| $E,\ D_i,\ L_{\text{dir}}$ | 原始有向超额图与拉普拉斯 | 非自身 Top-$k=5$ 内 $E_{ij}=\max(0, S_{ij}-\tau)$（$E_{ii}=0$）；$D_i=\sum_j E_{ij}$；$L_{\text{dir}}=\operatorname{diag}(D)-E$ |
| $V_+,\ \bar{D}_+$ | 活跃节点集与平均出度 | $V_+=\{i\in V:D_i>0\}$；$\bar{D}_+=\frac{1}{|V_+|}\sum_{i\in V_+} D_i$（$V_+=\emptyset$ 或 $\bar{D}_+\le \varepsilon=10^{-6}$ 时回退 `1.0`） |
| $\hat{E},\ \hat{D}_i,\ \hat{L}_{\text{dir}}$ | 全局缩放图与拉普拉斯 | $\hat{E}=E/\bar{D}_+$，$\hat{D}_i=\sum_j \hat{E}_{ij}$，$\hat{L}_{\text{dir}}=\operatorname{diag}(\hat{D})-\hat{E}$ |
| $f^{(0)}_i,\ \mathcal{C}_M$ | Stage 1 先验分与候选集 | $(I + \alpha \hat{L}_{\text{dir}}) f^{(0)} = u$（$\alpha=1.0$）；$\mathcal{C}_M=\operatorname{Top-}M(f^{(0)})$（$M=30$，同分按 `memory_id` 升序） |
| $P_i$ | 局部 3 分类 NLI 概率 | $i\in\mathcal{C}_M$ 上 $P_i=(P_{\text{ent},i}, P_{\text{neu},i}, P_{\text{con},i}) \in \Delta^2$（同一次 FP32 softmax 输出） |
| $d_i,\ d_{\text{tail}}$ | 非矛盾吸收率 | $i\in\mathcal{C}_M$ 时 $d_i=1-P_{\text{con},i}\in[0,1]$；$t\notin\mathcal{C}_M$ 时 $d_t=d_{\text{tail}}=1.0$（理论界要求 $d_{\text{tail}}\ge 1$） |
| $b_i,\ f_{\text{post}, i}$ | 无图基准分与后验先验分 | $b_i = \frac{u_i}{1+\beta d_i}$；$f_{\text{post}, i} = \frac{f^{(0)}_i}{1+\beta d_i}$（$\beta=0.5$） |
| $W^{\text{Tri}},\ W^{\text{Con}}$ | Stage 2 证据门控边权（限 $\mathcal{C}_M$） | $w^{\text{Tri}}_{ij}=(1-P_{\text{ent},i})P_{\text{con},j}\hat{E}_{ij}$（主方法）；$w^{\text{Con}}_{ij}=P_{\text{con},j}\hat{E}_{ij}$（仅 `P_con` 消融）；对角为 0 |
| $\mathcal{F}_W,\ f^*_i$ | 非线性障碍算子与最终分 | $\mathcal{F}_W(f)_i := f_i - \alpha\sum_{j\in\mathcal{C}_M} w_{ij}\max(0, f_j-f_i) = f_{\text{post}, i}$（$i\in\mathcal{C}_M$）；$t\notin\mathcal{C}_M$ 冻结 $f^*_t=f_{\text{post},t}$ |
| $f^{\text{PARW}},\ f^{\text{UD}}$ | 静态 PARW 与线性 DAG 对照分 | 静态 PARW：$(I+\lambda L_{\text{dir}}+\beta\operatorname{diag}(d))f^{\text{PARW}}=u$；`SI-PA-UD`：$(I+\alpha\tilde{\hat{L}}^{\text{up}}_{\text{dir}})f^{\text{UD}}_{\mathcal{C}_M}=f_{\text{post},\mathcal{C}_M}$ |

---

## 三、完整执行流程与精确 $O(M^2)$ 求解算法

```mermaid
flowchart TD
    subgraph Offline["离线准备（标准前置基座 + 全局度标准化）"]
        O1["冻结 BGE 编码并单位化旧记忆 -> v_1..v_N"]
        O2["计算旧库均值向量 mu"]
        O3["原始余弦 Top-5 超额截断 -> E_ij = max(0, S_ij - tau)"]
        O4["全局活跃平均出度缩放 -> E_hat = E / D_bar_pos (退化回退 1.0)"]
        O1 --> O2
        O1 --> O3 --> O4
    end

    subgraph Online["在线检索（新记忆 q_text 到达）"]
        Q["新记忆正文 q_text"]
        S1["步骤 1（前置表征）：1 次 LLM 生成 4 条肯定旧状态探针 -> BGE 编码均值 p_bar"]
        S2["步骤 2（前置去偏）：Hara 2015 单侧中心化 s_i = (v_i - mu)^T(p_bar - mu) -> u_i >= 0"]
        S3["步骤 3（Stage 1）：解 (I + alpha * L_hat_dir) f^(0) = u -> 稳定选 Top-30 候选 C_M"]
        S4["步骤 4（局部 3 分类 NLI + PA）：仅对 C_M 单次 FP32 前向取 (P_ent, P_neu, P_con) -> f_post = f^(0) / (1 + beta * d)"]
        S5["步骤 5（Stage 2 OUP-Tri）：冻结尾部 i not in C_M；在 C_M 上以 w_ij = (1 - P_ent_i) * P_con_j * E_hat_ij 跑 O(M^2) 降序贪心求 Bellman 最优解 f*"]
        Q --> S1 --> S2 --> S3 --> S4 --> S5
        Q -->|"原文直传"| S4
    end

    O2 --> S2
    O4 --> S3
    O4 --> S5
```

### 离线准备与在线步骤 1–4

1. **离线构图与全局度标准化（`build_state_contrast_graph` + `scale_directed_graph`）**：
   冻结 `BAAI/bge-base-en-v1.5`（CLS 池化、L2 单位化、转 `float64`）编码旧库并算 $\mu$；在未中心化原单位向量上算 $\tau = \operatorname{mean}_{i\ne j}(S_{ij}) + 2.0\operatorname{std}_{i\ne j}(S_{ij})$，每节点按降序（同分按 `memory_id` 升序）取至多 $k=5$ 个非自身邻居保留 $E_{ij}=\max(0, S_{ij}-\tau)$；对活跃节点 $V_+=\{i:D_i>0\}$ 求 $\bar{D}_+$（若 $V_+=\emptyset$ 或 $\bar{D}_+\le 10^{-6}$ 则回退 `1.0`），令 $\hat{E}=E/\bar{D}_+$。
2. **四维旧状态探针与单侧旧库中心化**：
   用 `ANCHORED_FOUR_DIM_PROMPT` 发起 1 次 LLM 调用生成 4 条不含显式否定词的旧状态肯定句，编码单位化后取算术平均 $\bar{p}=\frac{1}{4}\sum_{m=1}^4 p_m$（不重新单位化）；计算 $s_i=(v_i-\mu)^\top(\bar{p}-\mu)$ 及非负初分 $u_i=s_i-\min_\ell s_\ell \ge 0$。
3. **Stage 1 全库先验平滑与 Top-$M$ 自适应观测**：
   以 $\alpha=1.0$ 求解 $(I+\alpha\hat{L}_{\text{dir}})f^{(0)}=u$（场景级用 `np.linalg.solve`，十万级大库用数学等价的稀疏 Jacobi 迭代），按 $f^{(0)}_i$ 降序（同分按 `memory_id` 升序）选出至多 $M=30$ 条候选 $\mathcal{C}_M$。仅对 $\mathcal{C}_M$ 中的文本对 $(q_{\text{text}}, m_{i,\text{text}})$ 调用一次冻结 3 分类 NLI 模型 `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`，从模型配置 `id2label` 动态解析 `(entailment, neutral, contradiction)` 索引，读取完整三类概率 $(P_{\text{ent},i}, P_{\text{neu},i}, P_{\text{con},i})\in\Delta^2$，计算：
   $$d_i = \begin{cases} 1 - P_{\text{con}, i}, & i \in \mathcal{C}_M, \\ d_{\text{tail}} = 1.0, & i \notin \mathcal{C}_M, \end{cases}
   \qquad f_{\text{post}, i} = \frac{f^{(0)}_i}{1 + \beta d_i} \quad (\beta = 0.5).$$

### 在线步骤 5（Stage 2）：精确 $O(M^2)$ 降序贪心求解最优边门控受控吸收游走

1. **显式冻结尾部**：对一切 $t \notin \mathcal{C}_M$，置 $f^*_t = f_{\text{post}, t}$。
2. **构造 $\mathcal{C}_M \times \mathcal{C}_M$ 证据门控边权**（对角线为 0）：
   - 主方法 **`SI-PA-OUP-Tri`**：$w^{\text{Tri}}_{ij} = (1 - P_{\text{ent}, i})\,P_{\text{con}, j}\,\hat{E}_{ij}$；
   - 仅 `P_con` 对照消融 **`SI-PA-OUP-Con`**：$w^{\text{Con}}_{ij} = P_{\text{con}, j}\,\hat{E}_{ij}$。
3. **精确 $O(M^2)$ 降序贪心算法（`solve_obstacle_uphill_parw`）**：
   - 输入：$b = f_{\text{post}, \mathcal{C}_M} \in \mathbb{R}_{\ge 0}^{|\mathcal{C}_M|}$，非负零对角矩阵 $W \in \mathbb{R}_{\ge 0}^{|\mathcal{C}_M|\times|\mathcal{C}_M|}$，$\alpha = 1.0$。
   - 初始化已确定集合 $U_0 = \emptyset$。
   - 对 $t = 0, 1, \dots, |\mathcal{C}_M|-1$：
     1. 对所有未确定节点 $r \in \mathcal{C}_M \setminus U_t$，计算试探值：
        $$\hat{f}_r^{(t)} = \frac{b_r + \alpha \sum_{j \in U_t} w_{rj} f^*_j}{1 + \alpha \sum_{j \in U_t} w_{rj}}.$$
     2. 选取 $i_{t+1} \in \arg\max_{r \in \mathcal{C}_M \setminus U_t} \hat{f}_r^{(t)}$（确定性打破平局；由定理 4(i.2) 唯一性，最终解 $f^*$ 与平局打破顺序严格无关），置 $f^*_{i_{t+1}} = \hat{f}_{i_{t+1}}^{(t)}$，$U_{t+1} = U_t \cup \{i_{t+1}\}$。
   - 输出：按全局最终得分 $f^*_i$ 降序（同分按 `memory_id` 升序）返回候选列表。该算法无需任何矩阵分解或迭代调参，每步可用增量分子/分母维护做到 $O(M^2)$，在 $M=30$ 时仅约 900 次浮点乘加（实测双库主方法求解残差 $\le 2.78 \times 10^{-16}$，STALE V2 正式归档 Stage-2 均耗 `0.241 ms`）。

---

## 四、形式化定理与完整证明体系

以下五条定理与两条推论严格标明全部假设、前提条件与反例边界，并在第六节与 STALE V2 全量 400 场景和 MS MARCO 100 的逐节点诊断结果逐项闭环核验。

### 定理 1（状态分裂图上静态 PARW 的回拉–减罚分解与 $O(1/(\lambda\gamma))$ 密度分离坍缩）

**假设**：设 $E \in \mathbb{R}_{\ge 0}^{N\times N}$（$E_{ii}=0$），$u \in \mathbb{R}_{\ge 0}^N$，$d \in [0, d_{\max}]^N$（$d_{\max} \ge 1$），$\lambda > 0$，$\beta > 0$。记 $A_1^\lambda = I + \lambda L_{\text{dir}}$，$A_{\text{PARW}} = A_1^\lambda + \beta\operatorname{diag}(d)$，$f^{(0,\lambda)} = (A_1^\lambda)^{-1} u$，$f^{\text{post},\lambda}_i = \frac{f^{(0,\lambda)}_i}{1+\beta d_i}$，$f^{\text{PARW}} = A_{\text{PARW}}^{-1} u$。

**(i) 精确回拉–减罚恒等式**：
$f^{(0,\lambda)} - f^{\text{PARW}} = \beta A_{\text{PARW}}^{-1} \operatorname{diag}(d) f^{(0,\lambda)} \ge 0$，且 $(A_{\text{PARW}}^{-1})_{ij} > 0$ 当且仅当 $E$ 中存在从 $i$ 到 $j$ 的有向路径（$i=j$ 计 0 步路径）。对一切节点 $i \in V$ 精确成立：
$$f^{\text{PARW}}_i - f^{\text{post},\lambda}_i = \frac{\beta\lambda d_i D_i\,f^{\text{post},\lambda}_i \;-\; \lambda \sum_{j=1}^N E_{ij}\big(f^{(0,\lambda)}_j - f^{\text{PARW}}_j\big)}{1 + \beta d_i + \lambda D_i}. \tag{1.1}$$

**(ii) 确认冲突严格反向回拉与高出度相容干扰惩罚抵消**：
- **(a)** 若确认冲突 $c$ 满足 $d_c = 0$，且 $E$ 中存在从 $c$ 到某受罚节点 $j$（$d_j > 0,\ f^{(0,\lambda)}_j > 0$）的有向路径，则严格有 $f^{\text{PARW}}_c < f^{\text{post},\lambda}_c$。特别地，若存在一步跨状态边 $E_{ck} > 0$（$d_k > 0,\ f^{(0,\lambda)}_k > 0$），有显式下界：
  $$f^{\text{post},\lambda}_c - f^{\text{PARW}}_c \ge \frac{\beta\lambda E_{ck}\,d_k f^{(0,\lambda)}_k}{(1+\lambda D_c)(1+\beta d_k+\lambda D_k)} > 0. \tag{1.2}$$
- **(b)** 若 $k$ 满足 $d_k > 0,\ D_k > 0,\ f^{\text{post},\lambda}_k > 0$，则 $f^{\text{PARW}}_k > f^{\text{post},\lambda}_k \iff \beta d_k f^{\text{post},\lambda}_k > \frac{1}{D_k}\sum_{j=1}^N E_{kj}(f^{(0,\lambda)}_j - f^{\text{PARW}}_j)$。特别地，若 $k$ 的所有出邻居 $j$ 在 $E$ 中均不存在通向任何满足 $d_\ell f^{(0,\lambda)}_\ell > 0$ 的节点 $\ell$（含 $k$ 自身）的有向路径，则对全部出邻居有 $f^{(0,\lambda)}_j = f^{\text{PARW}}_j$，从而：
  $$\frac{f^{\text{PARW}}_k - f^{\text{post},\lambda}_k}{f^{(0,\lambda)}_k - f^{\text{post},\lambda}_k} = \frac{\lambda D_k}{1 + \beta d_k + \lambda D_k} \longrightarrow 1 \quad (\lambda D_k \to \infty), \qquad \text{等价于 } \frac{f^{\text{PARW}}_k}{f^{(0,\lambda)}_k} = \frac{1+\lambda D_k}{1+\beta d_k+\lambda D_k} \longrightarrow 1, \tag{1.2b}$$
  即 NLI 惩罚在 $\lambda D_k \to \infty$ 时被完全抵消。

**(iii) 闭强连通状态分裂簇的 $O(1/(\lambda\gamma))$ 分离坍缩**：
设 $E(\gamma) = \gamma E_0$（$\gamma > 0$），其中 $E_0$ 含闭强连通话题簇 $\mathcal{K} \subseteq V$（$|\mathcal{K}| \ge 2$，$E_0|_{\mathcal{K}}$ 不可约且对一切 $i \in \mathcal{K},\ j \notin \mathcal{K}$ 有 $E_{0,ij} = 0$；若簇非闭，下列结论适用于 $E_0$ 的每个闭汇强连通分量 sink SCC）。令 $L := L_0|_{\mathcal{K}}$，$\pi \in \mathbb{R}_{>0}^{|\mathcal{K}|}$ 为唯一满足 $\pi^\top L = 0,\ \pi^\top \mathbf{1} = 1$ 的左特征向量，$W := \{x \in \mathbb{R}^{|\mathcal{K}|} : \pi^\top x = 0\}$，$L^\# := (L|_W)^{-1} : W \to W$，$c^* := \frac{\sum_{j\in\mathcal{K}} \pi_j u_j}{1 + \beta \sum_{j\in\mathcal{K}} \pi_j d_j}$。则对一切 $\gamma > 0$ 与任意一对状态分裂节点 $c, k \in \mathcal{K}$：
$$\max\!\Big(\big|f^{\text{PARW}}_c(\gamma) - f^{\text{PARW}}_k(\gamma)\big|,\ \|f^{\text{PARW}}_{\mathcal{K}}(\gamma) - c^*\mathbf{1}\|_\infty\Big) \le \frac{2\|L^\#\|_{W,\infty}(1+\beta d_{\max})\|u\|_\infty}{\lambda\gamma}. \tag{1.3}$$
当 $|\mathcal{K}| = 2$（$\mathcal{K}=\{c,k\}$，$E_{0,ck}=w_{ck}>0,\ E_{0,kc}=w_{kc}>0,\ d_c=0,\ d_k>0$）时，精确闭式为：
$$f^{\text{PARW}}_c(\gamma) - f^{\text{PARW}}_k(\gamma) = \frac{(1+\beta d_k)u_c - u_k}{(1+\beta d_k) + \lambda\gamma\big[(1+\beta d_k)w_{ck} + w_{kc}\big]}. \tag{1.4}$$

**证明**：
- **(i)** 将 $A_{\text{PARW}}$ 分解为 $\Lambda(I - P)$，其中 $\Lambda = \operatorname{diag}(1+\beta d_i + \lambda D_i) > 0$，$P_{ij} = \frac{\lambda E_{ij}}{1+\beta d_i + \lambda D_i} \ge 0$。因 $P$ 每行和为 $\frac{\lambda D_i}{1+\beta d_i+\lambda D_i} < 1$，故 $\|P\|_\infty < 1$，$\rho(P) < 1$，Neumann 级数绝对收敛给出 $A_{\text{PARW}}^{-1} = \sum_{r=0}^\infty P^r \Lambda^{-1} \ge 0$；又 $\Lambda^{-1}$ 对角严格正且 $P_{ij}>0 \iff E_{ij}>0$，故 $(A_{\text{PARW}}^{-1})_{ij}>0 \iff E$ 中存在 $i \to j$ 有向路径。由 $A_{\text{PARW}}(f^{(0,\lambda)} - f^{\text{PARW}}) = (A_1^\lambda + \beta\operatorname{diag}(d))f^{(0,\lambda)} - u = \beta\operatorname{diag}(d)f^{(0,\lambda)}$ 左乘 $A_{\text{PARW}}^{-1}$ 得前半句。取 $A_{\text{PARW}}f^{\text{PARW}} = u = A_1^\lambda f^{(0,\lambda)}$ 第 $i$ 行，整理得 $(1+\beta d_i+\lambda D_i)f^{\text{PARW}}_i - (1+\lambda D_i)f^{(0,\lambda)}_i = -\lambda\sum_j E_{ij}(f^{(0,\lambda)}_j - f^{\text{PARW}}_j)$；两端同减 $(1+\beta d_i+\lambda D_i)f^{\text{post},\lambda}_i$，并用 $f^{(0,\lambda)}_i = (1+\beta d_i)f^{\text{post},\lambda}_i$ 化简系数 $(1+\lambda D_i)(1+\beta d_i) - (1+\beta d_i+\lambda D_i) = \beta\lambda d_i D_i$，即得 (1.1)。
- **(ii)** $d_c=0$ 时 $f^{\text{post},\lambda}_c = f^{(0,\lambda)}_c$，由 (i) 得 $f^{\text{post},\lambda}_c - f^{\text{PARW}}_c = \beta\sum_\ell (A_{\text{PARW}}^{-1})_{c\ell} d_\ell f^{(0,\lambda)}_\ell \ge \beta(A_{\text{PARW}}^{-1})_{cj} d_j f^{(0,\lambda)}_j > 0$；保留 Neumann 级数 $r=1$ 项 $(A_{\text{PARW}}^{-1})_{ck} \ge (P\Lambda^{-1})_{ck} = \frac{\lambda E_{ck}}{(1+\lambda D_c)(1+\beta d_k+\lambda D_k)}$ 得 (1.2)。(b) 由 (1.1) 分子符号立得；在无受罚路径条件下对 $k$ 的全部出邻居 $j$ 有 $f^{(0,\lambda)}_j - f^{\text{PARW}}_j = 0$，代入平衡式得 $f^{\text{PARW}}_k = \frac{u_k+\lambda\sum_j E_{kj}f^{(0,\lambda)}_j}{1+\beta d_k+\lambda D_k} = \frac{1+\lambda D_k}{1+\beta d_k+\lambda D_k}f^{(0,\lambda)}_k$，再除以 $f^{(0,\lambda)}_k - f^{\text{post},\lambda}_k = \frac{\beta d_k}{1+\beta d_k}f^{(0,\lambda)}_k$ 得 (1.2b)。
- **(iii)** 因 $\mathcal{K}$ 闭，$f^{\text{PARW}}_{\mathcal{K}}$ 满足 $(L + \varepsilon B) f(\varepsilon) = \varepsilon u_{\mathcal{K}}$，其中 $\varepsilon := (\lambda\gamma)^{-1} > 0$，$B := I + \beta\operatorname{diag}(d_{\mathcal{K}})$。因 $E_0|_{\mathcal{K}}$ 不可约且 $|\mathcal{K}| \ge 2$，对一切 $i\in\mathcal{K}$ 有 $D_{0,i} > 0$，行随机阵 $P_0 = D_0^{-1} E_0|_{\mathcal{K}}$ 不可约；Perron-Frobenius 定理给出唯一正则左特征向量 $\tilde{\pi} > 0$ 使 $\tilde{\pi}^\top(I - P_0) = 0$ 且特征值 1 为单重。置 $\pi_i = \frac{\tilde{\pi}_i/D_{0,i}}{\sum_\ell \tilde{\pi}_\ell/D_{0,\ell}} > 0$，则 $\pi^\top L = 0,\ \pi^\top\mathbf{1}=1$，$\ker(L)=\operatorname{span}(\mathbf{1})$，$\operatorname{Im}(L)=W$ 且 $W\cap\ker(L)=\{0\}$，故 $L|_W : W \to W$ 为线性双射，逆算子 $L^\#$ 在有限维空间上有界（$\|L^\#\|_{W,\infty} < \infty$ 且与 $\varepsilon$ 无关）。在 $i_{\max} \in \arg\max_{i\in\mathcal{K}} f_i(\varepsilon)$ 处 $(L f)_{i_{\max}} \ge 0$，故 $\varepsilon(1+\beta d_{i_{\max}}) f_{i_{\max}} \le \varepsilon u_{i_{\max}}$，得一致界 $0 \le f_i(\varepsilon) \le \|u\|_\infty$。分解 $f(\varepsilon) = \theta(\varepsilon)\mathbf{1} + r(\varepsilon)$（$\theta = \pi^\top f,\ r \in W$），代入得 $L r(\varepsilon) = \varepsilon(u_{\mathcal{K}} - B f(\varepsilon)) \in W$。因 $0 \le u_i \le \|u\|_\infty$ 且 $0 \le (B f)_i \le (1+\beta d_{\max})\|u\|_\infty$，有 $\|u_{\mathcal{K}} - B f(\varepsilon)\|_\infty \le (1+\beta d_{\max})\|u\|_\infty$，于是 $\|r(\varepsilon)\|_\infty \le \varepsilon \|L^\#\|_{W,\infty}(1+\beta d_{\max})\|u\|_\infty$。进而 $|f_c - f_k| = |r_c - r_k| \le 2\|r(\varepsilon)\|_\infty$；再由 $\pi^\top(u_{\mathcal{K}} - B f(\varepsilon)) = 0$ 得
  $$|\theta(\varepsilon) - c^*| = \frac{\left|\sum_{j\in\mathcal{K}}\pi_j(1+\beta d_j)r_j(\varepsilon)\right|}{\sum_{j\in\mathcal{K}}\pi_j(1+\beta d_j)} \le \|r(\varepsilon)\|_\infty,$$
  故 $\|f_{\mathcal{K}}(\varepsilon) - c^*\mathbf{1}\|_\infty \le |\theta(\varepsilon) - c^*| + \|r(\varepsilon)\|_\infty \le 2\|r(\varepsilon)\|_\infty$，合得 (1.3)。式 (1.4) 由 $2\times 2$ 克莱姆法则直接算出。$\square$

#### 推论 1（全局尺度标准化 SI 的结构必要性与 `mean(D_+)` / `median(D_+)` / `row_norm` 客观权衡）

1. **全局缩放的必要性**：在未缩放的 Stage 2 上行图（$E(\gamma) = \gamma E_0,\ \alpha > 0,\ w_{0,kc} > 0$）上，即使确认冲突 $c$ 满足 $f_c(\gamma) = f_{\text{post},c}(\gamma)$ 不被回拉，相容干扰 $f_k(\gamma) = f_c(\gamma) - \frac{f_c(\gamma) - f_{\text{post},k}(\gamma)}{1 + \alpha\gamma w_{0,kc}}$ 仍随 $\gamma \to \infty$ 导致分离度以 $O(1/(\alpha\gamma)) \to 0$ 坍缩。采用全局缩放 $\hat{E} = E/\bar{D}_+$ 后，只要 $V_+ \ne \emptyset$ 且 $\gamma > \varepsilon / \bar{D}_{0,+}$，恒有 $\hat{E}(\gamma E_0) \equiv \hat{E}(E_0)$；凡 $f_c(E_0) - f_k(E_0) > 0$，分离量对一切 $\gamma > \varepsilon/\bar{D}_{0,+}$ 严格保持 $\Omega(1)$ 不变。
2. **异常值敏感归一化（`max(D_i)`、`spectral ||E||_2`）的欠缩放缺陷**：虽然 $\max_i D_i$ 与 $\|E\|_2$ 也满足 1-齐次性 $s(\gamma E) = \gamma s(E)$，但它们被单个最密异常簇主导，会系统性压低普通节点的有效图权重（STALE V2 实测两者在 `OUP-Tri` 上显著低于 `mean(D_+)` `-0.0132` 与 `-0.0112`, `Holm p ≤ 3.37e-7`）。
3. **`mean(D_+)`、`median(D_+)` 与活跃行归一化 `row_norm` 的数学与实证双向权衡（诚实校准）**：
   - 任意 1-齐次全局标量（`mean(D_+)` 与 `median(D_+)`）同时保持：① $\gamma$-尺度不变性；② 孤立节点处 $D_i \to 0^+$ 的连续衰减；③ **全部跨行边权比 $\hat{E}_{mc}/\hat{E}_{kc} = E_{mc}/E_{kc}$ 不变**。由下文定理 4(iv.3)，当相容干扰属中立类（$P_{\text{ent},k} \approx 0$）时，跨行边权比 $\hat{E}_{mc} > \hat{E}_{kc}$ 是阻止其进入 Top-3 的唯一拓扑防线。在有界度 Top-$k$ 超额图（$D_i \in [0, k(1-\tau)]$，紧支集无无限重尾）上，`mean(D_+)` 还赋予 $\alpha=1$ 活跃节点 1:1 均值平衡与 $O(1)$ 流式增量更新，且与 `median(D_+)` 实证表现极为接近（STALE V2 `0.8279 vs 0.8284, Holm p = 0.0527`, `compat@3: 187 vs 190`）。
   - **活跃行归一化 `row_norm`（$P_{ij} = E_{ij}/D_i,\ i \in V_+$）的双向权衡**：因离线构图已做 $\tau = \mu_S + 2\sigma_S$ 强剪枝滤除了阈值下噪声边，低度活跃节点中存在较多仅勉强跨过阈值连向显式冲突的稀疏隐式冲突；`row_norm` 将其放大至满出度 $1.0$ 并将高密度局部簇封顶为 $1.0$，实证上在两库均提高了 `R@10` 与 `NDCG@10`（STALE V2 `86.93% / 0.8353`, `Holm p = 0.0527`；MS MARCO `95.67% / 0.9423`）。但正如上述不变量所预测，`row_norm` 破坏跨行边权比 $E_{mc}/E_{kc}$ 并放大弱连边的中立相容项，导致以中立相容为主的 STALE V2 上 **`compat@3` 恶化 +10 条（`187 → 197`）且 `R@3` 回落（`42.43% → 42.29%`）**（而 MS MARCO 同源改写属高蕴含类，已被 `OUP-Tri` 阻断，故 `s_par@3` 维持 `2`）。综合理论不变量完整度与降低前排核查负担的目标，主方法默认锁定 `mean(D_+)`，并在实验报告中完整并列汇报 `median(D_+)` 与 `row_norm`。

---

### 定理 2（单阶段静态正边 PARW 的不可能权衡与两阶段预算分裂的必要性）

**(a) 单阶段静态正边 PARW 的结构性不可能权衡**：
设 $W = \Phi(E) \in \mathbb{R}_{\ge 0}^{N\times N}$（$W_{ii}=0$）为任意写前静态（不依赖 $q$ 与 $d$）构权规则，求解 $(I + L_W + \beta\operatorname{diag}(d)) f^W = u$（$\beta > 0$）。对状态分裂节点 $\{c, m, k\} \subseteq V$ 满足 $d_c = 0,\ d_m = d_k = 1,\ u_c > u_m > 0,\ u_k > 0$：
1. 若 $\Phi$ 满足**支撑保持**（$E_{ij} > 0 \implies W_{ij} > 0$）且存在写前跨状态边 $E_{ck} > 0$，则必然 $f^W_c < f^{\text{post},W}_c$（确认冲突必遭回拉）；
2. 即使不要求支撑保持，若 $\Phi$ 满足**置换等变性** $\Phi(P E P^\top) = P \Phi(E) P^\top$，在**孤立对称 3-团**（$\{c, m, k\}$ 与 $V \setminus \{c, m, k\}$ 无连边，或 $V = \{c, m, k\}$，且对不同 $i, j \in \{c, m, k\}$ 有 $E_{ij} = w_0 > 0$）上，$\Phi$ 不可能同时满足：① 确认冲突零 NLI 回拉（$f^W_c \ge f^{\text{post},W}_c$）；② 隐式冲突严格抬升（$f^W_m > b_m = \frac{u_m}{1+\beta}$）；
3. 对图后重排 $f^{\text{post},W}_i = \frac{f^{(0,W)}_i}{1+\beta d_i}$，当 $f^{(0,W)}_m \le f^{(0,W)}_k$ 且 $d_m \ge d_k$ 时必有 $f^{\text{post},W}_m \le f^{\text{post},W}_k$，不可能翻转排名。

**(b) 预算化局部观测（$1 \le M < N$）下两阶段分裂（从 $f_{\text{post}}$ 出发 + 冻结尾部）的必要性**：
设 NLI 仅可查询至多 $M$ 个节点 $\mathcal{C}_M$，尾部 $t \notin \mathcal{C}_M$ 赋 $d_{\text{tail}} \ge 1$，$\alpha > 0,\ \beta > 0$。
1. **先全库图平滑后选 $\mathcal{C}_M$**：若按原始 $u$ 选 $\operatorname{Top-}M(u)$，一切 $u_m < u_{(M)}$ 的隐式冲突均被排除；经 Stage 1 $(I + \alpha\hat{L}_{\text{dir}}) f^{(0)} = u$ 后，若 $m$ 仅连向高初分冲突 $c$，只要 $\frac{u_m + \alpha\hat{E}_{mc} f^{(0)}_c}{1 + \alpha\hat{E}_{mc}} > f^{(0)}_{(M+1)}$ 即进入 $\mathcal{C}_M$。
2. **Stage 2 必须以 $f_{\text{post}}$ 为输入而非重置回 $u_{\mathcal{C}_M}$**：
   - **(i) 单跳尾部悬崖反例**：设孤立尾节点 $t \notin \mathcal{C}_M$（$f^{(0)}_t = u_t > 0$），隐式冲突 $m$ 满足 $u_m < \frac{1+\beta}{1+\beta d_{\text{tail}}} u_t$（$d_{\text{tail}}=1$ 时即 $u_m < u_t$），且 $m$ 在全图中仅有唯一出边连向节点 $j \in \mathcal{C}_M$，满足 $f^{(0)}_j > u_t$（使 $f^{(0)}_m > u_t \implies m \in \mathcal{C}_M$）且 $d_j = d_m = 1$（$P_{\text{con}, j} = 0$）。若 Stage 2 重置回 $u_{\mathcal{C}_M}$——无论在线性 `UD` 下解 $(I + \alpha\tilde{\hat{L}}^{\text{up}}_{\mathcal{C}_M} + \beta\operatorname{diag}(d_{\mathcal{C}_M})) f^{\text{UD,from-}u}_{\mathcal{C}_M} = u_{\mathcal{C}_M}$，还是在非线性 `OUP` 下解 $\mathcal{F}_{W_{\mathcal{C}_M}}(f^{\text{OUP,from-}u}_{\mathcal{C}_M})_i = \frac{u_i}{1+\beta d_i}$——因 $m$ 在 $\mathcal{C}_M$ 内上行出度均为 $0$，必得 $f^{\text{from-}u}_m = \frac{u_m}{1+\beta} < \frac{u_t}{1+\beta d_{\text{tail}}} = f_{\text{post}, t}$，直接触发尾部悬崖并抹除 Stage 1 召回；而从 $f_{\text{post}}$ 出发则保证 $f_m \ge f_{\text{post}, m} = \frac{f^{(0)}_m}{1+\beta} > \frac{u_t}{1+\beta d_{\text{tail}}} = f_t$。
   - **(ii) 多跳漏判隐式链断链**：对 2 跳漏判链 $m_2 \to m_1 \to c$（$P_{\text{con}, m_1} = P_{\text{con}, m_2} = 0,\ P_{\text{con}, c} = 1$），在 Stage 2 上无论 `UD`（$d_{m_2} - d_{m_1} = 0$）还是 `OUP`（$P_{\text{con}, m_1} = 0$）均有 $w_{m_2 m_1} = 0$，重置回 $u_{\mathcal{C}_M}$ 将彻底切断 $m_2$ 的多跳支持；唯经 Stage 1 无惩罚先验平滑才可将支持沿 $c \leftarrow m_1 \leftarrow m_2$ 传递。
3. **显式冻结尾部的必要性**：若放开尾节点 $t \notin \mathcal{C}_M$（$d_t = d_{\text{tail}} \ge 1$）沿上行边 $t \to c$（$d_c = 0,\ f_c = f_{\text{post}, c}$）借分，对无上行边的观测节点 $i \in \mathcal{C}_M$，只要 $\alpha\tilde{\hat{w}}_{tc}(f_c - f_i) > f_i - f_{\text{post}, t}$，未观测尾节点 $t$ 即严格反超已观测节点 $i \in \mathcal{C}_M$。

**证明**：(a.1) $W_{ck} > 0$ 且 $f^{(0,W)}_k \ge \frac{u_k}{1 + D^W_k} > 0$，由定理 1(ii)(a) 即得 $f^W_c < f^{\text{post},W}_c$。(a.2) 因 $\{c,m,k\}$ 为孤立对称 3-团，任意仅置换 $\{c,m,k\}$ 的置换矩阵 $P$ 均满足 $P E P^\top = E$，置换等变迫使 $W|_{\{c,m,k\}}$ 全部非对角元等于同一常数 $\bar{w} \ge 0$：若 $\bar{w} = 0$ 则 $f^W_m = b_m$ 违背②；若 $\bar{w} > 0$ 则 $W_{ck} = \bar{w} > 0$，由 (a.1) 违背①。(a.3) 与 (b.1)–(b.3) 由各对应单节点平衡式直接代入验证。$\square$

---

### 定理 3（典范闭三角色簇上 `SI-PA-UD` 的主导界、失效边界与矛盾单调性悖论）

**统一典范闭三角色簇模型（定理 3 与定理 4(iv) 共享）**：设 $\{c, m, k\} \subseteq \mathcal{C}_M$ 在 $\mathcal{C}_M$ 内无外向出边（$\forall i \in \{c, m, k\},\ \forall j \in \mathcal{C}_M \setminus \{c, m, k\},\ \hat{E}_{ij} = 0$）；在 $\{c, m, k\}$ 内部，$m$ 与 $k$ 仅指向 $c$（$\hat{E}_{mk} = \hat{E}_{km} = 0,\ \hat{E}_{mc} > 0,\ \hat{E}_{kc} \ge 0$），$c$ 可含任意指向 $m, k$ 的出边（$\hat{E}_{cm}, \hat{E}_{ck} \ge 0$）。假设 $d_c \in [0, 1)$，$d_m, d_k \in (d_c, 1]$（即 $P_{\text{con}, c} > \max(P_{\text{con}, m}, P_{\text{con}, k})$），且 $f_{\text{post}, c} > \max(f_{\text{post}, m}, f_{\text{post}, k})$，记 $\Delta_i := f_{\text{post}, c} - f_{\text{post}, i} > 0$（$i \in \{m, k\}$）。记全图正出邻域 $\mathcal{N}_c^+ := \{j \in V : \hat{E}_{cj} > 0\}$。

**(a) `SI-PA-UD` 的精确闭式、Stage-1 先验漂移界与排位翻转充要条件**：
1. **Stage-2 零 NLI 回拉 + 显式 Stage-1 漂移界**：$f^{\text{UD}}_c = f_{\text{post}, c}$；当 $\mathcal{N}_c^+ = \emptyset$ 时 $b_c = f_{\text{post}, c}$，当 $\mathcal{N}_c^+ \ne \emptyset$ 时：
   $$b_c - f_{\text{post}, c} = \frac{\alpha\sum_{j\in\mathcal{N}_c^+}\hat{E}_{cj}(u_c - f^{(0)}_j)}{(1+\alpha\hat{D}_c)(1+\beta d_c)} \le \frac{\alpha\hat{D}_c}{1+\alpha\hat{D}_c}\cdot\frac{u_c - \min_{j\in\mathcal{N}_c^+} f^{(0)}_j}{1+\beta d_c}. \tag{3.1}$$
   该漂移项不含任何 NLI 惩罚 $\beta d_j$，当高相似相容邻居满足 $f^{(0)}_j = u_c$ 时精确为 $0$（对比静态 PARW 在 $u_k = u_c$ 时仍存在严格 NLI 回拉）。
2. **严格不反超与排位翻转充要条件（$\alpha > 0$）**：记 $g^{\text{UD}}_i := \alpha(d_i - d_c)\hat{E}_{ic} \ge 0$。对 $i \in \{m, k\}$ 恒有 $f^{\text{UD}}_i = f_{\text{post}, c} - \frac{\Delta_i}{1 + g^{\text{UD}}_i} < f^{\text{UD}}_c$（对一切 $\alpha \ge 0$ 严格不反超）。在图后 NLI 失效区（$\Delta_m \ge \Delta_k > 0$）且 $\alpha > 0$ 时：
   $$f^{\text{UD}}_m > f^{\text{UD}}_k \iff \hat{E}_{mc} > T_{\text{UD}} := \frac{d_k - d_c}{d_m - d_c}\frac{\Delta_m}{\Delta_k}\hat{E}_{kc} + \frac{\Delta_m - \Delta_k}{\alpha(d_m - d_c)\Delta_k}. \tag{3.2}$$
   **显式失效边界**：若 $\Delta_m \ge \Delta_k > 0$、$P_{\text{con}, k} \le P_{\text{con}, m}$（$d_k \ge d_m > d_c$）且 $\hat{E}_{kc} \ge \hat{E}_{mc}$，则 $T_{\text{UD}} \ge \hat{E}_{kc} \ge \hat{E}_{mc}$，`SI-PA-UD` **必然失效**（$f^{\text{UD}}_m \le f^{\text{UD}}_k$）。

**(b) `SI-PA-UD` 的矛盾单调性违背定理（$\alpha > 0,\ \beta > 0$）**：
设 $i \in \mathcal{C}_M$ 满足 $f^{(0)}_i = f_0 > 0$，在 Stage 2 仅有唯一上行出边指向 $c$（$d_c = 0,\ f^{\text{UD}}_c = f_c > f_0,\ w = \hat{E}_{ic} > 0$）。固定 $f_0, f_c, w$，视 $f^{\text{UD}}_i$ 为 $d_i = 1 - P_{\text{con}, i} \in (0, 1]$ 的函数，则：
$$\frac{\partial f^{\text{UD}}_i}{\partial P_{\text{con}, i}} = -\frac{\partial f^{\text{UD}}_i}{\partial d_i} < 0 \iff \alpha w\!\left(f_c - f_0\,\frac{1 + 2\beta d_i}{(1 + \beta d_i)^2}\right) > \frac{\beta f_0}{(1 + \beta d_i)^2}. \tag{3.3}$$
只要 $\alpha w(f_c - f_0) > \beta f_0$，因 $\frac{1+2\beta d_i}{(1+\beta d_i)^2} \le 1$ 且 $\frac{1}{(1+\beta d_i)^2} \le 1$，不等式 (3.3) 在**整个 $(0, 1]$ 上恒成立**（具体反例：$\alpha=1,\ \beta=0.5,\ f_0=0.4,\ f_c=1.0,\ w=1.5 \implies f^{\text{UD}}(P_{\text{con}}=1.0) = 0.4000 < f^{\text{UD}}(0.5) = 0.6114 < f^{\text{UD}}(0.0) = 0.7067$）。

**(c) `SI-PA-UD` 的部分置信向下回拉**：若 $\alpha > 0$ 且 $i \in \mathcal{C}_M$ 仅有唯一 Stage-2 上行出边指向 $j \in \mathcal{C}_M$，满足 $\hat{E}_{ij} > 0,\ d_i > d_j$ 但 $f^{\text{UD}}_j < f_{\text{post}, i}$，则严格 $f^{\text{UD}}_i < f_{\text{post}, i}$。

**证明**：(a.1) 由 $f^{(0)}_c = \frac{u_c + \alpha\sum_{j\in\mathcal{N}_c^+}\hat{E}_{cj} f^{(0)}_j}{1+\alpha\hat{D}_c}$ 用 $u_c$ 减两端并除以 $1+\beta d_c$ 得 (3.1)。(a.2) 代入 $f^{\text{UD}}_i = f_{\text{post}, c} - \frac{\Delta_i}{1+g^{\text{UD}}_i}$，化简 $\frac{1+g^{\text{UD}}_m}{1+g^{\text{UD}}_k} > \frac{\Delta_m}{\Delta_k}$ 即得 (3.2)。(b) 对 $f^{\text{UD}}_i(d) = f_c - \frac{f_c - f_0/(1+\beta d)}{1+\alpha w d}$ 求导，合并分子中的 $-\alpha w f_0\big(\frac{1}{1+\beta d}+\frac{\beta d}{(1+\beta d)^2}\big) = -\alpha w f_0\frac{1+2\beta d}{(1+\beta d)^2}$ 即得 (3.3)。(c) 为凸组合直接推论。$\square$

---

### 定理 4（`SI-PA-OUP`：最优边门控 Bellman 等价性、精确求解、全局双单调性与严格占优）

考虑 $\mathcal{C}_M$ 上的非线性障碍算子方程（$\alpha \ge 0$，$W = (w_{ij})_{i,j\in\mathcal{C}_M} \ge 0$，$w_{ii}=0$，$b = f_{\text{post}, \mathcal{C}_M} \in \mathbb{R}^{|\mathcal{C}_M|}$）：
$$\mathcal{F}_W(f)_i := f_i - \alpha \sum_{j \in \mathcal{C}_M} w_{ij}\max(0, f_j - f_i) = b_i, \qquad i \in \mathcal{C}_M. \tag{4.1}$$

**(i) MDP Bellman 最优边门控等价性、存在唯一性、精确 $O(M^2)$ 求解、$\ell_\infty$ 非扩张性与普遍非线性**：
1. **受控吸收游走 Bellman 等价性**：$f \in \mathbb{R}^{|\mathcal{C}_M|}$ 是 (4.1) 的解，**当且仅当** $f$ 是二值边门控受控吸收随机游走的 Bellman 最优不动点：
   $$f_i = \max_{a_i \in \{0, 1\}^{\mathcal{C}_M}} \frac{b_i + \alpha\sum_{j\in\mathcal{C}_M} a_{ij} w_{ij} f_j}{1 + \alpha\sum_{j\in\mathcal{C}_M} a_{ij} w_{ij}}, \qquad i \in \mathcal{C}_M. \tag{4.1'}$$
2. **存在唯一性与精确 $O(M^2)$ 降序贪心算法**：对任意 $W \ge 0,\ \alpha \ge 0,\ b \in \mathbb{R}^{|\mathcal{C}_M|}$，(4.1)/(4.1') 存在**唯一解** $f^*$，并由第三节的 $M$ 步降序贪心算法精确求得（与平局打破顺序严格无关）。
3. **单侧非扩张、1-Lipschitz 稳定性与全局逆保序**：对任意 $b, \tilde{b}$ 及其解 $x, y$，恒成立：
   $$\max_{i\in\mathcal{C}_M}(x_i - y_i)_+ \le \max_{i\in\mathcal{C}_M}(b_i - \tilde{b}_i)_+, \qquad \|x - y\|_\infty \le \|b - \tilde{b}\|_\infty, \qquad (b \le \tilde{b} \implies x \le y). \tag{4.2}$$
4. **普遍非线性（不可约化为任何固定图或仅依赖 $(E, d)$ 的线性 PARW）**：对**任意**非零 $W \ge 0$（$w_{ii}=0$）与 $\alpha > 0$，解映射 $b \mapsto \mathcal{F}_W^{-1}(b)$ 在 $\mathbb{R}^{|\mathcal{C}_M|}$ 的 $|\mathcal{C}_M|!$ 个排位腔室上呈分段线性（激活边集由解 $f^*$ 本身决定），且严格非线性。

**(ii) 全节点无条件零向下回拉与严格可达祖先不反超**：
对**全部** $i \in \mathcal{C}_M$（含所有部分置信冲突），无条件成立 $f^*_i \ge b_i = f_{\text{post}, i}$。记 $\mathcal{A}_{\text{act}}(i)$ 为从 $i$ 沿严格上行有效边 $\{(u,v) : w_{uv} > 0,\ f^*_v > f^*_u\}$ 可达的节点集（含 $i$），则 $f^*_i \le M_i := \max_{k\in\mathcal{A}_{\text{act}}(i)} b_k$；若 $b_i < M_i$，则对 $c \in \arg\max_{k\in\mathcal{A}_{\text{act}}(i)} b_k$ 严格有 $f^*_i < M_i \le f^*_c$（对一切 $\alpha \ge 0$ 成立）。

**(iii) 无条件全局矛盾单调性与蕴含抑制单调性（彻底修复定理 3(b) 悖论）**：
取 $w^{\text{Con}}_{ij} = P_{\text{con}, j}\hat{E}_{ij}$ 或 $w^{\text{Tri}}_{ij} = (1 - P_{\text{ent}, i}) P_{\text{con}, j}\hat{E}_{ij}$。固定其他节点概率：
- 令 $\tilde{P}_{\text{con}, i} > P_{\text{con}, i}$ 且 $\tilde{P}_{\text{ent}, i} \le P_{\text{ent}, i}$（`Con` 版无需后者），则全节点 $\tilde{f}^* \ge f^*$；当 $f^{(0)}_i > 0,\ \beta > 0$ 时严格 $\tilde{f}^*_i > f^*_i$；
- 对偶地，在 `Tri` 版中固定 $P_{\text{con}, i}$ 增大 $P_{\text{ent}, i}$，则全节点 $\tilde{f}^* \le f^*$；当 $\alpha > 0$ 且存在 $j$ 使 $P_{\text{con}, j}\hat{E}_{ij} > 0,\ f^*_j > f^*_i$ 时严格 $\tilde{f}^*_i < f^*_i$。

**(iv) 典范闭三角色簇上严格改进 `SI-PA-UD`、反向边界与中立可辨识性边界**：
在定理 3 的**同一典范闭三角色簇模型**（$\alpha > 0,\ P_{\text{con}, c} > 0,\ \Delta_m \ge \Delta_k > 0$）下，恒有 $f^{\text{OUP}}_c = f_{\text{post}, c}$ 且 $f^{\text{OUP}}_i = f_{\text{post}, c} - \frac{\Delta_i}{1 + \alpha w_{ic}} < f^{\text{OUP}}_c$（$i \in \{m, k\}$）：
1. **`SI-PA-OUP-Con` 门槛与精确比较**：
   $$f^{\text{OUP-Con}}_m > f^{\text{OUP-Con}}_k \iff \hat{E}_{mc} > T_{\text{OUP-Con}} := \frac{\Delta_m}{\Delta_k}\hat{E}_{kc} + \frac{\Delta_m - \Delta_k}{\alpha P_{\text{con}, c}\Delta_k}. \tag{4.3a}$$
   与 (3.2) 的精确差值为：
   $$T_{\text{UD}} - T_{\text{OUP-Con}} = \frac{P_{\text{con}, m} - P_{\text{con}, k}}{P_{\text{con}, c} - P_{\text{con}, m}}\cdot\frac{\Delta_m}{\Delta_k}\hat{E}_{kc} + \frac{\Delta_m - \Delta_k}{\alpha\Delta_k}\cdot\frac{P_{\text{con}, m}}{P_{\text{con}, c}(P_{\text{con}, c} - P_{\text{con}, m})}. \tag{4.3b}$$
   - **严格占优**：当 $P_{\text{con}, c} > P_{\text{con}, m} > P_{\text{con}, k} \ge 0$ 时，$T_{\text{OUP-Con}} \le T_{\text{UD}}$ 恒成立，且严格 $T_{\text{OUP-Con}} < T_{\text{UD}}$ **当且仅当 $\hat{E}_{kc} > 0$ 或 $\Delta_m > \Delta_k$**；
   - **精确重合**：当 $P_{\text{con}, m} = P_{\text{con}, k} = 0$ 时，对**任意** $P_{\text{con}, c} \in (0, 1]$ 恒有 $T_{\text{UD}} = T_{\text{OUP-Con}}$（或在退化情形 $\hat{E}_{kc}=0,\ \Delta_m=\Delta_k$ 下均为 `0`）；
   - **反向边界（诚实披露）**：若 NLI 误判导致 $P_{\text{con}, c} > P_{\text{con}, k} > P_{\text{con}, m} \ge 0$，则 (4.3b) 首项为负，可能出现 $T_{\text{UD}} < T_{\text{OUP-Con}}$（正是 `UD` 违背单调性而给低 $P_{\text{con}}$ 节点更高借分权重的副产品）。
2. **`SI-PA-OUP-Tri`（$P_{\text{ent}, m} < 1$）**：
   $$f^{\text{OUP-Tri}}_m > f^{\text{OUP-Tri}}_k \iff \hat{E}_{mc} > T_{\text{OUP-Tri}} := \frac{1 - P_{\text{ent}, k}}{1 - P_{\text{ent}, m}}\frac{\Delta_m}{\Delta_k}\hat{E}_{kc} + \frac{\Delta_m - \Delta_k}{\alpha(1 - P_{\text{ent}, m}) P_{\text{con}, c}\Delta_k}. \tag{4.3c}$$
   当相容干扰属蕴含类（$P_{\text{ent}, k} \to 1$）而隐式冲突属中立类（$P_{\text{ent}, m} < 1$）时，含 $\hat{E}_{kc}$ 项趋于 $0$；只要满足与 $\hat{E}_{kc}$ 无关的门槛 $\hat{E}_{mc} > \frac{\Delta_m - \Delta_k}{\alpha(1 - P_{\text{ent}, m}) P_{\text{con}, c}\Delta_k}$，即便 $\hat{E}_{kc} \ge \hat{E}_{mc}$ 且 $f_{\text{post}, k} > f_{\text{post}, m}$ 也能严格恢复 $f_m > f_k$。
3. **中立可辨识性边界**：若相容干扰与隐式冲突均为纯中立（$P_{\text{ent}, k} = P_{\text{ent}, m} = P_{\text{con}, k} = P_{\text{con}, m} = 0$），则任意逐点 NLI 预言机无法区分二者，恢复 $f_m > f_k$ 必然依赖跨行图拓扑分离 $\hat{E}_{mc} > T_{\text{OUP-Con}}$。

#### 推论 2（逐点支配命题与 `(1 - P_ent)` 双面风险边界）

对一切 $u \ge 0,\ \hat{E} \ge 0,\ P_{\text{con}} \in [0, 1]^{\mathcal{C}_M},\ \alpha, \beta \ge 0$，在 $\mathcal{C}_M$ 上逐点成立：
$$f^{\text{OUP-Con}}_i \ge f^{\text{UD}}_i, \qquad \forall i \in \mathcal{C}_M. \tag{4.4}$$
**双面实证边界**：`OUP-Con` 彻底消除了矛盾单调性悖论与部分置信回拉，但对 $P_{\text{con}, k} \approx 0$ 的相容干扰并未压低借分边权（反而微增 $P_{\text{con}, k}\hat{E}_{kc}$）；对高蕴含相容干扰的真正阻断依赖 `OUP-Tri` 的 $(1 - P_{\text{ent}, i})$，其对称风险是若少量真冲突被 NLI 误判较高 $P_{\text{ent}}$，其上行借分会相应衰减。

**证明（定理 4 与推论 2）**：
- **(i.1 Bellman 等价)** 记 $g_i(a_i) = \frac{b_i + \alpha\sum_j a_{ij} w_{ij} f_j}{1 + \alpha\sum_j a_{ij} w_{ij}}$。因分母 $> 0$，$g_i(a_i) \le f_i \iff b_i + \alpha\sum_j a_{ij} w_{ij}(f_j - f_i) \le f_i$（等号亦等价）。因 $\alpha w_{ij} \ge 0$，对一切 $a_i \in \{0, 1\}^{\mathcal{C}_M}$ 有 $\sum_j a_{ij} w_{ij}(f_j - f_i) \le \sum_j w_{ij}\max(0, f_j - f_i)$，且在 $a^*_{ij} = \mathbb{I}[f_j > f_i]$ 取等。故 $\mathcal{F}_W(f)_i = b_i \implies \forall a_i,\ g_i(a_i) \le f_i = g_i(a^*_i) \implies \max_{a_i} g_i(a_i) = f_i$；反之若 $\max_{a_i} g_i(a_i) = f_i$，取 $a^*_i$ 得 $b_i + \alpha\sum_j w_{ij}\max(0, f_j - f_i) \le f_i$，取极大点 $\hat{a}_i$ 得 $f_i = b_i + \alpha\sum_j \hat{a}_{ij} w_{ij}(f_j - f_i) \le b_i + \alpha\sum_j w_{ij}\max(0, f_j - f_i)$，夹逼得 $\mathcal{F}_W(f)_i = b_i$。
- **(i.2 构造性存在与精确性)** 对 $t = 1, \dots, |\mathcal{C}_M|$ 归纳证明不变量 $(I_t) : f^*_{i_1} \ge \dots \ge f^*_{i_t} \ge \hat{f}_r^{(t)}$（$\forall r \notin U_t$）。基例 $t=1$：$f^*_{i_1} = b_{i_1} \ge b_r$，故 $\hat{f}_r^{(1)} = \frac{b_r + \alpha w_{r,i_1} f^*_{i_1}}{1 + \alpha w_{r,i_1}} \le f^*_{i_1}$。归纳步 $t \to t+1$：由 $(I_t)$ 得 $f^*_{i_t} \ge \hat{f}_{i_{t+1}}^{(t)} = f^*_{i_{t+1}}$；对任意 $r \notin U_{t+1}$，记 $S_r^{(t)} = 1 + \alpha\sum_{j\in U_t} w_{rj} \ge 1$，由选最大得 $\hat{f}_r^{(t)} \le f^*_{i_{t+1}}$，于是 $\hat{f}_r^{(t+1)} = \frac{S_r^{(t)}\hat{f}_r^{(t)} + \alpha w_{r,i_{t+1}} f^*_{i_{t+1}}}{S_r^{(t)} + \alpha w_{r,i_{t+1}}} \le f^*_{i_{t+1}}$，$(I_{t+1})$ 成立。由 $(I_{|\mathcal{C}_M|})$，$f^*_{i_1} \ge \dots \ge f^*_{i_{|\mathcal{C}_M|}}$，故对 $i = i_{t+1}$，一切 $j \in U_t$ 有 $f^*_j \ge f^*_i$ 而 $j \notin U_t$ 有 $f^*_j \le f^*_i$，从而 $\sum_j w_{ij}\max(0, f^*_j - f^*_i) = \sum_{j\in U_t} w_{ij}(f^*_j - f^*_i)$，与 $f^*_i = \hat{f}_i^{(t)}$ 等价于 $\mathcal{F}_W(f^*)_i = b_i$。
- **(i.3 唯一性与非扩张)** 设 $\mathcal{F}_W(x) = b,\ \mathcal{F}_W(y) = \tilde{b}$。若 $\delta_+ := \max_i (x_i - y_i) > 0$，取 $i^* \in \arg\max_i (x_i - y_i)$，则对一切 $j$ 有 $x_j - x_{i^*} \le y_j - y_{i^*} \implies \max(0, x_j - x_{i^*}) \le \max(0, y_j - y_{i^*})$。因 $\alpha w_{i^* j} \ge 0$，$b_{i^*} - \tilde{b}_{i^*} = \delta_+ - \alpha\sum_j w_{i^* j}[\max(0, x_j - x_{i^*}) - \max(0, y_j - y_{i^*})] \ge \delta_+ > 0$，即得 (4.2)，进而唯一且逆保序。
- **(i.4 普遍非线性)** 任取 $i \ne j$ 使 $w_{ij} > 0$，置 $b^{(1)} = e_j,\ b^{(2)} = \mathbf{1} - e_j$（和为 $\mathbf{1}$）。显见 $f^*(\mathbf{1}) = \mathbf{1}$，$f^*(b^{(2)})_i \ge b^{(2)}_i = 1$；对 $b^{(1)} = e_j$ 有 $f^*(e_j)_j = 1$ 且 $f^*(e_j)_i \le 1$，代入 (4.1) 得 $f^*(e_j)_i \ge \alpha w_{ij}(1 - f^*(e_j)_i) \implies f^*(e_j)_i \ge \frac{\alpha w_{ij}}{1 + \alpha w_{ij}} > 0$，故 $f^*(e_j)_i + f^*(\mathbf{1}-e_j)_i \ge 1 + \frac{\alpha w_{ij}}{1+\alpha w_{ij}} > 1 = f^*(\mathbf{1})_i$。
- **(ii)** $f^*_i = b_i + \alpha\sum_j w_{ij}\max(0, f^*_j - f^*_i) \ge b_i$。令 $S_+(i) = \{j : w_{ij} > 0,\ f^*_j > f^*_i\}$，则 $f^*_i = \frac{b_i + \alpha\sum_{j\in S_+(i)} w_{ij} f^*_j}{1 + \alpha\sum_{j\in S_+(i)} w_{ij}}$；按 $f^*$ 降序归纳得 $f^*_j \le M_i$（$\forall j \in S_+(i) \subseteq \mathcal{A}_{\text{act}}(i)$），故 $f^*_i \le M_i$，且 $b_i < M_i$ 时因 $b_i$ 权重 $1 > 0$ 得严格 $f^*_i < M_i \le f^*_c$。
- **(iii)** 增 $P_{\text{con}, i}$ 减 $P_{\text{ent}, i}$ 得 $\tilde{b} \ge b$ 且 $\tilde{W} \ge W$，故 $\mathcal{F}_{\tilde{W}}(f^*)_k \le \mathcal{F}_W(f^*)_k = b_k \le \tilde{b}_k = \mathcal{F}_{\tilde{W}}(\tilde{f}^*)_k$，由 (4.2) 得 $\tilde{f}^* \ge f^*$；当 $f^{(0)}_i > 0,\ \beta > 0$ 时 $\tilde{b}_i > b_i$，若反设 $\tilde{f}^*_i = f^*_i$ 代入 (4.1) 即导严格矛盾。蕴含单调性同理（$\tilde{b} = b,\ \tilde{W} \le W$）。
- **(iv)** 闭簇中 $c$ 无外向出边且 $b_c > \max(b_m, b_k)$，故 $f^{\text{OUP}}_c = b_c$ 且 $c \to m, c \to k$ 均不激活，余同定理 3(a) 代数化简。
- **(推论 2)** 记 $x = f^{\text{UD}}_{\mathcal{C}_M}$。因 $\tilde{\hat{E}}^{\text{up}}_{ij} = \max(0, d_i - d_j)\hat{E}_{ij} \le (1 - d_j)\hat{E}_{ij} = w^{\text{Con}}_{ij}$ 且 $x_j - x_i \le \max(0, x_j - x_i)$，对一切 $i \in \mathcal{C}_M$ 有 $\mathcal{F}_{W^{\text{Con}}}(x)_i \le x_i - \alpha\sum_j \tilde{\hat{E}}^{\text{up}}_{ij}(x_j - x_i) = b_i = \mathcal{F}_{W^{\text{Con}}}(f^{\text{OUP-Con}}_{\mathcal{C}_M})_i$，由 (4.2) 逆保序得 (4.4)。$\square$

---

### 定理 5（局部观测 $O(M)$ 保证：无条件零尾部悬崖、非渐近 NLI 扰动稳健界与预算截断误差界）

设 $1 \le M < N$，$F_M := \max_{i\in\mathcal{C}_M} f^{(0)}_i$，$\operatorname{osc}(f_{\text{post}}) := \max_{i\in\mathcal{C}_M} f_{\text{post}, i} - \min_{i\in\mathcal{C}_M} f_{\text{post}, i} \le F_M$，$\hat{D}_{\max, M} := \max_{i\in\mathcal{C}_M}\sum_{j\in\mathcal{C}_M} \hat{E}_{ij}$，边界矛盾割度 $\hat{D}^{\text{cut}}_{\max} := \max_{k\in\mathcal{C}_M}\sum_{t\notin\mathcal{C}_M} P_{\text{con}, t}\hat{E}_{kt}$。

**(a) 无条件零尾部悬崖（显式前提 $d_{\text{tail}} \ge 1$）**：
当 $u \ge 0,\ \alpha, \beta \ge 0,\ P_i \in \Delta^2$（$i \in \mathcal{C}_M$）且 **$d_{\text{tail}} \ge 1$** 时，冻结尾部下的 `SI-PA-UD` 与 `SI-PA-OUP` 均无条件满足：
$$\min_{i\in\mathcal{C}_M} f_i \ge \min_{i\in\mathcal{C}_M} f_{\text{post}, i} \ge \frac{\min_{i\in\mathcal{C}_M} f^{(0)}_i}{1 + \beta} \ge \frac{\max_{t\notin\mathcal{C}_M} f^{(0)}_t}{1 + \beta d_{\text{tail}}} = \max_{t\notin\mathcal{C}_M} f_t. \tag{5.0}$$
（反例边界：若 $d_{\text{tail}} < 1$ 且 $\beta > 0$，取 $f^{(0)}_i = f^{(0)}_t > 0,\ d_i = 1$ 且 $i$ 无上行边，则 $f_i = \frac{f^{(0)}_i}{1+\beta} < \frac{f^{(0)}_t}{1+\beta d_{\text{tail}}} = f_t$。）

**(b) 非渐近 NLI 概率扰动稳健界（旧库规模 $N$ 无关、密度 $\gamma$ 尺度不变）**：
设扰动后概率仍满足 $\tilde{P}_i \in \Delta^2$（$\forall i \in \mathcal{C}_M$），且 $\|\tilde{P}_{\text{con}} - P_{\text{con}}\|_\infty \le \epsilon_c$，$\|\tilde{P}_{\text{ent}} - P_{\text{ent}}\|_\infty \le \epsilon_e$。则：
$$\|\tilde{f}^{\text{OUP-Con}} - f^{\text{OUP-Con}}\|_\infty \le B_{\text{Con}}(\epsilon_c) := \big(\beta F_M + \alpha\hat{D}_{\max, M}\operatorname{osc}(f_{\text{post}})\big)\epsilon_c, \tag{5.1}$$
$$\|\tilde{f}^{\text{OUP-Tri}} - f^{\text{OUP-Tri}}\|_\infty \le B_{\text{Tri}}(\epsilon_c, \epsilon_e) := \beta F_M\epsilon_c + \alpha\hat{D}_{\max, M}\operatorname{osc}(f_{\text{post}})(\epsilon_c + \epsilon_e), \tag{5.2}$$
$$\|\tilde{f}^{\text{UD}} - f^{\text{UD}}\|_\infty \le B_{\text{UD}}(\epsilon_c) := \big(\beta F_M + 2\alpha\hat{D}_{\max, M}\operatorname{osc}(f_{\text{post}})\big)\epsilon_c. \tag{5.3}$$
**排位不变推论**：对任意 $(i, j) \in \mathcal{C}_M$，只要洁净分差 $f_i - f_j$ 严格大于对应上界的 2 倍（即 $2 B_{\text{Con}}(\epsilon_c)$、$2 B_{\text{Tri}}(\epsilon_c, \epsilon_e)$ 或 $2 B_{\text{UD}}(\epsilon_c)$），则排序 $f_i > f_j$ 在该扰动下严格保持；且 `OUP-Con` 的图扰动敏感系数仅为 `UD` 的 1/2。

**(c) $O(M)$ 局部预算 vs $O(N)$ 全库 NLI 预言机截断误差界**：
设 $f^{\text{full}}$ 为对全部 $N$ 条旧记忆调用 NLI 后在全图 $V$ 上运行同一 Stage 2 算子的解。则对一切 $i \in \mathcal{C}_M$：
$$0 \le f^{\text{OUP-Con, full}}_i - f^{\text{OUP-Con}}_i \le \alpha\hat{D}^{\text{cut}}_{\max}\big(F_M - \min_{k\in\mathcal{C}_M} f_{\text{post}, k}\big) \le \alpha\hat{D}^{\text{cut}}_{\max} F_M, \tag{5.4}$$
$$\big\|f^{\text{UD, full}}_{\mathcal{C}_M} - f^{\text{UD}}_{\mathcal{C}_M}\big\|_\infty \le \alpha\hat{D}^{\text{cut}}_{\max} F_M, \tag{5.5}$$
`OUP-Tri` 同样满足 (5.4)，且 $\hat{D}^{\text{cut}}_{\max}$ 可进一步收紧为 $\max_{k\in\mathcal{C}_M}(1 - P_{\text{ent}, k})\sum_{t\notin\mathcal{C}_M} P_{\text{con}, t}\hat{E}_{kt}$。

**证明**：
- **(a)** 由 $f^{(0)} \ge 0$、$\mathcal{C}_M = \operatorname{Top-}M(f^{(0)})$、$d_i \le 1 \le d_{\text{tail}}$ 及 Stage 2 凸包下界（`UD` 逆为行随机阵，`OUP` 逐点满足 $f^*_i \ge f_{\text{post}, i}$）立得。
- **(b)** 对任意 $i \in \mathcal{C}_M$，$|\tilde{b}_i - b_i| = f^{(0)}_i\frac{\beta|\tilde{d}_i - d_i|}{(1+\beta\tilde{d}_i)(1+\beta d_i)} \le \beta F_M \epsilon_c$。对 `OUP`：$\big(\mathcal{F}_{\tilde{W}}(\tilde{f}^*) - \mathcal{F}_{\tilde{W}}(f^*)\big)_i = (\tilde{b}_i - b_i) + \alpha\sum_{j\in\mathcal{C}_M}(\tilde{w}_{ij} - w_{ij})\max(0, f^*_j - f^*_i)$，由 (4.2) 与 $\max(0, f^*_j - f^*_i) \le \operatorname{osc}(f_{\text{post}})$ 及单纯形界 $|\tilde{w}^{\text{Con}}_{ij} - w^{\text{Con}}_{ij}| \le \epsilon_c\hat{E}_{ij}$、$|\tilde{w}^{\text{Tri}}_{ij} - w^{\text{Tri}}_{ij}| \le (\epsilon_c + \epsilon_e)\hat{E}_{ij}$ 得 (5.1)(5.2)。对 `UD`：$(I + \alpha\tilde{\hat{L}}^{\text{up,new}})(\tilde{f}^{\text{UD}} - f^{\text{UD}}) = (\tilde{b} - b) - \alpha(\tilde{\hat{L}}^{\text{up,new}} - \tilde{\hat{L}}^{\text{up}})f^{\text{UD}}$，利用非负行随机逆阵的 $\ell_\infty$ 算子范数等于 $1$、$|\max(0, \tilde{d}_i - \tilde{d}_j) - \max(0, d_i - d_j)| \le 2\epsilon_c$ 及 $|f^{\text{UD}}_i - f^{\text{UD}}_j| \le \operatorname{osc}(f_{\text{post}})$ 得 (5.3)。
- **(c)** 对 `OUP`：在 $\mathcal{C}_M$ 上 $\mathcal{F}_{W_{\mathcal{C}_M}}(f^{\text{full}}_{\mathcal{C}_M})_i = b_i + \delta^{\text{trunc}}_i$，其中 $\delta^{\text{trunc}}_i = \alpha\sum_{t\notin\mathcal{C}_M} w_{it}\max(0, f^{\text{full}}_t - f^{\text{full}}_i) \ge 0$；由 (4.2) 得 $f^{\text{full}}_{\mathcal{C}_M} \ge f^{\text{OUP}}_{\mathcal{C}_M} \ge f_{\text{post},\mathcal{C}_M}$ 且 $\|f^{\text{full}}_{\mathcal{C}_M} - f^{\text{OUP}}_{\mathcal{C}_M}\|_\infty \le \|\delta^{\text{trunc}}\|_\infty$；又全图上 $f^{\text{full}}_t \le \max_{v\in V} f^{(0)}_v = F_M$，即得 (5.4)。对 `UD`：$(I + \alpha\tilde{\hat{L}}^{\text{up}}_{\mathcal{C}_M})(f^{\text{UD,full}}_{\mathcal{C}_M} - f^{\text{UD}}_{\mathcal{C}_M})_i = \alpha\sum_{t\notin\mathcal{C}_M}\max(0, d_i - d_t)\hat{E}_{it}(f^{\text{UD,full}}_t - f^{\text{UD,full}}_i)$，用逆阵 $\ell_\infty$ 范数为 $1$、$|f^{\text{UD,full}}_t - f^{\text{UD,full}}_i| \le F_M$ 及 $\max(0, d_i - d_t) \le 1 - d_t = P_{\text{con}, t}$ 得 (5.5)。$\square$

---

## 五、可手算 4 节点数值算例（`float64` 精确核验）

下面构造 4 条旧记忆的统一算例（**刻意令隐式冲突与相容干扰指向显式冲突的边权完全相等** $\hat{E}_{21} = \hat{E}_{31} = 1.10$，不靠人为设大 $\hat{E}_{21}$ 掩盖边界；全部中间值与终值均经 `.venv\Scripts\python.exe` 按 `float64` 精确核验，`OUP` 求解残差 $\le 5.55 \times 10^{-17}$），直观对比全部 7 种打分机制。

**新记忆 $q_{\text{text}}$**：“医生要求我接下来六周左手腕绝对不能承重。”

**4 条旧记忆与原始有向超额边权**（假定 $\mu^\top\mu = 0.45,\ \bar{p}^\top\mu = 0.40 \implies -\bar{p}^\top\mu + \mu^\top\mu = +0.05$；$\min_\ell s_\ell = s_4 = -0.10 \implies u_i = s_i + 0.10$）：
- $M_1$（显式冲突）：每天做双手腕撑地俯卧撑；连向同话题相容项 $M_3$，$E_{13} = 0.16$（$D_1 = 0.16$）；
- $M_2$（隐式冲突，NLI 漏判为中立）：每周三、五晚按固定课表完成俯卧撑与核心打卡；连向 $M_1$，$E_{21} = 0.22$（$D_2 = 0.22$）；
- $M_3$（高蕴含同话题相容干扰）：医生已叮嘱我接下来六周左手腕避免承重并按期复查；连向 $M_1$，$E_{31} = 0.22$（$D_3 = 0.22$）；
- $M_4$（无关日常记忆，孤立尾节点）：周末在家听古典音乐；无强出边（$D_4 = 0.00$），且落在 Top-3 外。

**Step 0 — 全局活跃平均出度缩放（区别于行归一化）**：
3 个活跃节点出度分别为 $0.16,\ 0.22,\ 0.22$，平均出度 $\bar{D}_+ = (0.16 + 0.22 + 0.22)/3 = 0.20$。除以 $\bar{D}_+ = 0.20$ 得：
$$\hat{E}_{13} = 0.80,\qquad \hat{E}_{21} = 1.10,\qquad \hat{E}_{31} = 1.10,\qquad \hat{D}_4 = 0.00.$$
各边相对比例 $0.16 : 0.22 : 0.22 = 0.80 : 1.10 : 1.10$ 严格保留，孤立节点 $M_4$ 为 `0.00`。

**Step 1–4 — 中心化初分 $u_i$、Stage 1 先验分 $f^{(0)}_i$（$\alpha=1.0$）与局部 3 分类 NLI（$M=3,\ \beta=0.5$）**：

| 记忆 | $\bar{S}_i$ | $v_i^\top\bar{p}$ | $s_i$ | $u_i$ | Stage 1 $f^{(0)}_i$ | $(P_{\text{ent}}, P_{\text{neu}}, P_{\text{con}})$ | $d_i$ | $f_{\text{post}, i}$ |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| $M_1$（显式冲突） | 0.44 | 0.61 | +0.22 | 0.3200 | **0.303448** | `(0.01, 0.03, 0.96)` | 0.04 | **0.297498** |
| $M_2$（隐式冲突，中立） | 0.45 | 0.50 | +0.10 | 0.2000 | **0.254187** | `(0.02, 0.82, 0.16)` | 0.84 | **0.179005** |
| $M_3$（高蕴含相容干扰） | 0.47 | 0.58 | +0.16 | 0.2600 | **0.282759** | `(0.90, 0.08, 0.02)` | 0.98 | **0.189771** |
| $M_4$（无关记忆，尾部） | 0.46 | 0.31 | −0.10 | 0.0000 | **0.000000** | —（未观测） | 1.00 | **0.000000** |

按 $f^{(0)}$ 选出 $\mathcal{C}_3 = \{M_1, M_2, M_3\}$，$M_4$ 冻结尾部 $f^*_4 = f_{\text{post}, 4} = 0.0000$。

**Step 5 — Stage 2 三种上行机制对比（均限 $\mathcal{C}_3$，$\alpha = 1.0$）**：
- `SI-PA-UD`：$\tilde{\hat{E}}^{\text{up}}_{13} = 0$，$\tilde{\hat{E}}^{\text{up}}_{21} = 0.80 \times 1.10 = 0.880$，$\tilde{\hat{E}}^{\text{up}}_{31} = 0.94 \times 1.10 = \mathbf{1.034} > 0.880$（相容项 $M_3$ 借分权反而更大！）。
- `SI-PA-OUP-Con`：$w^{\text{Con}}_{13} = 0.02 \times 0.80 = 0.016$（降序贪心先定 $M_1$，最优边门控 $a^*_{13} = 0$ 自动关闭），$w^{\text{Con}}_{21} = w^{\text{Con}}_{31} = 0.96 \times 1.10 = 1.056$。
- **`SI-PA-OUP-Tri`**：$w^{\text{Tri}}_{13} = 0.99 \times 0.02 \times 0.80 = 0.01584$（先定 $M_1$，$a^*_{13} = 0$ 自动关闭）；$w^{\text{Tri}}_{21} = 0.98 \times 0.96 \times 1.10 = \mathbf{1.03488}$；$w^{\text{Tri}}_{31} = 0.10 \times 0.96 \times 1.10 = \mathbf{0.10560}$（蕴含阻断压降近 10 倍！）。
  - 降序贪心 3 步精确求解：
    1. $t=0$：$\arg\max b = M_1 \implies f^*_1 = \mathbf{0.297498}$；
    2. $t=1$：$\hat{f}^{(1)}_2 = \frac{0.179005 + 1.03488 \times 0.297498}{1 + 1.03488} = \mathbf{0.239268}$，$\hat{f}^{(1)}_3 = \frac{0.189771 + 0.10560 \times 0.297498}{1 + 0.10560} = \mathbf{0.200062} \implies$ 选 $M_2$，得 $f^*_2 = 0.2393$；
    3. $t=2$：$M_3$ 无指向 $M_2$ 的边，得 $f^*_3 = \mathbf{0.2001}$。

**全部 7 种打分方案对比（精确到小数点后 4 位）**：

| 打分方案 | $M_1$（显式） | $M_2$（隐式） | $M_3$（高蕴含干扰） | $M_4$（尾部） | 最终排序 | 揭示的数学机制 |
|---|---:|---:|---:|---:|---|---|
| 去图 `w/o Directed Graph`（$u_i/(1+0.5d_i)$） | 0.3137 | 0.1408 | 0.1745 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | NLI 漏判 $M_2$，无图救不回 |
| 去 NLI `w/o NLI`（Stage 1 $f^{(0)}_i$） | 0.3034 | 0.2542 | 0.2828 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | 相容干扰 $M_3$ 未受惩罚 |
| 旧版静态耦合 `nli_absorbing_graph`（$\lambda=2.5$） | 0.2827 | 0.1805 | 0.2037 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | $M_1$ 被 $M_3$ 反向回拉 **−6.28%**（对比 `f_post_old_1=0.3017`）；$M_3$ 获分母减罚 |
| 图后 NLI 重排 `SI_post_a1.0` | 0.2975 | 0.1790 | 0.1898 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | $M_1$ 零回拉，但无法抬升漏判 $M_2$ |
| 线性上行 DAG `SI-PA-UD`（$\alpha=1.0$） | 0.2975 | 0.2345 | 0.2445 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | 落入定理 3(a) 失效区：$d_3-d_1 > d_2-d_1$ 且 $\hat{E}_{31}=\hat{E}_{21}$，导致 $M_3 > M_2$ |
| 非线性仅矛盾 `SI-PA-OUP-Con`（$\alpha=1.0$） | 0.2975 | 0.2399 | 0.2451 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | 逐点 $\ge$ `UD`（推论 2）并缩窄 $M_3 - M_2$，但无蕴含阻断仍不能反超 |
| **主方法 `SI-PA-OUP-Tri`（$\alpha=1.0$）** | **0.2975** | **0.2393** | **0.2001** | **0.0000** | **$M_1 > M_2 > M_3 > M_4$** | **$M_1$ 最优门控零回拉，$M_2$ 借分反超 $M_3$，$M_3$ 被蕴含阻断且严守不反超界与零尾部悬崖** |

---

## 六、双库闭环实证与逐节点定理诊断汇总

> **归档与复核口径**：以下全部指标来自服务器 `pro6000` 正式归档运行（`cuda:0` FP32，复用冻结 BGE 向量、四维探针与 3 分类 NLI 缓存，`0` 新增 NLI 前向计算，`pytrec_eval` 合成排序误差严格为 `0.0`，`SI-PA-OUP-Tri/Con` 求解残差 $\le 2.78 \times 10^{-16}$）：
> - 远端快照目录：`pro6000:/home/dzp/paper/memory-comparison-retrieval/runs/experiments/stale-v2-400scene-si-pa-oup-20261229/` 与 `pro6000:/home/dzp/paper/memory-comparison-retrieval/runs/experiments/msmarco-100-si-pa-oup-20261229/`；
> - 本地正式评测报告：[stale_v2_400scene_si_pa_oup_eval.md](../reports/stale_v2_400scene_si_pa_oup_eval.md) 与 [msmarco_100_si_pa_oup_eval.md](../reports/msmarco_100_si_pa_oup_eval.md)。
>
> 全文严格区分两类尾部指标：`cliff` 定义为严格满足定理 5(a) 越界条件 $\max_{t\notin\mathcal{C}_{30}} f_t > \min_{i\in\mathcal{C}_{30}} f_i + 10^{-12}$ 的查询/场景数，`tail@10` 定义为尾节点实际挤入前 10 的候选条数。

### 6.1 STALE V2（统一全量口径：400 场景 / 107,708 条记忆 / 2,218 条金标冲突）

#### （1）主实验表（6 个标准基线 + `si_pa_oup_tri_graph`）

| 方法 | R@3 | R@5 | R@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 8.79% | 13.17% | 20.74% | 0.1868 |
| BGE Dense | 15.64% | 25.38% | 47.93% | 0.3970 |
| Hybrid (BM25 + Dense RRF) | 14.02% | 22.77% | 38.73% | 0.3305 |
| SparseCL (ArguAna) | 15.69% | 25.56% | 48.15% | 0.3986 |
| SparseCL (MS MARCO) | 21.73% | 30.70% | 44.14% | 0.4298 |
| SparseCL (HotpotQA) | 11.50% | 16.77% | 23.49% | 0.2313 |
| **`si_pa_oup_tri_graph`（主方法）** | **42.43%** | **62.17%** | **86.07%** | **0.8279** |

> **防过拟合与非盲披露**：在锁定 `Dev 30 / Holdout 370` 划分上，`SI-PA-OUP-Tri` 为 `0.8709 (R@10 89.02%) / 0.8244 (85.82%)`，对照 `SI-PA-UD` 为 `0.8729 (89.60%) / 0.8227 (85.72%)`——增益 100% 来自 `Holdout 370`（无 `Dev 30` 过拟合）；但须如实披露 `Holdout 370` 在仓库历史迭代中已被检视过，不属于盲测集。

#### （2）4 核心模块消融表

| 配置 | R@3 | R@5 | R@10 | NDCG@10 | `主方法 − 对照` ΔNDCG@10（Holm `p`） |
|---|---:|---:|---:|---:|---|
| **`si_pa_oup_tri_graph`（完整主方法）** | **42.43%** | **62.17%** | **86.07%** | **0.8279** | — |
| w/o 4D Probes（通用冲突四改写） | 39.59% | 57.89% | 79.22% | 0.7644 | +0.0635（`3.30e-15`） |
| w/o Bank Centering（去旧库中心化） | 42.06% | 59.96% | 83.59% | 0.8091 | +0.0188（`0.0031`） |
| w/o Directed Graph（去有向图传播） | 41.48% | 59.83% | 82.15% | 0.7975 | +0.0305（`4.65e-19`） |
| w/o NLI（$\beta=0$，仅 Stage 1 先验） | 32.42% | 50.99% | 83.14% | 0.7361 | +0.0918（`3.59e-32`） |

#### （3）核心机制与定理 2(b.2) 对照表

| 对照机制 | R@3 | R@5 | R@10 | NDCG@10 | `compat@3` | `cliff` / `tail@10` | `OUP-Tri − 对照` ΔNDCG@10 [95% CI] / Holm `p` (W/T/L) |
|---|---:|---:|---:|---:|---:|---:|---|
| `nli_absorbing_graph`（旧版静态 PARW） | 41.34% | 61.05% | 84.90% | 0.8128 | 212 | **212 / 0** | +0.0151 [+0.0103, +0.0202] / `1.71e-10` (172/156/72) |
| `SI_post_a1.0`（图后 NLI 重排） | 41.79% | 60.64% | 84.58% | 0.8154 | 200 | 0 / 0 | +0.0125 [+0.0088, +0.0164] / `7.26e-12` (160/180/60) |
| `SI-PA-UD`（线性上行 DAG） | 42.02% | 61.99% | 86.02% | 0.8265 | 194 | 0 / 0 | +0.0014 [-0.0002, +0.0031] / `0.00092` (54/324/22) |
| `SI-PA-UD-Tri`（三态线性 DAG） | 42.11% | 61.95% | 85.98% | 0.8262 | 192 | 0 / 0 | +0.0017（`UD-Tri vs UD`: -0.0003, `p=0.813`） |
| `SI-PA-OUP-Con`（仅 `P_con` 非线性 OUP） | 42.34% | 62.13% | 86.02% | 0.8277 | 189 | 0 / 0 | +0.0002（`OUP-Con vs UD`: +0.0012, `Holm p=0.00092`, 49/332/19） |
| `OUP-Tri-from-u`（Stage 2 重置回 $u$） | 42.02% | 61.45% | 84.72% | 0.8173 | 181 | **144 / 0** | +0.0106 [+0.0059, +0.0154] / `2.80e-05` (145/172/83) |
| **`SI-PA-OUP-Tri`（锁定主方法）** | **42.43%** | **62.17%** | **86.07%** | **0.8279** | **187** | **0 / 0** | 基准（Stage-2 均耗 `0.241 ms`） |

> **统计与悬崖边界披露**：① `SI-PA-OUP-Tri` 相对 `SI-PA-UD` 的双侧 Wilcoxon 检验高度显著（`Holm p = 0.00092`, `54W/324T/22L`），但均值差 `+0.0014` 的 95% Bootstrap CI `[-0.0002, +0.0031]` 略跨 0（受少数负向离群场景影响）；相对 `SI_post_a1.0`、`nli_absorbing_graph` 与 `OUP-Tri-from-u` 则 CI 与 Wilcoxon 均高度显著为正。② 按严格 `cliff` 定义（$\max_{t\notin\mathcal{C}_{30}} f_t > \min_{i\in\mathcal{C}_{30}} f_i + 10^{-12}$），旧版静态 PARW 实际触发 **`212/400`** 个悬崖场景，`from-u` 重置消融三臂（`UD/OUP-Con/OUP-Tri-from-u`）触发 **`144–147/400`** 个悬崖场景（同时显著损失多跳隐式召回 `-0.0104` 至 `-0.0169`, `Holm p ≤ 2.80e-5`），直接双证定理 2(b.2) 与定理 5(a)；而全部冻结尾部且从 `f_post` 出发的 `SI_post / UD / OUP` 臂严格保持 `cliff = 0/400, tail@10 = 0`。

#### （4）图尺度归一化与前置中心化边界对照（均在 `SI-PA-OUP-Tri` 下）

- **图尺度归一化对照**：`mean(D_+)` `42.43/62.17/86.07/0.8279 (compat@3=187)`；`median(D_+)` `42.34/62.17/86.16/0.8284 (190, mean−med=-0.0005, Holm p=0.0527)`；`max(D_i)` `0.8147 (193, +0.0132, p=1.65e-7)`；`spectral ||E||_2` `0.8167 (194, +0.0112, p=3.37e-7)`；`unscaled λ=2.5` `0.8266 (188, +0.0013, p=0.0226)`；**`row_norm`** `42.29/62.08/86.93/0.8353 (197, mean−row=-0.0074, Holm p=0.0527)`（如推论 1(3) 所析，`row_norm` 提升 `R@10/NDCG@10`，但使 `compat@3` 恶化 `+10` 条且 `R@3` 略降 `-0.14 pp`）。
- **前置中心化边界汇总**：`hara_g1`（`0.8279`）vs `raw`（`0.8091`, `Holm p=0.0061`）；`orth_mu`（`0.8294`, vs `hara` `Holm p=1.0`, 不显著）；`ols_cov`（`0.8252`）；`whiten_top1`（`0.7829`, `p=1.07e-8`）；`local_k`（`0.3961`, `p=1.6e-65`）；`local_top30`（`0.7194`, `p=1.3e-39`）。证明局部中心化与去主成分在状态分裂库上失效，标准 Hara 2015 全局中心化保持为前置去偏基座。

#### （5）逐节点定理 1–5 诊断（Top-30 共 12,000 候选）

- **回拉核查（`f/f_post < 0.999`）**：`d<0.5` 金标上 `nli_absorbing_graph` 为 **`84.92%`（1,019/1,200）** → `SI-PA-UD` 为 `2.08%`（25/1,202） → **`SI-PA-OUP-Con/Tri` 严格为 `0.00%`（0/1,202，全 12,000 节点 `0/12,000`，min `1.0000`）**。
- **矛盾单调性悖论核查（单点 `P_con += 0.05`）**：`SI-PA-UD` 实测检出 **`18/12,000`** 违例（min `-8.60e-4`），`SI-PA-UD-Tri` 检出 `16/12,000`；**`SI-PA-OUP-Con/Tri` 均为 `0/12,000`**。
- **推论 2 逐点支配**：`f^{OUP-Con} - f^{UD} >= 0` 在全部 `12,000` 节点上 **`0` 违例**（`min = 0.0`）。
- **角色三类概率均值 `(P_ent, P_neu, P_con)`**：`gold_hit` `(0.0021, 0.0512, 0.9467)`；`gold_missed` `(0.0191, 0.9100, 0.0708)`；`compatible` `(0.0430, 0.8536, 0.1034)`（主体为 `neutral`，直接印证定理 4(iv.3) 中立可辨识性边界）。
- **$D_{\text{out}}$ 四分位 `gold − compat` 分差**：`nli_absorbing_graph` 在 Q1–Q4 为 `0.0557 / 0.0542 / 0.0552 / 0.0511`（最密分位坍缩）；`SI-PA-OUP-Tri` 保持 `0.0613 / 0.0602 / 0.0617 / 0.0592`。最坏全尾割度上界（定理 5(c)）`Tri` 均值为 `1.0401`。

---

### 6.2 MS MARCO 100 零调参迁移（总库 110,592 条 / 每查询排除自身后可检索 110,591 条 / 100 查询 / 300 金标）

#### （1）主实验表（6 个标准基线 + `si_pa_oup_tri_graph`）

| 方法 | R@3 | R@5 | R@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 32.33% | 94.33% | 97.00% | 0.6023 |
| BGE Dense | 32.33% | 91.67% | 97.67% | 0.6016 |
| Hybrid (BM25 + Dense RRF) | 32.67% | 93.67% | 99.00% | 0.6128 |
| SparseCL (ArguAna) | 39.33% | 72.67% | 86.33% | 0.6180 |
| SparseCL (MS MARCO，同域训练) | 84.33% | 94.00% | 96.00% | 0.9289 |
| SparseCL (HotpotQA) | 79.00% | 86.00% | 90.67% | 0.8650 |
| **`si_pa_oup_tri_graph`（零调参迁移）** | **90.00%** | **93.00%** | **95.33%** | **0.9396** |

#### （2）模块消融与机制对照（含完整非显著统计边界披露）

| 配置 / 机制 | R@3 | R@5 | R@10 | NDCG@10 | `s_par@3` | `cliff` / `tail@10` | vs `OUP-Tri` 说明（$n=100$ 双侧 Wilcoxon） |
|---|---:|---:|---:|---:|---:|---:|---|
| **`SI-PA-OUP-Tri`（锁定主方法）** | 90.00% | 93.00% | 95.33% | 0.9396 | **2** | **0 / 0** | 基准（Stage-2 含 110k 排序 `1.14 ms`） |
| `SI-PA-OUP-Con`（仅 `P_con`） | 90.00% | 93.33% | 95.33% | 0.9398 | 2 | 0 / 0 | `OUP-Tri − Con = -0.0002`, `p=0.813` (2W/95T/3L)，不显著（唯一 `R@5` 单例见下） |
| `SI-PA-UD`（线性 DAG） | 90.00% | 93.33% | 95.33% | 0.9395 | 3 | 0 / 0 | `OUP-Tri − UD = +0.0000`, `p=1.0` (3W/94T/3L)，不显著 |
| `SI_post_a1.0`（图后 NLI） | 90.00% | 93.33% | 95.00% | 0.9376 | 2 | 0 / 0 | `OUP-Tri − post = +0.0020`, `p=0.0938` (5W/94T/1L)，未达 `0.05` 显著 |
| `nli_absorbing_graph`（旧版静态 PARW） | 86.00% | 90.67% | 95.67% | 0.9219 | 11 | **49 / 0** | `OUP-Tri − old = +0.0177`, `p=0.2372` (13W/79T/8L)，未达 `0.05` 显著 |
| `OUP-Tri-from-u`（Stage 2 重置回 $u$） | 91.00% | 94.00% | 95.00% | 0.9406 | 3 | **37 / 0** | 触发 `37/100` 悬崖查询（`422` 尾节点越界）；NDCG 差不显著（`p=0.625`） |
| w/o 4D Probes | — | — | — | — | — | — | 无通用改写缓存 |
| w/o Bank Centering | 91.33% | 94.00% | 96.33% | 0.9489 | 4 | 0 / 0 | `OUP-Tri − wo_BC = -0.0094`, `p=0.1099` (2W/88T/10L)，未达 `0.05` 显著 |
| w/o Directed Graph | 90.00% | 92.67% | 94.33% | 0.9342 | 4 | 0 / 0 | `OUP-Tri − wo_G = +0.0054`, `p=0.0781` (8W/90T/2L)，未达 `0.05` 显著 |
| w/o NLI（$\beta=0$） | 54.67% | 90.33% | 93.67% | 0.7401 | 124 | 0 / 0 | `OUP-Tri − wo_NLI = +0.1995`, `p=2.33e-13`，高度显著 |

- **图归一化对照（`OUP-Tri`）**：`mean(D_+)` `0.9396 (s_par@3=2)`、`median(D_+)` `0.9396 (2)`、`max(D_i)` `0.9396 (2)`、`spectral ||E||_2` `0.9380 (2)`、`row_norm` `90.33/93.33/95.67/0.9423 (2)`、`unscaled λ=2.5` `88.67/93.00/95.33/0.9319 (2)`（未缩放坍缩 `-0.0077`）。
- **逐节点定理 1–5 诊断（Top-30 共 3,000 候选）**：
  - **高蕴含干扰精确阻断（定理 4(iv.2)）**：`same_source_para`（`n=198`）三类概率均值为 `(P_ent=0.9579, P_neu=0.0369, P_con=0.0052)`；`SI-PA-OUP-Tri` 将其上行借分 `f/f_post` 均值从 `SI-PA-UD` 的 `1.1609` 与 `SI-PA-OUP-Con` 的 `1.1637` 骤降至 **`1.0081`**，`s_par@10` 从 `190` 压降至 **`173`**，`s_par@3` 从 `3` 降至 **`2`**，并将 Q1–Q4 的 `gold − s_par` 分差从 `nli_absorbing_graph` 的 `0.0495–0.0602` 与 `SI-PA-UD` 的 `0.1824–0.2033` 拉大至 **`0.2593–0.3180`**。
  - **回拉、单调性与尾部悬崖**：`nli_absorbing_graph` 在 `d<0.5` 金标上回拉 **`100.00%`（278/278）** 且触发 **`49/100`** 尾部悬崖查询；`SI-PA-UD` 全节点回拉 `6/3,000`（`449 < 1`）；**`SI-PA-OUP-Con/Tri` 均严格 `0/3,000` 回拉、`0/3,000` 单调违例、`0` 推论 2 违例、`0/100` 尾部悬崖**。110k 规模下 $\hat{D}_{\max, 30}$ 均值仅 `1.0721`（$O(1)$），最坏割度上界均值 `0.8813`。
  - **统计边界与 `R@5` 已核实单例**：在 $n=100$（且 79–98 查询打平）的 MS MARCO 100 上，仅 `w/o NLI` 达 `p<0.05` 显著，其余差值均如实标注为未达 `0.05` 显著。经正式归档核查，`OUP-Tri`（`R@5 93.00%`）与 `OUP-Con`（`93.33%`）全库仅差 1/300 条金标（查询 `7728501-para2-gpt4`，金标 `7728501-contra0-gpt4` 实测 `(P_ent, P_neu, P_con) = (0.3296, 0.0326, 0.6378)`）：该金标未被 `OUP-Tri` 向下回拉，相对 `f_post = 0.3508 (#9)` 仍抬升 `+3.53%` 至 `f_tri = 0.3632 (#6)`（对比 `f_con = 0.3670, 1.0462×, #5`），仅以 `0.0036` 居跨来源文档 `2752803-contra1-gpt4`（`0.3668`，非 qrels 金标，`OUP-Tri` 第 5 / `OUP-Con` 第 6）之后，`R@10` 仍命中；详见 [msmarco_100_si_pa_oup_eval.md](../reports/msmarco_100_si_pa_oup_eval.md)。

---

## 七、锁定参数汇总

| 项目 | 锁定取值（对应 `memory_retrieval/bipolar_graph.py` 与 `memory_retrieval/nli.py`） |
|---|---|
| 主方法标识 | `SI_PA_OUP_TRI_METHOD = "si_pa_oup_tri_graph"`（`MAIN_METHOD`；仅 `P_con` 消融为 `si_pa_oup_con_graph`） |
| 双塔编码器（前置基座） | 冻结 `BAAI/bge-base-en-v1.5`（CLS 池化、L2 单位化；图与中心化转 `float64`） |
| 探针与中心化（前置基座） | 1 次 LLM 生成 4 条肯定旧状态探针均值 $\bar{p}$（不重新单位化）；Hara 2015 单侧中心化 $(v_i-\mu)^\top(\bar{p}-\mu)$ 平移为 $u_i \ge 0$ |
| 有向图与全局度标准化 | 原单位向量余弦；非自身 Top-$k=5$；$\tau=\operatorname{mean}+2.0\operatorname{std}$；$E_{ij}=\max(0, S_{ij}-\tau)$；活跃平均出度全局缩放 $\hat{E}=E/\bar{D}_+$（$\bar{D}_+\le 10^{-6}$ 回退 `1.0`） |
| Stage 1 先验与局部 NLI | $(I+\alpha\hat{L}_{\text{dir}})f^{(0)}=u$（$\alpha=1.0$）；稳定取 Top-$M=30$；冻结 `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`（FP32，动态解析 `id2label` 三类概率）；$d_i=1-P_{\text{con},i}$，$d_{\text{tail}}=1.0$，$f_{\text{post},i}=f^{(0)}_i/(1+\beta d_i)$（$\beta=0.5$） |
| Stage 2 受控吸收游走 | 显式冻结 $t\notin\mathcal{C}_M$（$f^*_t=f_{\text{post},t}$）；在 $\mathcal{C}_M\times\mathcal{C}_M$ 构造 $w^{\text{Tri}}_{ij}=(1-P_{\text{ent},i})P_{\text{con},j}\hat{E}_{ij}$ 并用 $O(M^2)$ 降序贪心算法精确求解 $f^*_i - \alpha\sum_{j\in\mathcal{C}_M} w^{\text{Tri}}_{ij}\max(0, f^*_j - f^*_i) = f_{\text{post}, i}$（共享 $\alpha=1.0$） |

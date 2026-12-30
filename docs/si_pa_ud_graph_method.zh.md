> **已由新主方法取代**：本方法（`si_pa_ud_graph` / `SI-PA-UD`，线性证据上行 DAG 版）仅作历史对照保留；当前主方法请见 [SI-PA-OUP-Tri 方法说明（`si_pa_oup_tri_graph`）](si_pa_oup_graph_method.zh.md)。

# 方法设计：SI-PA-UD——全局度标准化与证据上行有向图吸收检索

**当前主方法定稿（`si_pa_ud_graph` / `SI-PA-UD`）：四维旧状态探针 → 旧库单侧中心化 → 活跃节点平均出度全局缩放与无惩罚先验平滑 → 局部 3 分类 NLI 观测（Top-30，仅用 `P_con`）→ 证据上行 DAG 后验吸收游走。**

- **代码实现入口**：
  - [memory_retrieval/bipolar_graph.py](../memory_retrieval/bipolar_graph.py) 中的 `ANCHORED_FOUR_DIM_PROMPT`、`build_state_contrast_graph`、`scale_directed_graph` 与 `compute_si_pa_ud_scores`（方法标识 `SI_PA_UD_METHOD = "si_pa_ud_graph"`）；
  - [memory_retrieval/nli.py](../memory_retrieval/nli.py) 中的 `LocalNLIScorer`（默认开源 3 分类 NLI 模型 `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`，`auto` 后端在 GPU 上默认走 `pytorch_cuda_fp32`，无 GPU 时默认走 `onnx_fp32` 并支持回退 `pytorch_fp32`，不启用 INT8 量化）；
  - [memory_retrieval/experiment.py](../memory_retrieval/experiment.py) 将 `MAIN_METHOD` 设为 `SI_PA_UD_METHOD`（历史版本 `nli_absorbing_graph` 与 `state_contrast_graph` 仍完整保留供复现对照，见 [nli_absorbing_graph_method.zh.md](nli_absorbing_graph_method.zh.md) 与 [state_contrast_mean_probes_method.zh.md](state_contrast_mean_probes_method.zh.md)）。
- **锁定参数（零新增自由参数）**：有向非自身近邻上限 $k=5$，强关联阈值系数 $\sigma_{\text{edge}}=2.0$，活跃节点平均出度全局缩放（$\bar{D}_+ \le 10^{-6}$ 时回退 `1.0`），无量纲图权重 $\alpha=1.0$（第一阶段与第二阶段共享，取代旧版带量纲参数 $\lambda=2.5$），局部核验预算 $M=30$，尾部默认吸收率 $d_{\text{tail}}=1.0$，吸收惩罚系数 $\beta=0.5$。
- **开销与评测边界**：不训练或微调任何模型，不使用新记忆原句双塔对比分，单次写入仅产生 1 次大模型调用和至多 $M=30$ 对局部 NLI 前向计算（仅使用矛盾概率 $P_{\text{con}}$，开销为 $O(M)$，不随旧库规模 $N$ 增长）。本方法只负责写入前候选排序，不替代下游冲突裁决或自动删改记忆；检索过程不读取金标、来源标签或场景类别。核心包默认在场景级旧库上使用稠密 `np.linalg.solve`；在十万级大库上，第一阶段可用数学等价的稀疏 Jacobi 迭代，第二阶段仅求解 $30 \times 30$ 的 DAG 方程。

---

## 一、研究问题与改进动机

### 1.1 任务定义

给定一条刚到达的新记忆正文 $q_{\text{text}}$ 和写入前的旧记忆库（共 $N$ 条记忆），系统需要在不逐条调用大模型阅读旧记忆的前提下，把与新记忆直接矛盾或因新事实而失效的旧记忆排到待核查列表前列，同时尽量把同话题相容干扰项与无关背景记忆压出前排（完整定义见 [研究问题与目标](research_problem_and_objectives.md)）。

### 1.2 旧版静态边耦合（`nli_absorbing_graph`）的两类副作用

旧版 `nli_absorbing_graph` 在方程 $(I + \lambda L_{\text{dir}} + \beta \operatorname{diag}(d)) f = u$ 中使用了不依赖 NLI 证据的**静态边权** $E_{ij}$ 与固定量纲系数 $\lambda=2.5$，实证核查暴露出三项具体局限：

1. **高置信真冲突被受罚邻居反拉低（副作用 1）**：某条冲突记忆 $i$ 即使被 NLI 判为高矛盾（$d_i \approx 0$），只要它有强关联出边指向同话题的相容干扰或低置信邻居 $j$（$d_j \approx 1$），邻居掉分就会通过静态边反向拉低 $f_i$。在 STALE V2 上，Top-30 内 1,200 条 $d<0.5$ 金标有 `84.9%` 低于图后 NLI 重排（`f_main / f_post` 均值 `0.9598`）。
2. **带强出边的相容干扰受到分母交叉项减罚（副作用 2）**：与图后重排 $f^{(0)}_i / (1+\beta d_i)$ 相比，静态耦合去掉了分母中的交叉折损项 $\beta\lambda d_i D_{\text{out}, ii}$；该项在帮 NLI 漏判隐式冲突借分的同时，也会减轻对有强出边相容干扰的惩罚。在 STALE V2 上，Top-30 内 1,956 条 $d \ge 0.5$ 相容干扰有 `66.6%` 略升（均值 `1.0186`），导致 Top-3 净增 16 条相容干扰，`NDCG@10` 与图后 NLI 重排统计打平（`0.8128 vs 0.8139, p=0.78`）。
3. **跨库边权尺度差异导致图过平滑**：$\lambda=2.5$ 是带量纲常数，不随语料库密度缩放。在 STALE V2 上每场景活跃节点平均 $\lambda D_{\text{out}}$ 约 `0.8` 级别；而在文档高度聚簇的改造版 MS MARCO 100（110,591 文档，Top-5 余弦均值 `0.9203` vs 阈值 `0.5075`）上，平均 $\lambda D_{\text{out}}$ 飙升至 `4.61–4.68`，远超自身权重 `1` 与 NLI 惩罚权重 $\beta d \le 0.5$，导致有向图整体转为负收益（`0.9219` vs 无图 `0.9342`）。

### 1.3 `SI-PA-UD` 的设计思路

`SI-PA-UD`（**S**cale-**I**nvariant **P**rior-**A**bsorption **U**phill-**D**AG）在不增加任何自由参数、模型或 NLI 调用次数的前提下，把旧版单步静态耦合改为**两阶段算子分裂**：

1. **离线活跃节点平均出度全局缩放（SI）**：对所有边权同除以一个全库常数 $\bar{D}_+$，消除跨语料密度差异，使无量纲系数 $\alpha=1.0$ 对应活跃节点的自然 1:1 平衡，同时严格保持孤立节点为零和边权相对比例不变。
2. **第一阶段（先验平滑 + 局部 NLI 吸收观测）**：先在全局缩放图上求解无惩罚先验分 $f^{(0)}$，圈出 Top-$M=30$ 候选集 $\mathcal{C}_M$；仅对 $\mathcal{C}_M$ 调用一次 3 分类 NLI 得 $d_i = 1 - P_{\text{con}, i}$（尾部设 $d_{\text{tail}} = 1.0$），计算无交叉折损误差的逐点后验先验 $f_{\text{post}, i} = f^{(0)}_i / (1 + \beta d_i)$。
3. **第二阶段（证据上行 DAG 后验游走，PA-UD）**：显式冻结尾部节点 $i \notin \mathcal{C}_M$；在 $\mathcal{C}_M \times \mathcal{C}_M$ 上只保留从低置信节点指向更高置信节点的有向边 $\tilde{\hat{E}}_{ij}^{\text{up}} = \max(0, d_i - d_j)\hat{E}_{ij}$，求解 $30 \times 30$ 精确有向无环图（DAG）方程，让 NLI 漏判的隐式冲突向高置信真冲突借分，同时切断高置信冲突向低置信邻居的回拉边。

---

## 二、统一名词表

| 符号 | 名称 | 定义与口径 |
|---|---|---|
| $N$ | 旧库记忆总数 | 写入新记忆前当前旧记忆库的记录条数 |
| $v_i$ | 旧记忆向量 | 第 $i$ 条旧记忆经冻结 `BAAI/bge-base-en-v1.5` 编码并 L2 单位化后的向量 |
| $q_{\text{text}},\ m_{i,\text{text}}$ | 新/旧记忆正文 | 原始自然语言文本，用于局部 NLI 推理 |
| $p_1,p_2,p_3,p_4$ | 四条旧状态探针向量 | 单次 LLM 生成的 4 条正面旧状态陈述经冻结 BGE 编码并 L2 单位化 |
| $\bar{p}$ | 探针平均向量 | $\frac{1}{4}\sum_{m=1}^4 p_m$（不重新 L2 单位化） |
| $\mu$ | 旧库平均向量 | $\frac{1}{N}\sum_{i=1}^N v_i$ |
| $S_{ij}$ | 原始余弦相似度 | 未中心化原单位向量点积 $v_i^\top v_j$ |
| $\bar{S}_i$ | 节点全局亲和度 | $v_i^\top \mu$（第 $i$ 条旧记忆与全库的平均相似度） |
| $s_i$ | 旧状态校准分 | 单侧中心化内积 $(v_i - \mu)^\top(\bar{p} - \mu)$ |
| $u_i$ | 非负初始冲突分 | $s_i - \min_\ell s_\ell \ge 0$ |
| $\tau$ | 强关联阈值 | 非对角 $S_{ij}$ 的均值加 $2.0$ 倍总体标准差 |
| $E_{ij},\ D_i$ | 原始有向超额边权与出度 | 非自身 Top-5 内 $E_{ij}=\max(0, S_{ij}-\tau)$；$D_i = \sum_{j=1}^N E_{ij}$ |
| $\bar{D}_+$ | 活跃节点平均出度 | $\operatorname{mean}_{i:D_i>0} D_i$；无活跃节点或 $\bar{D}_+ \le 10^{-6}$ 时取 `1.0` |
| $\hat{E}_{ij},\ \hat{D}_i,\ \hat{L}_{\text{dir}}$ | 全局缩放图与拉普拉斯 | $\hat{E} = E / \bar{D}_+$，$\hat{D}_i = \sum_j \hat{E}_{ij}$，$\hat{L}_{\text{dir}} = \operatorname{diag}(\hat{D}) - \hat{E}$ |
| $f^{(0)}_i$ | 第一阶段无惩罚先验分 | $(I + \alpha \hat{L}_{\text{dir}}) f^{(0)} = u$ 的唯一解（$\alpha=1.0$） |
| $\mathcal{C}_M$ | 局部核验候选集 | 按 $f^{(0)}_i$ 降序（同分按 `memory_id` 升序）取前 $M=30$ 条（$N \le M$ 时为全部） |
| $P_{\text{con}, i}$ | 局部 NLI 矛盾概率 | 3 分类 NLI 模型对 $(q_{\text{text}}, m_{i,\text{text}})$ 输出的 `contradiction` 概率，$[0,1]$ |
| $d_i$ | 非矛盾吸收率 | $i \in \mathcal{C}_M$ 时为 $1 - P_{\text{con}, i}$；$i \notin \mathcal{C}_M$ 时为 $d_{\text{tail}} = 1.0$ |
| $f_{\text{post}, i}$ | 后验先验分 | $f^{(0)}_i / (1 + \beta d_i)$（$\beta=0.5$） |
| $\tilde{\hat{E}}_{ij}^{\text{up}},\ \tilde{\hat{D}}_i^{\text{up}},\ \tilde{\hat{L}}_{\text{dir}}^{\text{up}}$ | 证据上行 DAG 图（限 $\mathcal{C}_M$） | 对 $i, j \in \mathcal{C}_M$，$\tilde{\hat{E}}_{ij}^{\text{up}} = \max(0, d_i - d_j)\hat{E}_{ij}$，$\tilde{\hat{D}}_i^{\text{up}} = \sum_{j \in \mathcal{C}_M} \tilde{\hat{E}}_{ij}^{\text{up}}$，$\tilde{\hat{L}}_{\text{dir}}^{\text{up}} = \operatorname{diag}(\tilde{\hat{D}}^{\text{up}}) - \tilde{\hat{E}}^{\text{up}}$ |
| $f_i$ | 最终排序分 | $i \notin \mathcal{C}_M$ 显式冻结为 $f_{\text{post}, i}$；$i \in \mathcal{C}_M$ 解 $(I + \alpha \tilde{\hat{L}}_{\text{dir}}^{\text{up}}) f_{\mathcal{C}_M} = f_{\text{post}, \mathcal{C}_M}$ |

---

## 三、完整执行流程

流程分为**离线准备阶段**（仅依赖写入前的旧记忆库）和**在线 4 步检索阶段**（新记忆到达时执行）。

```mermaid
flowchart TD
    subgraph Offline["离线准备（仅依赖写入前旧记忆库）"]
        O1["冻结 BGE 编码并单位化旧记忆 -> v_1..v_N"]
        O2["计算旧库平均向量 mu"]
        O3["原始余弦 Top-5 超额截断 -> E_ij = max(0, S_ij - tau)"]
        O4["全局常数缩放 -> E_hat = E / D_bar_pos (D_bar_pos <= 1e-6 时取 1.0)"]
        O1 --> O2
        O1 --> O3 --> O4
    end

    subgraph Online["在线检索（新记忆到达）"]
        Q["新记忆正文 q_text"]
        S1["步骤 1：1 次 LLM 调用生成 4 条正面旧状态探针 -> BGE 编码取均值 p_bar（不重新单位化）"]
        S2["步骤 2：单侧中心化 s_i = (v_i - mu)^T (p_bar - mu) -> 平移得 u_i >= 0"]
        S3["步骤 3（Stage 1）：解 (I + alpha * L_hat_dir) f^(0) = u -> 取 Top-30 候选 C_M -> 仅对 C_M 算 NLI P_con -> f_post = f^(0) / (1 + beta * d)"]
        S4["步骤 4（Stage 2）：冻结尾部 i not in C_M；在 C_M 上按 max(0, d_i - d_j) * E_hat_ij 解 30x30 DAG 方程得 f"]
        Q --> S1 --> S2 --> S3 --> S4
        Q -->|"原文直传"| S3
    end

    O2 --> S2
    O4 --> S3
    O4 --> S4
```

### 离线准备：编码、有向强关联图与全局度标准化

1. 使用冻结 `BAAI/bge-base-en-v1.5`（CLS 池化、L2 单位化，校验有限性与单位模长容差 `1e-5`）编码全部 $N$ 条旧记忆并转为 `float64`，计算旧库均值 $\mu = \frac{1}{N}\sum_{i=1}^N v_i$。
2. 在未中心化原单位向量上计算非自身余弦相似度 $S_{ij} = v_i^\top v_j$ 与阈值 $\tau = \operatorname{mean}_{i \ne j}(S_{ij}) + 2.0\operatorname{std}_{i \ne j}(S_{ij})$；对每条记忆 $i$ 按降序（同分按 `memory_id` 升序）取至多 $k=5$ 个非自身邻居 $\mathcal{N}_i$，保留超额边权 $E_{ij} = \max(0, S_{ij}-\tau)$（对角线为 0）。当 $N \le 1$ 时返回全零矩阵（对应 `build_state_contrast_graph`）。
3. **活跃节点平均出度全局缩放**（对应 `scale_directed_graph`）：计算每个节点的原始出度 $D_i = \sum_{j=1}^N E_{ij}$，在活跃节点集合 $\{i : D_i > 0\}$ 上取平均：
   $$\bar{D}_+ = \begin{cases} \operatorname{mean}_{i : D_i > 0} D_i, & \exists i: D_i > 0 \text{ 且均值} > 10^{-6}, \\ 1.0, & \text{其他（退化图保护）}, \end{cases}
   \qquad \hat{E} = \frac{E}{\bar{D}_+}.$$

**明确区分：全局常数缩放 $\hat{E}=E/\bar{D}_+$ 不是行归一化。**
- 行归一化会逐行除以各自的 $D_i$，把仅有 1 条极弱边（如 $E_{ij}=0.01$）的节点强行放大到满权 `1.00`，破坏强弱边比例；
- 全局缩放用同一个全库正标量 $\bar{D}_+$ 除所有边，具有四条精确性质：① 孤立节点出度严格保持为 `0`；② 任意两条边权的相对比例 $E_{ij}/E_{kl} = \hat{E}_{ij}/\hat{E}_{kl}$ 100% 不变；③ 代数上等价于将旧版带量纲系数 $\lambda$ 替换为 $\lambda_{\text{eff}} = \alpha / \bar{D}_+$；④ 当取 $\alpha = 1.0$ 时，全库活跃节点的平均总出边权恰好为 `1.0`，与节点自身注入权重 `1` 形成自然的 1:1 平衡，无需按数据集规模重调 $\lambda$。

### 在线步骤 1：单次 LLM 生成四条旧状态探针

使用 `ANCHORED_FOUR_DIM_PROMPT` 对新记忆正文 $q_{\text{text}}$ 发起 1 次 LLM 请求，返回严格 JSON 格式的 4 条非空肯定旧状态陈述句（同语种、每条不超过 30 词，避免 `not / never / no longer` 等显式否定词，覆盖：(a) 被取代或相反的状态、(b) 规则与实例的冲突、(c) 失去前提的计划或依赖、(d) 不相容的条件或情境）。用同一冻结 BGE 编码并 L2 单位化得 $p_1,\dots,p_4$，计算等权算术平均 $\bar{p} = \frac{1}{4}\sum_{m=1}^4 p_m$（**不做重新单位化**）。不计算新记忆原句的双塔向量对比分。

### 在线步骤 2：单侧旧库中心化与非负平移

遵循 Hara et al.（AAAI 2015）式（3）–（4）与 Suzuki et al.（EMNLP 2013）的全局中心化去偏（不重新 L2 归一化），计算：
$$s_i = (v_i - \mu)^\top(\bar{p} - \mu) = v_i^\top \bar{p} - \bar{S}_i - \bar{p}^\top \mu + \mu^\top \mu, \qquad u_i = s_i - \min_{1 \le \ell \le N} s_\ell \ge 0.$$
由于不做重新单位化，四探针先分别中心化再平均与先平均再中心化严格相等；查询侧公共常数 $-\bar{p}^\top \mu + \mu^\top \mu$ 在减去 $\min_\ell s_\ell$ 时自动抵消，净作用是从 $v_i^\top \bar{p}$ 中扣除节点自身背景中心度 $\bar{S}_i = v_i^\top \mu$。平移后的 $u_i \ge 0$ 保证后续除以 $1 + \beta d_i \ge 1$ 永远单调降分。

### 在线步骤 3（Stage 1）：先验图平滑与局部 NLI 吸收观测

1. 以锁定无量纲权重 $\alpha = 1.0$ 求解无惩罚先验方程（此时不依赖 NLI）：
   $$(I + \alpha \hat{L}_{\text{dir}}) f^{(0)} = u.$$
2. 按 $f^{(0)}_i$ 降序（同分按 `memory_id` 升序）选出前 $M = 30$ 条候选构成 $\mathcal{C}_M$（$N \le M$ 时取全部）。
3. 仅对 $\mathcal{C}_M$ 中的至多 30 个文本对 $(q_{\text{text}}, m_{i,\text{text}})$ 调用一次冻结 3 分类 NLI 模型 `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`，运行时动态解析 `id2label` 读取 `contradiction` 类概率 $P_{\text{con}, i} \in [0, 1]$（不使用 `entailment` 或 `neutral` 概率，保持与旧版相同的 `LocalNLIScorer` 接口）。
4. 定义非矛盾吸收率并计算**度无关后验先验** $f_{\text{post}}$（$\beta = 0.5$，$d_{\text{tail}} = 1.0$）：
   $$d_i = \begin{cases} 1 - P_{\text{con}, i}, & i \in \mathcal{C}_M, \\ d_{\text{tail}} = 1.0, & i \notin \mathcal{C}_M, \end{cases}
   \qquad f_{\text{post}, i} = \frac{f^{(0)}_i}{1 + \beta d_i}.$$

### 在线步骤 4（Stage 2）：$\mathcal{C}_M$ 上的证据上行 DAG 后验吸收游走

1. **显式冻结尾部节点**：对所有 $i \notin \mathcal{C}_M$，直接置 $f_i = f_{\text{post}, i}$。
2. **仅在 $\mathcal{C}_M \times \mathcal{C}_M$ 上构造证据上行边权**（对角线为 0）：
   $$\tilde{\hat{E}}_{ij}^{\text{up}} = \max(0, d_i - d_j)\,\hat{E}_{ij}, \qquad i, j \in \mathcal{C}_M.$$
   因为 $d_i - d_j = P_{\text{con}, j} - P_{\text{con}, i}$，只有当邻居 $j$ 的 NLI 矛盾概率严格高于自身 $i$ 时才保留单向借分边；同一置信度或指向更低矛盾概率邻居的边权严格归零。
3. **求解 $30 \times 30$ 线性方程组**（与 Stage 1 共享 $\alpha = 1.0$，零新增自由参数）：
   $$(I + \alpha \tilde{\hat{L}}_{\text{dir}}^{\text{up}}) f_{\mathcal{C}_M} = f_{\text{post}, \mathcal{C}_M},$$
   等价于逐点平衡式：
   $$f_i = \frac{f_{\text{post}, i} + \alpha \sum_{j \in \mathcal{C}_M} \tilde{\hat{E}}_{ij}^{\text{up}} f_j}{1 + \alpha \tilde{\hat{D}}_i^{\text{up}}}, \qquad i \in \mathcal{C}_M.$$
   按最终得分 $f_i$ 降序（同分按 `memory_id` 升序）输出候选排序。

---

## 四、数学性质与严谨边界证明

记 Stage 1 系数矩阵 $A_1 = I + \alpha \hat{L}_{\text{dir}}$，Stage 2 限 $\mathcal{C}_M$ 上的系数矩阵 $A_2 = I + \alpha \tilde{\hat{L}}_{\text{dir}}^{\text{up}}$。下面四条性质均直接由公式推出，并严格标明前提与边界。

### 性质 1：严格 M-矩阵、唯一非负解、Jacobi 收敛与精确 DAG 求解

- **证明**：对 $A_1$ 的任意行 $i$，对角元为 $1 + \alpha \hat{D}_i > 0$，非对角元均为 $-\alpha \hat{E}_{ij} \le 0$，且行对角占优量恒为：
  $$(A_1)_{ii} - \sum_{j \ne i} |(A_1)_{ij}| = 1 > 0.$$
  同理，$A_2$ 在 $\mathcal{C}_M$ 上的每行对角占优量恒为 $1 > 0$。因此 $A_1$ 和 $A_2$ 均为严格行对角占优 M-矩阵，必然可逆且 $A_1^{-1} \ge 0,\ A_2^{-1} \ge 0$。由 $u \ge 0$ 得 $f^{(0)} = A_1^{-1} u \ge 0$，进而 $f_{\text{post}} \ge 0$ 且 $f_{\mathcal{C}_M} = A_2^{-1} f_{\text{post}, \mathcal{C}_M} \ge 0$。同时严格行对角占优保证大库 Stage 1 的 Jacobi 迭代谱半径严格小于 1，必定收敛。
- **Stage 2 严格无环（DAG）**：$\tilde{\hat{E}}_{ij}^{\text{up}} > 0 \implies d_i > d_j$。若存在有向环 $i_1 \to i_2 \to \cdots \to i_r \to i_1$，将导出 $d_{i_1} > d_{i_2} > \cdots > d_{i_r} > d_{i_1}$ 的矛盾。因此按 $d_i$ 非降序重排 $\mathcal{C}_M$ 后 $A_2$ 是下三角矩阵（对角元均为 $1 + \alpha \tilde{\hat{D}}_i^{\text{up}} \ge 1$），可按拓扑序 $O(Mk)$ 精确回代（实测在 110k 规模 MS MARCO 上 $30 \times 30$ 求解仅需 `0.38 ms`，最大残差 `1.39e-15`）。

### 性质 2：高置信真冲突零回拉（含部分置信度的精确边界）

- **结论**：若候选 $i \in \mathcal{C}_M$ 是其 $\mathcal{C}_M$ 内出边邻居中的 $d$ 局部最小值（特别地，当 $P_{\text{con}, i} = 1$ 即 $d_i = 0$ 时必然成立），则对一切 $j \in \mathcal{C}_M$ 都有 $\max(0, d_i - d_j) = 0$，从而 $\tilde{\hat{D}}_i^{\text{up}} = 0$，代入平衡式得：
  $$f_i = f_{\text{post}, i} \quad \text{（零回拉）}.$$
- **精确边界（不可笼统声称所有 $P_{\text{con}} \ge 0.5$ 金标 0% 掉分）**：如果某条**部分置信**金标 $i$（$0.5 \le P_{\text{con}, i} < 1$，即 $0 < d_i \le 0.5$）恰好连向一个分值更低但 NLI 矛盾概率更高的邻居 $j \in \mathcal{C}_M$（$d_j < d_i$，例如 $P_{\text{con}, j} \approx 1$），那么 $\tilde{\hat{E}}_{ij}^{\text{up}} > 0$ 会把 $f_i$ 略微拉向 $f_j$。实测核验完全吻合这一边界：
  - STALE V2（400 场景）上，$d < 0.5$ 的 1,202 条金标中仅 **`2.1%`（25/1,202）** 出现 `f_new / f_post < 0.999`（最小值 `0.98571`，均值 `1.00153`），相对旧版静态耦合的 `84.9%`（均值 `0.9598`）消除了 95% 以上的副作用 1，且在 $d_i = 0$ 处严格为 `0%`；
  - MS MARCO 100 上，278 条 $d < 0.5$ 金标中 **`0/278`** 低于 `0.999`（最小值 `0.99953`，均值 `1.00040`）。

### 性质 3：常场一致性与凸包不反超界（精确前提）

- **证明**：因 $\tilde{\hat{L}}_{\text{dir}}^{\text{up}} \mathbf{1} = 0$，故 $A_2 \mathbf{1} = \mathbf{1}$。配合 $A_2^{-1} \ge 0$ 可得 $A_2^{-1} \mathbf{1} = \mathbf{1}$，即 $A_2^{-1}$ 是**行随机矩阵**（每行非负且行和为 1）。特别地，若 $\mathcal{C}_M$ 内后验先验恒为常数 $c$，则 $f_i = c$ 恒成立（常场一致性）。
- **上行祖先凸包界**：由 DAG 拓扑归纳，每个 $f_i$（$i \in \mathcal{C}_M$）都是 $f_{\text{post}, i}$ 与其严格更高置信度出边邻居 $f_j$（$d_j < d_i$）的凸组合。记 $\mathcal{A}(i) \subseteq \mathcal{C}_M$ 为从 $i$ 出发沿证据上行边可达的节点集合（含 $i$ 自身），则必然满足：
  $$f_i \le \max_{k \in \mathcal{A}(i)} f_{\text{post}, k}.$$
- **精确前提边界**：上述不等式保证——**一个靠上行借分的干扰项 $i$，绝不可能反超其自身可达上行祖先中后验先验最高的那条高置信真冲突 $g$**（若 $g$ 为 $d$ 的局部最小值，则 $f_g = f_{\text{post}, g}$；只要 $f_{\text{post}, i} < f_{\text{post}, g}$ 且所有中间祖先得分均不超过 $f_{\text{post}, g}$，就严格有 $f_i < f_g$；若 $f_{\text{post}, i} = f_{\text{post}, g}$，则取等号而非严格小于）。**不要过度表述为“干扰项绝不能反超任何冲突”**：如果某条未受提升的无关低分冲突 $g' \notin \mathcal{A}(i)$ 满足 $f_{\text{post}, g'} < f_{\text{post}, g}$，干扰项 $i$ 借 $g$ 的分仍有可能越过 $g'$（这正是实际数据中需配合关注 `compat@3` 与 `s_par@3` 的原因）。

### 性质 4：无条件零尾部悬崖（比任何条件化表述更强）

- **前提**：$u \ge 0$、$d_k = 1 - P_{\text{con}, k} \in [0, 1]$（$k \in \mathcal{C}_M$）、$d_{\text{tail}} = 1.0$、$\beta \ge 0$、Stage 2 显式冻结 $f_t = f_{\text{post}, t}$（$t \notin \mathcal{C}_M$）。
- **证明**：
  1. 由性质 1，$f^{(0)} \ge 0$；由 $\mathcal{C}_M = \operatorname{Top-}M(f^{(0)})$，有 $\min_{k \in \mathcal{C}_M} f^{(0)}_k \ge \max_{t \notin \mathcal{C}_M} f^{(0)}_t \ge 0$。
  2. 对所有 $k \in \mathcal{C}_M$，有 $d_k \le 1.0 = d_{\text{tail}} \implies 1 + \beta d_k \le 1 + \beta d_{\text{tail}}$，因此：
     $$\min_{k \in \mathcal{C}_M} f_{\text{post}, k} = \min_{k \in \mathcal{C}_M} \frac{f^{(0)}_k}{1 + \beta d_k} \ge \frac{\min_{k \in \mathcal{C}_M} f^{(0)}_k}{1 + \beta d_{\text{tail}}} \ge \frac{\max_{t \notin \mathcal{C}_M} f^{(0)}_t}{1 + \beta d_{\text{tail}}} = \max_{t \notin \mathcal{C}_M} f_{\text{post}, t}.$$
  3. 由性质 3，$A_2^{-1}$ 是行随机矩阵，所以任意 $i \in \mathcal{C}_M$ 的 $f_i$ 是 $\{f_{\text{post}, k} : k \in \mathcal{C}_M\}$ 的凸组合，故 $\min_{i \in \mathcal{C}_M} f_i \ge \min_{k \in \mathcal{C}_M} f_{\text{post}, k}$。
  4. 结合显式冻结 $f_t = f_{\text{post}, t}$（$t \notin \mathcal{C}_M$），直接得到**无条件成立**的零尾部悬崖不等式：
     $$\min_{i \in \mathcal{C}_M} f_i \ge \max_{t \notin \mathcal{C}_M} f_t.$$
- **设计说明**：把 Stage 2 限制在 $\mathcal{C}_M \times \mathcal{C}_M$ 并显式冻结尾部，是一个**主动设计选择**（而非由 $d_{\text{tail}} = 1.0$ 自动推出，因为若放开尾部节点参与 Stage 2，尾部到 $\mathcal{C}_M$ 的边满足 $d_t - d_j = 1 - d_j > 0$，尾部反而会借分越过 $\mathcal{C}_M$）。该选择同时换取了无条件零尾部悬崖与 $O(Mk)$ 的 Stage 2 求解开销。全部 STALE V2 400 场景和 MS MARCO 100 查询实测尾部越界数均为 `0`。

### 客观边界与假设说明

1. **理论保证的范围**：上述四条性质严格保证数值稳定性、零回拉（$d_i$ 局部最小处）、可达上行祖先不反超和无条件零尾部悬崖；但超参数取值（$k=5,\ \sigma_{\text{edge}}=2.0,\ \alpha=1.0,\ M=30,\ d_{\text{tail}}=1.0,\ \beta=0.5$）是结合任务特性确定的简洁锁定值，并非由理论唯一导出。
2. **仅使用 `P_con` 的权衡**：`si_pa_ud_graph` 只读取 `P_con`，不引入 `P_ent` 或 `P_neu`，保持与 `LocalNLIScorer` 接口一致且与 `SI_post_a1.0` 严格同信号对比。这使高置信同源改写在无图先验阶段外仍可能沿上行边向同源金标借分（受性质 3 不反超界限制；在 MS MARCO 100 上 `same_source_para@3` 为 `3`，低于旧版 `nli_absorbing_graph` 的 `11` 和无图的 `4`，且未挤掉任何金标）。
3. **数据集结构影响模块贡献比例**：在隐式冲突与泛化背景并存的记忆库（STALE V2）上，四个模块与两阶段机制全部带来显著正收益；在以显式矛盾与高余弦同源改写为主的事实库（MS MARCO 100）上，收益主要由 NLI 吸收项和四维探针驱动，旧库中心化在该库上与不去中心化统计无显著差异（详见第六节实测 $\bar{S}_i$ 证据）。

---

## 五、可手算数值算例（4 条记忆验证）

下面构造一个包含 4 条旧记忆的简化算例（所有中间值与结果均经 `.venv\Scripts\python.exe` 按 `float64` 精确核验至小数点后 4 位），在同一组输入下直观比较 **旧版静态耦合 `nli_absorbing_graph`**、**图后 NLI 重排 `SI_post_a1.0`** 与 **本方法 `si_pa_ud_graph`**。

**新记忆 $q_{\text{text}}$**：“医生要求我接下来六周左手腕绝对不能承重。”

**4 条旧记忆与有向超额边权**（假定 $\mu^\top \mu = 0.45$，$\bar{p}^\top \mu = 0.40$，故公共常数 $-\bar{p}^\top \mu + \mu^\top \mu = +0.05$；假定 $\min_\ell s_\ell = s_4 = -0.10$，故 $u_i = s_i + 0.10$）：
- $M_1$（显式冲突，高置信）：与 $M_3$ 同属训练/手腕话题，存在指向相容干扰 $M_3$ 的强出边 $E_{13} = 0.20$（$D_1 = 0.20$）；
- $M_2$（隐式冲突，NLI 漏判）：字面未提手腕，强连向 $M_1$，有 $E_{21} = 0.30$（$D_2 = 0.30$）；
- $M_3$（同话题相容干扰）：含较多高频词（$\bar{S}_3 = 0.47$），弱连向 $M_1$，有 $E_{31} = 0.10$（$D_3 = 0.10$）；
- $M_4$（无关日常记忆，孤立节点）：无强出边（$D_4 = 0.00$），且在 Stage 1 未进入 Top-3。

**Step 0 — 全局常数缩放（明显区别于行归一化）**：
3 个活跃节点的出度各不相同（$0.20,\ 0.30,\ 0.10$），平均出度为 $\bar{D}_+ = (0.20+0.30+0.10)/3 = 0.20$。除以 $\bar{D}_+ = 0.20$ 得：
$$\hat{E}_{13} = 1.00,\qquad \hat{E}_{21} = 1.50,\qquad \hat{E}_{31} = 0.50,\qquad \hat{D}_4 = 0.00.$$
各边相对比例 $0.30 : 0.20 : 0.10 = 1.50 : 1.00 : 0.50$ 完整保留，孤立节点 $M_4$ 严格保持为 `0.00`。

**Step 1–3 — 中心化初分 $u_i$、Stage 1 先验平滑 $f^{(0)}_i$（$\alpha=1.0$）与 NLI 观测（$M=3,\ \beta=0.5$）**：

| 记忆 | $\bar{S}_i$ | $v_i^\top \bar{p}$ | $s_i$ | $u_i$ | Stage 1 $f^{(0)}_i$ | NLI $P_{\text{con}, i}$ | $d_i$ | $f_{\text{post}, i}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $M_1$（显式冲突） | 0.44 | 0.60 | +0.21 | 0.3100 | **0.2900** | 0.96 | 0.04 | **0.2843** |
| $M_2$（隐式冲突，NLI 漏判） | 0.45 | 0.48 | +0.08 | 0.1800 | **0.2460** | 0.16 | 0.84 | **0.1732** |
| $M_3$（同话题相容干扰） | 0.47 | 0.58 | +0.16 | 0.2600 | **0.2700** | 0.02 | 0.98 | **0.1812** |
| $M_4$（无关记忆，Top-3 外） | 0.46 | 0.31 | −0.10 | 0.0000 | **0.0000** | — | 1.00 | **0.0000** |

手算核对 Stage 1：$f^{(0)}_1 = (0.31 + f^{(0)}_3)/2$、$f^{(0)}_3 = (0.26 + 0.5 f^{(0)}_1)/1.5$，联立精确解得 $f^{(0)}_1 = 0.2900$、$f^{(0)}_3 = 0.2700$；再代入 $f^{(0)}_2 = (0.18 + 1.5 \times 0.29)/2.5 = 0.2460$；$f^{(0)}_4 = 0.0000$。按 $f^{(0)}$ 选出 Top-3 $\mathcal{C}_3 = \{M_1, M_2, M_3\}$，$M_4$ 落在尾部取 $d_{\text{tail}} = 1.00$。

**Step 4 — Stage 2 证据上行 DAG 求解（限 $\mathcal{C}_3$，冻结 $M_4$）**：
- $\tilde{\hat{E}}_{13}^{\text{up}} = \max(0, 0.04 - 0.98) \times 1.00 = 0.00$（**切断 $M_1 \to M_3$ 回拉边**）；
- $\tilde{\hat{E}}_{21}^{\text{up}} = \max(0, 0.84 - 0.04) \times 1.50 = 1.20$；
- $\tilde{\hat{E}}_{31}^{\text{up}} = \max(0, 0.98 - 0.04) \times 0.50 = 0.47$。

按 DAG 拓扑序 $M_1 \to \{M_2, M_3\}$ 直接回代（未舍入中间值计算，保留 4 位小数）：
- $f_1 = f_{\text{post}, 1} = 0.2900 / 1.02 = \mathbf{0.2843}$（相对 `f_post_1` **0.00% 回拉**）；
- $f_2 = (0.173239 + 1.20 \times 0.284314) / (1 + 1.20) = 0.514416 / 2.20 = \mathbf{0.2338}$；
- $f_3 = (0.181208 + 0.47 \times 0.284314) / (1 + 0.47) = 0.314836 / 1.47 = \mathbf{0.2142}$；
- $f_4 = f_{\text{post}, 4} = \mathbf{0.0000}$（显式冻结，零尾部悬崖）。

**各打分方案对比（精确到小数点后 4 位）**：

| 打分方案 | $M_1$（显式） | $M_2$（隐式） | $M_3$（相容干扰） | $M_4$（无关） | 排序 | 暴露/修复的问题 |
|---|---:|---:|---:|---:|---|---|
| 去图 `w/o Directed Graph`（$u_i/(1+0.5d_i)$） | 0.3039 | 0.1268 | 0.1745 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | NLI 漏判 $M_2$，无图救不回 |
| 去 NLI `w/o NLI`（Stage 1 $f^{(0)}_i$） | 0.2900 | 0.2460 | 0.2700 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | 相容项 $M_3$ 未受压制 |
| 旧版静态耦合 `nli_absorbing_graph`（$\lambda=2.5$） | 0.2657 | 0.1748 | 0.1876 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | $M_1$ 被 $M_3$ 反拉低 **−8.37%**（对照 `f_post_old_1=0.2899`）；且 $M_2 < M_3$ |
| 图后 NLI 重排 `SI_post_a1.0` | 0.2843 | 0.1732 | 0.1812 | 0.0000 | $M_1 > M_3 > M_2 > M_4$ | $M_1$ 无回拉，但漏判 $M_2$ 仍压在 $M_3$ 之下 |
| **本方法 `si_pa_ud_graph`（$\alpha=1.0$）** | **0.2843** | **0.2338** | **0.2142** | **0.0000** | **$M_1 > M_2 > M_3 > M_4$** | **$M_1$ 零回拉，$M_2$ 反超 $M_3$，$M_3 < M_1$ 严守不反超界** |

注：旧版 `nli_absorbing_graph` 的无惩罚先验解为 $f^{(0)}_{\text{old}} = (0.2957,\ 0.2296,\ 0.2671,\ 0.0000)$，对应 $f_{\text{post, old}, 1} = 0.295714 / 1.02 = 0.289916$，故 $M_1$ 的 `f_old / f_post_old = 0.265656 / 0.289916 = 0.9163`（相对下降 `8.37%`）；而在 `si_pa_ud_graph` 中，$M_1$ 的 `f / f_post = 1.0000`，同时 $M_3$ 虽靠 $M_3 \to M_1$ 弱边上行借分从 `0.1812` 升至 `0.2142`，仍严格低于其上行祖先 $M_1$（`0.2142 < 0.2843`，而 $M_2$ 升至 `0.2338` 反超 $M_3$（`0.2142`））。

---

## 六、已核验基准结果汇总

> **存档状态说明**：以下 `si_pa_ud_graph` 指标来自服务器 `pro6000` 只读核验运行（复用哈希校验冻结向量、四维探针与 FP32 NLI 缓存，`pytrec_eval` 误差 `< 1e-12`，全部 NLI 臂 `cliff = 0`），**尚未在仓库 `runs/experiments/` 中归档为正式实验快照，也尚未生成对应的独立 `reports/` 报告文件**。差值列统一采用 **`主方法 − 对照臂`**（正值表示 `si_pa_ud_graph` 更高）。

### 6.1 STALE V2（统一全量：400 场景 / 107,708 条记忆 / 2,218 条金标冲突）

#### （1）主实验表（6 个标准基线 + `si_pa_ud_graph`）

| 方法 | R@3 | R@5 | R@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 8.79% | 13.17% | 20.74% | 0.1868 |
| BGE Dense | 15.64% | 25.38% | 47.93% | 0.3970 |
| Hybrid (BM25 + Dense RRF) | 14.02% | 22.77% | 38.73% | 0.3305 |
| SparseCL (ArguAna) | 15.69% | 25.56% | 48.15% | 0.3986 |
| SparseCL (MS MARCO) | 21.73% | 30.70% | 44.14% | 0.4298 |
| SparseCL (HotpotQA) | 11.50% | 16.77% | 23.49% | 0.2313 |
| **`si_pa_ud_graph`（主方法）** | **42.02%** | **61.99%** | **86.02%** | **0.8265** |

> **子集核对与非盲披露**：`si_pa_ud_graph` 在锁定开发集 `Dev 30` 上为 `R@10 89.60% / NDCG@10 0.8729`，在 `Holdout 370` 上为 `R@10 85.72% / NDCG@10 0.8227`（无过拟合反转）。但需如实披露：`Holdout 370` 虽未参与 `SI-PA-UD` 选择，却在此前仓库历史探索中被检视过，**不属于从未接触的盲测集**。

#### （2）4 核心模块消融表

| 配置 | R@3 | R@5 | R@10 | NDCG@10 | `主方法 − 对照` ΔNDCG@10（Holm `p`） |
|---|---:|---:|---:|---:|---|
| **`si_pa_ud_graph`（完整主方法）** | **42.02%** | **61.99%** | **86.02%** | **0.8265** | — |
| w/o 4D Probes（通用冲突四改写） | 39.13% | 57.30% | 78.72% | 0.7599 | +0.0666（`1.36e-17`） |
| w/o Bank Centering（去旧库中心化） | 41.79% | 59.69% | 83.36% | 0.8069 | +0.0196（`0.0040`） |
| w/o Directed Graph（去有向图传播） | 41.48% | 59.83% | 82.15% | 0.7975 | +0.0290（`1.92e-18`） |
| w/o NLI（$\beta=0$，仅 Stage 1 先验） | 32.42% | 50.99% | 83.14% | 0.7361 | +0.0903（`1.53e-32`） |

#### （3）机制对照表（2 行紧凑对照）

| 对照机制 | R@3 | R@5 | R@10 | NDCG@10 | `主方法 − 对照` ΔNDCG@10（Holm `p`）与关键变化 |
|---|---:|---:|---:|---:|---|
| Post-graph NLI（`SI_post_a1.0`） | 41.79% | 60.64% | 84.58% | 0.8154 | +0.0111（`6.26e-10`），Top-10 净增 +32 条金标 |
| Old static coupling（`nli_absorbing_graph`） | 41.34% | 61.05% | 84.90% | 0.8128 | +0.0137（`6.13e-11`），`compat@3: 212 → 194` |

> 附注（全局度标准化单项核查）：去掉全局缩放、退回 $\lambda=2.5$ 的上行 DAG 变体为 `42.11% / 61.59% / 85.57% / 0.8246`（`主方法 − 该变体 = +0.0019`，`Holm p = 0.0055`）。注：显示均值均经 4 位小数舍入，差值与 `p` 值按未舍入逐查询结果计算（20,000 次分层 Bootstrap + 双侧 Wilcoxon Holm-Bonferroni）。

---

### 6.2 MS MARCO 100 零调参迁移（110,591 条可检索文档 / 100 查询 / 300 金标）

#### （1）主实验表（6 个标准基线 + `si_pa_ud_graph`）

| 方法 | R@3 | R@5 | R@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 32.33% | 94.33% | 97.00% | 0.6023 |
| BGE Dense | 32.33% | 91.67% | 97.67% | 0.6016 |
| Hybrid (BM25 + Dense RRF) | 32.67% | 93.67% | 99.00% | 0.6128 |
| SparseCL (ArguAna) | 39.33% | 72.67% | 86.33% | 0.6180 |
| SparseCL (MS MARCO，同域训练) | 84.33% | 94.00% | 96.00% | 0.9289 |
| SparseCL (HotpotQA) | 79.00% | 86.00% | 90.67% | 0.8650 |
| **`si_pa_ud_graph`（零调参迁移）** | **90.00%** | **93.33%** | **95.33%** | **0.9395** |

相对同域训练的 `SparseCL (MS MARCO)`，`si_pa_ud_graph` 的 `R@3` 高 `+5.67 pp`（`p = 0.0261`），`NDCG@10` 高 `+0.0107`（统计持平，`p = 0.173`）；图求解总耗时从旧版 `15.74 ms`（`8.92 + 6.82 ms`，共 `291` 步 Jacobi）降至 **`3.25 ms`**（Stage 1 `2.87 ms / 40` 步 + Stage 2 `0.38 ms`，提速 **4.8 倍**），局部 NLI 调用量不变（$O(M=30)$）。

#### （2）4 核心模块消融表

| 配置 | R@3 | R@5 | R@10 | NDCG@10 | `主方法 − 对照` ΔNDCG@10（`p`）与说明 |
|---|---:|---:|---:|---:|---|
| **`si_pa_ud_graph`（完整主方法）** | **90.00%** | **93.33%** | **95.33%** | **0.9395** | — |
| w/o 4D Probes（通用冲突四改写） | —（无改写缓存） | — | — | — | — |
| w/o Bank Centering（去旧库中心化） | 90.67% | 93.67% | 96.67% | 0.9487 | -0.0092（`p = 0.206`），无显著差异 |
| w/o Directed Graph（去有向图传播） | 90.00% | 92.67% | 94.33% | 0.9342 | +0.0054（`p = 0.160`），`R@10 +1.00 pp` |
| w/o NLI（$\beta=0$，仅 Stage 1 先验） | 54.67% | 90.33% | 93.67% | 0.7401 | +0.1995（`p = 2.43e-13`） |

> **为什么旧库中心化在 STALE V2 显著有效，在 MS MARCO 上与不去中心化统计无显著差异？** 实测节点全局亲和度 $\bar{S}_i = v_i^\top \mu$ 显示：在 MS MARCO 上，干扰项与真冲突的背景中心度几乎相同甚至更低（`same_source_para` 均值 **`0.3787`** $\approx$ 金标 **`0.3780`**，`cross_source_contra` 均值 **`0.3610`** $<$ 金标 **`0.3780`**），中心化无法拉开二者；而在 STALE V2 上，泛化日常背景的 $\bar{S}_i$ 明显高于真冲突（`other` 均值 **`0.4938`** $>$ 金标 **`0.4504`**），因此扣掉 $\bar{S}_i$ 带来显著收益（`+0.0196, Holm p = 0.0040`）。

#### （3）机制对照表（2 行紧凑对照）

| 对照机制 | R@3 | R@5 | R@10 | NDCG@10 | `主方法 − 对照` ΔNDCG@10 与关键变化 |
|---|---:|---:|---:|---:|---|
| Post-graph NLI（`SI_post_a1.0`） | 90.00% | 93.33% | 95.00% | 0.9376 | +0.0019（`95% CI [+0.0001, +0.0055]`，`4W/96T/0L`） |
| Old static coupling（`nli_absorbing_graph`） | 86.00% | 90.67% | 95.67% | 0.9219 | +0.0176（`p = 0.251`），`R@3 +4.00 pp` |

> 附注（全局度标准化单项核查）：去掉全局缩放、退回 $\lambda=2.5$ 的上行 DAG 变体为 `88.00% / 92.67% / 95.67% / 0.9325`（`主方法 − 该变体 = +0.0070`），说明活跃节点平均出度缩放有效消除了高聚簇语料下的 Stage 1 过平滑，使有向图相对 `w/o Directed Graph` 由旧版 `-0.0123` 转为净正 `+0.0054`。

---

## 七、锁定参数汇总

| 项目 | 锁定取值（对应 `memory_retrieval/bipolar_graph.py` 与 `memory_retrieval/nli.py`） |
|---|---|
| 方法标识 | `SI_PA_UD_METHOD = "si_pa_ud_graph"`（`MAIN_METHOD`） |
| 双塔编码器 | 冻结 `BAAI/bge-base-en-v1.5`（CLS 池化、L2 单位化；图与中心化转 `float64`） |
| 探针生成 | 1 次 LLM 调用（`ANCHORED_FOUR_DIM_PROMPT`），4 条正面旧状态陈述，均值不重新单位化 |
| 中心化与初分 | 单侧旧库中心化 $(v_i - \mu)^\top(\bar{p} - \mu)$，减库内最小值平移为 $u_i \ge 0$（无新记忆原句向量分） |
| 有向图与全局缩放 | 原单位向量余弦；非自身 Top-$k=5$；阈值 $\tau = \operatorname{mean}+2.0\operatorname{std}$（总体标准差）；超额边权 $E_{ij}=\max(0, S_{ij}-\tau)$；全局常数缩放 $\hat{E}=E/\bar{D}_+$（$\bar{D}_+ \le 10^{-6}$ 时回退 `1.0`），不做行归一化 |
| Stage 1 先验平滑与 NLI | $(I + \alpha \hat{L}_{\text{dir}}) f^{(0)} = u$（$\alpha=1.0$）；稳定取 Top-$M=30$；冻结 3 分类 NLI `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`（动态解析 `id2label`，仅用 `P_con`，`d_i = 1 - P_con`，$d_{\text{tail}} = 1.0$）；$f_{\text{post}, i} = f^{(0)}_i / (1 + \beta d_i)$（$\beta = 0.5$） |
| Stage 2 证据上行 DAG | 显式冻结 $i \notin \mathcal{C}_M$（$f_i = f_{\text{post}, i}$）；仅在 $\mathcal{C}_M \times \mathcal{C}_M$ 上设 $\tilde{\hat{E}}_{ij}^{\text{up}} = \max(0, d_i - d_j)\hat{E}_{ij}$ 并求解 $(I + \alpha \tilde{\hat{L}}_{\text{dir}}^{\text{up}}) f_{\mathcal{C}_M} = f_{\text{post}, \mathcal{C}_M}$（共享 $\alpha=1.0$） |

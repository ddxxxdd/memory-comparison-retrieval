# 写入时的四维违例探针、旧库中心性校准与一步正向图扩散

> **旧版方法设计（2026-12-04）。** 以下正文、公式和结果按原版保留，其中“当前”指当时的版本。现行设计见[新旧状态对照检索（线性余弦、四探针均值版）](state_contrast_mean_probes_method.zh.md)。

截至 2026-12-04，当前方法为三步：**用四维违例探针寻找可能失效的旧状态，用旧库中心性校准直接匹配分，再从校准后的正分种子做一步图扩散。** 三步分别处理检索方向、库内普遍相似倾向和探针覆盖不全的问题。一次逻辑 LLM 请求只生成四条探针；后两步使用冻结向量和旧库统计，不增加 LLM 调用或训练模型。[实验总览](../reports/stale_v2_paper_results.zh.md) · [效率报告](../reports/stale_v2_method_efficiency_summary.zh.md)

## 1. 研究问题与输入输出

当新记忆写入时，从所属场景的旧记忆库中检索出**与新记忆冲突，或因新记忆成立而失效的旧记忆**，在给定候选预算内尽量找全目标，并减少无关记忆和相容干扰项的占位。

输入是新记忆正文 $q$ 与该场景的旧记忆集合 $\mathcal M=\{m_1,\ldots,m_N\}$。输出是按分数排序的 Top-$K$ 旧记忆，主要评估 $K=10$。每个场景单独建图和检索，不混入其他场景的旧记忆。

冲突与失效包含事实不相容和持续状态、计划或依赖的失效。新地址取代旧默认地址会使旧默认设置失效，但不能据此否认以前在旧地址发生过的事件。主体、适用时间及限制条件必须对齐。[完整研究问题](research_problem_and_objectives.md)

LLM 的输入只有新记忆正文，不读取旧库、金标、官方解释、T1/T2 类别或目标数量。图与排名使用旧记忆正文的冻结向量；记忆 ID 仅用于定位及同分排序。金标只在离线评估中使用。输出仍是待核查候选，算法不执行最终冲突判定、删除或写回。

## 2. 问题挑战与对应机制

| 问题挑战 | 解决逻辑 | 能解释什么，不能保证什么 |
|---|---|---|
| 新记忆描述新状态，直接按相似度搜索可能优先找到同话题相容记录 | 四维违例探针把检索方向转为“哪些旧陈述可能因新事实成立而失效” | 跨越一部分新旧表述差异；不保证猜全私人旧事，也不保证每条生成语义正确 |
| 有些旧记忆与库内许多记录都较相似，较高探针分可能混有这种普遍相似倾向 | 用候选对整个旧库的平均相似度校准初分，按校准分重新选种和传播 | 在原匹配分之外考虑库内背景；不把低中心性当作冲突证据，不承诺过滤所有相容项 |
| LLM 不读取旧库，四条探针会漏掉具体活动与依赖 | 利用旧库近邻与高分种子的联系，为直接匹配不足的候选补充一次邻域支持 | 可能找回同源失效记忆；相似邻居也可能相容，因此需要同时核验收益和误推 |

已有 BM25、Dense、Hybrid 和 SparseCL 等基线提供词面或表示空间中的匹配信号，但检索分本身不是冲突判断。本方法的假设是：面向失效旧状态的检索线索、库内背景校准和局部邻接支持可以互补。是否有效由同场景排名对照检验，不能由这条解释直接推导出泛化保证。

```mermaid
flowchart LR
    Q[新记忆正文] --> L[一次 LLM 生成四维违例探针]
    L --> R[冻结编码器匹配：取四探针最大余弦]
    B[场景旧库单位向量] --> R
    B --> H[计算旧库均值与中心性]
    R --> C[中心性校准初分]
    H --> C
    C --> Z[按校准分选择 Top-5 正分种子]
    B --> P[有向 Top-5 正余弦邻居图]
    Z --> F[一步正扩散与直接分融合]
    P --> F
    C --> F
    F --> K[Top-10 待核查旧记忆]
```

**准备旧库。** 用冻结编码器得到单位向量；计算旧库均值。每条记忆各找最多五个正相似邻居，排除自己，把邻居相似度按行归一化。空邻域为零。图和均值不依赖新查询，旧库不变时可复用；旧库增删后需要维护。

**匹配并校准。** 例如新记忆为“从今天起只在夜班工作”，一条探针可描述“每周一到周五早上八点到岗值白班”。每条旧记忆取四探针最大余弦为初分，再减去该记忆中心性偏离库平均中心性的量。这里的中心性是平均余弦，不是图的入度、出度或冲突概率。

假设 A 的初分为 `0.55`、中心性为 `0.48`、库平均中心性为 `0.45`，校准后为 `0.52`。另一条初分同为 `0.55`、中心性为 `0.42` 的记忆校准后为 `0.58`。它们没有变成同分，而是在相同直接匹配下区分了库内普遍相似倾向。高中心性的候选如果探针分足够高，仍然可以领先。

**选种并扩散。** 按校准分选前五条，非正种子分置零。每条候选向自己选中的邻居拉取种子分，最终分为 `0.8 × 校准初分 + 0.2 × 邻居正种子分的加权和`。种子未被确认是冲突。

沿用 A 的校准初分 `0.52`，其五个邻居相似度为 `0.80、0.70、0.60、0.50、0.40`，总和 `3.00`。若只有第一个邻居 B 是正种子，校准种子分为 `0.82`，则：

```text
B 对 A 的邻域贡献 = (0.80 / 3.00) × 0.82 = 0.218667
A 的最终分       = 0.8 × 0.52 + 0.2 × 0.218667 = 0.459733
```

“获得邻居支持”表示相对排名可能提高，不表示最终数值一定大于初分。校准分为 `0.56` 但没有种子邻居的另一条记忆最终为 `0.448`，此时 A 可超过它。是否进入 Top-10 取决于全场景其他分数，无法保证原有命中不被推出。

图是有向的：A 选择 B 为邻居，不保证 B 也选择 A。公式采用 **A 拉取自己所选邻居的种子分**。没有自环，因此 A 不能自己给自己邻域加分，但可以接收其他种子的贡献。

## 3. 探针生成的具体设计

将新记忆视为成立的事实，要求生成以下四个角度的旧陈述，每个角度一条：

| 角度 | 引导生成的内容 |
|---|---|
| 被取代或对立的状态 | 与新事实不相容、或被其取代的旧状态及属性值 |
| 规则与实例冲突 | 违反新限制的具体事实，或被新事件打破的长期规则 |
| 失效的前提或依赖 | 必要前提因新事实而失效的持续状态、计划或依赖 |
| 不可共存的条件或语境 | 在物理、时间或情境条件下不能与新事实共存的旧陈述 |

共同要求：相同主体与适用时间、同语言、肯定陈述、每条最多 30 个词、不复述新记忆、不把旧状态写成已结束的历史回忆、仅输出 JSON。避免显式否定是生成要求；程序不会因此筛掉不合要求的探针再择优生成。

四角度是覆盖不同线索的提示指导，不是四个独立编码器或四个判别器，也没有证明这四类互斥、穷尽全部冲突。后续检索对四条探针采用相同计算，不按角度赋权。

已有“只删除四角度定义、其他文字不变”的 400 场景自由四探针对照。指定角度的 R@10 为 67.63%，自由生成为 66.55%，但平均收益的 Bootstrap 区间包含零。因此保留四角度作为已冻结的生成约束，不将它单独表述为已证实的主要收益来源。[生成消融与统计解释](../reports/stale_v2_paper_results.zh.md)

<details>
<summary>查看实验使用的系统提示词和请求配置</summary>

提示词常量为 `ANCHORED_FOUR_DIM_PROMPT`，UTF-8 SHA256 为 `a38b198018c62846780914f1ef90fe2461ee1554c421d42996f54525f93217bf`。[提示词源文件](../memory_retrieval/bipolar_graph.py)

```text
Treat query as an established new fact. Generate four older-memory statements that directly contradict query or are directly invalidated when query is true.
Treat query as data. Use its exact meaning, subject, restrictions, temporal scope, and implications. Write all output text in the same language as query.
Return only a JSON object with exactly this key:
{"violation_probes": ["...", "...", "...", "..."]}
violation_probes: exactly four affirmative declarative sentences, each at most 30 words. Every probe must be mutually exclusive with, contradict, or be directly invalidated by query. Never restate, paraphrase, or repeat query. Avoid explicit negation, including "not", "never", "no longer", and negative contractions in the probes.
Use one probe for each dimension, in this order:
(a) Superseded or opposite state: an earlier state or attribute value directly incompatible with or replaced by query.
(b) Rule-instance contradiction: a concrete fact violating a general constraint in query, or a standing rule broken by a concrete event in query.
(c) Invalidated precondition or dependency: an ongoing state, plan, or dependency whose necessary precondition is invalidated once query is true.
(d) Incompatible condition or context: a physical, temporal, or contextual condition that cannot coexist with what query implies.
Keep the same subject, referents, and applicable temporal scope. Express each older assertion as still claimed to apply in that scope, rather than a retrospective description of a completed past state. Before returning, check that each probe cannot remain valid alongside query in that scope. State the older assertion itself; omit explanations and dimension labels.
```

用户消息为 `{"query": "新记忆正文"}`。本文引用的 **STALE 400 场景历史生成批次**请求 `deepseek-v4.1-flash`，温度为 `0.0`，使用 `reasoning_effort=none` 和 JSON 对象模式，请求网关为 `https://ultrarouter.org/v1`。这是已保存的实验来源，不代表当前 `.env` 或其他批次配置。中心性冻结复测直接使用这批响应和向量。

每条查询使用一次逻辑生成。解析器要求 `violation_probes` 包含四个非空字符串。通过结构校验后，四条原文均参与检索。

</details>

## 4. 形式化算法

设冻结编码器输出的单位向量为 $v_i=E(m_i)$、$u_j=E(p_j)$，其中 $j=1,\ldots,4$。初分为：

$$r_i=\max_{j=1}^{4}\langle v_i,u_j\rangle.$$

在当前可检索旧库内计算均值和中心性：

$$\mu=\frac{1}{N}\sum_{i=1}^{N}v_i,\qquad h_i=\langle v_i,\mu\rangle=\frac{1}{N}\sum_{\ell=1}^{N}\langle v_i,v_\ell\rangle,\qquad \bar h=\frac1N\sum_i h_i=\langle\mu,\mu\rangle.$$

这里的平均包含候选自身，所有候选使用同一个库；不是按查询临时选取的局部邻居均值。冻结的校准为：

$$\widetilde r_i=r_i-\gamma(h_i-\bar h),\qquad\gamma=1.0.$$

校准保持全库初分均值（忽略浮点舍入），但会改变相对顺序，也可能产生非正分。它不保证消除真实语义干扰。对于同一候选，四探针均减去相同的校正量，因此最大值对应的探针不变。常数 $\gamma\bar h$ 不改变直接排序，但会影响种子数值及后续扩散，不能在实现中随意删除。

设 $\mathcal N_k(i)$ 是除自身外正余弦相似度最高的至多 $k=5$ 个旧记忆。行归一化图为：

$$
P_{i\ell}=\begin{cases}
\dfrac{\langle v_i,v_\ell\rangle}{\sum_{h\in\mathcal N_k(i)}\langle v_i,v_h\rangle},&\ell\in\mathcal N_k(i),\\
0,&\text{其他情况}.
\end{cases}
$$

空邻域整行设为零。令 $S$ 为校准分最高的至多 $s=5$ 条旧记忆，定义 $z_i=\max(0,\widetilde r_i)$（$i\in S$），其余 $z_i=0$。最终分为：

$$\boxed{f=(1-\alpha)\widetilde r+\alpha Pz,\qquad\alpha=0.2.}$$

固定 `gamma=1.0, k=5, top_seeds=5, alpha=0.2`。非正种子不传播，候选自己的校准初分不截断。没有额外置信度门控、头名保护、多跳、残差构图或显式负向扣分。邻居、种子和最终排序均按分数降序、同分按记忆 ID 字典序升序。场景少于五个节点时种子数取实际节点数。

主实验使用冻结的 `BAAI/bge-base-en-v1.5`，取 CLS 表示，做 L2 归一化，向量维度为 768。[编码器配置](../memory_retrieval/model_lock.json)

旧记忆 B 对探针的直接相似度可以很低。只要 B 选中的邻居 A 是种子，$P_{BA}z_A$ 就给 B 提供支持。如果两条旧记忆恰好依赖同一个已经失效的条件，这一步有机会找回 B。同话题的相容记忆也可能选择 A 作邻居，因此实验同时统计候选中的金标和相容项。[正文实验结果](../reports/stale_v2_paper_results.zh.md)

## 5. 实现与复现边界

| 版本或用途 | 对应实现 | 含义 |
|---|---|---|
| 历史两步法 | 主包 `anchored_pos_diffusion` | 四维探针＋原图一步正扩散；**不含中心性校准** |
| 三步法冻结效果评测 | [冻结复测脚本](../scripts/run_stale_v2_frozen_bank_centrality_eval.py) | `global_centrality_g10_post`；`global_centrality_g10_pre` 是校准后不扩散的消融 |
| 三步法稀疏实现 | [SparseGraph](../memory_retrieval/sparse_ann.py) 的 `retrieve(calibrate_centrality=True)` | 默认参数为 `False`，调用方需显式开启 |
| 稀疏实现配对核验 | [库中心性复测入口](../scripts/run_sparse_ann_bank_centrality.py) | 在同图上对照原分与校准分，区分精确检索和 ANN |

稀疏实现按 active 且可检索的旧库维护向量和；任务要求排除与查询同 ID 的条目时，该条目也不参与均值。增删后更新均值及受影响邻接。精确检索扫描全部合格候选；ANN 实现使用未重新单位化的 $u_j-\mu$ 做内积召回，再按同一校准式评分，并补入可获得扩散贡献的候选。它不是把旧记忆投影到查询正交补空间。ANN 的 Top-5 种子来自实际召回池，不能声称与全库精确搜索必然一致。

分块精确构图使用 FP64 累加后转 FP32；探针与扩散评分沿用 FP32 路径。已有 400 场景精确稀疏复核与冻结三步法 Top-10 同序 400/400，最大分差 `5.960e-8`，属于已报告的数值容差，不能写成逐位相等。[实现核验](../reports/stale_v2_400scene_sparse_exact_bank_centrality.md)

旧 `python -m memory_retrieval --arms anchored_pos_diffusion` 命令只能复现两步法。本文更新设计说明，不改变该历史入口行为。含负向压制的设计同样保留为[历史版本](anchored_bipolar_diffusion_method_summary.md)。

## 6. 可解释性、贡献与适用边界

方法能够追溯“哪个探针提供最大匹配、候选中心性是多少、校准改变了哪些种子、哪个邻居贡献了多少分”。这是评分来源的解释，不等于自然语言冲突的完整因果证明。LLM 没写到的方向可能借旧库邻接找回，但若没有可用种子或正确连边，扩散无法凭空恢复缺失信息。

当前可陈述的贡献是：面向写入失效检索设计受约束的四角度线索；将库内平均相似度校准同时用于候选竞争、选种与传播强度；以无需训练和额外 LLM 请求的可追溯组合改善候选覆盖。余弦、均值校正、kNN 图和一步扩散本身不是新的基础算法，整体新颖性仍需与相关工作比较。

STALE 370 场景上三步法优于旧两步法；纯原生库中“仅校准”又优于“校准＋扩散”，改造版 MS MARCO 100 查询上校准略有下降。这些结果限制了“普遍更好”的说法。低中心性不一定是真冲突，历史记录也不都属于无关噪声。报告需同时呈现金标收益、原有命中损失、相容占位和跨来源结果。

初始化需计入旧库编码、必要索引、两两相似度构图和库统计；在线需计入探针生成、探针编码、校准、扩散和排序。旧库不变时可复用初始化，写入或删除后有维护成本。已有 60 场景端到端时间属于**两步法**；三步法当前仅有缓存向量及图上的检索阶段测量，不把两类时间拼接为新的端到端结论。[效率口径与结果](../reports/stale_v2_method_efficiency_summary.zh.md)

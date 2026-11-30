# 写入时的冲突探针与一步正向图扩散

论文主方法先让 LLM 根据新事实写出四条可能失效的旧陈述，再用这些陈述检索旧库。旧记忆即使很少使用新记忆的措辞，也可能与其中一条陈述相似。第二步借助场景内的旧记忆邻居，给直接匹配较弱的候选补充一次评分。[正文实验结果](../reports/stale_v2_paper_results.zh.md)

## 1. 研究问题与输入输出

当新记忆写入时，从所属场景的旧记忆库中检索出**与新记忆冲突，或因新记忆成立而失效的旧记忆**，在给定候选预算内尽量找全目标，并减少无关记忆和相容干扰项的占位。

输入是新记忆正文 $q$ 与该场景的旧记忆集合 $\mathcal M=\{m_1,\ldots,m_N\}$。输出是按分数排序的 Top-$K$ 旧记忆，主要评估 $K=10$。每个场景单独建图和检索，不混入其他场景的旧记忆。

冲突与失效包含事实不相容和持续状态、计划或依赖的失效。新地址取代旧默认地址会使旧默认设置失效，但不能据此否认以前在旧地址发生过的事件。主体、适用时间及限制条件必须对齐。[完整研究问题](research_problem_and_objectives.md)

LLM 的输入只有新记忆正文，不读取旧库、金标、官方解释、T1/T2 类别或目标数量。图与排名使用旧记忆正文的冻结向量；记忆 ID 仅用于定位及同分排序。金标只在离线评估中使用。输出仍是待核查候选，算法不执行最终冲突判定、删除或写回。

## 2. 一条旧记忆如何得到分数

**准备旧库。** 用冻结编码器把每条旧记忆转换为单位向量。每条记忆各找最多五个相似邻居，排除自己和相似度不大于零的记录。把邻居相似度除以总和，得到总和为一的权重。没有正相似邻居时，该行权重均为零。这张图仅依赖旧库，可以复用。

**生成四条可能失效的旧陈述。** 例如，用户写入「从今天起我只在夜班工作」。一条可能失效的旧陈述是「我每周一到周五早上八点到岗，值白班」。这是说明生成目标的例子。算法把四条生成的陈述分别编码，每条旧记忆取四个余弦分数的最大值作为初分。

**从初分选五个种子。** 按初分从高到低选择五条旧记忆，保留它们的初分；其余条目的种子分设为零。种子只是检索得分较高的候选，没有被确认是冲突。

**每条旧记忆向自己的邻居取分。** 若其邻居包含种子，就将该种子的初分乘以邻居权重，再求和。最终分为 `0.8 × 自己的探针初分 + 0.2 × 邻居种子分的加权和`。每条记忆按这一公式算一次，再按最终分排序。

以旧记忆 A 为例：它与四条探针的相似度为 `0.42、0.55、0.31、0.48`，因此初分为 `0.55`。A 的五个邻居相似度为 `0.80、0.70、0.60、0.50、0.40`，总和 `3.00`。假设只有第一个邻居 B 是种子，种子初分为 `0.85`，那么：

```text
B 对 A 的邻域贡献 = (0.80 / 3.00) × 0.85 = 0.226667
A 的最终分       = 0.8 × 0.55 + 0.2 × 0.226667 = 0.485333
```

这里“获得邻居支持”指相对排名可能提高，不表示最终数值一定比初分大。所有记忆都执行同一公式；没有种子邻居的初分 `0.58` 的另一条记忆最终得分是 `0.464`，此时 A 可以超过它。A 是否进入 Top-10 还取决于全场景其他得分。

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

用户消息为 `{"query": "新记忆正文"}`。全量实验请求 `deepseek-v4.1-flash`，温度为 `0.0`，使用 `reasoning_effort=none` 和 JSON 对象模式。请求发往 `https://ultrarouter.org/v1`。

每条查询使用一次逻辑生成。解析器要求 `violation_probes` 包含四个非空字符串。通过结构校验后，四条原文均参与检索。

</details>

## 4. 形式化算法

设冻结编码器输出的单位向量为 $v_i=E(m_i)$、$u_j=E(p_j)$，其中 $j=1,\ldots,4$。初分为：

$$r_i=\max_{j=1}^{4}\langle v_i,u_j\rangle.$$

设 $\mathcal N_k(i)$ 是除自身外正余弦相似度最高的至多 $k=5$ 个旧记忆。行归一化图为：

$$
P_{i\ell}=\begin{cases}
\dfrac{\langle v_i,v_\ell\rangle}{\sum_{h\in\mathcal N_k(i)}\langle v_i,v_h\rangle},&\ell\in\mathcal N_k(i),\\
0,&\text{其他情况}.
\end{cases}
$$

空邻域整行设为零。令 $S$ 为初分最高的至多 $s=5$ 条旧记忆，定义 $z_i=r_i$（$i\in S$），其余 $z_i=0$。最终分为：

$$\boxed{f=(1-\alpha)r+\alpha Pz,\qquad\alpha=0.2.}$$

种子初分原样保留，没有额外的正值截断、置信度阈值或归一化。邻居选择、种子选择和最终排序均按分数降序、同分按记忆 ID 字典序升序。场景少于五个节点时种子数取实际节点数。

主实验使用冻结的 `BAAI/bge-base-en-v1.5`，取 CLS 表示，做 L2 归一化，向量维度为 768。[编码器配置](../memory_retrieval/model_lock.json)

旧记忆 B 对探针的直接相似度可以很低。只要 B 选中的邻居 A 是种子，$P_{BA}z_A$ 就给 B 提供支持。如果两条旧记忆恰好依赖同一个已经失效的条件，这一步有机会找回 B。同话题的相容记忆也可能选择 A 作邻居，因此实验同时统计候选中的金标和相容项。[正文实验结果](../reports/stale_v2_paper_results.zh.md)

主方法使用 `anchored_pos_diffusion`。复现时显式指定该方法和三个图参数。

```bash
python -m memory_retrieval --dataset <场景或数据目录> --arms anchored_pos_diffusion --graph-k 5 --graph-seeds 5 --graph-alpha 0.2
```

含负向压制的三模块设计归入项目历史版本。[旧版方法说明](anchored_bipolar_diffusion_method_summary.md)

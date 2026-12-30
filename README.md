# 写入时的隐式冲突与状态失效检索

写入新记忆时，系统从该场景写入前的旧记忆库中找准并找全与新记忆冲突或因新事实而失效的旧记忆，按待核查优先级降序输出候选列表，不自动判断冲突或更新记忆。

## 当前主方法与已核验结果

**当前主方法（`si_pa_oup_tri_graph` / `SI-PA-OUP-Tri`）**：将写时冲突检索的图评分从被动静态线性 PARW 升级为**尺度不变两阶段最优边门控受控吸收游走**。

- **标准前置基座（不作为核心数学创新宣称）**：四维旧状态正面探针（任务表征转换）→ 旧库单侧中心化（Hara 2015 / Suzuki 2013 全局去偏，弃用早期双中心化）→ Top-$k=5$、$\sigma_{\text{edge}}=2.0$ 有向超额相似图。
- **核心机制创新（零新增自由参数、零新模型、零额外 NLI 前向计算）**：离线活跃节点平均出度全局缩放 $\hat E = E / \bar D_+$ → Stage 1 先验平滑 $(I+\alpha\hat L_{\text{dir}})f^{(0)}=u$（$\alpha=1.0$）与 Top-$M=30$ 局部 3 分类 NLI 观测（同一次 softmax 读取 `(P_ent, P_neu, P_con)`，$d_i=1-P_{\text{con},i}$，$d_{\text{tail}}=1.0$，$f_{\text{post},i}=f^{(0)}_i/(1+\beta d_i)$，$\beta=0.5$）→ Stage 2 显式冻结尾部，并在 $\mathcal{C}_M\times\mathcal{C}_M$ 上以精确 $O(M^2)$ 降序贪心算法求解非线性单调障碍方程（MDP Bellman 最优边门控不动点）$f_i - \alpha\sum_{j\in\mathcal{C}_M} w^{\text{Tri}}_{ij}\max(0,f_j-f_i)=f_{\text{post},i}$，其中 $w^{\text{Tri}}_{ij}=(1-P_{\text{ent},i})P_{\text{con},j}\hat E_{ij}$（另保留仅用 `P_con` 的消融 `si_pa_oup_con_graph`）。[研究问题](docs/research_problem_and_objectives.md) · [现行主方法设计与五定理证明](docs/si_pa_oup_graph_method.zh.md) · [评测口径](docs/evaluation_protocol.zh.md)

- **STALE V2 全量统一口径（400 场景 / 107,708 条记忆 / 2,218 条金标冲突）**：R@3 `42.43%`、R@5 `62.17%`、R@10 `86.07%`、NDCG@10 `0.8279`（`compat@3 = 187, cliff = 0`；对比 `SI_post_a1.0` `+0.0125, Holm p=7.26e-12`；对比旧版 `nli_absorbing_graph` `+0.0151, Holm p=1.71e-10`；对比 `SI-PA-UD` 双侧 Wilcoxon `Holm p=0.00092`, `54W/324T/22L`，均值 Bootstrap 95% CI `[-0.0002, +0.0031]`）。`Dev 30` 为 `89.02% / 0.8709`，`Holdout 370` 为 `85.82% / 0.8244`（注：`Holdout 370` 曾在此前仓库探索中被检视，非盲测集）。[STALE V2 评测报告](reports/stale_v2_400scene_si_pa_oup_eval.md)
- **MS MARCO 100 零调参迁移（全库 110,592 文档 / 单查询 110,591 条可检索 / 300 条金标）**：`si_pa_oup_tri_graph` 为 R@3 `90.00%`、R@5 `93.00%`、R@10 `95.33%`、NDCG@10 `0.9396`（`s_par@3 = 2, s_par@10 = 173, cliff = 0, tail@10 = 0`；`si_pa_oup_con_graph` 为 `90.00% / 93.33% / 95.33% / 0.9398`, `s_par@3 = 2, s_par@10 = 190`；详见报告中的单条 `R@5` 差异核查与统计显著性边界披露）。[MS MARCO 100 评测报告](reports/msmarco_100_si_pa_oup_eval.md)

## 历史版本实验记录

- **前一版线性上行 DAG（`si_pa_ud_graph`）**：STALE V2 全量 400 场景（107,708 条记忆 / 2,218 条金标冲突）R@3 `42.02%`、R@5 `61.99%`、R@10 `86.02%`、NDCG@10 `0.8265`（`compat@3 = 194`）；MS MARCO 100（110,591 条可检索 / 300 金标）`90.00% / 93.33% / 95.33% / 0.9395`（`s_par@3 = 3`）。[方法归档](docs/si_pa_ud_graph_method.zh.md)

- **旧版静态边耦合 NLI 吸收图（`nli_absorbing_graph`）**：STALE V2 全量 400 场景（107,708 条记忆 / 2,218 条金标冲突）R@3 `41.34%`、R@5 `61.05%`、R@10 `84.90%`、NDCG@10 `0.8128`；MS MARCO 100（110,591 文档 / 300 金标）`86.00% / 90.67% / 95.67% / 0.9219`。[方法归档](docs/nli_absorbing_graph_method.zh.md) · [STALE 历史报告](reports/stale_v2_400scene_nli_absorbing_eval.md) · [MS MARCO 历史报告](reports/msmarco_100_nli_absorbing_eval.md)
- **历史双塔对照版（`state_contrast_graph`）**：STALE V2 全量 400 场景（2,218 金标）R@3 `34.08%`、R@5 `52.71%`、R@10 `82.96%`、NDCG@10 `0.7457`。[方法归档](docs/state_contrast_mean_probes_method.zh.md) · [400 场景评测](reports/stale_v2_400scene_state_contrast_eval_directed.md) · [模块消融](reports/stale_v2_400scene_state_contrast_ablation_directed.md) · [Dev 30 轮数对照](reports/stale_v2_dev30_mean_state_propagation_directed.md)
- **历史三步法与旧两步法效果**：STALE 排除 Dev 的 370 场景上，历史三步法（`global_centrality_g10_post`）R@10 为 `81.22%`，旧两步法（`anchored_pos_diffusion`）为 `74.43%`；含 Dev 的全量 400 场景为 `81.47%` 对 `74.66%`。[历史三步法总览](reports/stale_v2_paper_results.zh.md)
- **历史效率测量**：旧两步法已有 8 方法 × 60 场景完整分步骤计时（平均完整 16.898 秒、在线 8.911 秒）；不同版本与计时口径不混用。[效率与共享成本](reports/stale_v2_method_efficiency_summary.zh.md)

## 写作和复核入口

| 用途 | 文件 |
|---|---|
| 现行主方法设计、五定理证明、算例与已核验结果（`si_pa_oup_tri_graph`） | [SI-PA-OUP 方法说明](docs/si_pa_oup_graph_method.zh.md) · [STALE V2 报告](reports/stale_v2_400scene_si_pa_oup_eval.md) · [MS MARCO 100 报告](reports/msmarco_100_si_pa_oup_eval.md) |
| 前一版线性上行 DAG 归档（`si_pa_ud_graph`） | [SI-PA-UD 方法归档](docs/si_pa_ud_graph_method.zh.md) |
| 研究问题、目标与任务边界 | [研究问题](docs/research_problem_and_objectives.md) |
| 评测指标口径与版本边界 | [评测口径](docs/evaluation_protocol.zh.md) |
| 历史静态边耦合 NLI 吸收图（`nli_absorbing_graph`） | [方法归档](docs/nli_absorbing_graph_method.zh.md) · [STALE 历史报告](reports/stale_v2_400scene_nli_absorbing_eval.md) · [MS MARCO 历史报告](reports/msmarco_100_nli_absorbing_eval.md) |
| 历史双塔对照版（`state_contrast_graph`） | [方法归档](docs/state_contrast_mean_probes_method.zh.md) · [400 场景评测](reports/stale_v2_400scene_state_contrast_eval_directed.md) · [模块消融](reports/stale_v2_400scene_state_contrast_ablation_directed.md) · [Dev 30 轮数对照](reports/stale_v2_dev30_mean_state_propagation_directed.md) |
| 历史三步法主表、消融、配对检验与适用边界 | [历史实验总览](reports/stale_v2_paper_results.zh.md) · [中心性冻结复测](reports/stale_v2_frozen_bank_centrality_eval.md) |
| 历史版本分步骤时间、在线与建库成本 | [效率综合报告](reports/stale_v2_method_efficiency_summary.zh.md) |
| 历史两步法逐场景统计与来源 | [实验统计底稿](reports/stale_v2_paper_evidence.zh.md) |
| 三份 JSONL 的字段、分场景旧库与金标 | [STALE 构建规范](docs/stale_dataset_construction.zh.md) · [服务器构建与验收](docs/stale_v2_server_run.zh.md) |
| 历史 400 场景套件说明 | [400 场景实验说明](reports/stale_v2_suite.md) |
| 历史方法设计归档 | [旧版三步法/正扩散说明](docs/conflict_probes_positive_diffusion_method.zh.md) · [含负向压制的旧版方法](docs/anchored_bipolar_diffusion_method_summary.md) |

服务器保存完整 STALE V2 记忆库和论文排名。本地可阅读方法文档、效果与效率报告及统计底稿。每条 `queries.jsonl` 查询通过 `scenario_id` 选择自己的旧库，通过 `query_id` 对应 `gold.jsonl`。V2 全量 400 场景共 107,708 条记忆、2,218 条金标冲突（含 400 个官方目标和 1,818 个合成目标）。

## 复核已有结果

在服务器项目根目录运行回归测试：

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests
```

`reports/` 中的报告用于写作与复核。原始运行产物按各自目录保存在 `runs/experiments/`，包括排名、向量、请求、协议和日志；历史网关与机器可读结果保留原路径。注：历史脚本 `scripts/summarize_stale_v2_paper_evidence.py --check` 绑定校验 2026-11-25 历史两步法时期的 `memory_retrieval/bipolar_graph.py` 哈希，仅适用于对应历史快照核验，不用于校验现行代码。

## 实现入口与单场景复现

现行主方法 `si_pa_oup_tri_graph` 的核心实现位于 [bipolar_graph.py](memory_retrieval/bipolar_graph.py)（`ANCHORED_FOUR_DIM_PROMPT`、`build_state_contrast_graph`、`scale_directed_graph`、`solve_obstacle_uphill_parw`、`compute_si_pa_oup_scores`）与 [nli.py](memory_retrieval/nli.py)（`resolve_tri_label_indices`、`LocalNLIScorer.score_tri_probs`）；[experiment.py](memory_retrieval/experiment.py) 将 `MAIN_METHOD` 设为 `si_pa_oup_tri_graph`，CLI 默认运行主方法。消融变体 `si_pa_oup_con_graph` 与历史版本 `si_pa_ud_graph`、`nli_absorbing_graph`、`state_contrast_graph` 仍可通过 `--arms` 显式调用。

历史三步法的精确冻结评测位于 [run_stale_v2_frozen_bank_centrality_eval.py](scripts/run_stale_v2_frozen_bank_centrality_eval.py)，稀疏实现为 [SparseGraph.retrieve](memory_retrieval/sparse_ann.py)（需显式设置 `calibrate_centrality=True`）。[稀疏/ANN 配对核验入口](scripts/run_sparse_ann_bank_centrality.py)

下面的命令会新建**历史两步法与基线**单场景实验；若要运行当前主方法单场景实验，去掉 `--arms` 或显式包含 `si_pa_oup_tri_graph`。通用冲突四改写及其加图对照共用生成和独立入口。[通用四改写脚本](scripts/run_stale_v2_generic_conflict_comparison.py)

```bash
scene='data/stale_scenarios_v2/augmented/scenarios/T1/7c0ae4e7-6b5a-42a2-891b-0ccf553bfe7f'
.venv/bin/python -m memory_retrieval --dataset "$scene" --arms anchored_pos_diffusion anchored_probes_only bm25 dense hybrid sparsecl_arguana sparsecl_msmarco sparsecl_hotpotqa
```

主包使用冻结 BGE 和三个 SparseCL 检查点，默认从同级 `../baselines/SparseCL` 读取权重，可用 `--model-root` 指定位置。单场景输出默认保存在新的 `runs/experiments/` 子目录。每次运行的请求缓存按 URL 和完整请求正文匹配。[模型配置](memory_retrieval/model_lock.json) · [环境变量示例](.env.example)

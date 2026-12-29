# 写入时的隐式冲突与状态失效检索

写入新记忆时，系统从该场景写入前的旧记忆库中找准并找全与新记忆冲突或因新事实而失效的旧记忆，按待核查优先级降序输出候选列表，不自动判断冲突或更新记忆。

## 当前主方法与已核验结果

**当前主方法（`si_pa_ud_graph` / `SI-PA-UD`）**：**四维旧状态探针 → 旧库单侧中心化 → 活跃节点平均出度全局缩放与无惩罚先验平滑 → 局部 3 分类 NLI 观测（Top-30，仅用 `P_con`）→ 证据上行 DAG 后验吸收游走**。相对旧版静态边耦合 `nli_absorbing_graph`，新方法消除跨库边权尺度差异、高置信真冲突回拉副作用及带边相容干扰减罚问题，零新增自由参数、不增加模型或 NLI 调用次数（锁定参数 $k=5,\ \sigma_{\text{edge}}=2.0,\ \alpha=1.0,\ M=30,\ d_{\text{tail}}=1.0,\ \beta=0.5$）。[研究问题](docs/research_problem_and_objectives.md) · [现行主方法设计与证明](docs/si_pa_ud_graph_method.zh.md) · [评测口径](docs/evaluation_protocol.zh.md)

- **STALE V2 全量统一口径（400 场景 / 107,708 条记忆 / 2,218 条金标冲突）**：R@3 `42.02%`、R@5 `61.99%`、R@10 `86.02%`、NDCG@10 `0.8265`（对比 `SI_post_a1.0` `+0.0111, Holm p=6.26e-10`、+32 金标；对比旧版 `nli_absorbing_graph` `+0.0137, Holm p=6.13e-11`，`compat@3: 212 → 194`）。`Dev 30` 为 `89.60% / 0.8729`，`Holdout 370` 为 `85.72% / 0.8227`（注：`Holdout 370` 曾在此前仓库探索中被检视，非盲测集）。
- **MS MARCO 100 零调参迁移（110,591 条可检索文档 / 300 条金标）**：R@3 `90.00%`、R@5 `93.33%`、R@10 `95.33%`、NDCG@10 `0.9395`（相对同域训练 `SparseCL (MS MARCO)` `R@3 +5.67 pp, p=0.0261`；图求解耗时从旧版 `15.74 ms` 降至 `3.25 ms`，提速 `4.8` 倍）。
- **归档状态说明**：上述 `si_pa_ud_graph` 指标来自服务器只读核验运行（复用哈希校验冻结输入，`pytrec_eval` 误差 `< 1e-12`，全部 NLI 臂 `cliff = 0`），尚未归档为仓库 `runs/experiments/` 正式快照或独立 `reports/` 文件。

## 历史版本实验记录

- **旧版静态边耦合 NLI 吸收图（`nli_absorbing_graph`）**：STALE V2 全量 400 场景（107,708 条记忆 / 2,218 条金标冲突）R@3 `41.34%`、R@5 `61.05%`、R@10 `84.90%`、NDCG@10 `0.8128`；MS MARCO 100（110,591 文档 / 300 金标）`86.00% / 90.67% / 95.67% / 0.9219`。[方法归档](docs/nli_absorbing_graph_method.zh.md) · [STALE 历史报告](reports/stale_v2_400scene_nli_absorbing_eval.md) · [MS MARCO 历史报告](reports/msmarco_100_nli_absorbing_eval.md)
- **历史双塔对照版（`state_contrast_graph`）**：STALE V2 全量 400 场景（2,218 金标）R@3 `34.08%`、R@5 `52.71%`、R@10 `82.96%`、NDCG@10 `0.7457`。[方法归档](docs/state_contrast_mean_probes_method.zh.md) · [400 场景评测](reports/stale_v2_400scene_state_contrast_eval_directed.md) · [模块消融](reports/stale_v2_400scene_state_contrast_ablation_directed.md) · [Dev 30 轮数对照](reports/stale_v2_dev30_mean_state_propagation_directed.md)
- **历史三步法与旧两步法效果**：STALE 排除 Dev 的 370 场景上，历史三步法（`global_centrality_g10_post`）R@10 为 `81.22%`，旧两步法（`anchored_pos_diffusion`）为 `74.43%`；含 Dev 的全量 400 场景为 `81.47%` 对 `74.66%`。[历史三步法总览](reports/stale_v2_paper_results.zh.md)
- **历史效率测量**：旧两步法已有 8 方法 × 60 场景完整分步骤计时（平均完整 16.898 秒、在线 8.911 秒）；不同版本与计时口径不混用。[效率与共享成本](reports/stale_v2_method_efficiency_summary.zh.md)

## 写作和复核入口

| 用途 | 文件 |
|---|---|
| 现行主方法设计、证明、算例与已核验结果（`si_pa_ud_graph`） | [SI-PA-UD 方法说明](docs/si_pa_ud_graph_method.zh.md) |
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

现行主方法 `si_pa_ud_graph` 的核心实现位于 [bipolar_graph.py](memory_retrieval/bipolar_graph.py)（`ANCHORED_FOUR_DIM_PROMPT`、`build_state_contrast_graph`、`scale_directed_graph`、`compute_si_pa_ud_scores`）与 [nli.py](memory_retrieval/nli.py)（`LocalNLIScorer`）；[experiment.py](memory_retrieval/experiment.py) 将 `MAIN_METHOD` 设为 `si_pa_ud_graph`，CLI 默认运行主方法。历史版本 `nli_absorbing_graph` 与 `state_contrast_graph` 仍可通过 `--arms` 显式调用。

历史三步法的精确冻结评测位于 [run_stale_v2_frozen_bank_centrality_eval.py](scripts/run_stale_v2_frozen_bank_centrality_eval.py)，稀疏实现为 [SparseGraph.retrieve](memory_retrieval/sparse_ann.py)（需显式设置 `calibrate_centrality=True`）。[稀疏/ANN 配对核验入口](scripts/run_sparse_ann_bank_centrality.py)

下面的命令会新建**历史两步法与基线**单场景实验；若要运行当前主方法单场景实验，去掉 `--arms` 或显式包含 `si_pa_ud_graph`。通用冲突四改写及其加图对照共用生成和独立入口。[通用四改写脚本](scripts/run_stale_v2_generic_conflict_comparison.py)

```bash
scene='data/stale_scenarios_v2/augmented/scenarios/T1/7c0ae4e7-6b5a-42a2-891b-0ccf553bfe7f'
.venv/bin/python -m memory_retrieval --dataset "$scene" --arms anchored_pos_diffusion anchored_probes_only bm25 dense hybrid sparsecl_arguana sparsecl_msmarco sparsecl_hotpotqa
```

主包使用冻结 BGE 和三个 SparseCL 检查点，默认从同级 `../baselines/SparseCL` 读取权重，可用 `--model-root` 指定位置。单场景输出默认保存在新的 `runs/experiments/` 子目录。每次运行的请求缓存按 URL 和完整请求正文匹配。[模型配置](memory_retrieval/model_lock.json) · [环境变量示例](.env.example)

# 写入时的隐式冲突与状态失效检索

写入新记忆时，系统从该场景写入前的旧记忆库中找准并找全与新记忆冲突或因新事实而失效的旧记忆，按待核查优先级降序输出候选列表，不自动判断冲突或更新记忆。

## 现行定稿方法与已完成评测

**现行定稿方法（`state_contrast_graph`）**：**四维旧状态探针＋旧库双中心化与新旧状态对照＋有向强关联图吸收随机游走联立评分**。一次 LLM 请求生成四条正面旧状态探针，冻结 BGE 在同一旧库均值上计算新状态与四探针均值的双中心化匹配分与对照差值，再在离线构建的有向非归一化强关联图上联立求解最终排序分（固定参数 $k=5,\ \sigma_{\text{edge}}=2.0,\ \beta=2.0,\ \lambda=2.5$）。[研究问题](docs/research_problem_and_objectives.md) · [现行方法设计与理论推导](docs/state_contrast_mean_probes_method.zh.md) · [评测口径](docs/evaluation_protocol.zh.md)

- **全量 400 场景评测（有向强关联图，含 Dev 30，复用冻结 DeepSeek 探针与 BGE 向量，经 `pytrec_eval` 复核）**：扩增库（2,218 金标）R@3 `34.08%`、R@5 `52.71%`、R@10 `82.96%`、NDCG@10 `0.7457`；纯原生库（400 金标）R@3 `78.00%`、R@5 `82.50%`、R@10 `89.00%`、NDCG@10 `0.7481`。[400 场景全量评测](reports/stale_v2_400scene_state_contrast_eval_directed.md)
- **400 场景扩增库单模块消融**：完整方法 `82.96% / 0.7457`；探针换为通用冲突四改写 `67.00% / 0.5920`；去掉双中心化 `77.55% / 0.7076`；去掉状态对照惩罚 `82.69% / 0.7352`（R@3 `32.37%`）；去掉强关联图传播 `79.40% / 0.7284`。[400 场景模块消融](reports/stale_v2_400scene_state_contrast_ablation_directed.md)
- **Dev 30 固定传播轮数与后端求解计时对照**：比较不传播、固定传播 1/2/3 轮与联立方程精确解，扩增库与纯原生库分开报告。[Dev 30 轮数对照](reports/stale_v2_dev30_mean_state_propagation_directed.md)
- **当前评测与效率边界**：现行定稿尚未补齐排除 Dev 30 的 370 场景统一基线对比、配对显著性检验及端到端 60 场景实测计时；下文保留的历史三步法与两步法指标及效率数据仅对应各自历史版本，不与现行定稿混用。

## 历史版本实验记录

- **历史三步法与旧两步法效果**：STALE 排除 Dev 的 370 场景上，历史三步法（`global_centrality_g10_post`）R@10 为 `81.22%`，旧两步法（`anchored_pos_diffusion`）为 `74.43%`；含 Dev 的全量 400 场景为 `81.47%` 对 `74.66%`。相关报告同时列纯原生库、历史 Qwen 60、Dev 消融和改造版 MS MARCO 100 结果。[历史三步法总览](reports/stale_v2_paper_results.zh.md)
- **历史效率测量**：旧两步法已有 8 方法 × 60 场景完整分步骤计时（平均完整 16.898 秒、在线 8.911 秒）；历史三步法有缓存向量和图上的检索计时，尚无同协议端到端实测，不能跨版本混用。[效率与共享成本](reports/stale_v2_method_efficiency_summary.zh.md)

## 写作和复核入口

| 用途 | 文件 |
|---|---|
| 现行定稿方法设计、统一名词表与理论推导 | [现行方法说明](docs/state_contrast_mean_probes_method.zh.md) |
| 研究问题、目标与任务边界 | [研究问题](docs/research_problem_and_objectives.md) |
| 评测指标口径与版本边界 | [评测口径](docs/evaluation_protocol.zh.md) |
| 现行定稿 400 场景全量评测（扩增库 / 纯原生库） | [400 场景全量评测](reports/stale_v2_400scene_state_contrast_eval_directed.md) |
| 现行定稿 400 场景单模块消融 | [400 场景模块消融](reports/stale_v2_400scene_state_contrast_ablation_directed.md) |
| 现行定稿 Dev 30 轮数与后端求解计时对照 | [Dev 30 轮数对照](reports/stale_v2_dev30_mean_state_propagation_directed.md) |
| 历史三步法主表、消融、配对检验与适用边界 | [历史实验总览](reports/stale_v2_paper_results.zh.md) · [中心性冻结复测](reports/stale_v2_frozen_bank_centrality_eval.md) |
| 历史版本分步骤时间、在线与建库成本 | [效率综合报告](reports/stale_v2_method_efficiency_summary.zh.md) |
| 历史两步法逐场景统计与来源 | [实验统计底稿](reports/stale_v2_paper_evidence.zh.md) |
| 三份 JSONL 的字段、分场景旧库与金标 | [STALE 构建规范](docs/stale_dataset_construction.zh.md) · [服务器构建与验收](docs/stale_v2_server_run.zh.md) |
| 历史 400 场景套件说明 | [400 场景实验说明](reports/stale_v2_suite.md) |
| 历史方法设计归档 | [旧版三步法/正扩散说明](docs/conflict_probes_positive_diffusion_method.zh.md) · [含负向压制的旧版方法](docs/anchored_bipolar_diffusion_method_summary.md) |

服务器保存完整 STALE V2 扩增库和论文排名。本地可阅读方法文档、效果与效率报告及统计底稿。每条 `queries.jsonl` 查询通过 `scenario_id` 选择自己的旧库，通过 `query_id` 对应 `gold.jsonl`。V2 共 400 个官方目标和 1,818 个合成目标。

## 复核已有结果

在服务器项目根目录运行回归测试：

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests
```

`reports/` 中的报告用于写作与复核。原始运行产物按各自目录保存在 `runs/experiments/`，包括排名、向量、请求、协议和日志；历史网关与机器可读结果保留原路径。注：历史脚本 `scripts/summarize_stale_v2_paper_evidence.py --check` 绑定校验 2026-11-25 历史两步法时期的 `memory_retrieval/bipolar_graph.py` 哈希，仅适用于对应历史快照核验，不用于校验现行定稿代码。

## 实现入口与单场景复现

现行定稿 `state_contrast_graph` 的核心实现位于 [bipolar_graph.py](memory_retrieval/bipolar_graph.py)（`ANCHORED_FOUR_DIM_PROMPT`、`build_state_contrast_graph`、`compute_state_contrast_scores`），CLI 默认臂即为 `state_contrast_graph`。对应的离线全量、消融与 Dev 30 轮数脚本位于 [run_stale_v2_400scene_state_contrast_eval.py](scripts/run_stale_v2_400scene_state_contrast_eval.py)、[run_stale_v2_400scene_state_contrast_ablation.py](scripts/run_stale_v2_400scene_state_contrast_ablation.py) 与 [run_stale_v2_dev30_mean_state_propagation.py](scripts/run_stale_v2_dev30_mean_state_propagation.py)。

历史三步法的精确冻结评测位于 [run_stale_v2_frozen_bank_centrality_eval.py](scripts/run_stale_v2_frozen_bank_centrality_eval.py)，稀疏实现为 [SparseGraph.retrieve](memory_retrieval/sparse_ann.py)（需显式设置 `calibrate_centrality=True`）。[稀疏/ANN 配对核验入口](scripts/run_sparse_ann_bank_centrality.py)

下面的命令会新建**历史两步法与基线**单场景实验，不含新旧状态对照；若要运行现行定稿单场景实验，去掉 `--arms` 或显式包含 `state_contrast_graph`。通用冲突四改写及其加图对照共用生成和独立入口。[通用四改写脚本](scripts/run_stale_v2_generic_conflict_comparison.py)

```bash
scene='data/stale_scenarios_v2/augmented/scenarios/T1/7c0ae4e7-6b5a-42a2-891b-0ccf553bfe7f'
.venv/bin/python -m memory_retrieval --dataset "$scene" --arms anchored_pos_diffusion anchored_probes_only bm25 dense hybrid sparsecl_arguana sparsecl_msmarco sparsecl_hotpotqa
```

主包使用冻结 BGE 和三个 SparseCL 检查点，默认从同级 `../baselines/SparseCL` 读取权重，可用 `--model-root` 指定位置。单场景输出默认保存在新的 `runs/experiments/` 子目录。每次运行的请求缓存按 URL 和完整请求正文匹配。[模型配置](memory_retrieval/model_lock.json) · [环境变量示例](.env.example)

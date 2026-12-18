# 写入时的隐式冲突与状态失效检索

**当前方法设计（2026-12-11）：[新旧状态对照检索：线性余弦、四探针均值版](docs/state_contrast_mean_probes_method.zh.md)。** 新记忆原句与四探针均值分别表示新状态与可能失效的旧状态；对照两者并结合旧库强关联图，给单条旧记忆排序。以下保留旧版实验和复现入口，其指标不属于本次定稿。

## 旧版方法与实验记录

写入新记忆时，系统从该场景的旧库中找出与它冲突或因它而失效的旧记忆。当前方法为**四维旧状态探针＋新旧状态对照＋强关联旧记忆联立评分**：一次 LLM 请求生成四条探针，冻结 BGE 在同一旧库上计算新状态与旧状态的双中心化匹配分，再以强关联旧记忆构图并求解排序分数。输出是待核查候选排序，不自动判断冲突或更新记忆。[研究问题](docs/research_problem_and_objectives.md) · [当前方法公式与依据](docs/state_contrast_mean_probes_method.zh.md)

**已完成结果**：STALE 排除 Dev 的 370 场景上，三步法 R@10 为 81.22%，旧两步法为 74.43%；含 Dev 的全量 400 场景为 81.47% 对 74.66%。报告同时列纯原生库、历史 Qwen 60、Dev 消融和改造版 MS MARCO 100 的不利结果，不宣称普遍提升。[实验总览](reports/stale_v2_paper_results.zh.md) · [评测口径](docs/evaluation_protocol.zh.md)

**效率测量**：旧两步法已有 8 方法 × 60 场景完整分步骤计时（平均完整 16.898 秒、在线 8.911 秒）；最新三步法目前有缓存向量和图上的检索计时，尚无同协议端到端实测，不能混用版本。[效率与共享成本](reports/stale_v2_method_efficiency_summary.zh.md)

## 写作和复核入口

| 用途 | 文件 |
|---|---|
| 三步法主表、消融、配对检验与适用边界 | [实验总览](reports/stale_v2_paper_results.zh.md) |
| 三步法 370/400、纯原生库、Qwen 原始汇总 | [中心性冻结复测](reports/stale_v2_frozen_bank_centrality_eval.md) |
| 各方法分步骤时间、在线与建库成本 | [效率综合报告](reports/stale_v2_method_efficiency_summary.zh.md) |
| 历史两步法逐场景统计与来源 | [实验统计底稿](reports/stale_v2_paper_evidence.zh.md) |
| 三份 JSONL 的字段、分场景旧库与金标 | [STALE 构建规范](docs/stale_dataset_construction.zh.md) · [服务器构建与验收](docs/stale_v2_server_run.zh.md) |
| 全量排名的运行目录与复核命令 | [400 场景实验说明](reports/stale_v2_suite.md) |
| 历史设计 | [含负向压制的旧版方法](docs/anchored_bipolar_diffusion_method_summary.md) |

服务器保存完整 STALE V2 扩增库和论文排名。本地可阅读方法文档、效果与效率总览及统计底稿。每条 `queries.jsonl` 查询通过 `scenario_id` 选择自己的旧库，通过 `query_id` 对应 `gold.jsonl`。V2 共 400 个官方目标和 1,818 个合成目标。

## 复核已有结果

在服务器项目根目录执行下列命令。第一条校验冻结的统计文件、来源哈希和发布的统计底稿。第二条运行当前保留的回归测试。

```bash
.venv/bin/python -B scripts/summarize_stale_v2_paper_evidence.py --check
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests
```

`reports/` 中的总览用于写作；各批次冻结报告用于复核。上面的统计检查命令校验历史两步法底稿，不代表所有新实验都由该命令核验。正式、探索和中断运行原始文件按各自目录保存在 `runs/experiments/`，包括排名、向量、请求、协议和日志；历史网关与机器可读结果保留原路径。

## 实现入口与历史单场景复现

三步法的精确冻结评测位于 [run_stale_v2_frozen_bank_centrality_eval.py](scripts/run_stale_v2_frozen_bank_centrality_eval.py)，稀疏实现为 [SparseGraph.retrieve](memory_retrieval/sparse_ann.py)，需显式设置 `calibrate_centrality=True`。[稀疏/ANN 配对核验入口](scripts/run_sparse_ann_bank_centrality.py)

下面的命令会新建**历史两步法**单场景实验，不含新旧状态对照。当前 CLI 默认臂为 `state_contrast_graph`；显式传 `anchored_pos_diffusion` 运行历史正向扩散法，`anchored_bipolar_diffusion` 运行历史双极扩散法，`anchored_probes_only` 运行仅探针基线。通用冲突四改写及其加图对照共用生成和独立入口。[通用四改写脚本](scripts/run_stale_v2_generic_conflict_comparison.py)

```bash
scene='data/stale_scenarios_v2/augmented/scenarios/T1/7c0ae4e7-6b5a-42a2-891b-0ccf553bfe7f'
.venv/bin/python -m memory_retrieval --dataset "$scene" --arms anchored_pos_diffusion anchored_probes_only bm25 dense hybrid sparsecl_arguana sparsecl_msmarco sparsecl_hotpotqa
```

主包使用冻结 BGE 和三个 SparseCL 检查点，默认从同级 `../baselines/SparseCL` 读取权重，可用 `--model-root` 指定位置。单场景输出默认保存在新的 `runs/experiments/` 子目录。每次运行的请求缓存按 URL 和完整请求正文匹配。[模型配置](memory_retrieval/model_lock.json) · [环境变量示例](.env.example)

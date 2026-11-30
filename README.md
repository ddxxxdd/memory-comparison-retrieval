# 写入时的隐式冲突与状态失效检索

写入新记忆时，系统从该场景的旧库中找出与它冲突或因它而失效的旧记忆。论文方法先生成四条可能失效的旧陈述，再用冻结 BGE 匹配旧库，并在相似旧记忆之间做一步正向图扩散。评分输出排名前十的核查候选。[研究问题](docs/research_problem_and_objectives.md) · [最终方法和算例](docs/conflict_probes_positive_diffusion_method.zh.md)

**论文实验结果**使用 STALE V2 的 400 个场景。表 1 比较完整方法与七个基线配置，报告 R@5、R@10、NDCG@10 和前十命中的官方目标数。表 2 用同一批场景比较完整方法、仅冲突探针和通用冲突四改写加正向图扩散。候选分析用实际条数说明前十里找回了多少目标、混入了多少相容记忆。[两张核心实验表与分析](reports/stale_v2_paper_results.zh.md) · [评测口径](docs/evaluation_protocol.zh.md)

## 写作和复核入口

| 用途 | 文件 |
|---|---|
| 论文表 1、表 2 和前十候选构成 | [正文实验结果](reports/stale_v2_paper_results.zh.md) |
| 逐场景指标、配对统计与来源 | [实验统计底稿](reports/stale_v2_paper_evidence.zh.md) |
| 三份 JSONL 的字段、分场景旧库与金标 | [STALE 构建规范](docs/stale_dataset_construction.zh.md) · [服务器构建与验收](docs/stale_v2_server_run.zh.md) |
| 全量排名的运行目录与复核命令 | [400 场景实验说明](docs/stale_v2_suite.md) |
| 历史设计 | [含负向压制的旧版方法](docs/anchored_bipolar_diffusion_method_summary.md) |

服务器保存完整 STALE V2 扩增库和论文排名。本地可阅读两张表和统计底稿。每条 `queries.jsonl` 查询通过 `scenario_id` 选择自己的旧库，通过 `query_id` 对应 `gold.jsonl`。V2 共 400 个官方目标和 1,818 个合成目标。

## 复核已有结果

在服务器项目根目录执行下列命令。第一条校验冻结的统计文件、来源哈希和发布的统计底稿。第二条运行当前保留的回归测试。

```bash
.venv/bin/python -B scripts/summarize_stale_v2_paper_evidence.py --check
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests
```

`reports/` 顶层的两份报告用于论文写作和复核。正式、探索和中断运行的原始文件按各自的运行目录保存在 `runs/experiments/`，包括排名、向量、请求记录、协议和运行日志。旧网关的记录沿用各自的目录名和配置。历史实验的机器可读结果也保留在原路径。

## 复现单个场景

下面的命令在服务器上为 Austin 场景新建一次实验。主包的历史默认臂含负向压制，复现论文主方法需显式传 `anchored_pos_diffusion`。去图消融使用 `anchored_probes_only`。通用冲突四改写及其加图对照共用一次文本生成和一个独立实验入口。[通用冲突四改写脚本](scripts/run_stale_v2_generic_conflict_comparison.py)

```bash
scene='data/stale_scenarios_v2/augmented/scenarios/T1/7c0ae4e7-6b5a-42a2-891b-0ccf553bfe7f'
.venv/bin/python -m memory_retrieval --dataset "$scene" --arms anchored_pos_diffusion anchored_probes_only bm25 dense hybrid sparsecl_arguana sparsecl_msmarco sparsecl_hotpotqa
```

主包使用冻结 BGE 和三个 SparseCL 检查点，默认从同级 `../baselines/SparseCL` 读取权重，可用 `--model-root` 指定位置。单场景输出默认保存在新的 `runs/experiments/` 子目录。每次运行的请求缓存按 URL 和完整请求正文匹配。[模型配置](memory_retrieval/model_lock.json) · [环境变量示例](.env.example)

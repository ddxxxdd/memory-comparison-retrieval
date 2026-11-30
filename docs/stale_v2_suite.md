# STALE V2 全量实验的结果与复核

论文用同一批 400 个场景，每个场景在自己的旧记忆库中检索。表 1 比较主方法和七个基线配置，表 2 包含完整方法、去图扩散和替换探针三行。论文数值取自服务器保存的冻结排名。[正文两张表](../reports/stale_v2_paper_results.zh.md) · [指标和统计口径](evaluation_protocol.zh.md)

## 结果在哪里

服务器项目目录为 `/home/dzp/paper/memory-comparison-retrieval`。下表的路径均相对于 `runs/experiments/`。

| 实验目录 | 论文所用文件 |
|---|---|
| `stale-v2-400scene-suite-current-env-20261125/` | `inputs/` 保存旧库、查询和金标。`main/arms/` 保存六个无生成基线、仅探针和完整方法的排名。完整方法对应 `anchored_pos_diffusion.jsonl`。 |
| `stale-v2-400scene-generic-conflict-comparison/` | `arms/llm_generic_4rewrite_only.jsonl` 进入表 1，`arms/llm_generic_4rewrite_pos_diffusion.jsonl` 进入表 2。`report.zh.md` 和 `comparison.json` 记录生成、复用和核验细节。 |
| `stale-v2-paper-evidence/` | `per_query_metrics.json` 保存逐场景指标，`summary.json` 和 `statistics.json` 保存汇总及配对统计。`provenance.json` 和 `completion.json` 分别记录来源与输出的 SHA256。 |

[全量主实验脚本](../scripts/run_stale_v2_suite.py) 的 `main` 阶段已完成。该套件的原 `rewrite` 阶段中断。论文中的通用冲突四改写取自随后完成的独立运行，按原顺序取前四条文本，保留原响应和请求记录，两个改写配置共享同一批输出。[通用改写脚本](../scripts/run_stale_v2_generic_conflict_comparison.py)

## 在服务器上复核

从项目根目录执行下列命令，可逐项核对统计底稿、来源文件和发表到 `reports/` 的报告副本。复核只读已有文件。

```bash
.venv/bin/python -B scripts/summarize_stale_v2_paper_evidence.py --check
```

统计底稿还使用历史 60 场景排名和向量、自由四探针排名，以及 `stale-v2-frozen-residual-graph-eval/summary.json` 中的 Dev 场景 ID。对应输入按原路径保留，便于按同一份清单复核。旧网关记录保有各自的协议和来源。[冻结统计底稿](../reports/stale_v2_paper_evidence.zh.md)

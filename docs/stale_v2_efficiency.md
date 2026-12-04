# STALE V2 60 场景历史两步法效率对比

入口：[run_stale_v2_efficiency.py](../scripts/run_stale_v2_efficiency.py)。本入口只比较运行时间，不新增效果评测、训练或方法变体。

**状态：已完成。** 2026-12-01 完成 8 方法 × 60 场景，共 480 份计时；进程墙钟为 6,699.819 秒（111.66 分钟）。[原始汇总报告](../reports/stale_v2_60scene_efficiency.md) · [机器可读计时](../reports/stale_v2_60scene_efficiency.json) · [最新效率综合报告](../reports/stale_v2_method_efficiency_summary.zh.md)

本脚本测量的是当时的**四维探针＋一步正扩散两步法**，不含后来增加的旧库中心性校准。它不是最新三步法端到端时间的执行入口；三步法已有的缓存检索计时另列，不能混用版本。

使用 `stale-v2-60scene-bipolar-seed20261122/inputs` 与 `selection.json` 锁定的同一批 60 场景（30 T1、30 T2，16,188 条旧记忆）。只读取源实验的原始文本输入、选样及校验记录。每条新记忆只检索自己的场景。

## 方法与计时

8 个方法为：BM25、BGE Dense、Hybrid、SparseCL ArguAna / MS MARCO / HotpotQA、通用冲突四改写、历史两步法（`anchored_pos_diffusion`）。不运行负向压制、中心性校准或新增消融。

- 所有方法与场景串行执行，CPU 4 线程、FP32、编码批大小 4；编码器采用原冻结检查点。每个方法独立加载需要的模型，加载与资产核验时间单列。没有额外预热轮次。
- 每个方法独立重新编码各自需要的旧库。SparseCL 同时计入 BGE 与其训练检查点的旧库/原句编码、HNSW 索引构建与粗召回、原余弦/Hoyer 打分和融合排序。BM25 计入索引创建。
- 我们的方法重新执行主包 `build_knn_transition`，计时包住整个函数，包含旧库两两相似度计算、Top-5 邻居选择及行归一化；不读现成图。
- LLM 方法重新生成和编码四条文本；每场景一次逻辑请求、单请求串行，采用**运行当时**服务器 `.env` 的配置并冻结到协议。不能把现在的环境配置当作该历史批次来源。请求体保持温度 0、JSON、`reasoning_effort=none`。格式失败保留原始响应并停止，不按效果重抽，不校验返回模型名称。
- 探针提示词与通用改写提示词直接引用现有常量。四维探针要求恰好四条；通用改写沿用已批准的“至少四条非空字符串，原顺序取前四条”规则。
- 正向方法只计算既定正扩散公式：`0.8*r0+0.2*(P@z_pos)`，固定 `k=5, top_seeds=5, alpha=0.2`，种子与最终同分规则不变。不运行已弃用的负向分支。原查询输入 LLM，但正扩散公式不使用原查询向量，因此不额外编码它。
- **建库时间**＝旧库编码＋所需索引创建＋所需两两相似度及构图。
- **在线时间**＝所需 LLM 生成（含传输重试和退避）＋所需原句/生成文本编码＋粗召回＋打分＋排序。
- **总时间**＝以上实际串行步骤的计时之和；同时保存每场景平均值。模型加载另列，JSON 另有“总时间＋模型加载”。输入核验、结果写盘和恢复等待不计入方法时间。这不是 16 并发批处理吞吐时间。

`comparison.json` 和 `report.zh.md` 只汇总各方法的时间。每个场景的 `timing.json` 保存时间分项及 Top-10 ID/分数，供审查场景隔离与实际计算；不会计算 Recall、NDCG 等效果指标。

## 复现入口（不会由文档更新自动运行）

在服务器项目根目录：

```bash
# 只核验 60 场景、配置、模型文件和输出路径；不建输出，不加载模型，不请求 API
.venv/bin/python -B scripts/run_stale_v2_efficiency.py --check

# 如另行授权重测，须指定全新目录；原 60 场景测量已完成
.venv/bin/python -B scripts/run_stale_v2_efficiency.py --output runs/experiments/<全新名称>

# 仅恢复该次尚未完成的测量
.venv/bin/python -B scripts/run_stale_v2_efficiency.py --output runs/experiments/<全新名称> --resume
```

输出：`runs/experiments/stale-v2-60scene-efficiency/`。新建独立缓存，不从历史实验导入响应、向量、图或排名。输出已存在时要求 `--resume`，配置或来源哈希改变时拒绝继续。

完成样本复用其原始计时，不重复编码或生成；未完成样本重新计算未落盘的本地步骤。已保存的有效生成响应只在本轮恢复时复用，保留其最初测得的耗时（含此前同请求传输失败的耗时），不会把缓存读取计为新生成。若响应只有 SQLite 缓存而缺少完整计时记录，拒绝给出缩短的测量结果。模型因恢复而再次加载的开销在单列模型加载项累计。普通未完成样本的本地失败重算成本不混入该场景最终一次完成步骤的对比时间。

`.running` 排他锁防重复启动；进程异常被强杀可能留下锁，确认无运行实例后才可人工移除。任何历史目录、主包、数据与 `.env` 都不改动。若需要另开测量，使用 `--output runs/experiments/<全新名称>`。

离线自测：

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_stale_v2_efficiency.py
```

测试仅使用假接口、假编码器、可控时钟和临时目录，不发真实请求或执行模型推理。


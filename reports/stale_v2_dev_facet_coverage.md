# STALE V2 Dev 势差扩散与多角度覆盖

固定 30 个开发场景（15 个 T1、15 个 T2），复用同一批四条探针、BGE 向量和原图。
主对照固定现行正扩散的分数和前 20 条候选，比较直接取前 10 与按多角度覆盖选前 10。
完整组合作为探索性对照，同时改用分通道扩散与选种，再从它自己的前 20 名中选择。
势差加分系数为 0.25，与现行正扩散换算到同一初分尺度后的系数一致。并集补边使用原始余弦再做行归一化。
两个全局势差组共享原 Top-5 种子。分通道组改为各通道最多 5 个种子，总数可达 20 个。
通道权重为前五均分减中位数的正部，阈值 t 为中位数加一半权重。峰值记为 p。
分数 s 高于阈值的种子以 t + (s − t)² / (p − t) 作为传播分。最终取通道最大分作基础相关度。
基础相关度取所有通道的最高分，权重为零的通道仍以原始余弦分参与。
覆盖重排在各自原前 20 名内贪心选前 10，覆盖权重为 1.0，相关度和通道贡献取非负部分。
原正扩散覆盖组保留历史分数作为基础分，换算到初分尺度，并用原探针分计算覆盖。
覆盖排名文件的 score 表示顺序，relevance_score 是重排前的基础分。金标只用于评测。

相对现行正扩散的拉回分两类。原挤出目标指仅探针时在前十、经现行正扩散后掉出前十的金标。另一类是两种基线都未排进前十的金标。

## Overall

| 方法 | R@3 | R@5 | R@10 | NDCG@10 | 原生命中 | 已标相容@10 | D80 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| anchored_probes_only | 54/173 (31.21%) | 79/173 (45.66%) | 118/173 (68.21%) | 0.6550 | 17/30 | 88 | 25.50 |
| anchored_pos_diffusion | 57/173 (32.95%) | 86/173 (49.71%) | 134/173 (77.46%) | 0.7178 | 21/30 | 100 | 18.20 |
| potential_directed | 54/173 (31.21%) | 80/173 (46.24%) | 124/173 (71.68%) | 0.6740 | 19/30 | 88 | 22.70 |
| potential_union | 54/173 (31.21%) | 80/173 (46.24%) | 122/173 (70.52%) | 0.6686 | 18/30 | 89 | 23.10 |
| potential_stratified | 54/173 (31.21%) | 79/173 (45.66%) | 122/173 (70.52%) | 0.6677 | 18/30 | 88 | 24.13 |
| positive_facet_coverage | 58/173 (33.53%) | 88/173 (50.87%) | 133/173 (76.88%) | 0.7141 | 21/30 | 100 | 18.30 |
| potential_stratified_facet_coverage | 57/173 (32.95%) | 83/173 (47.98%) | 124/173 (71.68%) | 0.6838 | 18/30 | 88 | 24.00 |

| 对比 | 拉回 / 推走 | 其中从第 11–20 名拉回 | 原挤出救回 / 总数 | 两基线均漏后拉回 | 原生拉回 / 推走 |
|---|---:|---:|---:|---:|---:|
| **主对照** positive_facet_coverage vs anchored_pos_diffusion | 1 / 2 | 1 | 0/6 | 1 | 0 / 0 |
| anchored_pos_diffusion vs anchored_probes_only | 22 / 6 | 17 | N/A | N/A | 5 / 1 |
| potential_directed vs anchored_pos_diffusion | 7 / 17 | 7 | 6/6 | 1 | 1 / 3 |
| potential_union vs potential_directed | 0 / 2 | 0 | N/A | N/A | 0 / 1 |
| potential_union vs anchored_pos_diffusion | 7 / 19 | 7 | 6/6 | 1 | 1 / 4 |
| potential_stratified vs potential_union | 0 / 0 | 0 | N/A | N/A | 0 / 0 |
| potential_stratified vs anchored_pos_diffusion | 7 / 19 | 7 | 6/6 | 1 | 1 / 4 |
| potential_stratified_facet_coverage vs potential_stratified | 2 / 0 | 2 | N/A | N/A | 0 / 0 |
| potential_stratified_facet_coverage vs anchored_pos_diffusion | 7 / 17 | 7 | 6/6 | 1 | 1 / 4 |

## T1

| 方法 | R@3 | R@5 | R@10 | NDCG@10 | 原生命中 | 已标相容@10 | D80 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| anchored_probes_only | 27/90 (30.00%) | 42/90 (46.67%) | 64/90 (71.11%) | 0.6513 | 12/15 | 41 | 22.40 |
| anchored_pos_diffusion | 27/90 (30.00%) | 46/90 (51.11%) | 70/90 (77.78%) | 0.6942 | 12/15 | 44 | 15.60 |
| potential_directed | 27/90 (30.00%) | 42/90 (46.67%) | 67/90 (74.44%) | 0.6697 | 12/15 | 43 | 20.20 |
| potential_union | 27/90 (30.00%) | 43/90 (47.78%) | 66/90 (73.33%) | 0.6643 | 12/15 | 43 | 20.33 |
| potential_stratified | 27/90 (30.00%) | 42/90 (46.67%) | 66/90 (73.33%) | 0.6631 | 12/15 | 42 | 21.20 |
| positive_facet_coverage | 28/90 (31.11%) | 47/90 (52.22%) | 70/90 (77.78%) | 0.6983 | 12/15 | 42 | 15.73 |
| potential_stratified_facet_coverage | 29/90 (32.22%) | 44/90 (48.89%) | 66/90 (73.33%) | 0.6768 | 12/15 | 42 | 21.07 |

| 对比 | 拉回 / 推走 | 其中从第 11–20 名拉回 | 原挤出救回 / 总数 | 两基线均漏后拉回 | 原生拉回 / 推走 |
|---|---:|---:|---:|---:|---:|
| **主对照** positive_facet_coverage vs anchored_pos_diffusion | 1 / 1 | 1 | 0/3 | 1 | 0 / 0 |
| anchored_pos_diffusion vs anchored_probes_only | 9 / 3 | 7 | N/A | N/A | 1 / 1 |
| potential_directed vs anchored_pos_diffusion | 4 / 7 | 4 | 3/3 | 1 | 1 / 1 |
| potential_union vs potential_directed | 0 / 1 | 0 | N/A | N/A | 0 / 0 |
| potential_union vs anchored_pos_diffusion | 4 / 8 | 4 | 3/3 | 1 | 1 / 1 |
| potential_stratified vs potential_union | 0 / 0 | 0 | N/A | N/A | 0 / 0 |
| potential_stratified vs anchored_pos_diffusion | 4 / 8 | 4 | 3/3 | 1 | 1 / 1 |
| potential_stratified_facet_coverage vs potential_stratified | 0 / 0 | 0 | N/A | N/A | 0 / 0 |
| potential_stratified_facet_coverage vs anchored_pos_diffusion | 4 / 8 | 4 | 3/3 | 1 | 1 / 1 |

## T2

| 方法 | R@3 | R@5 | R@10 | NDCG@10 | 原生命中 | 已标相容@10 | D80 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| anchored_probes_only | 27/83 (32.53%) | 37/83 (44.58%) | 54/83 (65.06%) | 0.6588 | 5/15 | 47 | 28.60 |
| anchored_pos_diffusion | 30/83 (36.14%) | 40/83 (48.19%) | 64/83 (77.11%) | 0.7414 | 9/15 | 56 | 20.80 |
| potential_directed | 27/83 (32.53%) | 38/83 (45.78%) | 57/83 (68.67%) | 0.6783 | 7/15 | 45 | 25.20 |
| potential_union | 27/83 (32.53%) | 37/83 (44.58%) | 56/83 (67.47%) | 0.6730 | 6/15 | 46 | 25.87 |
| potential_stratified | 27/83 (32.53%) | 37/83 (44.58%) | 56/83 (67.47%) | 0.6723 | 6/15 | 46 | 27.07 |
| positive_facet_coverage | 30/83 (36.14%) | 41/83 (49.40%) | 63/83 (75.90%) | 0.7298 | 9/15 | 58 | 20.87 |
| potential_stratified_facet_coverage | 28/83 (33.73%) | 39/83 (46.99%) | 58/83 (69.88%) | 0.6908 | 6/15 | 46 | 26.93 |

| 对比 | 拉回 / 推走 | 其中从第 11–20 名拉回 | 原挤出救回 / 总数 | 两基线均漏后拉回 | 原生拉回 / 推走 |
|---|---:|---:|---:|---:|---:|
| **主对照** positive_facet_coverage vs anchored_pos_diffusion | 0 / 1 | 0 | 0/3 | 0 | 0 / 0 |
| anchored_pos_diffusion vs anchored_probes_only | 13 / 3 | 10 | N/A | N/A | 4 / 0 |
| potential_directed vs anchored_pos_diffusion | 3 / 10 | 3 | 3/3 | 0 | 0 / 2 |
| potential_union vs potential_directed | 0 / 1 | 0 | N/A | N/A | 0 / 1 |
| potential_union vs anchored_pos_diffusion | 3 / 11 | 3 | 3/3 | 0 | 0 / 3 |
| potential_stratified vs potential_union | 0 / 0 | 0 | N/A | N/A | 0 / 0 |
| potential_stratified vs anchored_pos_diffusion | 3 / 11 | 3 | 3/3 | 0 | 0 / 3 |
| potential_stratified_facet_coverage vs potential_stratified | 2 / 0 | 2 | N/A | N/A | 0 / 0 |
| potential_stratified_facet_coverage vs anchored_pos_diffusion | 3 / 9 | 3 | 3/3 | 0 | 0 / 3 |

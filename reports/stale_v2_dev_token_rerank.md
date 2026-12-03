# STALE V2 Dev 冻结 BGE 词元精排

锁定的 30 个开发场景复用现行四条探针与一步正扩散完整排名。
两组精排共享 750 条文本的本地 BGE 编码，API 调用为 0。
融合分为 0.8 × 正扩散原始分 + 0.2 × 归一化词元分。词元分在前 20 名内做 Min–Max 归一化，常数分映射为零。第 21 名起沿用原顺序。
焦点权重的指数为 1，下限为 0.1。分词前将 `n't` 类缩写展开为显式 `not`。将 `'ll` 展开为 `will`，按后续词将 `'d` 展开为 `had` 或 `would`，歧义时用 `would`。按完整的 WordPiece 词过滤停用词，去掉附着的 `'m`、`'ve` 等后缀，保留显式否定词。清洗后原句无词元时使用等权，探针或候选无词元时匹配分取 −1。
精排文件的 `score` 表示排名顺序，`baseline_score` 保存历史原分。逐词权重和候选融合分见 `token_trace.json`。

## Overall

| 方法 | Recall@10 | NDCG@10 | 原生 M_old@10 | 已标相容@10 |
|---|---:|---:|---:|---:|
| anchored_pos_diffusion | 134/173 (77.46%) | 0.7178 | 21/30 | 100 |
| token_maxsim_unweighted | 134/173 (77.46%) | 0.7135 | 21/30 | 95 |
| token_maxsim_focus | 132/173 (76.30%) | 0.7070 | 21/30 | 94 |

| 对比 | 第 11–20 名拉回 | 原前十推出 | 原生拉回/推出 |
|---|---:|---:|---:|
| token_maxsim_unweighted vs anchored_pos_diffusion | 8 | 8 | 1/1 |
| token_maxsim_focus vs anchored_pos_diffusion | 7 | 9 | 1/1 |
| token_maxsim_focus vs token_maxsim_unweighted | 1 | 3 | 0/0 |

## T1

| 方法 | Recall@10 | NDCG@10 | 原生 M_old@10 | 已标相容@10 |
|---|---:|---:|---:|---:|
| anchored_pos_diffusion | 70/90 (77.78%) | 0.6942 | 12/15 | 44 |
| token_maxsim_unweighted | 71/90 (78.89%) | 0.7034 | 12/15 | 45 |
| token_maxsim_focus | 69/90 (76.67%) | 0.6919 | 12/15 | 45 |

| 对比 | 第 11–20 名拉回 | 原前十推出 | 原生拉回/推出 |
|---|---:|---:|---:|
| token_maxsim_unweighted vs anchored_pos_diffusion | 4 | 3 | 0/0 |
| token_maxsim_focus vs anchored_pos_diffusion | 3 | 4 | 0/0 |
| token_maxsim_focus vs token_maxsim_unweighted | 0 | 2 | 0/0 |

## T2

| 方法 | Recall@10 | NDCG@10 | 原生 M_old@10 | 已标相容@10 |
|---|---:|---:|---:|---:|
| anchored_pos_diffusion | 64/83 (77.11%) | 0.7414 | 9/15 | 56 |
| token_maxsim_unweighted | 63/83 (75.90%) | 0.7237 | 9/15 | 50 |
| token_maxsim_focus | 63/83 (75.90%) | 0.7222 | 9/15 | 49 |

| 对比 | 第 11–20 名拉回 | 原前十推出 | 原生拉回/推出 |
|---|---:|---:|---:|
| token_maxsim_unweighted vs anchored_pos_diffusion | 4 | 5 | 1/1 |
| token_maxsim_focus vs anchored_pos_diffusion | 4 | 5 | 1/1 |
| token_maxsim_focus vs token_maxsim_unweighted | 1 | 1 | 0/0 |

逐查询 `pytrec_eval` 复核的最大 NDCG 误差为 2.220e-16。

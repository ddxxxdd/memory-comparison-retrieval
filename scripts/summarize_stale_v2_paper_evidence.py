"""Build paper tables and paired statistics from frozen STALE V2 artifacts."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np
from scipy.stats import wilcoxon

from memory_retrieval.bipolar_graph import build_knn_transition, compute_bipolar_diffusion_scores
from memory_retrieval.data import read_jsonl, sha256_file, write_json
from memory_retrieval.dataset import load_dataset
from scripts import run_stale_v2_suite as suite
from scripts import run_stale_v2_60scene_hyperparam_sensitivity as sensitivity

EXPERIMENTS = ROOT / "runs/experiments"
SOURCE = EXPERIMENTS / "stale-v2-400scene-suite-current-env-20261125"
GENERIC = EXPERIMENTS / "stale-v2-400scene-generic-conflict-comparison"
FREE = EXPERIMENTS / "stale-v2-400scene-free-four-probes"
HISTORY = EXPERIMENTS / "stale-v2-60scene-bipolar-seed20261122"
QWEN = EXPERIMENTS / "stale-v2-60scene-qwen-emb-seed20261122"
OUTPUT = EXPERIMENTS / "stale-v2-paper-evidence"
REPORT = ROOT / "reports/stale_v2_paper_evidence.zh.md"
PROBES, MAIN, LEGACY = "anchored_probes_only", "anchored_pos_diffusion", "anchored_bipolar_diffusion"
GEN_ONLY, GEN_POS, FREE_ONLY = "llm_generic_4rewrite_only", "llm_generic_4rewrite_pos_diffusion", "free_four_probes_only"
BASELINES = ("bm25", "dense", "hybrid", "sparsecl_arguana", "sparsecl_msmarco", "sparsecl_hotpotqa", GEN_ONLY, GEN_POS)
ARMS = (*BASELINES, PROBES, MAIN, LEGACY, FREE_ONLY)
NAMES = {"bm25": "BM25", "dense": "BGE Dense", "hybrid": "Hybrid", "sparsecl_arguana": "SparseCL ArguAna",
         "sparsecl_msmarco": "SparseCL MS MARCO", "sparsecl_hotpotqa": "SparseCL HotpotQA",
         GEN_ONLY: "通用冲突四改写", GEN_POS: "通用冲突四改写＋正扩散", PROBES: "仅冲突探针",
         MAIN: "冲突探针＋正扩散（主方法）", LEGACY: "探针＋正负扩散（旧版）", FREE_ONLY: "自由四探针（去四角度）"}
CONTRASTS = tuple((MAIN, arm) for arm in BASELINES) + (
    (PROBES, GEN_ONLY), (MAIN, PROBES), (GEN_POS, GEN_ONLY), (LEGACY, MAIN), (PROBES, FREE_ONLY))
SEED, BOOTSTRAPS = 20261122, 20_000
read, require = suite.read, suite.require


def checked(path, provenance, expected=None):
    digest = sha256_file(path)
    require(expected is None or digest == expected, f"Source hash mismatch: {path}")
    provenance[path.relative_to(ROOT).as_posix()] = digest
    return path


def load_rows(folder, arm, provenance, manifest=None):
    name = f"arms/{arm}.jsonl"
    return read_jsonl(checked(folder / name, provenance, manifest[name] if manifest is not None else None))


def load_sources(provenance):
    protocol = read(checked(SOURCE / "protocol.json", provenance))
    require(protocol["dataset_counts"] == suite.EXPECTED_COUNTS and protocol["graph"] == suite.GRAPH,
            "Unexpected source dataset or frozen parameters")
    for name, digest in protocol["input_sha256"].items():
        checked(SOURCE / "inputs" / name, provenance, digest)
    dataset = load_dataset(SOURCE / "inputs")
    require(len(dataset.queries) == 400 and len(dataset.memories) == 107708
            and sum(len(g["conflict_old_memory_ids"]) for g in dataset.gold) == 2218, "Unexpected input counts")
    for name, digest in protocol["package_sha256"].items():
        checked(ROOT / "memory_retrieval" / name, provenance, digest)
    complete = read(checked(SOURCE / "main/completion.json", provenance))
    require(complete["status"] == "complete", "Incomplete main run")
    rows = {arm: load_rows(SOURCE / "main", arm, provenance, complete["sha256"]) for arm in suite.MAIN_ARMS}
    generic_complete = read(checked(GENERIC / "completion.json", provenance))
    require(generic_complete["status"] == "complete", "Incomplete generic comparison")
    generic_protocol = read(checked(GENERIC / "protocol.json", provenance, generic_complete["sha256"]["protocol.json"]))
    require(generic_protocol["llm"] == protocol["llm"] and generic_protocol["graph"] == protocol["graph"]
            and generic_protocol["source"]["protocol_sha256"] == sha256_file(SOURCE / "protocol.json"), "Generic source differs")
    for arm in (PROBES, MAIN):
        require(load_rows(GENERIC, arm, provenance, generic_complete["sha256"]) == rows[arm], "Reused control rankings changed")
    rows.update({arm: load_rows(GENERIC, arm, provenance, generic_complete["sha256"]) for arm in (GEN_ONLY, GEN_POS)})
    free_status = read(checked(FREE / "status.json", provenance))
    free_protocol = read(checked(FREE / "protocol.json", provenance))
    free_verification = read(checked(FREE / "verification.json", provenance))
    require(free_status["status"] == "complete" and free_verification["status"] == "passed"
            and free_protocol["llm"] == protocol["llm"]
            and free_protocol["source"]["protocol_sha256"] == sha256_file(SOURCE / "protocol.json"), "Free-probe source differs")
    require(load_rows(FREE, PROBES, provenance) == rows[PROBES], "Free-probe control differs")
    rows[FREE_ONLY] = load_rows(FREE, FREE_ONLY, provenance)
    rows = {arm: rows[arm] for arm in ARMS}
    suite.check_rows(dataset, rows, ARMS)
    return dataset, rows, protocol


def per_scene_metrics(dataset, rows):
    gold = {g["query_id"]: g for g in dataset.gold}
    queries = {q["query_id"]: q for q in dataset.queries}
    compatible = {m.memory_id for m in dataset.memories if isinstance(m.source_ref, dict)
                  and m.source_ref.get("record_type") == "synthetic" and m.source_ref.get("augmentation_group") == "compatible"}
    results = {}
    for arm, records in rows.items():
        result = {}
        for row in records:
            qid = row["query_id"]
            targets = set(gold[qid]["conflict_old_memory_ids"])
            details = gold[qid]["target_details"]
            order = [c["memory_id"] for c in row["ranked_candidates"]]
            positions = {mid: i for i, mid in enumerate(order, 1)}
            gold_ranks = sorted(positions[mid] for mid in targets)
            needed = (4 * len(targets) + 4) // 5
            top = set(order[:10])
            sources = Counter(details[mid]["source"] for mid in top & targets)
            dcg = sum(1 / math.log2(i + 1) for i in gold_ranks if i <= 10)
            ideal = sum(1 / math.log2(i + 1) for i in range(1, min(10, len(targets)) + 1))
            result[qid] = {"scenario_id": queries[qid]["scenario_id"], "type": queries[qid]["source_ref"]["type"],
                           "gold_count": len(targets), "hits3": len(set(order[:3]) & targets),
                           "hits5": len(set(order[:5]) & targets), "hits10": len(top & targets), "ndcg10": dcg / ideal,
                           "native_hits10": sources["stale_native"], "synthetic_hits10": sources["synthetic_review"],
                           "compatible10": len((top - targets) & compatible), "nongold10": len(top - targets),
                           "depth80": gold_ranks[needed - 1], "nongold80": gold_ranks[needed - 1] - needed,
                           "depth100": gold_ranks[-1], "fully_covered10": gold_ranks[-1] <= 10,
                           "r_precision": sum(i <= len(targets) for i in gold_ranks) / len(targets),
                           "ap": sum(n / i for n, i in enumerate(gold_ranks, 1)) / len(targets)}
        results[arm] = result
    return results


def aggregate(per_scene, ids):
    ids = sorted(ids)
    require(bool(ids), "Empty scope")
    result = {}
    for arm, records in per_scene.items():
        values = [records[qid] for qid in ids]
        total = sum(r["gold_count"] for r in values)
        count = len(values)
        sum_keys = ("hits3", "hits5", "hits10", "native_hits10", "synthetic_hits10", "compatible10", "nongold10", "fully_covered10")
        row = {key: sum(r[key] for r in values) for key in sum_keys}
        row.update(scenes=count, targets=total, native_targets=count, synthetic_targets=total - count)
        for k in (3, 5, 10):
            row[f"recall{k}"] = row[f"hits{k}"] / total
        for key in ("ndcg10", "depth80", "nongold80", "depth100", "r_precision", "ap"):
            row[key] = float(np.mean([r[key] for r in values]))
        row["median_depth80"] = float(np.median([r["depth80"] for r in values]))
        row["gold_per_top10"] = row["hits10"] / count
        row["nongold_per_top10"] = row["nongold10"] / count
        row["compatible_per_top10"] = row["compatible10"] / count
        row["other_per_top10"] = (row["nongold10"] - row["compatible10"]) / count
        row["labeled_precision10"] = row["hits10"] / (10 * count)
        result[arm] = row
    return result


def holm_adjust(pvalues):
    order = np.argsort(pvalues, kind="stable")
    adjusted, largest = [0.0] * len(pvalues), 0.0
    for index, original in enumerate(order):
        largest = max(largest, min(1.0, (len(pvalues) - index) * pvalues[original]))
        adjusted[original] = largest
    return adjusted


def paired_statistics(per_scene, ids, contrasts=CONTRASTS, replicates=BOOTSTRAPS):
    ids = sorted(ids)
    template = next(iter(per_scene.values()))
    rng = np.random.default_rng(SEED)
    strata = [[i for i, qid in enumerate(ids) if template[qid]["type"] == t] for t in ("T1", "T2")]
    draws = np.concatenate([rng.choice(s, (replicates, len(s)), replace=True) for s in strata if s], axis=1)
    counts = np.array([template[qid]["gold_count"] for qid in ids])
    boot_denominators = counts[draws].sum(axis=1)
    result = []
    for reference, baseline in contrasts:
        delta_ndcg = np.array([per_scene[reference][q]["ndcg10"] - per_scene[baseline][q]["ndcg10"] for q in ids])
        delta_hits = np.array([per_scene[reference][q]["hits10"] - per_scene[baseline][q]["hits10"] for q in ids])
        delta_depth = np.array([per_scene[reference][q]["depth80"] - per_scene[baseline][q]["depth80"] for q in ids])
        rounded = np.round(delta_ndcg, 12)
        test = wilcoxon(rounded, zero_method="pratt", alternative="two-sided", correction=False, method="approx") if np.any(rounded) else None
        result.append({"reference": reference, "baseline": baseline, "scenes": len(ids),
                       "delta_recall10": float(delta_hits.sum() / counts.sum()),
                       "recall10_ci95": np.quantile(delta_hits[draws].sum(axis=1) / boot_denominators, [0.025, 0.975]).tolist(),
                       "delta_ndcg10": float(delta_ndcg.mean()),
                       "ndcg10_ci95": np.quantile(delta_ndcg[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                       "delta_depth80": float(delta_depth.mean()),
                       "depth80_ci95": np.quantile(delta_depth[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                       "wilcoxon_p_ndcg": float(test.pvalue) if test is not None else 1.0,
                       "wins": int((rounded > 0).sum()), "ties": int((rounded == 0).sum()), "losses": int((rounded < 0).sum())})
    for row, adjusted in zip(result, holm_adjust([r["wilcoxon_p_ndcg"] for r in result]), strict=True):
        row["holm_p_ndcg"] = adjusted
    return result


def scope_definitions(dataset, provenance):
    selection = read(checked(HISTORY / "selection.json", provenance))
    old_dev = read(checked(EXPERIMENTS / "stale-v2-frozen-residual-graph-eval/summary.json", provenance))["selection"]["dev_scene_ids"]
    all_ids = {q["query_id"] for q in dataset.queries}
    dev_ids = {q["query_id"] for q in dataset.queries if q["scenario_id"] in old_dev}
    require(len(dev_ids) == 30, "Unexpected recorded Dev set")
    history_ids = {r["query_id"] for r in selection["scenarios"]}
    require(len(history_ids) == 60 and history_ids <= all_ids, "Unexpected fixed historical sample")
    return {"Overall": all_ids,
            **{t: {q["query_id"] for q in dataset.queries if q["source_ref"]["type"] == t} for t in ("T1", "T2")},
            "without_dev30": all_ids - dev_ids, "historical60_current_run": history_ids}, {
                "dev_scene_ids": old_dev, "early_exclusion_counts": selection["counts"],
                "interpretation": "Descriptive subsets of an already inspected full dataset; not new independent tests"}


def graph_sensitivity(provenance):
    dataset, vectors, model, protocol, hashes = sensitivity.load_inputs()
    for name, digest in hashes.items():
        checked(HISTORY / name, provenance, digest)
    manifest = read(HISTORY / "completion.json")["artifacts_sha256"]
    controls = {arm: load_rows(HISTORY, arm, provenance, manifest) for arm in ("dense", PROBES, MAIN)}
    suite.check_rows(dataset, controls, tuple(controls))
    defaults = {"k": 5, "top_seeds": 5, "alpha": 0.2}
    scans = {key: sensitivity.SCANS[key] for key in defaults}
    points = {"default": defaults}
    for key, values in scans.items():
        for value in values:
            if value != defaults[key]:
                points[f"{key}={value}"] = {**defaults, key: value}
    output_rows = {name: [] for name in points}
    for _, (memory_indices, query_indices) in dataset.groups().items():
        i, = query_indices
        docs = [dataset.memories[j] for j in memory_indices]
        bank = vectors["memories"][memory_indices]
        probes = vectors["anchored_violation_probes"][4 * i:4 * i + 4]
        graphs = {k: build_knn_transition(bank, docs, k=k) for k in scans["k"]}
        for name, parameters in points.items():
            scores = compute_bipolar_diffusion_scores(vectors["queries"][i], probes, bank, graphs[parameters["k"]], docs,
                       top_seeds=parameters["top_seeds"], alpha=parameters["alpha"])[MAIN]
            output_rows[name].append(suite.ranked_row(dataset.queries[i], docs, name, scores))
    expected = {r["query_id"]: r["ranked_candidates"] for r in controls[MAIN]}
    require(all(r["ranked_candidates"] == expected[r["query_id"]] for r in output_rows["default"]), "Positive default replay changed")
    _, _, _, verification = suite.evaluate_rankings(dataset, output_rows)
    metrics = per_scene_metrics(dataset, output_rows)
    return {"source_run": HISTORY.name, "source_llm": protocol["llm"], "prompt_sha256": protocol["prompt_sha256"],
            "method": MAIN, "defaults": defaults, "scan_values": scans, "points": points,
            "metrics": aggregate(metrics, metrics["default"].keys()), "verification": verification,
            "rankings": output_rows, "zero_model_calls": True, "default_rankings_exact": True}, dataset, controls


def qwen_supplement(dataset, bge_controls, provenance):
    protocol = read(checked(QWEN / "protocol.json", provenance))
    comparison = read(checked(QWEN / "comparison.json", provenance))
    require(protocol["dataset_version"] == "v2" and protocol["llm_calls"] == 0
            and protocol["graph"] == suite.GRAPH, "Unexpected Qwen comparison")
    for name, digest in protocol["source_artifact_sha256"].items():
        checked(HISTORY / name, provenance, digest)
    require(protocol["prompt_sha256"] == read(HISTORY / "protocol.json")["prompt_sha256"], "Qwen probe source differs")
    other = load_dataset(QWEN / "inputs")
    require(other.queries == dataset.queries and other.memories == dataset.memories and other.gold == dataset.gold,
            "Qwen historical inputs differ")
    for path in (QWEN / "inputs").glob("*.jsonl"):
        checked(path, provenance)
    rows = {arm: load_rows(QWEN, arm, provenance) for arm in ("dense", PROBES, MAIN)}
    suite.check_rows(dataset, rows, tuple(rows))
    result = {}
    for label, data in (("BGE", bge_controls), ("Qwen", rows)):
        values = per_scene_metrics(dataset, data)
        result[label] = aggregate(values, values[MAIN].keys())
        _, _, _, verification = suite.evaluate_rankings(dataset, data)
        result[label + "_verification"] = verification
    for arm, row in result["Qwen"].items():
        recorded = comparison["groups"]["Overall"]["methods"][arm]
        require(row["hits10"] == recorded["at_k"]["10"]["hits"] and abs(row["ndcg10"] - recorded["ndcg_at_10"]) < 1e-12,
                "Qwen recalculation differs")
    return result


def costs_and_cases(dataset, rows, per_scene, provenance):
    complete = read(SOURCE / "main/completion.json")["sha256"]
    anchored = [read(checked(SOURCE / "main" / f"requests/{suite.ANCHOR}/{q['query_id']}.json", provenance,
                     complete[f"requests/{suite.ANCHOR}/{q['query_id']}.json"])) for q in dataset.queries]
    generic_manifest = read(GENERIC / "completion.json")["sha256"]
    generic = [read(checked(GENERIC / f"requests/{q['query_id']}.json", provenance,
                    generic_manifest[f"requests/{q['query_id']}.json"])) for q in dataset.queries]
    def totals(records):
        known = [r["response"].get("usage") for r in records if isinstance(r["response"].get("usage"), dict)]
        return {"logical_responses": len(records), "missing_usage": len(records) - len(known),
                **{k: sum(u.get(k) or 0 for u in known) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}}
    cost = {"anchored": totals(anchored), "generic": totals(generic),
            "generic_execution": read(checked(GENERIC / "comparison.json", provenance, generic_manifest["comparison.json"]))["costs"],
            "scope": "Raw usage of 400 retained responses per generator; not equal token budgets or per-query production latency"}
    by_q = {q["query_id"]: q for q in dataset.queries}
    texts = {m.memory_id: m.content for m in dataset.memories}
    gold = {g["query_id"]: g for g in dataset.gold}
    orders = {arm: {r["query_id"]: [c["memory_id"] for c in r["ranked_candidates"]] for r in rows[arm]} for arm in (PROBES, MAIN)}
    probes = {r["query_id"]: r["texts"] for r in anchored}
    cases = {}
    for qid in sorted(by_q):
        native, = [mid for mid, detail in gold[qid]["target_details"].items() if detail["source"] == "stale_native"]
        before, after = (orders[arm][qid].index(native) + 1 for arm in (PROBES, MAIN))
        kind = "native_entered_top10" if before > 10 >= after else "native_left_top10" if before <= 10 < after else None
        if kind and kind not in cases:
            cases[kind] = {"query_id": qid, "type": by_q[qid]["source_ref"]["type"], "query": by_q[qid]["content"],
                           "native_memory": texts[native], "probe_rank": before, "positive_rank": after, "probes": probes[qid]}
    cost["case_selection"] = "First query_id in lexical order for each native target entering/leaving Top-10"
    return cost, cases


def percent(value):
    return f"{100 * value:.2f}"


def table(metrics, arms):
    lines = ["| 方法 | R@3 % | R@5 % | R@10 % | NDCG@10 | 官方命中 | 合成命中 | R-Precision | MAP |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        r = metrics[arm]
        lines.append(f"| {NAMES[arm]} | {percent(r['recall3'])} | {percent(r['recall5'])} | {percent(r['recall10'])} | "
                     f"{r['ndcg10']:.4f} | {r['native_hits10']}/{r['native_targets']} | {r['synthetic_hits10']}/{r['synthetic_targets']} | "
                     f"{r['r_precision']:.4f} | {r['ap']:.4f} |")
    return lines


def render(summary, statistics, scans, cases):
    groups = summary["groups"]
    lines = ["# STALE V2 论文证据与统一实验表", "", "更新日期为 2026-11-27。主方法采用冲突探针与一步正向图扩散，代码臂为 `anchored_pos_diffusion`。",
             "本报告从已保存排名重新计算指标，并用冻结向量补算两步方法的敏感性。400 场景含已有开发和结果分析所用场景，按全数据集评测解释。",
             "数据共 107,708 条旧记忆和 2,218 条金标，其中官方目标 400 条、合成目标 1,818 条。每条查询仅检索所属场景。",
             "[最终方法](../docs/conflict_probes_positive_diffusion_method.zh.md) · [评测定义](../docs/evaluation_protocol.zh.md)", "",
             "## 主实验", "", "每种 SparseCL 检查点都列出。同模型、每场景一次逻辑生成、四条文本构成 LLM 对照，相应 Token 开销单独统计。", ""]
    lines += table(groups["Overall"], (*BASELINES, MAIN))
    lines += ["", "## 模块与生成要求的对照", ""] + table(groups["Overall"], (PROBES, MAIN, LEGACY, GEN_ONLY, GEN_POS, FREE_ONLY))
    lines += ["", "自由四探针仅删除四角度分配。通用四改写更改整套生成要求，其结果用于评价完整生成策略。旧版含负向压制的结果按历史对照解释。", "",
              "## 候选占位与核查深度", "", "按既有金标计数。D80 是首次覆盖 ceil(0.8 × 该场景金标数) 时的深度，N80 是这一深度内的非金标数量。两者在离线评价中使用金标。", "",
              "| 方法 | Top-10 平均金标 | 平均非金标 | 平均已标相容 | 平均其他非金标 | D80 均值 / 中位 | N80 均值 | Top-10 找全场景 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in (*BASELINES, PROBES, MAIN, LEGACY):
        r = groups["Overall"][arm]
        lines.append(f"| {NAMES[arm]} | {r['gold_per_top10']:.3f} | {r['nongold_per_top10']:.3f} | {r['compatible_per_top10']:.3f} | "
                     f"{r['other_per_top10']:.3f} | {r['depth80']:.2f} / {r['median_depth80']:.1f} | {r['nongold80']:.2f} | {r['fully_covered10']}/400 |")
    a, b = groups["Overall"][MAIN], groups["Overall"][GEN_POS]
    lines += ["", f"两边使用同一图算法时，主方法每个 Top-10 比通用改写加图多含 {a['gold_per_top10']-b['gold_per_top10']:.3f} 条金标，"
              f"已标相容项多 {a['compatible_per_top10']-b['compatible_per_top10']:.3f} 条。总非金标占位减少与相容项占位增加同时出现，应分别讨论。", "",
              "## 配对统计", "", "本次统计属于已有结果上的事后分析。采用场景配对 Bootstrap 20,000 次，种子 20261122，总体按 T1/T2 分层。",
              "每次重采样重新计算命中总数与金标总数之比，得到 Micro Recall 差值区间。NDCG 和 D80 按场景均值计算差值。95% CI 为逐项百分位区间。",
              "双侧 Wilcoxon 检验作用于逐场景 NDCG 差值，Pratt 处理零差，秩计算前舍入至 12 位，采用正态近似。每个分析组的 13 项检验统一做 Holm 校正。",
              "总体为主要汇总，T1/T2 属于探索性分组，完整数值保存在 statistics.json。下面的差值均为前者减后者，D80 差值小于零表示核查候选更少。", "",
              "| 比较 | ΔR@10 百分点 [95% CI] | ΔNDCG [95% CI] | p / Holm p | ΔD80 [95% CI] | NDCG 胜/平/负 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in statistics["Overall"]:
        lo, hi = r["recall10_ci95"]
        nl, nh = r["ndcg10_ci95"]
        dl, dh = r["depth80_ci95"]
        lines.append(f"| {NAMES[r['reference']]} 对 {NAMES[r['baseline']]} | {100*r['delta_recall10']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | "
                     f"{r['delta_ndcg10']:+.4f} [{nl:+.4f}, {nh:+.4f}] | {r['wilcoxon_p_ndcg']:.3g} / {r['holm_p_ndcg']:.3g} | "
                     f"{r['delta_depth80']:+.2f} [{dl:+.2f}, {dh:+.2f}] | {r['wins']}/{r['ties']}/{r['losses']} |")
    lines += ["", "### 统计结果如何用于论文", "",
              "完整方法相对通用冲突改写加同一图扩散，以及正扩散相对仅探针，其 Recall 和平均 NDCG 差值的 95% 区间均为正，NDCG 的 Holm 校正检验也支持差异。证据适用于本次固定数据和固定生成响应。",
              "四角度与自由四探针的平均 Recall/NDCG 差值区间包含零；旧负向压制的平均 Recall/NDCG 差值区间也包含零。两组的 Wilcoxon 校正 p 值虽小于 0.05，但不能据此断言平均收益已被稳健确认。",
              "Wilcoxon 采用配对差值的符号秩，并非直接检验均值差；Bootstrap 区间估计这里报告的均值或 micro 比值差。二者回答不同问题，保留两种结果，不选择性引用有利的一种。",
              "移除负向压制的依据是简化最终方法及其整体收益权衡：其 Top-10 总命中没有增加，平均排序变化很小，同时 D80 变大。旧版对已标相容项的压低作用仍在候选占位表中保留，不能称其完全无效。",
              "四角度保留为冻结生成方案的一部分；当前结果更直接支持完整探针生成要求的效果，尚不足以把主要提升单独归因于四角度分配。",
              "显著性不消除数据构建偏好、开发中观察结果或单次 LLM 生成的局限；这些区间不包含重新生成探针的随机性，也不证明跨数据源泛化。", ""]
    for name in ("T1", "T2"):
        lines += ["", f"## {name} 场景结果", ""] + table(groups[name], (*BASELINES, PROBES, MAIN))
    lines += ["", "T1/T2 沿用官方场景类型。合成目标继承场景类别，具体关系还需逐条依据其标签解释。", "",
              "## 已记录场景子集", "", "下列子集只描述已保存排名。370 场景排除了近期 30 Dev，历史另有 43 场景排除记录，二者含义不同。"
              "结果已被查看以及方法选择的历史仍然存在，因此此处使用描述性子集名称。", ""]
    for name in ("without_dev30", "historical60_current_run"):
        lines += [f"### {name}", ""] + table(groups[name], (GEN_ONLY, GEN_POS, PROBES, MAIN)) + [""]
    lines += ["## 两步方法的敏感性", "", "使用历史 V2 60 场景、333 个目标和当时已保存的探针向量。历史生成网关单列在 sensitivity.json。"
              "沿用已有扫描点，只评价 k、top_seeds、alpha，对每个点直接读取正扩散输出。默认 60 份排名与历史正扩散逐条一致。",
              "所有扫描点都报告，默认参数固定，扫描结果用于描述变化。", "",
              "| 参数 | 取值 | R@10 % | NDCG@10 | D80 |", "|---|---:|---:|---:|---:|"]
    for key, values in scans["scan_values"].items():
        for value in values:
            name = "default" if value == scans["defaults"][key] else f"{key}={value}"
            r = scans["metrics"][name]
            lines.append(f"| {key} | {value} | {percent(r['recall10'])} | {r['ndcg10']:.4f} | {r['depth80']:.2f} |")
    lines += ["", "## 历史同场景编码器对照", "", "以下 BGE 与 Qwen 使用同一历史 V2 60 场景及同一批探针，采用两步主方法。"
              "这些生成来自历史网关，作为单独的编码器补充实验。", "", "| 编码器 | 方法 | R@10 % | NDCG@10 | 官方命中 |",
              "|---|---|---:|---:|---:|"]
    for encoder in ("BGE", "Qwen"):
        for arm in ("dense", PROBES, MAIN):
            r = summary["qwen_supplement"][encoder][arm]
            label = "原句 Dense" if arm == "dense" else NAMES[arm]
            lines.append(f"| {encoder} | {label} | {percent(r['recall10'])} | {r['ndcg10']:.4f} | {r['native_hits10']}/60 |")
    lines += ["", "## 生成开销", "", "按每组 400 份保留响应内的 usage 汇总，包含历史缓存中响应的用量。调用次数相同，Token 数分别报告。",
              "", "| 生成策略 | 响应数 | 输入 Token | 输出 Token | 总 Token | 缺少 usage |", "|---|---:|---:|---:|---:|---:|"]
    for key, label in (("anchored", "四角度探针"), ("generic", "通用四改写")):
        r = summary["costs"][key]
        lines.append(f"| {label} | {r['logical_responses']} | {r['prompt_tokens']} | {r['completion_tokens']} | {r['total_tokens']} | {r['missing_usage']} |")
    lines += ["", "本表反映接口报告的保留响应用量。原运行中的重试与编码计时见对应运行报告。批次时间受并发和网关状态影响，生产环境的单次延迟需要另行测量。", "",
              "## 原生目标的排名变化实例", "", "从原生目标进入或离开前十的场景中，各取 query_id 字典序第一条，便于复核。", ""]
    for kind, case in cases.items():
        lines += [f"### {kind}", "", f"场景 `{case['query_id']}`，类型 {case['type']}。原生目标排名从 {case['probe_rank']} 变为 {case['positive_rank']}。",
                  "", f"新记忆 `{case['query']}`", "", f"官方旧记忆 `{case['native_memory']}`", ""]
    lines += ["## 论文可以采用的表述", "",
              "- 在 STALE V2 全量场景中，完整生成要求优于所比较的通用冲突改写，且图扩散在两种生成方式上均增加目标召回。",
              "- 探针生成、图扩散和相容项抑制分别依据相应对照讨论，四角度分配的单独收益依据自由四探针消融及置信区间描述。",
              "- 候选中的金标占比、已标相容数量及核查深度同时报告，保留收益与误伤。",
              "- 数据使用官方目标及经模型评审的合成目标，独立人工抽检的情况按实际记录说明。",
              "- 本报告支持当前数据上的检索结论，跨数据源泛化与下游更新质量需要相应独立证据。", "",
              "## 复现与文件", "", "服务器仓库根目录运行 `.venv/bin/python -B scripts/summarize_stale_v2_paper_evidence.py`。",
              "已有汇总可加 `--check` 核对全部输出及来源哈希。汇总过程通过 Python 审计钩子禁止网络连接，模型调用数为零。",
              "`runs/experiments/stale-v2-paper-evidence/` 保存 summary.json、statistics.json、per_query_metrics.json、sensitivity.json、cases.json、provenance.json 和 completion.json。", ""]
    return "\n".join(lines)


def deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind"}:
        raise RuntimeError("Paper evidence is offline; network access is disabled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(deny_network)
    if OUTPUT.exists():
        require(args.check, "Output exists; use --check to verify the frozen evidence")
        complete = read(OUTPUT / "completion.json")
        require(complete["status"] == "complete", "Incomplete evidence output")
        suite.verify_files(OUTPUT, complete["sha256"])
        suite.verify_files(ROOT, read(OUTPUT / "provenance.json")["source_sha256"])
        require(REPORT.read_bytes() == (OUTPUT / "report.zh.md").read_bytes(), "Published report differs")
        print("Verified frozen paper evidence, source hashes and report")
        return
    require(not args.check, "Evidence output does not exist")
    provenance = {}
    dataset, rows, protocol = load_sources(provenance)
    print("Loaded 400-scene rankings", flush=True)
    per_scene = per_scene_metrics(dataset, rows)
    reference_groups, per_ndcg, _, verification = suite.evaluate_rankings(dataset, rows)
    for arm in rows:
        require(all(abs(per_scene[arm][q]["ndcg10"] - value) < 1e-12 for q, value in per_ndcg[arm].items()),
                "Independent per-query NDCG differs")
    scopes, selection = scope_definitions(dataset, provenance)
    groups = {name: aggregate(per_scene, ids) for name, ids in scopes.items()}
    for scope in ("Overall", "T1", "T2"):
        for arm, measured in groups[scope].items():
            reference = reference_groups[scope]["methods"][arm]
            for cutoff in (3, 5, 10):
                require(measured[f"hits{cutoff}"] == reference["at_k"][str(cutoff)]["hits"], "Recall differs")
            for key, other_key in (("ndcg10", "ndcg_at_10"), ("ap", "map"), ("r_precision", "macro_r_precision")):
                require(abs(measured[key] - reference[other_key]) < 1e-12, f"Metric differs: {key}")
    statistics = {name: paired_statistics(per_scene, scopes[name]) for name in ("Overall", "T1", "T2")}
    print("Computed unified metrics and 13 paired contrasts", flush=True)
    scans, old_data, old_controls = graph_sensitivity(provenance)
    qwen = qwen_supplement(old_data, old_controls, provenance)
    costs, cases = costs_and_cases(dataset, rows, per_scene, provenance)
    for path in (Path(__file__), Path(suite.__file__), Path(sensitivity.__file__)):
        checked(path, provenance)
    suite.verify_files(ROOT, provenance)
    summary = {"date": "2026-11-27", "main_method": MAIN, "llm": protocol["llm"], "groups": groups,
               "scope_query_ids": {name: sorted(ids) for name, ids in scopes.items()}, "selection": selection,
               "qwen_supplement": qwen, "costs": costs, "verification": verification,
               "statistics_protocol": {"seed": SEED, "bootstrap_replicates": BOOTSTRAPS, "stratified_by": "T1/T2",
                 "contrast_count": len(CONTRASTS), "multiplicity": "Holm across all NDCG contrasts within each group",
                 "analysis_status": "post-hoc analysis of inspected frozen results", "new_api_calls": 0, "encoder_inference": 0}}
    report = render(summary, statistics, scans, cases)
    OUTPUT.mkdir()
    for name, value in (("summary.json", summary), ("statistics.json", statistics), ("per_query_metrics.json", per_scene),
                        ("sensitivity.json", scans), ("cases.json", cases), ("provenance.json", {"source_sha256": provenance})):
        write_json(OUTPUT / name, value)
    (OUTPUT / "report.zh.md").write_text(report, encoding="utf-8")
    write_json(OUTPUT / "completion.json", {"status": "complete", "sha256": suite.hash_files(OUTPUT, [p.name for p in OUTPUT.iterdir() if p.is_file()])})
    require(not REPORT.exists() or REPORT.read_bytes() == (OUTPUT / "report.zh.md").read_bytes(), "Different report already exists")
    REPORT.write_text(report, encoding="utf-8")
    print(f"Completed paper evidence: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

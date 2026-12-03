"""Compare potential-based diffusion and greedy facet coverage on the locked STALE v2 Dev set."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np

from memory_retrieval.baselines import rank
from memory_retrieval.data import Memory, fingerprint, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
from scripts.run_stale_v2_dev_neg_sparse_mutex import LOCKED_TEST, locked_partition, native_hash
from scripts.run_stale_v2_suite import evaluate_rankings
from scripts.summarize_stale_v2_paper_evidence import aggregate, per_scene_metrics


OUTPUT = frozen.EXPERIMENTS / "stale-v2-dev-facet-coverage"
REPORT = ROOT / "reports/stale_v2_dev_facet_coverage.md"
PROBES, POSITIVE = frozen.PROBES, frozen.POSITIVE
DIRECTED = "potential_directed"
UNION = "potential_union"
STRATIFIED = "potential_stratified"
COVERAGE = "positive_facet_coverage"
FULL = "potential_stratified_facet_coverage"
ARMS = (PROBES, POSITIVE, DIRECTED, UNION, STRATIFIED, COVERAGE, FULL)
PRIMARY_CONTRAST = (COVERAGE, POSITIVE)
CONTRASTS = (PRIMARY_CONTRAST, (POSITIVE, PROBES), (DIRECTED, POSITIVE), (UNION, DIRECTED), (UNION, POSITIVE),
             (STRATIFIED, UNION), (STRATIFIED, POSITIVE), (FULL, STRATIFIED), (FULL, POSITIVE))
ALPHA = frozen.GRAPH["alpha"]
TOP_SEEDS = frozen.GRAPH["top_seeds"]
GAIN = ALPHA / (1 - ALPHA)
POOL_SIZE, TOP_K = 20, 10
THRESHOLD_FRACTION, COVERAGE_WEIGHT = 0.5, 1.0


def union_transition(bank, transition):
    receivers, donors = np.nonzero(transition)
    weights = np.einsum("ij,ij->i", bank[receivers], bank[donors], dtype=np.float64)
    frozen.require(np.all(weights > 0), "Cached graph edge has nonpositive cosine")
    directed = np.zeros_like(transition, dtype=np.float64)
    directed[receivers, donors] = weights
    union = np.maximum(directed, directed.T)
    totals = union.sum(axis=1, keepdims=True)
    return np.divide(union, totals, out=np.zeros_like(union), where=totals > 0)


def potential_scores(scores, transition, seed_values, active):
    receivers, donors = np.nonzero(transition)
    excess = np.maximum(0.0, seed_values[donors] - scores[receivers])
    contributions = excess * active[donors] * transition[receivers, donors, None]
    gains = np.zeros_like(scores, dtype=np.float64)
    np.add.at(gains, receivers, contributions)
    return scores + GAIN * gains


def facet_seeds(similarities, docs):
    weights = np.zeros(similarities.shape[1], dtype=np.float64)
    values = np.zeros_like(similarities, dtype=np.float64)
    active = np.zeros_like(similarities, dtype=bool)
    trace = []
    for column, scores in enumerate(similarities.T.astype(np.float64)):
        head = rank(scores, docs)[:TOP_SEEDS]
        median = float(np.median(scores))
        weights[column] = max(0.0, float(scores[head].mean()) - median)
        threshold = median + THRESHOLD_FRACTION * weights[column]
        peak = float(scores[head[0]])
        seeds = []
        if weights[column] > 0 and peak > threshold:
            for index in head:
                if scores[index] <= threshold:
                    break
                strength = (scores[index] - threshold) / (peak - threshold)
                values[index, column] = threshold + strength * (scores[index] - threshold)
                active[index, column] = True
                seeds.append({"memory_id": docs[index].memory_id, "cosine": float(scores[index]),
                              "potential": float(values[index, column])})
        trace.append({"probe": column + 1, "weight": float(weights[column]), "threshold": float(threshold),
                      "seeds": seeds})
    return weights, values, active, trace


def coverage_order(order, relevance, facets, weights, docs):
    relevance = np.maximum(0.0, relevance)
    contributions = np.maximum(0.0, facets).astype(np.float64)
    remaining = list(order[:POOL_SIZE])
    covered = np.zeros_like(weights)
    chosen, trace = [], []
    for _ in range(min(TOP_K, len(remaining))):
        extra = COVERAGE_WEIGHT * (np.log1p(contributions[remaining] / (1.0 + covered)) @ weights)
        marginal = relevance[remaining] + extra
        winner = min(range(len(remaining)), key=lambda pos: (-float(marginal[pos]), docs[remaining[pos]].memory_id))
        index = remaining.pop(winner)
        chosen.append(index)
        trace.append({"memory_id": docs[index].memory_id, "relevance": float(relevance[index]),
                      "coverage_gain": float(extra[winner]), "marginal_gain": float(marginal[winner])})
        covered += contributions[index]
    return [*chosen, *remaining, *order[POOL_SIZE:]], trace


def coverage_row(query, docs, arm, parent_order, relevance, facets, weights):
    order, trace = coverage_order(parent_order, relevance, facets, weights, docs)
    row = {"query_id": query["query_id"], "scenario_id": query["scenario_id"], "method": arm,
           "library_size": len(docs), "ranked_candidates": [
               {"memory_id": docs[index].memory_id, "score": float(len(order) - position),
                "relevance_score": float(relevance[index])} for position, index in enumerate(order)]}
    return row, trace


def score_scene(query, docs, bank, probes, transition, saved):
    index = {doc.memory_id: position for position, doc in enumerate(docs)}
    frozen.require(len(index) == len(docs), "Duplicate memory IDs")
    _, initial, probe_order = frozen.read_ranking(saved[PROBES], PROBES, query, index)
    _, positive, positive_order = frozen.read_ranking(saved[POSITIVE], POSITIVE, query, index)
    similarities = np.stack([bank @ probe for probe in probes], axis=1)
    seed_indices = [index[memory_id] for memory_id in probe_order[:TOP_SEEDS]]
    global_seeds = np.zeros_like(initial)
    global_seeds[seed_indices] = initial[seed_indices]
    replayed = (1 - ALPHA) * initial + ALPHA * (transition @ global_seeds)
    frozen.require(np.allclose(similarities.max(axis=1), initial, atol=frozen.SCORE_ATOL, rtol=0)
                   and np.allclose(replayed, positive, atol=frozen.SCORE_ATOL, rtol=0),
                   f"Cached rankings do not match vectors and graph: {query['query_id']}")

    active = np.zeros((len(docs), 1), dtype=bool)
    active[seed_indices, 0] = True
    union = union_transition(bank, transition)
    directed_scores = potential_scores(initial[:, None], transition, global_seeds[:, None], active)[:, 0]
    union_scores = potential_scores(initial[:, None], union, global_seeds[:, None], active)[:, 0]
    weights, seed_values, facet_active, seed_trace = facet_seeds(similarities, docs)
    facets = potential_scores(similarities, union, seed_values, facet_active)
    relevance = facets.max(axis=1)
    coverage, baseline_trace = coverage_row(query, docs, COVERAGE, [index[mid] for mid in positive_order],
                                            positive.astype(np.float64) / (1 - ALPHA), similarities, weights)
    full, full_trace = coverage_row(query, docs, FULL, rank(relevance, docs), relevance, facets, weights)
    return {PROBES: saved[PROBES][0], POSITIVE: saved[POSITIVE][0],
            DIRECTED: ranked_row(query, docs, DIRECTED, directed_scores),
            UNION: ranked_row(query, docs, UNION, union_scores),
            STRATIFIED: ranked_row(query, docs, STRATIFIED, relevance), COVERAGE: coverage, FULL: full}, {
                "global_seed_ids": probe_order[:TOP_SEEDS], "facet_seeds": seed_trace,
                "coverage_selection": {COVERAGE: baseline_trace, FULL: full_trace}}


def load_inputs(source, selection_path, locked_test):
    selected = frozen.load_selection(selection_path)
    _, test_ids, test_text_hashes = locked_partition(locked_test)
    frozen.require(not selected.keys() & test_ids, "Dev scene IDs overlap the locked Test set")
    stage = source / "main"
    protocol = json.loads((source / "protocol.json").read_bytes())
    completion = json.loads((stage / "completion.json").read_bytes())
    hashes = completion["sha256"]
    stage_protocol = json.loads(frozen.checked_bytes(stage / "protocol.json", hashes["protocol.json"]))
    frozen.require(completion["status"] == "complete" and completion["stage"] == stage_protocol["stage"] == "main"
                   and stage_protocol["suite_protocol_sha256"] == fingerprint(protocol)
                   and protocol["graph"] == frozen.GRAPH
                   and protocol["prompt_sha256"][frozen.VARIANT] == frozen.PROMPT_SHA256
                   and protocol["reuse"]["llm_generated_history"] is False,
                   "Expected the completed main stage with the current query-only prompt")
    query_ids = {query["query_id"] for query, _ in selected.values()}
    input_hashes = protocol["input_sha256"]
    queries = frozen.selected_jsonl(source / "inputs/queries.jsonl", "scenario_id", "source_ref",
                                    selected.keys(), input_hashes["queries.jsonl"])
    memories = frozen.selected_jsonl(source / "inputs/memories.jsonl", "scenario_id", "source_ref",
                                     selected.keys(), input_hashes["memories.jsonl"])
    golds = frozen.selected_jsonl(source / "inputs/gold.jsonl", "query_id", "review_status",
                                  query_ids, input_hashes["gold.jsonl"])
    frozen.require(sum(map(len, memories.values())) == frozen.EXPECTED_MEMORIES
                   and sum(len(row["conflict_old_memory_ids"]) for rows in golds.values() for row in rows)
                   == frozen.EXPECTED_TARGETS, "Dev corpus or target count changed")
    return selected, queries, memories, golds, test_text_hashes, protocol, hashes


def changes(rows, golds, ids, old_arm, new_arm):
    keys = ("top10_recovered", "top10_dropped", "recovered_from_11_to_20", "native_recovered", "native_dropped")
    totals = dict.fromkeys(keys, 0)
    against_positive = old_arm == POSITIVE
    if against_positive:
        totals.update(positive_displaced=0, positive_displaced_recovered=0, missed_by_both_recovered=0)
    for query_id in ids:
        old = rows[old_arm][query_id]["ranked_candidates"]
        new = rows[new_arm][query_id]["ranked_candidates"]
        old_positions = {item["memory_id"]: position for position, item in enumerate(old, 1)}
        new_top = {item["memory_id"] for item in new[:TOP_K]}
        probe_top = ({item["memory_id"] for item in rows[PROBES][query_id]["ranked_candidates"][:TOP_K]}
                     if against_positive else set())
        for memory_id, detail in golds[query_id]["target_details"].items():
            position = old_positions[memory_id]
            gained = position > TOP_K and memory_id in new_top
            lost = position <= TOP_K and memory_id not in new_top
            totals["top10_recovered"] += gained
            totals["top10_dropped"] += lost
            totals["recovered_from_11_to_20"] += gained and position <= POOL_SIZE
            totals["native_recovered"] += gained and detail["source"] == "stale_native"
            totals["native_dropped"] += lost and detail["source"] == "stale_native"
            if against_positive:
                displaced = position > TOP_K and memory_id in probe_top
                totals["positive_displaced"] += displaced
                totals["positive_displaced_recovered"] += gained and displaced
                totals["missed_by_both_recovered"] += gained and not displaced
    return totals


def evaluate(dataset, rows):
    _, trec, _, verification = evaluate_rankings(dataset, rows)
    per_scene = per_scene_metrics(dataset, rows)
    frozen.require(all(abs(rec["ndcg10"] - trec[arm][query_id]) < 1e-12
                       for arm, records in per_scene.items() for query_id, rec in records.items()),
                   "Per-scene NDCG@10 failed independent verification")
    by_query = {arm: {row["query_id"]: row for row in records} for arm, records in rows.items()}
    golds = {gold["query_id"]: gold for gold in dataset.gold}
    groups, contrasts = {}, {}
    for kind in ("Overall", "T1", "T2"):
        ids = [q["query_id"] for q in dataset.queries if kind == "Overall" or q["source_ref"]["type"] == kind]
        groups[kind] = aggregate(per_scene, ids)
        contrasts[kind] = [{"before": old, "after": new, "primary": (new, old) == PRIMARY_CONTRAST,
                            **changes(by_query, golds, ids, old, new)}
                           for new, old in CONTRASTS]
    return groups, contrasts, verification


def diagnose(source, selection, locked_test):
    selected, queries, memories, golds, test_text_hashes, protocol, hashes = load_inputs(source, selection, locked_test)
    stage = source / "main"
    dataset = Dataset({}, [], [], [])
    outputs = {arm: [] for arm in ARMS}
    traces, model, checkpoints = {}, {}, {}
    for scene_id, (locked_query, native_id) in selected.items():
        query, = queries[scene_id]
        query_id = query["query_id"]
        gold, = golds[query_id]
        docs = [Memory.from_dict(row) for row in memories[scene_id]]
        details = gold["target_details"]
        targets = set(gold["conflict_old_memory_ids"])
        by_id = {doc.memory_id: doc for doc in docs}
        frozen.require(query == locked_query and len(by_id) == len(docs) and len(docs) >= POOL_SIZE
                       and all(doc.scenario_id == scene_id for doc in docs)
                       and len(gold["conflict_old_memory_ids"]) == len(targets)
                       and targets == details.keys() and targets <= by_id.keys()
                       and all(detail["source"] in frozen.SOURCES for detail in details.values())
                       and [mid for mid, detail in details.items() if detail["source"] == "stale_native"] == [native_id]
                       and native_hash(by_id[native_id].content) not in test_text_hashes,
                       f"Dev inputs changed or native M_old overlaps Test: {scene_id}")
        _, vectors, transition, saved = frozen.load_scene(stage, hashes, query, memories[scene_id], gold,
                                                         protocol["llm"], model)
        scored, traces[scene_id] = score_scene(query, docs, vectors["memories"],
                                              vectors["anchored_violation_probes"], transition, saved)
        for arm, row in scored.items():
            outputs[arm].append(row)
        dataset.queries.append(query)
        dataset.gold.append(gold)
        dataset.memories.extend(docs)
        name = f"scenes/{scene_id}/complete.json"
        checkpoints[name] = hashes[name]
    groups, contrasts, verification = evaluate(dataset, outputs)
    frozen.require((groups["Overall"][PROBES]["hits10"], groups["Overall"][POSITIVE]["hits10"]) == (118, 134),
                   "Frozen Dev control Top-10 hits differ from the earlier diagnostic")
    summary = {"scope": "locked_30_dev_only", "scenario_ids": list(selected), "selection": str(selection),
               "selection_sha256": frozen.DEV_SELECTION_SHA256, "source": str(source),
               "source_protocol_sha256": sha256_file(source / "protocol.json"),
               "source_main_completion_sha256": sha256_file(stage / "completion.json"),
               "source_input_sha256": protocol["input_sha256"], "scene_checkpoints_sha256": checkpoints,
               "prompt_sha256": frozen.PROMPT_SHA256, "model": model, "locked_test_overlap": 0,
               "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0,
               "parameters": {"graph_k": frozen.GRAPH["k"], "alpha": ALPHA, "potential_gain": GAIN,
                              "global_seeds": TOP_SEEDS, "max_seeds_per_facet": TOP_SEEDS, "head_mean_size": TOP_SEEDS,
                              "threshold_fraction": THRESHOLD_FRACTION, "coverage_weight": COVERAGE_WEIGHT,
                              "coverage_pool": POOL_SIZE, "budget": TOP_K},
               "groups": groups, "contrasts": contrasts, "verification": verification}
    return summary, outputs, traces


def markdown(summary):
    lines = ["# STALE V2 Dev 势差扩散与多角度覆盖", "",
             "固定 30 个开发场景（15 个 T1、15 个 T2），复用同一批四条探针、BGE 向量和原图。",
             "主对照固定现行正扩散的分数和前 20 条候选，比较直接取前 10 与按多角度覆盖选前 10。",
             "完整组合作为探索性对照，同时改用分通道扩散与选种，再从它自己的前 20 名中选择。",
             "势差加分系数为 0.25，与现行正扩散换算到同一初分尺度后的系数一致。并集补边使用原始余弦再做行归一化。",
             "两个全局势差组共享原 Top-5 种子。分通道组改为各通道最多 5 个种子，总数可达 20 个。",
             "通道权重为前五均分减中位数的正部，阈值 t 为中位数加一半权重。峰值记为 p。",
             "分数 s 高于阈值的种子以 t + (s − t)² / (p − t) 作为传播分。最终取通道最大分作基础相关度。",
             "基础相关度取所有通道的最高分，权重为零的通道仍以原始余弦分参与。",
             "覆盖重排在各自原前 20 名内贪心选前 10，覆盖权重为 1.0，相关度和通道贡献取非负部分。",
             "原正扩散覆盖组保留历史分数作为基础分，换算到初分尺度，并用原探针分计算覆盖。",
             "覆盖排名文件的 score 表示顺序，relevance_score 是重排前的基础分。金标只用于评测。", "",
             "相对现行正扩散的拉回分两类。原挤出目标指仅探针时在前十、经现行正扩散后掉出前十的金标。"
             "另一类是两种基线都未排进前十的金标。", ""]
    for group, metrics in summary["groups"].items():
        lines.extend([f"## {group}", "", "| 方法 | R@3 | R@5 | R@10 | NDCG@10 | 原生命中 | 已标相容@10 | D80 均值 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, row in metrics.items():
            recall = " | ".join(f"{row[f'hits{cutoff}']}/{row['targets']} ({row[f'recall{cutoff}']:.2%})"
                                for cutoff in (3, 5, 10))
            lines.append(f"| {arm} | {recall} | {row['ndcg10']:.4f} | {row['native_hits10']}/{row['scenes']} | "
                         f"{row['compatible10']} | {row['depth80']:.2f} |")
        lines.extend(["", "| 对比 | 拉回 / 推走 | 其中从第 11–20 名拉回 | 原挤出救回 / 总数 | 两基线均漏后拉回 | 原生拉回 / 推走 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for row in summary["contrasts"][group]:
            label = "**主对照** " if row["primary"] else ""
            displaced = (f"{row['positive_displaced_recovered']}/{row['positive_displaced']}"
                         if "positive_displaced" in row else "N/A")
            lines.append(f"| {label}{row['after']} vs {row['before']} | {row['top10_recovered']} / {row['top10_dropped']} | "
                         f"{row['recovered_from_11_to_20']} | {displaced} | {row.get('missed_by_both_recovered', 'N/A')} | "
                         f"{row['native_recovered']} / {row['native_dropped']} |")
        lines.append("")
    return "\n".join(lines)


def publish(output, summary, rankings, traces):
    frozen.require_new_output(output)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
        staged = Path(directory) / "results"
        for arm, rows in rankings.items():
            write_jsonl(staged / "arms" / f"{arm}.jsonl", rows)
        report = staged / "report.zh.md"
        report.write_text(markdown(summary), encoding="utf-8")
        write_json(staged / "summary.json", {**summary, "report_sha256": sha256_file(report)})
        write_json(staged / "selection_trace.json", traces)
        frozen.rename_directory_noreplace(staged, output)


def publish_report(output, report):
    frozen.require(output.is_dir() and not output.is_symlink(), "The completed diagnostic directory is required")
    summary = json.loads((output / "summary.json").read_bytes())
    frozen.require(summary["scope"] == "locked_30_dev_only", "Unexpected diagnostic scope")
    content = frozen.checked_bytes(output / "report.zh.md", summary["report_sha256"])
    frozen.publish_once(report, content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Publish the saved report without scoring again")
    args = parser.parse_args(argv)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    sys.addaudithook(frozen.forbid_network)
    if not args.publish_report:
        frozen.require_new_output(OUTPUT)
        frozen.require_new_output(REPORT)
        summary, rankings, traces = diagnose(frozen.SOURCE, frozen.DEV_SELECTION, frozen.EXPERIMENTS / LOCKED_TEST)
        publish(OUTPUT, summary, rankings, traces)
    publish_report(OUTPUT, REPORT)
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()

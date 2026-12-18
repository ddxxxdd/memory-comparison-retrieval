"""Compare fixed graph-propagation rounds with the frozen mean-state solution on Dev 30."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory


def offline(event, args):
    blocked = {"torch", "transformers", "sentence_transformers", "onnxruntime", "openai"}
    if event.startswith("socket.") or (event == "import" and args[0].split(".")[0] in blocked):
        raise RuntimeError(f"Offline evaluation blocked {event}")


sys.addaudithook(offline)
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "4"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from memory_retrieval.data import Memory, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row
from scripts import historical_v2_compat
from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
from scripts import run_stale_v2_frozen_bank_centrality_eval as corpus_checks
from scripts.run_stale_v2_dev_facet_coverage import load_inputs
from scripts.run_stale_v2_dev_neg_sparse_mutex import LOCKED_TEST, native_hash, rename_directory_noreplace, require_new_output
from scripts.run_stale_v2_suite import evaluate_rankings
from scripts.summarize_stale_v2_paper_evidence import aggregate, per_scene_metrics


EXPERIMENTS = frozen.EXPERIMENTS
SOURCE = frozen.SOURCE
SELECTION = frozen.DEV_SELECTION
LOCKED_TEST_PATH = EXPERIMENTS / LOCKED_TEST
OUTPUT = EXPERIMENTS / "stale-v2-dev30-mean-state-propagation-directed-20261218"
REPORT = ROOT / "reports/stale_v2_dev30_mean_state_propagation_directed.md"
K, BETA, LAMBDA = 5, 2.0, 2.5
ROUNDS = (1, 2, 3)
NO_GRAPH, EXACT = "no_graph", "exact_solution"
STEP_ARMS = tuple(f"fixed_{rounds}_step" for rounds in ROUNDS)
ARMS = (NO_GRAPH, *STEP_ARMS, EXACT)
CORPORA = ("augmented", "native")
PARAMETERS = {"beta": BETA, "lambda": LAMBDA, "graph_k": K, "edge_sigma": 2.0}
require = frozen.require


def unit_vectors(values):
    values = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    require(np.isfinite(values).all() and np.allclose(norms, 1.0, atol=1e-5, rtol=0),
            "Expected frozen unit BGE vectors")
    return values / norms


def graph_weights(bank, memory_ids):
    bank = np.asarray(bank, dtype=np.float64)
    count = len(bank)
    require(bank.ndim == 2 and count > 1 and len(memory_ids) == count
            and len(set(memory_ids)) == count and np.isfinite(bank).all()
            and np.allclose(np.linalg.norm(bank, axis=1), 1.0, atol=1e-5, rtol=0),
            "Expected aligned unit old-memory vectors")
    similarities = bank @ bank.T
    off_diagonal = similarities[~np.eye(count, dtype=bool)]
    threshold = float(off_diagonal.mean() + 2.0 * off_diagonal.std())
    directed = np.zeros_like(similarities)
    identifiers = np.asarray(memory_ids, dtype=str)
    for index, row in enumerate(similarities):
        order = np.lexsort((identifiers, -row))
        neighbors = order[order != index][:min(K, count - 1)]
        directed[index, neighbors] = np.maximum(0.0, row[neighbors] - threshold)
    np.fill_diagonal(directed, 0.0)
    return directed, threshold


def propagation_scores(initial, penalty_difference, weights):
    require(initial.ndim == penalty_difference.ndim == 1 and initial.shape == penalty_difference.shape
            and weights.shape == (len(initial), len(initial)) and np.isfinite(weights).all()
            and np.isfinite(initial).all() and np.isfinite(penalty_difference).all()
            and np.all(initial >= 0) and np.all(penalty_difference >= 0) and np.all(weights >= 0)
            and not np.any(np.diag(weights)),
            "Invalid nonnegative source, penalty or directed graph")
    started = time.perf_counter()
    degree = weights.sum(axis=1)
    denominator = 1.0 + BETA * penalty_difference + LAMBDA * degree
    setup_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores = {NO_GRAPH: initial / (1.0 + BETA * penalty_difference)}
    timings = {NO_GRAPH: time.perf_counter() - started}
    propagated = initial.copy()
    elapsed = setup_seconds
    for rounds in ROUNDS:
        started = time.perf_counter()
        propagated = (initial + LAMBDA * (weights @ propagated)) / denominator
        elapsed += time.perf_counter() - started
        scores[f"fixed_{rounds}_step"] = propagated.copy()
        timings[f"fixed_{rounds}_step"] = elapsed
    started = time.perf_counter()
    system = np.diag(denominator) - LAMBDA * weights
    exact = np.linalg.solve(system, initial)
    timings[EXACT] = setup_seconds + time.perf_counter() - started
    scores[EXACT] = exact
    residuals = {arm: float(np.max(np.abs(system @ values - initial))) for arm, values in scores.items()}
    require(all(np.isfinite(values).all() for values in scores.values()), "Nonfinite ranking scores")
    require(residuals[EXACT] <= 1e-10 * max(1.0, float(np.max(initial))), "Exact linear solve failed")
    return scores, timings, residuals


def score_variants(bank, query, probes, memory_ids):
    started = time.perf_counter()
    bank, query, probes = (unit_vectors(values) for values in (bank, query, probes))
    require(bank.ndim == 2 and query.shape == (bank.shape[1],)
            and probes.shape == (4, bank.shape[1]), "Expected one query and four probes")
    unit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    weights, threshold = graph_weights(bank, memory_ids)
    graph_seconds = time.perf_counter() - started
    started = time.perf_counter()
    bank_mean = bank.mean(axis=0)
    centered_bank = bank - bank_mean
    old_state_score = centered_bank @ (probes.mean(axis=0) - bank_mean)
    new_state_score = centered_bank @ (query - bank_mean)
    initial = old_state_score - old_state_score.min()
    penalty_difference = np.maximum(0.0, new_state_score - old_state_score)
    state_seconds = time.perf_counter() - started
    scores, timings, residuals = propagation_scores(initial, penalty_difference, weights)
    return scores, {"threshold": threshold, "edges": int(np.count_nonzero(weights)),
                    "initial_min": float(initial.min()), "initial_max": float(initial.max()),
                    "positive_penalty_count": int(np.count_nonzero(penalty_difference)),
                    "fixed_point_residual_inf": residuals,
                    "timing_seconds": {"graph": graph_seconds, "unit_validation": unit_seconds,
                                       "state_scores": state_seconds, "scoring": timings}}


def evaluate_corpus(dataset, rankings):
    _, _, _, verification = evaluate_rankings(dataset, rankings)
    per_scene = per_scene_metrics(dataset, rankings)
    scopes = {"Overall": {query["query_id"] for query in dataset.queries},
              **{group: {query["query_id"] for query in dataset.queries
                         if query["source_ref"]["type"] == group} for group in ("T1", "T2")}}
    groups = {name: aggregate(per_scene, query_ids) for name, query_ids in scopes.items()}
    return groups, per_scene, verification


def top10_changes(dataset, rankings):
    changes = []
    by_query = {arm: {row["query_id"]: row for row in records} for arm, records in rankings.items()}
    for query, gold in zip(dataset.queries, dataset.gold, strict=True):
        query_id = query["query_id"]
        require(query_id == gold["query_id"], "Gold/query order mismatch")
        exact = by_query[EXACT][query_id]["ranked_candidates"]
        exact_positions = {item["memory_id"]: position for position, item in enumerate(exact, 1)}
        for arm in (NO_GRAPH, *STEP_ARMS):
            candidates = by_query[arm][query_id]["ranked_candidates"]
            positions = {item["memory_id"]: position for position, item in enumerate(candidates, 1)}
            moves = [{"memory_id": memory_id, "source": detail["source"],
                      "variant_rank": positions[memory_id], "exact_rank": exact_positions[memory_id],
                      "direction": "recovered" if positions[memory_id] <= 10 else "dropped"}
                     for memory_id, detail in gold["target_details"].items()
                     if (positions[memory_id] <= 10) != (exact_positions[memory_id] <= 10)]
            changes.append({"query_id": query_id, "scenario_id": query["scenario_id"], "variant": arm,
                            "top10_same_order": [item["memory_id"] for item in candidates[:10]] ==
                                                [item["memory_id"] for item in exact[:10]],
                            "top10_same_set": {item["memory_id"] for item in candidates[:10]} ==
                                              {item["memory_id"] for item in exact[:10]},
                            "gold_moves_vs_exact": moves})
    return changes


def build_report(summary):
    lines = ["# STALE V2 Dev 30：固定传播轮数对照（有向强关联图）", "",
             "只使用锁定 Dev 30 场景及其已保存探针、BGE 向量。固定比较不传播、传播 1/2/3 次与图方程精确解；扩增库和纯原生库分开统计。无 API 调用、无编码器加载或推理。",
             "固定设置：线性双中心化，初分和新旧对照均使用四探针算术平均；β=2、λ=2.5、旧库有向非自身 Top-5 强关联图（不做对称化），边阈值为非对角余弦均值加 2 倍总体标准差。固定轮数从初分 u 开始，每轮只更新邻居得分，并始终使用同一个 u。", ""]
    for corpus in CORPORA:
        lines.extend([f"## {'扩增库' if corpus == 'augmented' else '纯原生库'}", ""])
        for scope in ("Overall", "T1", "T2"):
            metrics = summary["corpora"][corpus]["groups"][scope]
            lines.extend([f"### {scope}", "",
                          "| 评分方式 | R@3 | R@5 | R@10 | NDCG@10 | 命中/金标 | 官方命中 | 已标相容席位 |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|"])
            for arm in ARMS:
                row = metrics[arm]
                label = {NO_GRAPH: "不传播，保留相容惩罚", "fixed_1_step": "固定传播1次",
                         "fixed_2_step": "固定传播2次", "fixed_3_step": "固定传播3次",
                         EXACT: "联立方程精确解"}[arm]
                lines.append(f"| {label} | {row['recall3']:.2%} | {row['recall5']:.2%} | {row['recall10']:.2%} | "
                             f"{row['ndcg10']:.4f} | {row['hits10']}/{row['targets']} | "
                             f"{row['native_hits10']}/{row['scenes']} | {row['compatible10']} |")
            lines.append("")
        lines.extend(["### 后端计算计时", "", "| 方式 | 建图与单位化 ms | 均值与状态评分 ms | 求解/传播 ms | 排序 ms | 后端合计 ms | 相对精确解拉回/推走金标 | Top-10 同序场景 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm in ARMS:
            timing = summary["corpora"][corpus]["timing_mean_seconds"][arm]
            comparison = summary["corpora"][corpus]["vs_exact"].get(arm)
            moves = f"{comparison['recovered']}/{comparison['dropped']}" if comparison else "—"
            same = f"{comparison['top10_same_order']}/30" if comparison else "—"
            values = " | ".join(f"{1000 * timing[key]:.4f}" for key in
                                ("graph_and_unit_validation", "state_scores", "scoring", "sorting", "total"))
            lines.append(f"| {arm} | {values} | {moves} | {same} |")
        lines.append("")
    lines.extend(["## 复核", "",
                  f"本次排名共 {summary['ranking_count']} 份，输入场景为30（T1=15、T2=15）。pytrec_eval 复核最大 NDCG@10 误差："
                  f"扩增库 {summary['corpora']['augmented']['verification']['max_ndcg_error']:.3g}，"
                  f"纯原生库 {summary['corpora']['native']['verification']['max_ndcg_error']:.3g}。",
                  f"精确解方程残差最大值：{max(scene['fixed_point_residual_inf'][EXACT] for scene in summary['scene_audit']):.3g}。",
                  "计时为本次离线后端计算，固定轮数累计计算到该轮；不含 LLM、编码、文件读取、审计、评测或模型加载。共同建图和状态评分每场景实际计算一次后列入各组；它们不是重复实测。不传播组的合计排除其不使用的图准备耗时，详见逐场景记录。",
                  "固定一次是从 f^(0)=u 开始的一轮同步更新，与精确解不保证等价。不传播组使用 u/(1+βd)，图项在分子和分母中同时移除。",
                  "这里只报告开发集对照，不根据结果自动挑选轮数或改写冻结方案。源码和输入哈希见 protocol.json。"])
    return "\n".join(lines) + "\n"


def load_dev_inputs():
    decision = json.loads(frozen.checked_bytes(corpus_checks.DEV_SUMMARY, corpus_checks.DEV_SUMMARY_SHA256))
    source_hashes = {"protocol.json": decision["source_protocol_sha256"],
                     "main/completion.json": decision["source_main_completion_sha256"]}
    corpus_checks.suite.verify_files(SOURCE, source_hashes)
    selected, queries, memories, golds, test_hashes, protocol, hashes = load_inputs(
        SOURCE, SELECTION, LOCKED_TEST_PATH)
    require(len(selected) == 30 and {query["source_ref"]["type"] for query, _ in selected.values()} == {"T1", "T2"},
            "Expected exactly the locked 30 Dev scenes")
    historical_v2_compat.select_implementation(protocol["package_sha256"], ROOT / "memory_retrieval").verify()
    manifest = json.loads(frozen.checked_bytes(corpus_checks.suite.DATA / "manifest.json", protocol["manifest_sha256"]))
    base_hashes = manifest["base_files_sha256"]
    fields = (("queries", "scenario_id", "source_ref", selected.keys()),
              ("memories", "scenario_id", "source_ref", selected.keys()),
              ("gold", "query_id", "target_details", {query["query_id"] for query, _ in selected.values()}))
    base_queries, base_memories, base_golds = [frozen.selected_jsonl(corpus_checks.BASE / f"{name}.jsonl", key,
            next_key, wanted, base_hashes[f"{name}.jsonl"]) for name, key, next_key, wanted in fields]
    return selected, queries, memories, golds, test_hashes, protocol, hashes, (base_queries, base_memories, base_golds), base_hashes, source_hashes


def timing_summary(audit, corpus):
    scenes = [scene for scene in audit if scene["corpus"] == corpus]
    result = {}
    for arm in ARMS:
        shared = {"graph_and_unit_validation": float(np.mean([scene["timing_seconds"]["unit_validation"]
                          + (0.0 if arm == NO_GRAPH else scene["timing_seconds"]["graph"]) for scene in scenes])),
                  "state_scores": float(np.mean([scene["timing_seconds"]["state_scores"] for scene in scenes]))}
        shared["scoring"] = float(np.mean([scene["timing_seconds"]["scoring"][arm] for scene in scenes]))
        shared["sorting"] = float(np.mean([scene["sorting_seconds"][arm] for scene in scenes]))
        result[arm] = {**shared, "total": sum(shared.values())}
    return result


def run(output):
    selected, queries, memories, golds, test_hashes, protocol, hashes, base, base_hashes, source_hashes = load_dev_inputs()
    base_queries, base_memories, base_golds = base
    corpora_data = {label: Dataset({}, [], [], []) for label in CORPORA}
    rankings = {label: {arm: [] for arm in ARMS} for label in CORPORA}
    audit, model = [], {}
    source_stage = SOURCE / "main"
    for scene_id, (locked_query, native_id) in selected.items():
        query, = queries[scene_id]
        gold, = golds[query["query_id"]]
        native_gold, = base_golds[query["query_id"]]
        require(query == locked_query and base_queries[scene_id] == [query]
                and native_gold["conflict_old_memory_ids"] == [native_id],
                f"Dev query or native target mismatch: {scene_id}")
        _, vectors, _, _ = frozen.load_scene(source_stage, hashes, query, memories[scene_id], gold,
                                             protocol["llm"], model)
        augmented_docs = [Memory.from_dict(row) for row in memories[scene_id]]
        native_docs = [Memory.from_dict(row) for row in base_memories[scene_id]]
        native_positions = corpus_checks.base_positions(augmented_docs, native_docs)
        require(native_hash(next(doc.content for doc in native_docs if doc.memory_id == native_id))
                not in test_hashes, f"Locked Dev target overlaps Test: {scene_id}")
        for label, docs, bank, scene_gold in (
                ("augmented", augmented_docs, vectors["memories"], gold),
                ("native", native_docs, vectors["memories"][native_positions], native_gold)):
            scores, scene_audit = score_variants(bank, vectors["queries"][0],
                                                 vectors["anchored_violation_probes"],
                                                 [doc.memory_id for doc in docs])
            for arm, values in scores.items():
                started = time.perf_counter()
                rankings[label][arm].append(ranked_row(query, docs, arm, values))
                scene_audit.setdefault("sorting_seconds", {})[arm] = time.perf_counter() - started
            corpora_data[label].queries.append(query)
            corpora_data[label].gold.append(scene_gold)
            corpora_data[label].memories.extend(docs)
            audit.append({"scenario_id": scene_id, "query_id": query["query_id"], "corpus": label,
                          "bank_size": len(docs), **scene_audit})

    results = {}
    for label in CORPORA:
        corpus_checks.check_corpus(corpora_data[label], {"T1": 15, "T2": 15},
                                   len(corpora_data[label].memories),
                                   sum(len(gold["conflict_old_memory_ids"])
                                       for gold in corpora_data[label].gold))
        groups, per_scene, verification = evaluate_corpus(corpora_data[label], rankings[label])
        changes = top10_changes(corpora_data[label], rankings[label])
        results[label] = {"groups": groups, "verification": verification,
                         "timing_mean_seconds": timing_summary(audit, label),
                         "vs_exact": {arm: {"top10_same_order": sum(row["top10_same_order"] for row in changes if row["variant"] == arm),
                            **{direction: sum(move["direction"] == direction for row in changes if row["variant"] == arm
                                for move in row["gold_moves_vs_exact"]) for direction in ("recovered", "dropped")}}
                            for arm in (NO_GRAPH, *STEP_ARMS)}}
        write_json(output / label / "per_scene.json", per_scene)
        write_jsonl(output / label / "changes_vs_exact.jsonl", changes)
        write_jsonl(output / label / "rankings.jsonl",
                    (row for arm in ARMS for row in rankings[label][arm]))

    scene_checkpoint_hashes = {scene: hashes[f"scenes/{scene}/complete.json"] for scene in selected}
    protocol_record = {"scope": "locked_dev30_only", "arms": ARMS, "parameters": PARAMETERS,
                      "fixed_point_initialization": "u", "fixed_rounds": ROUNDS,
                      "probe_aggregation": "arithmetic_mean_of_four_double_centered_scores",
                      "probe_mean_not_renormalized": True, "tie_break": "memory_id_ascending",
                      "dev_selection_sha256": frozen.DEV_SELECTION_SHA256,
                      "source": SOURCE.name, "source_protocol_sha256": source_hashes["protocol.json"],
                      "source_main_completion_sha256": source_hashes["main/completion.json"],
                      "source_input_sha256": protocol["input_sha256"],
                      "stage_checkpoint_sha256": scene_checkpoint_hashes,
                      "native_source_input_sha256": base_hashes,
                      "prompt_sha256": frozen.PROMPT_SHA256, "bge_identity": model,
                      "source_package_sha256": protocol["package_sha256"],
                      "helper_sha256": {str(Path(module.__file__).relative_to(ROOT).as_posix()): sha256_file(Path(module.__file__))
                                        for module in (frozen, corpus_checks)},
                      "runner_sha256": sha256_file(Path(__file__)),
                      "dev_scenario_ids": list(selected), "no_parameter_search": True,
                      "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0}
    write_json(output / "protocol.json", protocol_record)
    summary = {"scope": "locked_dev30_only", "arms": ARMS, "corpora": results,
               "scene_audit": audit, "ranking_count": len(selected) * len(CORPORA) * len(ARMS),
               "scenario_count": len(selected), "scenario_types": {"T1": 15, "T2": 15},
               "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0,
               "source_protocol_sha256": protocol_record["source_protocol_sha256"],
               "source_main_completion_sha256": protocol_record["source_main_completion_sha256"]}
    write_json(output / "summary.json", summary)
    write_jsonl(output / "scene_audit.jsonl", audit)
    (output / "report.zh.md").write_text(build_report(summary), encoding="utf-8")
    (output / "runner.py").write_bytes(Path(__file__).read_bytes())
    corpus_checks.suite.verify_files(SOURCE, source_hashes)
    historical_v2_compat.select_implementation(protocol["package_sha256"], ROOT / "memory_retrieval").verify()
    write_json(output / "completion.json", {"status": "complete", "scope": summary["scope"],
                "sha256": {path.relative_to(output).as_posix(): sha256_file(path)
                           for path in sorted(output.rglob("*")) if path.is_file()}})


def publish_report():
    require(OUTPUT.is_dir() and not OUTPUT.is_symlink(), "Expected a completed result directory")
    completion = json.loads((OUTPUT / "completion.json").read_bytes())
    require(completion["status"] == "complete" and completion["scope"] == "locked_dev30_only",
            "Expected the completed Dev 30 comparison")
    content = frozen.checked_bytes(OUTPUT / "report.zh.md", completion["sha256"]["report.zh.md"])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    frozen.publish_once(REPORT, content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Publish an existing completed report without scoring")
    args = parser.parse_args(argv)
    if args.publish_report:
        publish_report()
        return
    require_new_output(OUTPUT)
    require_new_output(REPORT)
    started = time.perf_counter()
    with TemporaryDirectory(dir=OUTPUT.parent, prefix=".dev30-mean-state-") as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        run(staged)
        rename_directory_noreplace(staged, OUTPUT)
    publish_report()
    print(f"Dev 30 fixed-propagation comparison written to {OUTPUT} in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()

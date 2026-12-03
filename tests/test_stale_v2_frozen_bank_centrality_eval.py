"""Exercise the frozen evaluator with synthetic scenes and temporary paths only."""

from copy import deepcopy
import subprocess
import sys

import numpy as np
import pytest

from memory_retrieval.bipolar_graph import build_knn_transition, compute_bipolar_diffusion_scores
from memory_retrieval.data import Memory
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_frozen_bank_centrality_eval as evaluation


def test_holdout_370_excludes_exact_locked_dev_30():
    queries = [{"scenario_id": f"{kind}_{index}", "query_id": f"query_{kind}_{index}", "source_ref": {"type": kind}}
               for kind in ("T1", "T2") for index in range(200)]
    locked = {f"{kind}_{index}" for kind in ("T1", "T2") for index in range(15)}
    dev_ids = {query["query_id"] for query in queries if query["scenario_id"] in locked}
    scopes = evaluation.split_queries(queries, locked)
    assert len(scopes["holdout370"]) == 370
    assert len(scopes["all400"]) == 400
    assert not scopes["holdout370"] & dev_ids
    assert scopes["holdout370"] | dev_ids == scopes["all400"]
    with pytest.raises(ValueError, match="Dev split"):
        evaluation.split_queries(queries, (locked - {"T1_0"}) | {"T2_15"})


def test_exact_history_replay_and_frozen_candidate_scores():
    query = {"query_id": "query", "scenario_id": "scene"}
    docs = [Memory(f"memory_{index:02}", "example", "history") for index in range(12)]
    memory_ids = [doc.memory_id for doc in docs]
    angles = np.linspace(0.05, 1.2, len(docs), dtype=np.float32)
    bank = np.column_stack((np.cos(angles), np.sin(angles)))
    probes = np.array([[1, 0], [0.8, 0.6], [0, 1], [0.6, 0.8]], dtype=np.float32)
    graph = build_knn_transition(bank, docs, k=5)
    expected = compute_bipolar_diffusion_scores(probes[0], probes, bank, graph, docs, top_seeds=5, alpha=0.2)
    saved = {arm: {query["query_id"]: ranked_row(query, docs, arm, expected[arm])} for arm in evaluation.CONTROLS}
    checkpoint = {arm: list(rows.values()) for arm, rows in saved.items()}
    rows, trace = evaluation.score_scene(query["query_id"], query["scenario_id"], memory_ids, bank, probes, graph)
    evaluation.check_baselines(rows, saved, checkpoint)

    centrality = bank @ bank.mean(axis=0, dtype=np.float64)
    initial = (expected[evaluation.PROBES] - (centrality - centrality.mean())).astype(np.float32)
    chosen = sorted(range(len(docs)), key=lambda i: (-float(initial[i]), memory_ids[i]))[:5]
    seed_values = np.zeros_like(initial)
    seed_values[chosen] = np.maximum(0.0, initial[chosen])
    assert rows[evaluation.PRE] == ranked_row(query, docs, evaluation.PRE, initial)
    assert rows[evaluation.POST] == ranked_row(query, docs, evaluation.POST, 0.8 * initial + 0.2 * (graph @ seed_values))
    assert [seed["memory_id"] for seed in trace[evaluation.POST]] == [memory_ids[index] for index in chosen]

    changed = deepcopy(saved)
    item = changed[evaluation.POSITIVE]["query"]["ranked_candidates"][0]
    item["score"] = float(np.nextafter(item["score"], np.inf))
    with pytest.raises(ValueError, match="Historical baseline mismatch"):
        evaluation.check_baselines(rows, changed)
    reversed_checkpoint = deepcopy(checkpoint)
    reversed_checkpoint[evaluation.POSITIVE][0]["ranked_candidates"].reverse()
    with pytest.raises(ValueError, match="Historical baseline mismatch"):
        evaluation.check_baselines(rows, saved, reversed_checkpoint)


def test_candidate_clips_only_its_own_nonpositive_seed_scores_and_breaks_ties():
    ids = ["z", "d", "c", "b", "a", "e"]
    bank = np.tile(np.array([-1, 0], dtype=np.float32), (6, 1))
    probes = np.tile(np.array([1, 0], dtype=np.float32), (4, 1))
    rows, trace = evaluation.score_scene("query", "scene", ids, bank, probes)
    assert [seed["memory_id"] for seed in trace[evaluation.POST]] == sorted(ids)[:5]
    assert all(seed["initial_score"] == -1.0 and seed["seed_value"] == 0.0
               and seed["clipped_nonpositive"] for seed in trace[evaluation.POST])
    assert all(seed["seed_value"] == -1.0 for seed in trace[evaluation.POSITIVE])
    assert all(row["score"] == float(np.float32(-0.8)) for row in rows[evaluation.POST]["ranked_candidates"])


def test_base_maps_original_rows_and_rebuilds_before_diffusion():
    docs = [Memory(f"native_{index}", f"text {index}", {"record_type": "M_old" if index == 0 else "history"})
            for index in range(6)]
    synthetic = Memory("a_synth", "synthetic", {"record_type": "synthetic"})
    augmented = [*reversed(docs), synthetic]
    positions = evaluation.base_positions(augmented, docs)
    assert positions == [5, 4, 3, 2, 1, 0]
    with pytest.raises(ValueError, match="not exactly"):
        evaluation.base_positions(augmented, docs[:-1])
    with pytest.raises(ValueError, match="content"):
        evaluation.base_positions(augmented, [Memory(docs[0].memory_id, "different", docs[0].source_ref), *docs[1:]])

    bank = np.tile(np.array([1, 0], dtype=np.float32), (len(augmented), 1))
    probes = bank[:4]
    memory_ids = [doc.memory_id for doc in docs]
    graph = build_knn_transition(bank, augmented, k=5)
    full_base_graph = build_knn_transition(bank[positions], docs, k=5)
    assert not np.array_equal(full_base_graph, graph[np.ix_(positions, positions)])
    rebuilt = evaluation.score_scene("query", "scene", memory_ids, bank[positions], probes)
    explicit = evaluation.score_scene("query", "scene", memory_ids, bank[positions], probes, full_base_graph)
    assert rebuilt == explicit


def test_paired_metrics_and_report_recovery_on_simulated_native_scenes(tmp_path):
    dataset = Dataset({}, [], [], [])
    rankings = {arm: [] for arm in evaluation.ARMS}
    traces = []
    angles = np.linspace(0.05, 1.2, 12, dtype=np.float32)
    bank = np.column_stack((np.cos(angles), np.sin(angles)))
    probes = np.array([[1, 0], [0.8, 0.6], [0, 1], [0.6, 0.8]], dtype=np.float32)
    for kind in ("T1", "T2"):
        query_id = f"query_{kind}"
        docs = [Memory(f"{kind}_{index:02}", "example", {"record_type": "M_old" if index == 0 else "history"}, kind)
                for index in range(len(bank))]
        rows, trace = evaluation.score_scene(query_id, kind, [doc.memory_id for doc in docs], bank, probes)
        for arm, row in rows.items():
            rankings[arm].append(row)
        traces.append(trace)
        target = docs[0].memory_id
        dataset.queries.append({"query_id": query_id, "scenario_id": kind, "source_ref": {"type": kind}})
        dataset.memories.extend(docs)
        dataset.gold.append({"query_id": query_id, "conflict_old_memory_ids": [target],
                             "target_details": {target: {"source": "stale_native"}}})
    scopes, moves, verification = evaluation.evaluate_corpus(
        dataset, rankings, traces, {"holdout370": {"query_T1", "query_T2"}}, native_only=True)
    assert verification["verified_query_rankings"] == 8
    assert verification["max_ndcg_error"] < 1e-12
    overview = scopes["holdout370"]["groups"]["Overall"]
    for arm, metric in overview["metrics"].items():
        order = [row["memory_id"] for row in rankings[arm][0]["ranked_candidates"]]
        position = order.index("T1_00") + 1
        assert metric["official"]["mrr"] == 1 / position
        assert metric["official"]["mean_rank"] == metric["depth80"] == metric["median_depth80"] == position
        assert metric["official"]["hits"] == {str(k): 2 * int(position <= k) for k in (1, 3, 5, 10)}
    assert all(sum(counts.values()) == 10 for counts in overview["top5_seed_categories"].values())
    for trial in overview["paired_statistics"]:
        assert trial["scenes"] == 2
        assert trial["ndcg10_ci95"] == [trial["delta_ndcg10"]] * 2
        assert 0 <= trial["wilcoxon_p_ndcg"] <= 1

    output, report = tmp_path / "results", tmp_path / "report.md"
    artifacts = {"base": (rankings, traces, moves)}
    summary = {"scope": evaluation.SCOPE, "corpora": {
        "base": {"status": "complete", "scopes": scopes, "verification": verification}}}
    evaluation.publish(output, summary, artifacts)
    assert not report.exists()
    evaluation.publish_report(output, report)
    evaluation.publish_report(output, report)
    assert report.read_bytes() == (output / "report.zh.md").read_bytes()
    with pytest.raises(FileExistsError):
        evaluation.publish(output, summary, artifacts)
    report.write_text("different", encoding="utf-8")
    with pytest.raises(FileExistsError):
        evaluation.publish_report(output, report)


def test_partial_qwen_cache_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "QWEN", tmp_path)
    assert evaluation.collect_qwen(None, {}) is None
    (tmp_path / "vectors").mkdir()
    (tmp_path / "vectors" / "memories.npy").touch()
    with pytest.raises(ValueError, match="Incomplete Qwen"):
        evaluation.collect_qwen(None, {})


def test_cli_blocks_socket_resolution_before_scoring(tmp_path):
    program = "\n".join((
        "from pathlib import Path",
        "import socket",
        "import sys",
        "from scripts import run_stale_v2_frozen_bank_centrality_eval as runner",
        "runner.OUTPUT = Path(sys.argv[1]) / 'results'",
        "runner.REPORT = Path(sys.argv[1]) / 'report.md'",
        "runner.collect_bge = lambda: socket.getaddrinfo('localhost', 0)",
        "runner.main([])",
    ))
    child = subprocess.run([sys.executable, "-B", "-c", program, str(tmp_path)], cwd=evaluation.ROOT,
                           capture_output=True, text=True, check=False)
    assert child.returncode != 0
    assert "Network access prohibited in this offline diagnostic" in child.stderr
    assert not list(tmp_path.iterdir())

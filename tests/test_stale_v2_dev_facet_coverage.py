"""Check the Dev diagnostic with synthetic vectors and temporary output only."""

import numpy as np
import pytest

from memory_retrieval.bipolar_graph import build_knn_transition, compute_bipolar_diffusion_scores
from memory_retrieval.data import Memory
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_dev_facet_coverage as diagnostic


def memories(count, scene_id="scene"):
    return [Memory(f"{scene_id}_{number:02}", "example", {"record_type": "history"}, scene_id)
            for number in range(count)]


def test_potential_requires_an_active_higher_scoring_neighbor():
    scores = np.array([[0.6, 0.2], [0.6, 0.4], [0.4, -0.4], [0.3, -0.4]])
    transition = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0.75, 0.25, 0, 0], [1, 0, 0, 0]])
    seed_values = np.zeros_like(scores)
    seed_values[1] = scores[1]
    active = seed_values != 0
    gains = np.array([[0, 0.2], [0, 0], [0.05, 0.2], [0, 0]])
    np.testing.assert_allclose(diagnostic.potential_scores(scores, transition, seed_values, active),
                               scores + diagnostic.GAIN * gains, atol=1e-12, rtol=0)


def test_union_preserves_cosine_weights_before_row_normalization():
    bank = np.array([[1, 0], [0.6, 0.8], [0, 1], [-1, 0]], dtype=np.float32)
    directed = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    expected = [[0, 1, 0, 0], [0.6 / 1.4, 0, 0.8 / 1.4, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    np.testing.assert_allclose(diagnostic.union_transition(bank, directed), expected, atol=1e-8, rtol=0)


def test_facet_threshold_and_soft_activation():
    head = np.array([0.9, 0.85, 0.8, 0.75, 0.7, 0.1, 0.0, -0.1])
    scores = np.column_stack([head, np.full_like(head, 0.4)])
    docs = memories(len(head))
    weights, potentials, active, trace = diagnostic.facet_seeds(scores, docs)
    assert weights == pytest.approx([0.075, 0.0])
    assert [seed["memory_id"] for seed in trace[0]["seeds"]] == [doc.memory_id for doc in docs[:3]]
    assert not trace[1]["seeds"] and not active[:, 1].any()
    threshold = 0.7625
    assert potentials[:3, 0] == pytest.approx(threshold + (head[:3] - threshold) ** 2 / (0.9 - threshold))
    assert not active[3:, 0].any()


def test_greedy_coverage_keeps_parent_top20_pool_and_tail_order():
    docs = memories(23)
    order = list(range(len(docs)))
    relevance = np.full(len(docs), 0.5)
    facets = np.zeros((len(docs), 2))
    facets[:10, 0] = 1
    facets[10, 1] = 1
    facets[22, 1] = 2
    chosen, trace = diagnostic.coverage_order(order, relevance, facets, np.ones(2), docs)
    assert chosen[:3] == [0, 10, 1]
    assert sorted(chosen[:20]) == order[:20]
    assert chosen[20:] == order[20:]
    assert chosen[10:20] == sorted(set(order[:20]) - set(chosen[:10]))
    assert trace[1]["coverage_gain"] > trace[2]["coverage_gain"]


def test_dev_overlap_fails_before_loading_main(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostic.frozen, "load_selection", lambda _: {"shared": ({}, "native")})
    monkeypatch.setattr(diagnostic, "locked_partition", lambda _: ({}, {"shared"}, set()))
    with pytest.raises(ValueError, match="overlap"):
        diagnostic.load_inputs(tmp_path / "absent-source", tmp_path / "dev", tmp_path / "test")


def test_top10_recoveries_split_displaced_and_missed_by_both_controls():
    memory_ids = [doc.memory_id for doc in memories(23)]
    tops = {diagnostic.PROBES: memory_ids[:10], diagnostic.POSITIVE: memory_ids[2:12],
            diagnostic.COVERAGE: [memory_ids[0], memory_ids[12], *memory_ids[2:9], memory_ids[11]]}
    rows = {}
    for arm, top in tops.items():
        order = top + [memory_id for memory_id in memory_ids if memory_id not in top]
        rows[arm] = {"query": {"ranked_candidates": [{"memory_id": memory_id} for memory_id in order]}}
    details = {memory_ids[position]: {"source": "synthetic_review"} for position in (0, 1, 2, 10, 12)}
    details[memory_ids[0]]["source"] = "stale_native"
    golds = {"query": {"target_details": details}}
    stats = diagnostic.changes(rows, golds, ["query"], diagnostic.POSITIVE, diagnostic.COVERAGE)
    assert stats == {"top10_recovered": 2, "top10_dropped": 1, "recovered_from_11_to_20": 2,
                     "native_recovered": 1, "native_dropped": 0, "positive_displaced": 2,
                     "positive_displaced_recovered": 1, "missed_by_both_recovered": 1}
    baseline = diagnostic.changes(rows, golds, ["query"], diagnostic.PROBES, diagnostic.POSITIVE)
    assert baseline["top10_dropped"] == stats["positive_displaced"]
    assert "positive_displaced_recovered" not in baseline


def test_saved_controls_metrics_and_publication(tmp_path):
    dataset = Dataset({}, [], [], [])
    rankings = {arm: [] for arm in diagnostic.ARMS}
    traces = {}
    angles = np.linspace(0.05, 1.2, 22, dtype=np.float32)
    bank = np.column_stack((np.cos(angles), np.sin(angles)))
    probes = np.array([[1, 0], [0.8, 0.6], [0, 1], [0.6, 0.8]], dtype=np.float32)
    for kind in ("T1", "T2"):
        query = {"query_id": f"query_{kind}", "scenario_id": kind, "source_ref": {"type": kind}}
        docs = memories(len(bank), kind)
        transition = build_knn_transition(bank, docs)
        scores = compute_bipolar_diffusion_scores(probes[0], probes, bank, transition, docs)
        saved = {arm: [ranked_row(query, docs, arm, scores[arm])]
                 for arm in (diagnostic.PROBES, diagnostic.POSITIVE)}
        measured, traces[kind] = diagnostic.score_scene(query, docs, bank, probes, transition, saved)
        assert measured[diagnostic.PROBES] == saved[diagnostic.PROBES][0]
        assert measured[diagnostic.POSITIVE] == saved[diagnostic.POSITIVE][0]
        for arm, row in measured.items():
            rankings[arm].append(row)
        native = saved[diagnostic.POSITIVE][0]["ranked_candidates"][0]["memory_id"]
        dataset.queries.append(query)
        dataset.memories.extend(docs)
        dataset.gold.append({"query_id": query["query_id"], "conflict_old_memory_ids": [native],
                             "target_details": {native: {"source": "stale_native"}}})
    groups, contrasts, verification = diagnostic.evaluate(dataset, rankings)
    expected = groups["Overall"][diagnostic.POSITIVE]
    assert expected["hits10"] == expected["native_hits10"] == 2 and expected["ndcg10"] == 1.0
    assert verification["verified_query_rankings"] == len(diagnostic.ARMS) * 2
    assert verification["max_ndcg_error"] < 1e-12
    row = contrasts["Overall"][0]
    assert row["primary"] and (row["after"], row["before"]) == diagnostic.PRIMARY_CONTRAST
    assert row["recovered_from_11_to_20"] == row["top10_recovered"]
    assert row["positive_displaced"] == row["positive_displaced_recovered"] == row["missed_by_both_recovered"] == 0

    output, report = tmp_path / "results", tmp_path / "report.md"
    summary = {"scope": "locked_30_dev_only", "groups": groups, "contrasts": contrasts}
    diagnostic.publish(output, summary, rankings, traces)
    with pytest.raises(FileExistsError):
        diagnostic.publish(output, summary, rankings, traces)
    diagnostic.publish_report(output, report)
    diagnostic.publish_report(output, report)
    assert report.read_bytes() == (output / "report.zh.md").read_bytes()
    assert "**主对照**" in report.read_text(encoding="utf-8")
    report.write_text("different", encoding="utf-8")
    with pytest.raises(FileExistsError):
        diagnostic.publish_report(output, report)

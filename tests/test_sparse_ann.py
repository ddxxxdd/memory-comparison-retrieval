from hashlib import sha256
import os
from types import SimpleNamespace

import numpy as np
import pytest

from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import build_knn_transition, compute_bipolar_diffusion_scores
from memory_retrieval.sparse_ann import GRAPH_K, SparseGraph, best, probe_scores
from scripts import run_sparse_ann_bank_centrality as calibration_runner
from scripts import run_sparse_ann_conflict_retrieval as runner


def vectors(count, dimensions=12):
    matrix = np.random.default_rng(20261122).normal(size=(count, dimensions)).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def dense(bank, ids, probes):
    docs = [SimpleNamespace(memory_id=memory_id) for memory_id in ids]
    transition = build_knn_transition(bank, docs, k=GRAPH_K)
    scores = compute_bipolar_diffusion_scores(probes[0], probes, bank, transition, docs)[runner.DENSE]
    return [ids[position] for position in rank(scores, docs)], scores


@pytest.mark.parametrize("excluded", (None, 6))
def test_sparse_reverse_graph_matches_dense_with_virtual_removal(excluded):
    bank = vectors(47)
    ids = [f"m{index:02d}" for index in reversed(range(len(bank)))]
    probes = bank[[6, 21, 25, 36]]
    graph = SparseGraph(bank, ids, approximate=False)
    keep = [index for index in range(len(ids)) if index != excluded]
    expected, expected_scores = dense(bank[keep], [ids[index] for index in keep], probes)
    result = graph.retrieve(probes, exclude_id=None if excluded is None else ids[excluded], count=len(bank))
    assert graph.ids[result.positions].tolist() == expected
    observed = dict(zip(graph.ids[result.positions], result.scores, strict=True))
    np.testing.assert_allclose([observed[ids[index]] for index in keep], expected_scores, rtol=0, atol=1e-6)


def test_tied_topk_uses_ids_even_at_partition_boundary():
    ids = np.asarray(["z", "a", "b", "c"], dtype=object)
    positions, _ = best(np.array([0, 3, 2, 1]), np.ones(4), ids, 2)
    assert ids[positions].tolist() == ["a", "b"]


def test_approximate_query_includes_reverse_neighbors_beyond_probe_pool(monkeypatch):
    bank = vectors(130)
    ids = [f"m{index:03d}" for index in range(len(bank))]
    graph = SparseGraph(bank, ids, approximate=True)
    pool = np.arange(8, dtype=np.int32)
    probes = bank[pool[:4]]
    seed = pool[np.argmax(probe_scores(bank[pool], probes))]
    receiver = 129
    graph.incoming[seed][receiver] = np.float32(1)

    def search(queries, count, ef, excluded=None, forbidden=-1):
        for _ in queries:
            yield pool

    monkeypatch.setattr(graph, "_search", search)
    result = graph.retrieve(probes, approximate_probes=True, count=len(bank))
    assert result.initial_candidates == len(pool)
    assert result.expanded_candidates > 0
    assert receiver in result.positions
    score = result.scores[result.positions.tolist().index(receiver)]
    assert score >= float((1 - runner.ALPHA) * probe_scores(bank[receiver:receiver + 1], probes)[0]
                          + runner.ALPHA * probe_scores(bank[seed:seed + 1], probes)[0]) - 1e-6


@pytest.mark.parametrize("approximate", (False, True))
def test_calibrated_scores_match_frozen_formula_after_updates_and_exclusion(approximate):
    bank = vectors(16)
    ids = [f"m{index:02d}" for index in range(len(bank))]
    probes = bank[[0, 6, 10, 15]]
    graph = SparseGraph(bank, ids, approximate=approximate)
    graph.delete(ids[3])
    graph.insert("replacement", vectors(30)[-1])
    for excluded in (None, ids[6]):
        active_ids = sorted(set(graph.slots) - {excluded})
        active = graph.bank[[graph.slots[memory_id] for memory_id in active_ids]]
        docs = [SimpleNamespace(memory_id=memory_id) for memory_id in active_ids]
        centrality = active @ active.mean(axis=0, dtype=np.float64)
        corrected = (probe_scores(active, probes) - (centrality - centrality.mean())).astype(np.float32)
        seeds = rank(corrected, docs)[:runner.TOP_SEEDS]
        strengths = np.zeros_like(corrected)
        strengths[seeds] = corrected[seeds].clip(min=0)
        transition = build_knn_transition(active, docs, k=GRAPH_K)
        expected = (1 - runner.ALPHA) * corrected + runner.ALPHA * (transition @ strengths)
        expected_order = rank(expected, docs)
        result = graph.retrieve(probes, approximate_probes=approximate, calibrate_centrality=True,
                                exclude_id=excluded, count=len(active))
        assert graph.ids[result.seeds].tolist() == [active_ids[position] for position in seeds]
        assert graph.ids[result.positions].tolist() == [active_ids[position] for position in expected_order]
        np.testing.assert_allclose(result.scores, expected[expected_order], atol=1e-6, rtol=0)


def test_hnsw_search_uses_calibrated_direction_before_candidate_cutoff():
    angles = np.concatenate((np.linspace(0.05, 0.57, 105), [-np.arccos(0.8)]))
    bank = np.stack((np.cos(angles), np.sin(angles)), axis=1).astype(np.float32)
    graph = SparseGraph(bank, [f"m{index:03d}" for index in range(len(bank))], approximate=True)
    probes = np.tile(np.array([1, 0], dtype=np.float32), (4, 1))
    original = graph.retrieve(probes, approximate_probes=True)
    calibrated = graph.retrieve(probes, approximate_probes=True, calibrate_centrality=True)
    assert len(bank) - 1 not in original.seeds
    assert calibrated.seeds[0] == calibrated.positions[0] == len(bank) - 1


def test_calibrated_hnsw_scores_graph_added_candidate(monkeypatch):
    bank = vectors(20)
    graph = SparseGraph(bank, [f"m{index:02d}" for index in range(len(bank))], approximate=True)
    probes = bank[:4]
    centroid = bank.mean(axis=0, dtype=np.float64)
    centrality = bank @ centroid
    corrected = (probe_scores(bank, probes) - (centrality - centrality.mean())).astype(np.float32)
    seed = int(np.argmax(corrected[:4]))
    receiver = len(bank) - 1
    graph.incoming = [{} for _ in bank]
    graph.incoming[seed][receiver] = np.float32(1)

    def search(queries, count, ef, excluded=None, forbidden=-1):
        np.testing.assert_array_equal(queries, (probes - centroid).astype(np.float32))
        for _ in queries:
            yield np.arange(4, dtype=np.int32)

    monkeypatch.setattr(graph, "_search", search)
    result = graph.retrieve(probes, approximate_probes=True, calibrate_centrality=True)
    assert result.expanded_candidates == 1
    score = result.scores[result.positions.tolist().index(receiver)]
    assert score == pytest.approx((1 - runner.ALPHA) * corrected[receiver] + runner.ALPHA * corrected[seed], abs=1e-6)


def test_calibrated_diffusion_clips_negative_seed_strength():
    bank = np.tile(np.array([1, 0], dtype=np.float32), (8, 1))
    graph = SparseGraph(bank, [f"m{index:02d}" for index in range(len(bank))], approximate=False)
    result = graph.retrieve(-bank[:4], calibrate_centrality=True)
    np.testing.assert_array_equal(result.scores, np.full(len(bank), -(1 - runner.ALPHA), dtype=np.float32))


def test_calibration_experiment_pairs_original_and_calibrated_on_the_same_graphs(monkeypatch):
    bank = vectors(16)
    ids = [f"m{index:02d}" for index in range(len(bank))]
    graphs = [SparseGraph(bank, ids, approximate=approximate) for approximate in (False, True)]
    calls = []
    retrieve = SparseGraph.retrieve

    def track(graph, probes, **settings):
        calls.append((graph, settings["approximate_probes"], settings["calibrate_centrality"], settings["exclude_id"]))
        return retrieve(graph, probes, **settings)

    monkeypatch.setattr(SparseGraph, "retrieve", track)
    rows = calibration_runner.score_query(graphs, "m01", bank[:4], exclude_id="m01")
    assert calls == [(graph, approximate, calibrated, "m01")
                     for graph, approximate in ((graphs[0], False), (graphs[1], False), (graphs[1], True))
                     for calibrated in (False, True)]
    for variant in ("original", "calibrated"):
        assert [row["arm"] for row in rows[variant]] == list(calibration_runner.ARMS)
    assert rows["original"][0]["scores"] != rows["calibrated"][0]["scores"]


def test_calibration_report_can_recover_publication_without_rescoring(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration_runner, "ROOT", tmp_path)
    monkeypatch.setattr(calibration_runner.frozen, "EXPERIMENTS", tmp_path / "runs")
    output = calibration_runner.frozen.EXPERIMENTS / calibration_runner.RUNS["dev"]
    output.mkdir(parents=True)
    report = tmp_path / "reports" / f"{output.name.replace('-', '_')}.md"
    report.parent.mkdir()
    body = b"published report\n"
    (output / "report.zh.md").write_bytes(body)
    runner.WRITE(output / "summary.json", {"artifacts_sha256": {"report.zh.md": sha256(body).hexdigest()}})

    def rescore(*args):
        pytest.fail("Report recovery must not run the experiment")

    def fail_link(*args):
        raise PermissionError("simulated link failure")

    monkeypatch.setattr(calibration_runner, "dev_run", rescore)
    link = os.link
    monkeypatch.setattr(os, "link", fail_link)
    with pytest.raises(PermissionError, match="simulated link failure"):
        calibration_runner.main(["dev", "--publish-report"])
    assert not report.exists()
    monkeypatch.setattr(os, "link", link)
    calibration_runner.main(["dev", "--publish-report"])
    assert report.read_bytes() == body
    report.write_bytes(b"different report\n")
    with pytest.raises(FileExistsError):
        calibration_runner.main(["dev", "--publish-report"])
    assert report.read_bytes() == b"different report\n"


def test_exact_delete_insert_matches_fresh_graph_and_lexical_tie():
    bank = vectors(48)
    bank[0] = bank[1]
    ids = [f"m{index:02d}" for index in range(len(bank))]
    graph = SparseGraph(bank, ids, approximate=False, reserve=2)
    for position in (0, 21):
        graph.delete(ids[position])
        keep = [index for index in range(len(ids)) if index != position]
        fresh = SparseGraph(bank[keep], [ids[index] for index in keep], approximate=False)
        for memory_id in fresh.slots:
            assert graph.top_edges(graph.slots[memory_id]) == fresh.top_edges(fresh.slots[memory_id])
        graph.insert(ids[position], bank[position])
        assert graph.missed_insertions(ids[position]) == 0
    fresh = SparseGraph(bank, ids, approximate=False)
    for memory_id in ids:
        assert graph.top_edges(graph.slots[memory_id]) == fresh.top_edges(fresh.slots[memory_id])


def test_exact_delete_reinsert_preserves_tied_fp32_graph_and_ranking():
    direction = np.random.default_rng(20261122).normal(size=768).astype(np.float32)
    direction /= np.linalg.norm(direction)
    bank = np.tile(direction, (48, 1))
    ids = [f"m{index:02d}" for index in range(len(bank))]
    graph = SparseGraph(bank, ids, approximate=False)
    initial = graph.retrieve(bank[:4])
    neighbors, values = graph.neighbors.copy(), graph.similarities.copy()
    graph.delete(ids[0])
    graph.insert(ids[0], direction)
    replay = graph.retrieve(bank[:4])
    np.testing.assert_array_equal(graph.neighbors, neighbors)
    np.testing.assert_array_equal(graph.similarities, values)
    np.testing.assert_array_equal(replay.positions, initial.positions)
    np.testing.assert_array_equal(replay.scores, initial.scores)
    assert graph.top_edges(16) == set(ids[:5])


def test_dense_comparison_records_cutoff_and_order_changes():
    assert runner.compare_top10(["m1", "m2"], ["m2", "m1"]) == {
        "same_order": False, "same_ids": True, "dense_only": [], "sparse_only": []}
    assert runner.compare_top10(["m1", "m2"], ["m1", "m3"]) == {
        "same_order": False, "same_ids": False, "dense_only": ["m2"], "sparse_only": ["m3"]}


@pytest.mark.parametrize("approximate", (False, True))
def test_graph_checkpoint_uses_saved_adjacency_and_index(tmp_path, monkeypatch, approximate):
    bank = vectors(150)
    ids = [f"m{index:03d}" for index in range(len(bank))]
    graph, timing = runner.load_or_build_graph(tmp_path, bank, ids, 2, approximate, "pinned-input")
    expected = graph.retrieve(bank[:4], approximate_probes=approximate, exclude_id=ids[0])

    def unexpected_build(*args):
        pytest.fail("A complete graph checkpoint cannot be rebuilt on resume")

    monkeypatch.setattr(SparseGraph, "_build_rows", unexpected_build)
    restored, saved_timing = runner.load_or_build_graph(tmp_path, bank, ids, 2, approximate, "pinned-input")
    replay = restored.retrieve(bank[:4], approximate_probes=approximate, exclude_id=ids[0])
    np.testing.assert_array_equal(restored.neighbors, graph.neighbors)
    np.testing.assert_array_equal(replay.positions, expected.positions)
    np.testing.assert_array_equal(replay.scores, expected.scores)
    assert saved_timing["total_seconds"] == timing["total_seconds"]
    with pytest.raises(ValueError, match="provenance"):
        runner.load_or_build_graph(tmp_path, bank, ids, 2, approximate, "different-input")
    with (tmp_path / "neighbors.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        runner.load_or_build_graph(tmp_path, bank, ids, 2, approximate, "pinned-input")


def test_msmarco_settings_read_only_the_server_dotenv(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("LLM_BASE_URL=https://current.example/v1\nLLM_API_KEY=example-config\nLLM_MODEL=configured\n"
                    "API_MAX_RETRIES=2\n", encoding="utf-8")
    monkeypatch.setenv("LLM_BASE_URL", "https://old.example/v1")
    monkeypatch.setenv("LLM_MODEL", "old")
    monkeypatch.setenv("LLM_API_KEY", "example-environment")
    monkeypatch.setenv("API_MAX_RETRIES", "8")
    settings = runner.msmarco_settings(path)
    assert (settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.max_retries) == (
        "https://current.example/v1", "example-config", "configured", 2)
    path.write_text("LLM_BASE_URL=https://current.example/v1\nLLM_MODEL=configured\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        runner.msmarco_settings(path)


def test_hnsw_tombstones_and_virtual_removal_are_filtered():
    bank = vectors(47)
    ids = [f"m{index:02d}" for index in range(len(bank))]
    graph = SparseGraph(bank, ids, approximate=True)
    removed = ids[:24]
    for memory_id in removed:
        graph.delete(memory_id)
    graph.insert(removed[0], bank[0])
    result = graph.retrieve(bank[:4], approximate_probes=True, exclude_id=ids[-1], count=len(bank))
    live = set(ids) - set(removed[1:]) - {ids[-1]}
    assert set(graph.ids[result.positions]) == live
    assert set(graph.ids[result.seeds]) <= live
    assert all(graph.alive[positions].all() for positions in (result.positions, result.seeds))
    for memory_id in graph.slots:
        assert graph.top_edges(graph.slots[memory_id]) <= graph.slots.keys() - {memory_id}


def test_report_metrics_respect_order_and_after_update_comparison():
    ids = [f"doc{index}" for index in range(10)]
    original = {"query_id": "query", "arm": runner.EXACT, "ranked": ids, "retrieval_seconds": 0.01}
    current = {**original, "ranked": ids[::-1]}
    evaluation = runner.metrics([current], {"query": {"doc0": 1}}, {}, {}, {}, static=[original])
    metrics = evaluation["Overall"][runner.EXACT]
    assert (metrics["hits5"], metrics["hits10"], metrics["top10_unchanged_after_updates"]) == (0, 1, 0)
    assert metrics["ndcg10"] == pytest.approx(1 / np.log2(11))

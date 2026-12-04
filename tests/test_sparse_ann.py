from types import SimpleNamespace

import numpy as np
import pytest

from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import build_knn_transition, compute_bipolar_diffusion_scores
from memory_retrieval.sparse_ann import GRAPH_K, SparseGraph, best, probe_scores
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

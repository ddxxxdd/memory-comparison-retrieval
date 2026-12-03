"""Check the bank calibration diagnostic using synthetic vectors only."""

import numpy as np
import pytest

from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import build_knn_transition, compute_bipolar_diffusion_scores
from memory_retrieval.data import Memory
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_dev_bank_centrality as diagnostic


@pytest.mark.parametrize("gamma", (0.5, 1.0))
def test_constant_density_preserves_scores_seeds_and_rank_exactly(gamma):
    docs = [Memory(memory_id, "example", "history") for memory_id in ("b", "a", "d", "c", "e", "zero", "boost")]
    initial = np.array([0.5, 0.5, -0.2, -0.2, -0.7, 0.0, 0.75], dtype=np.float32)
    transition = np.roll(np.eye(len(docs), dtype=np.float32), 1, axis=1)

    calibrated = diagnostic.calibrate(initial, np.full_like(initial, 0.50), gamma)
    baseline_seeds, baseline_z, baseline_bonus, baseline_final = diagnostic.diffuse(initial, transition, docs)
    seeds, seed_values, bonus, final = diagnostic.diffuse(calibrated, transition, docs)

    np.testing.assert_array_equal(calibrated, initial, strict=True)
    assert seeds == baseline_seeds == [6, 1, 0, 5, 3]
    np.testing.assert_array_equal(seed_values, baseline_z, strict=True)
    np.testing.assert_array_equal(seed_values, np.maximum(initial, 0.0))
    np.testing.assert_array_equal(bonus, baseline_bonus, strict=True)
    np.testing.assert_array_equal(final, baseline_final, strict=True)
    assert rank(final, docs) == rank(baseline_final, docs)


def test_local_density_caps_neighbors_and_ignores_self_and_nonpositive_affinities():
    bank = np.array([[1, 0, 0, 0, 0], *([[0.5, 0.5, 0.5, 0.5, 0]] * 10),
                     [0.25, -0.75, -0.5, -0.25, 0.25], [-1, 0, 0, 0, 0], [0, 0, 0, 0, -1]], dtype=np.float32)
    densities = diagnostic.local_density(bank)
    expected = np.array([0.5, *([0.95] * 10), 0.25, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_array_equal(densities, expected, strict=True)
    np.testing.assert_array_equal(diagnostic.local_density(bank[:1]), [0.0])


def test_centroid_projection_zeros_degenerate_rows_and_centers_probes():
    eps = diagnostic.CENTER_EPS
    vectors = np.array([[0, 0], [eps / 2, 0], [eps, 0], [2 * eps, 0]])
    np.testing.assert_array_equal(diagnostic.unit_rows(vectors), [[0, 0], [0, 0], [0, 0], [1, 0]])

    bank = np.array([[1, 0], [0, 1]], dtype=np.float32)
    probes = np.tile(np.array([0, -1], dtype=np.float32), (4, 1))
    query, docs, transition, saved = scene_fixture("T1", bank, probes)
    rows, centrality, _, _ = diagnostic.score_scene(query, docs, bank, probes, transition, saved)
    np.testing.assert_array_equal(centrality, [0.5, 0.5])
    centered = rows["center_cosine_pre"]["ranked_candidates"]
    assert [row["score"] for row in centered] == pytest.approx([1 / np.sqrt(5), -1 / np.sqrt(5)])

    unit_vector = np.ones(3, dtype=np.float32)
    unit_vector /= np.linalg.norm(unit_vector)
    bank = np.tile(unit_vector, (12, 1))
    probes = np.tile(unit_vector, (4, 1))
    query, docs, transition, saved = scene_fixture("T1", bank, probes)
    rows, _, _, trace = diagnostic.score_scene(query, docs, bank, probes, transition, saved)
    assert all(row["score"] == 0 for row in rows["center_cosine_post"]["ranked_candidates"])
    assert all(seed["clipped_nonpositive"] and seed["z_pos"] == 0 for seed in trace["center_cosine"]["seeds"])


def scene_fixture(kind, bank, probes):
    query = {"query_id": f"query_{kind}", "scenario_id": kind, "source_ref": {"type": kind}}
    docs = [Memory(f"{kind}_{position:02}", "example", {"record_type": "history"}, kind)
            for position in range(len(bank))]
    docs[-1] = Memory(docs[-1].memory_id, "compatible",
                      {"record_type": "synthetic", "augmentation_group": "compatible"}, kind)
    transition = build_knn_transition(bank, docs, k=5)
    scores = compute_bipolar_diffusion_scores(probes[0], probes, bank, transition, docs, top_seeds=5, alpha=0.2)
    saved = {arm: [ranked_row(query, docs, arm, scores[arm])] for arm in (diagnostic.frozen.PROBES, diagnostic.frozen.POSITIVE)}
    return query, docs, transition, saved


def test_scene_audit_metrics_and_publication(tmp_path):
    angles = np.linspace(0.05, 1.2, 16, dtype=np.float32)
    bank = np.column_stack((np.cos(angles), np.sin(angles)))
    probes = np.array([[1, 0], [0.8, 0.6], [0, 1], [0.6, 0.8]], dtype=np.float32)
    dataset = Dataset({}, [], [], [])
    rankings = {arm: [] for arm in diagnostic.ARMS}
    traces, moves = [], []
    for kind in ("T1", "T2"):
        query, docs, transition, saved = scene_fixture(kind, bank, probes)
        rows, centrality, densities, diffusion = diagnostic.score_scene(query, docs, bank, probes, transition, saved)
        reference = rows[diagnostic.frozen.POSITIVE]
        assert reference == saved[diagnostic.frozen.POSITIVE][0]
        assert rows["baseline_post"]["ranked_candidates"] == reference["ranked_candidates"]
        native = reference["ranked_candidates"][0]["memory_id"]
        gold = {"query_id": query["query_id"], "conflict_old_memory_ids": [native],
                "target_details": {native: {"source": "stale_native"}}}
        doc_index = {doc.memory_id: position for position, doc in enumerate(docs)}
        for variant, trace in diffusion.items():
            seed_values = np.zeros(len(docs), dtype=np.float32)
            assert [seed["memory_id"] for seed in trace["seeds"]] == [
                row["memory_id"] for row in rows[f"{variant}_pre"]["ranked_candidates"][:5]]
            for seed in trace["seeds"]:
                seed_values[doc_index[seed["memory_id"]]] = seed["z_pos"]
            np.testing.assert_array_equal(trace["candidate_bonus"], 0.2 * (transition @ seed_values))
        for arm, row in rows.items():
            rankings[arm].append(row)
        traces.append(diagnostic.audit_scene(query, docs, gold, rows, centrality, densities, diffusion))
        moves.extend(diagnostic.top10_changes(gold, rows))
        dataset.queries.append(query)
        dataset.memories.extend(docs)
        dataset.gold.append(gold)

    groups, verification = diagnostic.summarize(dataset, rankings, traces, moves)
    assert verification["verified_query_rankings"] == len(diagnostic.ARMS) * 2
    assert verification["max_ndcg_error"] < 1e-12
    overall = groups["Overall"]
    assert overall["h_i_by_category"]["gold"]["count"] == 2
    assert overall["h_i_by_category"]["synthetic_compatible"]["count"] == 2
    assert overall["h_i_by_category"]["history"]["count"] == 28
    assert overall["metrics"]["baseline_post"]["native_hits10"] == 2
    assert sum(overall["metrics"]["baseline_post"]["top10_seats"].values()) == 20
    assert sum(overall["diffusion"]["baseline"]["seed_categories"].values()) == 10
    assert overall["vs_anchored_pos_diffusion"]["baseline"] == dict.fromkeys(
        ("gold_recovered", "gold_dropped", "native_recovered", "native_dropped"), 0)
    for group in ("T1", "T2"):
        assert groups[group]["metrics"]["baseline_post"]["native_hits10"] == 1

    output, report = tmp_path / "results", tmp_path / "report.md"
    summary = {"scope": "locked_30_dev_only", "groups": groups, "verification": verification}
    diagnostic.publish(output, summary, rankings, traces, moves)
    diagnostic.publish_report(output, report)
    assert report.read_bytes() == (output / "report.zh.md").read_bytes()
    assert (output / "top10_changes.jsonl").is_file()
    assert len(list((output / "arms").glob("*.jsonl"))) == len(diagnostic.ARMS)
    with pytest.raises(FileExistsError):
        diagnostic.publish(output, summary, rankings, traces, moves)


def test_top10_changes_keeps_native_and_synthetic_ids_and_ranks():
    ids = [f"memory_{position:02}" for position in range(12)]

    def ranking(order):
        return {"query_id": "query", "scenario_id": "scene", "ranked_candidates": [
            {"memory_id": memory_id} for memory_id in order]}

    rows = {diagnostic.frozen.POSITIVE: ranking(ids), **{f"{variant}_post": ranking(ids) for variant in diagnostic.VARIANTS}}
    rows[f"{diagnostic.LOCAL}_post"] = ranking([*ids[:9], ids[11], ids[10], ids[9]])
    gold = {"target_details": {ids[9]: {"source": "stale_native"}, ids[11]: {"source": "synthetic_review"}}}
    changes = diagnostic.top10_changes(gold, rows)
    assert [(row["memory_id"], row["source"], row["reference_rank"], row["variant_rank"], row["direction"])
            for row in changes] == [(ids[9], "stale_native", 10, 12, "dropped"),
                                    (ids[11], "synthetic_review", 12, 10, "recovered")]
    assert all(row["variant"] == diagnostic.LOCAL and row["scenario_id"] == "scene" for row in changes)

"""Check paper metrics and paired inference on small, hand-counted rankings."""

import math
from types import SimpleNamespace

import pytest

from memory_retrieval.data import Memory
from scripts import summarize_stale_v2_paper_evidence as evidence


def test_rank_metrics_and_recall_depth_use_each_scenes_gold_count():
    docs = [Memory(f"m{i}", str(i), {"record_type": "history"}, "s") for i in range(1, 13)]
    docs[1] = Memory("m2", "compatible", {"record_type": "synthetic", "augmentation_group": "compatible"}, "s")
    targets = ["m1", "m3", "m5", "m9", "m11", "m12"]
    dataset = SimpleNamespace(memories=docs,
        queries=[{"query_id": "q", "scenario_id": "s", "source_ref": {"type": "T1"}}],
        gold=[{"query_id": "q", "conflict_old_memory_ids": targets,
               "target_details": {m: {"source": "stale_native" if m == "m11" else "synthetic_review"} for m in targets}}])
    rows = {"a": [{"query_id": "q", "ranked_candidates": [{"memory_id": m.memory_id} for m in docs]}]}
    metrics = evidence.per_scene_metrics(dataset, rows)
    q = metrics["a"]["q"]
    assert (q["hits3"], q["hits5"], q["hits10"], q["native_hits10"], q["synthetic_hits10"]) == (2, 3, 4, 0, 4)
    assert (q["depth80"], q["nongold80"], q["depth100"]) == (11, 6, 12)
    assert (q["compatible10"], q["nongold10"], q["fully_covered10"]) == (1, 6, False)
    assert q["r_precision"] == 0.5
    assert q["ap"] == pytest.approx((1 + 2/3 + 3/5 + 4/9 + 5/11 + 6/12) / 6)
    assert q["ndcg10"] == pytest.approx(sum(1/math.log2(i+1) for i in (1, 3, 5, 9)) /
                                          sum(1/math.log2(i+1) for i in range(1, 7)))
    totals = evidence.aggregate(metrics, ["q"])["a"]
    assert totals["recall10"] == pytest.approx(4 / 6)
    assert totals["labeled_precision10"] == 0.4
    assert totals["gold_per_top10"] == 4 and totals["other_per_top10"] == 5


def test_pairing_micro_denominator_and_stratified_bootstrap():
    # One scene per stratum: every stratified replicate must keep both scenes.
    def row(kind, gold, hits, ndcg, depth):
        return dict(type=kind, gold_count=gold, hits10=hits, ndcg10=ndcg, depth80=depth)
    data = {"a": {"q1": row("T1", 4, 4, 0.8, 4), "q2": row("T2", 7, 4, 0.6, 8)},
            "b": {"q2": row("T2", 7, 3, 0.5, 9), "q1": row("T1", 4, 2, 0.7, 6)}}
    result, = evidence.paired_statistics(data, ["q2", "q1"], (("a", "b"),), replicates=100)
    assert result["delta_recall10"] == pytest.approx(3/11)
    assert result["recall10_ci95"] == pytest.approx([3/11, 3/11])
    assert result["delta_ndcg10"] == pytest.approx(0.1)
    assert result["delta_depth80"] == -1.5
    assert (result["wins"], result["ties"], result["losses"]) == (2, 0, 0)
    assert [result] == evidence.paired_statistics(data, ["q1", "q2"], (("a", "b"),), replicates=100)


def test_identical_methods_have_zero_intervals_and_p_one():
    records = {f"q{i}": dict(type="T1", gold_count=4, hits10=3, ndcg10=0.5, depth80=12) for i in range(12)}
    result, = evidence.paired_statistics({"a": records, "b": records}, records, (("a", "b"),), replicates=100)
    assert result["recall10_ci95"] == result["ndcg10_ci95"] == result["depth80_ci95"] == [0, 0]
    assert result["wilcoxon_p_ndcg"] == result["holm_p_ndcg"] == 1
    assert (result["wins"], result["ties"], result["losses"]) == (0, 12, 0)


def test_holm_adjusts_whole_family_preserving_original_order():
    assert evidence.holm_adjust([0.04, 0.01, 0.03, 0.9]) == pytest.approx([0.09, 0.04, 0.09, 0.9])


def test_recorded_source_tampering_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "ROOT", tmp_path)
    source = tmp_path / "ranking.json"
    source.write_text("original", encoding="utf-8")
    provenance = {}
    evidence.checked(source, provenance)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Source hash mismatch"):
        evidence.checked(source, {}, provenance["ranking.json"])

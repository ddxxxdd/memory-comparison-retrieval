"""Verify the selected PARW ablations and reporting with synthetic scenes."""

from scripts import run_stale_v2_400scene_parw_eval as evaluation

import numpy as np
import pytest

from memory_retrieval.data import Memory, read_jsonl
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row


ABLATIONS = ("no_centering", "max_instead_of_logmeanexp", "no_graph", "no_absorption")
PARW_METHODS = ("parw_full", *ABLATIONS)
ORIGINAL = "global_centrality_g10_post"
METHODS = (ORIGINAL, *PARW_METHODS)


@pytest.fixture
def vectors():
    rng = np.random.default_rng(512)
    bank = rng.normal(size=(16, 12))
    bank[:4] *= 0.1
    bank[:4, 0] += 1
    bank[4:7] *= 0.1
    bank[4:7, 1] += 1
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    probes = rng.normal(size=(4, 12))
    probes[0] *= 0.1
    probes[0, 0] += 1
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    return {"memories": bank.astype(np.float32), "anchored_violation_probes": probes.astype(np.float32),
            "queries": np.eye(12, dtype=np.float32)[1:2]}


@pytest.mark.parametrize("size", (16, 14))
def test_scores_and_rankings_match_frozen_dev(vectors, size):
    parw = evaluation.parw
    reference = parw.reference_function()
    bank, query, probes = (parw.normalized(values) for values in
                           (vectors["memories"][:size], vectors["queries"][0], vectors["anchored_violation_probes"]))
    expected, audit = parw.score(bank, query, probes, reference)
    actual = evaluation.score_parw_arms(bank, query, probes, reference)
    assert audit["edges"] > 0 and audit["active_absorption"] > 0
    assert tuple(actual) == PARW_METHODS
    assert evaluation.METHODS == METHODS
    docs = [Memory(f"m{index:02}", "synthetic", {"record_type": "history"}, "scene") for index in range(size)]
    record = {"query_id": "query", "scenario_id": "scene"}
    for method, scores in actual.items():
        np.testing.assert_allclose(scores, expected[method], atol=1e-12, rtol=0)
        ranked = ranked_row(record, docs, method, scores)["ranked_candidates"]
        frozen = ranked_row(record, docs, method, expected[method])["ranked_candidates"]
        assert [item["memory_id"] for item in ranked] == [item["memory_id"] for item in frozen]
    for method in ABLATIONS:
        assert not np.allclose(actual[method], actual["parw_full"], atol=1e-8, rtol=0)


def test_synthetic_runner_publishes_all_arms_and_scopes(tmp_path, monkeypatch, vectors):
    datasets = {corpus: Dataset({}, [], [], []) for corpus in ("augmented", "native")}
    rankings = {corpus: {method: [] for method in METHODS} for corpus in datasets}
    scopes = {"all400": set(), "remaining310": set()}
    for kind in ("T1", "T2"):
        for index in range(2):
            scene = f"{kind}_{index}"
            query_id = f"q_{scene}"
            query = {"query_id": query_id, "scenario_id": scene, "source_ref": {"type": kind}}
            scopes["all400"].add(query_id)
            if index == 1:
                scopes["remaining310"].add(query_id)
            docs = [Memory(f"{scene}_{position:02}", "synthetic", {"record_type": "M_old" if position == 0 else "history"}, scene)
                    for position in range(14)]
            docs.extend(Memory(f"{scene}_{label}", "synthetic", {"record_type": "synthetic", "augmentation_group": label}, scene)
                        for label in ("conflict", "compatible"))
            for corpus, dataset in datasets.items():
                bank = docs if corpus == "augmented" else docs[:14]
                details = {docs[0].memory_id: {"source": "stale_native"}}
                if corpus == "augmented":
                    details[docs[14].memory_id] = {"source": "synthetic_review"}
                dataset.memories.extend(bank)
                dataset.queries.append(query)
                dataset.gold.append({"query_id": query_id, "conflict_old_memory_ids": list(details), "target_details": details})
                rankings[corpus][ORIGINAL].append(ranked_row(query, bank, ORIGINAL, np.arange(len(bank), 0, -1)))

    output, report_path = tmp_path / "results", tmp_path / "report.md"
    monkeypatch.setattr(evaluation, "OUTPUT", output)
    monkeypatch.setattr(evaluation, "REPORT", report_path)
    monkeypatch.setattr(evaluation.sys, "argv", ["synthetic"])
    monkeypatch.setattr(evaluation, "load_inputs", lambda: (datasets, rankings, scopes, (None, {}, {}), {}))
    monkeypatch.setattr(evaluation.cache, "load_scene", lambda *args: (None, vectors, None, None))
    evaluation.main()

    summary = evaluation.suite.read(output / "summary.json")
    protocol = evaluation.suite.read(output / "protocol.json")
    assert protocol["methods"] == list(METHODS)
    assert protocol["primary_ablations"] == list(ABLATIONS)
    assert protocol["wilcoxon_holm_family"]["comparisons"] == 5
    assert protocol["api_calls"] == protocol["encoder_loads"] == protocol["encoder_inferences"] == 0
    assert set(summary) == set(datasets)
    for corpus in datasets:
        rows = read_jsonl(output / corpus / "rankings.jsonl")
        assert {row["method"] for row in rows} == set(METHODS)
        assert len(rows) == len(METHODS) * 4
        assert [row for row in rows if row["method"] == ORIGINAL] == rankings[corpus][ORIGINAL]
        assert {row["library_size"] for row in rows} == ({16} if corpus == "augmented" else {14})
        assert summary[corpus]["verification"]["verified_query_rankings"] == len(rows)
        for scope, query_ids in scopes.items():
            result = summary[corpus]["scopes"][scope]
            assert set(result["query_ids"]) == query_ids
            assert set(result["groups"]) == {"Overall", "T1", "T2"}
            assert all(set(group) == set(METHODS) for group in result["groups"].values())
            assert [pair["baseline"] for pair in result["paired"]] == [ORIGINAL, *ABLATIONS]
            metrics = result["groups"]["Overall"]
            for pair in result["paired"]:
                assert pair["reference"] == "parw_full" and pair["scenes"] == len(query_ids)
                assert pair["holm_p_ndcg"] >= pair["wilcoxon_p_ndcg"]
                for metric in ("recall3", "recall5", "recall10", "ndcg10"):
                    assert pair[f"delta_{metric}"] == pytest.approx(metrics["parw_full"][metric] - metrics[pair["baseline"]][metric])
                    low, high = pair[f"{metric}_ci95"]
                    assert low <= high

    report = report_path.read_text(encoding="utf-8")
    assert report == (output / "report.zh.md").read_text(encoding="utf-8")
    assert report.count("#### 主比较") == report.count("#### 主体消融") == 4
    assert report.count("#### 总体配对比较") == report.count("Holm 校正 p") == 4
    assert "官方目标@10" in report and "已标相容@10" in report
    assert "5 个总体对比中分别做 Holm 校正" in report
    for table in report.split("#### 主体消融")[1:]:
        for label in evaluation.ABLATIONS.values():
            assert f"| Overall | {label} |" in table

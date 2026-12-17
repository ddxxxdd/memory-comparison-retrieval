"""Synthetic coverage for the full offline state-contrast evaluation."""

import numpy as np
import pytest

from memory_retrieval.data import Memory, read_jsonl, write_json
from memory_retrieval.dataset import Dataset
from scripts import run_stale_v2_400scene_state_contrast_eval as evaluation


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "OUTPUT", tmp_path / "result")
    monkeypatch.setattr(evaluation, "REPORT", tmp_path / "report.md")
    monkeypatch.setattr(evaluation, "SOURCE", tmp_path / "source")
    monkeypatch.setattr(evaluation, "TYPES", {"T1": 1, "T2": 1})
    monkeypatch.setattr(evaluation, "CORPORA", {"augmented": (32, 4), "native": (28, 2)})
    datasets = {name: Dataset({}, [], [], []) for name in evaluation.CORPORA}
    vectors = {}
    generator = np.random.default_rng(20261215)
    for scene in evaluation.TYPES:
        query = {"query_id": f"query_{scene}", "scenario_id": scene, "source_ref": {"type": scene}}
        docs = [Memory(f"{scene}_{index:02}", f"text {index}",
                       {"record_type": "M_old" if index == 0 else "history"}, scene) for index in range(14)]
        docs.extend(Memory(f"{scene}_{label}", label, {"record_type": "synthetic", "augmentation_group": label},
                           scene) for label in ("conflict", "compatible"))
        for name, dataset in datasets.items():
            dataset.queries.append(query)
            details = {docs[0].memory_id: {"source": "stale_native"}}
            if name == "augmented":
                dataset.memories.extend(docs)
                details[docs[14].memory_id] = {"source": "synthetic_review"}
            else:
                dataset.memories.extend(reversed(docs[:14]))
            dataset.gold.append({"query_id": query["query_id"], "conflict_old_memory_ids": list(details),
                                 "target_details": details})
        values = generator.normal(size=(21, 12))
        values[:3] = values[0] + 0.01 * values[:3]
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        vectors[scene] = {"memories": values[:16], "queries": values[16:17], "anchored_violation_probes": values[17:]}

    def load_scene(stage, hashes, query, docs, gold, llm, encoder):
        assert stage == tmp_path / "source/main" and llm == {"model": "synthetic"}
        assert all(doc["scenario_id"] == query["scenario_id"] for doc in docs)
        encoder["model"] = "synthetic"
        return None, vectors[query["scenario_id"]], None, None

    monkeypatch.setattr(evaluation, "load_inputs", lambda: (datasets, {}, {"model": "synthetic"}, {}))
    monkeypatch.setattr(evaluation.cache, "load_scene", load_scene)
    return datasets, vectors


def test_only_current_full_method_on_both_banks(replay):
    datasets, vectors = replay
    evaluation.main([])
    output = evaluation.OUTPUT
    protocol = evaluation.suite.read(output / "protocol.json")
    assert protocol["parameters"] == {"beta": 2, "lambda": 2.5, "graph_k": 5, "edge_sigma": 2}
    assert protocol["api_calls"] == protocol["encoder_loads"] == protocol["encoder_inferences"] == 0
    summary = evaluation.suite.read(output / "summary.json")
    assert summary["ranking_count"] == 4
    for name, dataset in datasets.items():
        rows = read_jsonl(output / name / "rankings.jsonl")
        assert len(rows) == 2
        assert set(summary["corpora"][name]["metrics"]) == {"Overall", "T1", "T2"}
        assert summary["corpora"][name]["verification"]["verified_query_rankings"] == 2
        for row in rows:
            scene = row["scenario_id"]
            stored = vectors[scene]
            docs = [doc for doc in dataset.memories if doc.scenario_id == scene]
            bank = stored["memories"] if name == "augmented" else stored["memories"][:14][::-1]
            weights = evaluation.graph.build_state_contrast_graph(bank, docs)
            scores = evaluation.graph.compute_state_contrast_scores(
                stored["queries"][0], stored["anchored_violation_probes"], bank, weights)
            query = next(query for query in dataset.queries if query["scenario_id"] == scene)
            assert row == evaluation.ranked_row(query, docs, "state_contrast_graph", scores)
    assert evaluation.REPORT.read_bytes() == (output / "report.zh.md").read_bytes()
    with pytest.raises(FileExistsError):
        evaluation.main([])


def test_wrong_native_bank_stops_before_publication(replay):
    datasets, _ = replay
    datasets["native"].memories.pop()
    with pytest.raises(ValueError, match="Base bank"):
        evaluation.main([])
    assert not evaluation.OUTPUT.exists() and not evaluation.REPORT.exists()


def test_interrupted_publication_never_rescores(replay, monkeypatch):
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise OSError("report publication interrupted")

        patch.setattr(evaluation.cache, "publish_once", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            evaluation.main([])
    assert not evaluation.REPORT.exists()
    monkeypatch.setattr(evaluation, "load_inputs", lambda: pytest.fail("reloaded source"))
    evaluation.main(["--publish-report"])
    assert evaluation.REPORT.read_bytes() == (evaluation.OUTPUT / "report.zh.md").read_bytes()
    evaluation.REPORT.write_text("other", encoding="utf-8")
    with pytest.raises(FileExistsError):
        evaluation.main(["--publish-report"])
    assert evaluation.REPORT.read_text(encoding="utf-8") == "other"


def test_source_hash_mismatch_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "SOURCE", tmp_path)
    write_json(tmp_path / "protocol.json", {})
    write_json(tmp_path / "main/completion.json", {})
    with pytest.raises(ValueError, match="Artifacts changed"):
        evaluation.load_inputs()


def test_reject_parameter_change(monkeypatch):
    monkeypatch.setattr(evaluation.graph, "STATE_CONTRAST_BETA", 0)
    with pytest.raises(ValueError, match="Frozen"):
        evaluation.method_parameters()


@pytest.mark.parametrize("event, arguments", [("socket.connect", ()), ("import", ("torch",))])
def test_offline_guard(event, arguments):
    with pytest.raises(RuntimeError, match="Offline"):
        evaluation.offline(event, arguments)

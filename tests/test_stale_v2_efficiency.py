"""Efficiency protocol regressions: fake HTTP/encoder, temporary paths, controlled clocks."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import sqlite3

import numpy as np
import pytest

from memory_retrieval.bipolar_graph import compute_bipolar_diffusion_scores
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, fingerprint, write_json, write_jsonl, sha256_file
from memory_retrieval.dataset import Dataset
from scripts import run_stale_v2_efficiency as runner


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def vector(text):
    import hashlib
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little"))
    v = rng.normal(size=8).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def scene():
    docs = [Memory(f"m{i:02d}", f"Old text {i}", "text", "s1") for i in range(13)]
    query = {"query_id": "q1", "scenario_id": "s1", "content": "New state", "source_ref": {"type": "T1"}}
    return Dataset({}, docs, [query], [])


@pytest.fixture
def settings(tmp_path):
    return Settings(llm_base_url="https://fixture.invalid/v1", llm_api_key="fake-key",
                    llm_model="configured-model", llm_temperature=0.0,
                    llm_json_mode=True, llm_reasoning_effort="none", cache_path=tmp_path / "unused.sqlite3")


class FakeEncoder:
    calls = []
    clock = None

    def __init__(self, name, root):
        self.name = name
        self.calls.append(("load", name))
        if self.clock:
            self.clock.advance(2)

    def encode_groups(self, groups):
        texts = groups["texts"]
        self.calls.append(("encode", self.name, tuple(texts)))
        if self.clock:
            self.clock.advance(len(texts))
        return {"texts": np.stack([vector(text) for text in texts])}, {}, {"texts": 99999}


def returned(method, count=4):
    key = "queries" if method == runner.GENERIC else "violation_probes"
    return {"model": "any-return-name", "choices": [{"finish_reason": "stop",
             "message": {"content": json.dumps({key: [f"Probe {i}" for i in range(count)]})}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}}


@pytest.fixture
def fake_api(monkeypatch):
    state = SimpleNamespace(calls=[], response=returned(runner.OUR), fail=False, clock=Clock())

    class FakeClient:
        def __init__(self, config):
            self.settings, self.events = config, []
            config.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(config.cache_path) as db:
                db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, request TEXT, response TEXT)")

        def _post(self, url, key, body, stage):
            state.calls.append((url, key, body, self.settings.cache_path))
            state.clock.advance(7)
            if state.fail:
                self.events.append({"status": "network_error", "cached": False})
                raise runner.generic.APIError("simulated transport failure")
            self.events.append({"status": "ok", "cached": False})
            return state.response
    monkeypatch.setattr(runner, "APIClient", FakeClient)
    return state


def test_positive_scoring_matches_main_package_including_ties(scene):
    bank = np.stack([vector(doc.content) for doc in scene.memories])
    q = vector("q")
    probes = np.stack([vector(str(i)) for i in range(4)])
    transition = runner.build_knn_transition(bank, scene.memories, k=5)
    expected = compute_bipolar_diffusion_scores(q, probes, bank, transition, scene.memories,
                                               top_seeds=5, alpha=0.2, beta=0.3)["anchored_pos_diffusion"]
    np.testing.assert_array_equal(runner.positive_scores(bank, probes, scene.memories, transition), expected)
    probes[:] = probes[0]
    expected = compute_bipolar_diffusion_scores(q, probes, bank, transition, scene.memories)["anchored_pos_diffusion"]
    np.testing.assert_array_equal(runner.positive_scores(bank, probes, scene.memories, transition), expected)


def test_query_only_payload_original_prompts_and_response_rules(scene, settings, tmp_path, fake_api):
    for method in (runner.OUR, runner.GENERIC):
        directory = tmp_path / method
        directory.mkdir()
        fake_api.response = returned(method, 5 if method == runner.GENERIC else 4)
        texts, seconds = runner.generated_texts(method, scene.queries[0], settings, directory, fake_api.clock)
        assert texts == [f"Probe {i}" for i in range(4)] and seconds == 7
        url, key, body, cache = fake_api.calls[-1]
        assert url == settings.llm_identity()["url"] and body["model"] == settings.llm_model
        assert json.loads(body["messages"][1]["content"]) == {"query": scene.queries[0]["content"]}
        assert body["messages"][0]["content"] == (runner.generic.PROMPT if method == runner.GENERIC
                                                  else runner.generic.suite.ANCHORED_FOUR_DIM_PROMPT)
        assert body["temperature"] == 0.0 and body["reasoning_effort"] == "none"
        assert cache.parent == directory
        assert runner.read(directory / "request.json")["response"] == fake_api.response


@pytest.mark.parametrize("method,count", [(runner.OUR, 5), (runner.OUR, 3), (runner.GENERIC, 3)])
def test_invalid_generation_is_retained_and_never_regenerated(method, count, scene, settings, tmp_path, fake_api):
    fake_api.response = returned(method, count)
    with pytest.raises(ValueError):
        runner.generated_texts(method, scene.queries[0], settings, tmp_path, fake_api.clock)
    assert runner.read(tmp_path / "request.json")["response"] == fake_api.response
    with pytest.raises(ValueError, match="regeneration"):
        runner.generated_texts(method, scene.queries[0], settings, tmp_path, fake_api.clock)
    assert len(fake_api.calls) == 1


def test_response_resume_retains_original_latency_and_transport_failure_time(scene, settings, tmp_path, fake_api):
    fake_api.fail = True
    with pytest.raises(runner.generic.APIError):
        runner.generated_texts(runner.OUR, scene.queries[0], settings, tmp_path, fake_api.clock)
    fake_api.fail = False
    texts, seconds = runner.generated_texts(runner.OUR, scene.queries[0], settings, tmp_path, fake_api.clock)
    assert seconds == 14 and len(fake_api.calls) == 2
    fake_api.clock.advance(1000)
    assert runner.generated_texts(runner.OUR, scene.queries[0], settings, tmp_path, fake_api.clock) == (texts, 14)
    assert len(fake_api.calls) == 2
    with pytest.raises(ValueError, match="configuration"):
        runner.generated_texts(runner.OUR, scene.queries[0], replace(settings, llm_model="changed"), tmp_path, fake_api.clock)


@pytest.mark.parametrize("method", runner.METHODS)
def test_each_method_fresh_required_steps_isolated_and_accounted(method, scene, settings, tmp_path, monkeypatch):
    clock = Clock()
    FakeEncoder.calls, FakeEncoder.clock = [], clock
    encoders = {name: FakeEncoder(name, None) for name in runner.model_names(method)}
    directory = tmp_path / method
    directory.mkdir()
    graphs, indices = [], []

    def generate(arm, query, config, path, timer):
        assert arm == method and query["scenario_id"] == "s1"
        return [f"Probe {i}" for i in range(4)], 7.0

    original_graph = runner.build_knn_transition

    def build_graph(bank, docs, k):
        clock.advance(5)
        graphs.append([doc.memory_id for doc in docs])
        return original_graph(bank, docs, k)

    def make_index(bank):
        clock.advance(3)
        indices.append(len(bank))
        return len(bank)

    def search(index, q, size):
        clock.advance(2)
        return np.arange(size)

    monkeypatch.setattr(runner, "generated_texts", generate)
    monkeypatch.setattr(runner, "build_knn_transition", build_graph)
    monkeypatch.setattr(runner, "build_coarse_index", make_index)
    monkeypatch.setattr(runner, "coarse_search", search)
    result = runner.run_sample(method, scene, encoders, settings, directory, clock=clock)
    steps = result["steps"]
    assert result["total_seconds"] == sum(steps.values())
    assert result["build_seconds"] + result["online_seconds"] == result["total_seconds"]
    assert steps["bank_encode_seconds"] == (0 if method == "bm25" else len(scene.memories) * len(encoders))
    assert steps["query_encode_seconds"] == (len(encoders) if method not in ("bm25", runner.OUR, runner.GENERIC) else 0)
    assert steps["llm_seconds"] == (7 if method in (runner.OUR, runner.GENERIC) else 0)
    assert steps["generated_encode_seconds"] == (4 if method in (runner.OUR, runner.GENERIC) else 0)
    assert steps["graph_build_seconds"] == (5 if method == runner.OUR else 0)
    assert bool(indices) == method.startswith("sparsecl_")
    assert bool(graphs) == (method == runner.OUR)
    assert all(row["memory_id"] in {doc.memory_id for doc in scene.memories} for row in result["top10"])
    assert len(result["top10"]) == 10


def test_graph_phase_includes_pairwise_multiply_and_neighbor_selection(scene, settings, tmp_path, monkeypatch):
    """A single timer surrounds the unmodified main-package graph function."""
    clock = Clock()
    FakeEncoder.clock, FakeEncoder.calls = clock, []
    encoder = FakeEncoder("bge", None)
    called = []
    original = runner.build_knn_transition

    def graph(bank, docs, k):
        called.append(bank.copy())
        clock.advance(11)
        return original(bank, docs, k)

    monkeypatch.setattr(runner, "build_knn_transition", graph)
    monkeypatch.setattr(runner, "generated_texts", lambda *args: (["p1", "p2", "p3", "p4"], 7.0))
    result = runner.run_sample(runner.OUR, scene, {"bge": encoder}, settings, tmp_path, clock=clock)
    assert len(called) == 1 and result["steps"]["graph_build_seconds"] == 11
    assert result["build_seconds"] == len(scene.memories) + 11
    assert result["total_seconds"] == len(scene.memories) + 11 + 7 + 4


def test_complete_sample_resume_does_not_request_or_encode_and_report_uses_saved_times(
        scene, settings, tmp_path, fake_api, monkeypatch):
    monkeypatch.setattr(runner, "METHODS", ("dense", runner.OUR))
    monkeypatch.setattr(runner, "FrozenEncoder", FakeEncoder)
    FakeEncoder.clock, FakeEncoder.calls = None, []
    protocol = {"model_root": "fake"}
    runner.run([scene], settings, tmp_path, protocol)
    first = runner.summarize(tmp_path, [scene], protocol)
    calls, requests = list(FakeEncoder.calls), list(fake_api.calls)
    runner.run([scene], settings, tmp_path, protocol)
    second = runner.summarize(tmp_path, [scene], protocol)
    assert first == second and FakeEncoder.calls == calls and fake_api.calls == requests
    assert first["methods"][runner.OUR]["steps"]["llm_seconds"] >= 0
    assert "两两相似度及构图" in runner.report(first)
    assert set(first["methods"][runner.OUR]["steps"]) == set(runner.STEPS)


def test_interrupt_after_generation_reuses_latency_but_recomputes_unfinished_encoding(
        scene, settings, tmp_path, fake_api, monkeypatch):
    monkeypatch.setattr(runner, "METHODS", (runner.OUR,))
    monkeypatch.setattr(runner, "FrozenEncoder", FakeEncoder)
    FakeEncoder.clock, FakeEncoder.calls = fake_api.clock, []
    original_encode = FakeEncoder.encode_groups
    broken = {"once": True}

    def interrupt(self, groups):
        if len(groups["texts"]) == 4 and broken["once"]:
            broken["once"] = False
            raise KeyboardInterrupt()
        return original_encode(self, groups)
    monkeypatch.setattr(FakeEncoder, "encode_groups", interrupt)
    protocol = {"model_root": "fake"}
    with pytest.raises(KeyboardInterrupt):
        runner.run([scene], settings, tmp_path, protocol)
    assert len(fake_api.calls) == 1 and not list(tmp_path.rglob("timing.json"))
    runner.run([scene], settings, tmp_path, protocol)
    assert len(fake_api.calls) == 1
    row = runner.read(tmp_path / runner.OUR / "q1/timing.json")
    assert row["steps"]["llm_seconds"] >= 0
    bank_calls = [row for row in FakeEncoder.calls if row[0] == "encode" and len(row[2]) == len(scene.memories)]
    assert len(bank_calls) == 2


def test_loader_reads_only_selected_raw_inputs_and_rejects_selection_drift(tmp_path, monkeypatch, scene):
    monkeypatch.setattr(runner, "COUNTS", {"queries": 1, "memories": 13, "targets": 1, "T1": 1})
    write_jsonl(tmp_path / "inputs/memories.jsonl", [doc.to_dict() for doc in scene.memories])
    write_jsonl(tmp_path / "inputs/queries.jsonl", scene.queries)
    write_jsonl(tmp_path / "inputs/gold.jsonl", [{"query_id": "q1", "conflict_old_memory_ids": ["m00"]}])
    write_json(tmp_path / "protocol.json", {"dataset_version": "v2"})
    write_json(tmp_path / "selection.json", {"scenarios": [{"scenario_id": "s1", "query_id": "q1", "type": "T1"}]})
    hashes = {str(p.relative_to(tmp_path)).replace("\\", "/"): sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    write_json(tmp_path / "completion.json", {"status": "complete", "artifacts_sha256": hashes})
    values, provenance = runner.load_inputs(tmp_path)
    assert len(values) == 1 and values[0].gold == []
    assert provenance["counts"]["memories"] == 13
    assert not (tmp_path / "encoders").exists() and not (tmp_path / "arms").exists()
    write_json(tmp_path / "selection.json", {"scenarios": []})
    with pytest.raises(ValueError, match="SHA256"):
        runner.load_inputs(tmp_path)


def test_check_does_not_create_output_or_load_model(tmp_path, monkeypatch, scene, settings):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "load_inputs", lambda source: ([scene], {"counts": {"queries": 1}}))
    monkeypatch.setattr(runner.generic.control_source, "file_settings", lambda: settings)
    monkeypatch.setattr(runner, "make_protocol", lambda *args: {"model_root": "fake"})
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: pytest.fail("No model during check"))
    monkeypatch.setattr(runner, "APIClient", lambda *args: pytest.fail("No API during check"))
    output = tmp_path / "runs/experiments/new"
    runner.main(["--source", str(tmp_path / "source"), "--output", str(output), "--check"])
    assert not output.exists()


def test_existing_output_requires_resume_and_changed_protocol_refused(tmp_path, monkeypatch, scene, settings):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "load_inputs", lambda source: ([scene], {"counts": {"queries": 1}}))
    monkeypatch.setattr(runner.generic.control_source, "file_settings", lambda: settings)
    monkeypatch.setattr(runner, "make_protocol", lambda *args: {"model_root": "new"})
    output = tmp_path / "runs/experiments/new"
    output.mkdir(parents=True)
    write_json(output / "protocol.json", {"model_root": "old"})
    with pytest.raises(ValueError, match="use --resume"):
        runner.main(["--source", str(tmp_path / "source"), "--output", str(output), "--check"])
    with pytest.raises(ValueError, match="protocol differs"):
        runner.main(["--source", str(tmp_path / "source"), "--output", str(output), "--resume", "--check"])



def test_unaccounted_sqlite_hit_is_retained_as_error_and_never_becomes_fast_sample(
        scene, settings, tmp_path, monkeypatch):
    class CachedClient:
        calls = 0

        def __init__(self, config):
            self.events = [{"status": "ok", "cached": True}]

        def _post(self, *args):
            self.__class__.calls += 1
            return returned(runner.OUR)

    monkeypatch.setattr(runner, "APIClient", CachedClient)
    with pytest.raises(ValueError, match="shortened measurement"):
        runner.generated_texts(runner.OUR, scene.queries[0], settings, tmp_path, Clock())
    record = runner.read(tmp_path / "request.json")
    assert record["response"] is not None and record["error"] is not None
    with pytest.raises(ValueError, match="regeneration"):
        runner.generated_texts(runner.OUR, scene.queries[0], settings, tmp_path, Clock())
    assert CachedClient.calls == 1


def test_controlled_clock_score_sort_and_summary_totals(scene, settings, tmp_path, monkeypatch):
    """Nonzero scoring and sort times must survive checkpointing and aggregation."""
    clock = Clock()
    FakeEncoder.clock, FakeEncoder.calls = clock, []
    encoder = FakeEncoder("bge", None)
    base_score = runner.positive_scores
    base_rank = runner.rank
    monkeypatch.setattr(runner, "generated_texts", lambda *args: (["p1", "p2", "p3", "p4"], 7.0))

    def score(*args):
        clock.advance(3)
        return base_score(*args)

    def sort(*args):
        clock.advance(2)
        return base_rank(*args)

    monkeypatch.setattr(runner, "positive_scores", score)
    monkeypatch.setattr(runner, "rank", sort)
    monkeypatch.setattr(runner, "METHODS", (runner.OUR,))
    directory = tmp_path / runner.OUR / "q1"
    directory.mkdir(parents=True)
    result = runner.run_sample(runner.OUR, scene, {"bge": encoder}, settings, directory, clock=clock)
    assert result["steps"]["score_seconds"] == 5  # positive scoring includes seed sorting
    assert result["steps"]["sort_seconds"] == 2
    protocol = {"test": "clock"}
    result["signature"] = runner.sample_signature(scene, runner.OUR, protocol)
    runner.atomic_json(directory / "timing.json", result)
    runner.atomic_json(directory.parent / "model_loading.json",
                       {"protocol_sha256": fingerprint(protocol), "seconds": 9})
    summary = runner.summarize(tmp_path, [scene], protocol)["methods"][runner.OUR]
    assert summary["total_seconds"] == result["total_seconds"]
    assert summary["mean_total_seconds"] == result["total_seconds"]
    assert summary["total_including_model_load_seconds"] == result["total_seconds"] + 9
    assert summary["steps"]["score_seconds"] == 5 and summary["steps"]["sort_seconds"] == 2


def test_each_method_encodes_its_own_bank_instead_of_reusing_dense(
        scene, settings, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "METHODS", ("dense", runner.OUR, runner.GENERIC))
    monkeypatch.setattr(runner, "FrozenEncoder", FakeEncoder)
    monkeypatch.setattr(runner, "generated_texts", lambda *args: (["p1", "p2", "p3", "p4"], 7.0))
    FakeEncoder.clock, FakeEncoder.calls = None, []
    runner.run([scene], settings, tmp_path, {"model_root": "fake"})
    bank_calls = [row for row in FakeEncoder.calls if row[0] == "encode" and len(row[2]) == len(scene.memories)]
    assert len(bank_calls) == 3


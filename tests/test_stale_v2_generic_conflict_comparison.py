"""Temporary archives, simulated HTTP and a fake frozen encoder only."""

from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from memory_retrieval.data import canonical_json, fingerprint, read_jsonl, sha256_file, write_json, write_jsonl
from scripts import run_stale_v2_generic_conflict_comparison as runner
from stale_v2_ranking_fixtures import archive, tiny_control


def response(texts=None, finish="stop"):
    return {"model": "unverified-returned-name", "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            "choices": [{"finish_reason": finish, "message": {"content": json.dumps({"queries": texts or ["a", "b", "c", "d"]})}}]}


def add_history(source, query, settings, texts, *, success=True):
    directory = source / "rewrite"
    body = runner.payload(query, settings.llm_model)
    request = {"url": settings.llm_identity()["url"], "body": body}
    key = fingerprint(request)
    returned = response(texts) if success else None
    event = {"status": "ok" if success else "http_error", "cached": False, "seconds": 1.0,
             "usage": returned["usage"] if success else None}
    record = {"query_id": query["query_id"], "variant": runner.GENERIC, "request": body, "request_fingerprint": key,
              "response": returned, "error": None if success and len(texts) == 4 else {"type": "ValueError", "message": "old failure"},
              "origin": "new", "events": [event], "seconds": 1.0}
    if success and len(texts) == 4:
        record["texts"] = texts
    write_json(directory / "requests" / runner.GENERIC / f"{query['query_id']}.json", record)
    with sqlite3.connect(directory / "response_cache.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, request TEXT, response TEXT)")
        if success:
            db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?)", (key, canonical_json(request), canonical_json(returned)))
    return record


@pytest.fixture
def generic_archive(tiny_control, monkeypatch):
    sample = tiny_control
    stage = sample.source / "main"
    complete = runner.read(stage / "completion.json")
    all_rows = []
    for kind in ("T1", "T2"):
        folder = stage / "scenes" / f"dev_{kind}"
        checkpoint = runner.read(folder / "complete.json")
        meta = runner.read(folder / "vectors/bge/queries.json")
        meta["model"] = sample.locked.model
        write_json(folder / "vectors/bge/queries.json", meta)
        checkpoint["sha256"]["vectors/bge/queries.json"] = sha256_file(folder / "vectors/bge/queries.json")
        write_json(folder / "complete.json", checkpoint)
        for name in ("complete.json", "vectors/bge/queries.json"):
            complete["sha256"][f"scenes/dev_{kind}/{name}"] = sha256_file(folder / name)
        all_rows.extend(runner.read(folder / "rankings.json")[runner.CONTROLS[1]])
    write_jsonl(stage / "arms" / f"{runner.CONTROLS[1]}.jsonl", all_rows)
    complete["sha256"][f"arms/{runner.CONTROLS[1]}.jsonl"] = sha256_file(stage / "arms" / f"{runner.CONTROLS[1]}.jsonl")
    write_json(stage / "completion.json", complete)
    write_json(sample.source / "rewrite/protocol.json", {"stage": "rewrite",
        "suite_protocol_sha256": fingerprint(runner.read(sample.source / "protocol.json")),
        "sources": {"main_completion_sha256": sha256_file(stage / "completion.json")}})
    first, second = sample.locked.dataset.queries
    add_history(sample.source, first, sample.settings, ["old one", "old two", "old three", "old four"])
    add_history(sample.source, second, sample.settings, [], success=False)
    monkeypatch.setattr(runner, "SOURCE", sample.source)
    locked = runner.load_source(sample.source, sample.settings)
    return SimpleNamespace(**vars(sample), main_control=all_rows, locked_generic=locked)


def test_settings_come_only_from_project_env(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LLM_BASE_URL=https://fixture.invalid/v1\nLLM_API_KEY=fake-file-key\n"
                                    "LLM_MODEL=file-model\nLLM_TEMPERATURE=0\nLLM_REASONING_EFFORT=none\n"
                                    "API_MAX_RETRIES=8\n", encoding="utf-8")
    monkeypatch.setattr(runner.control_source, "ROOT", tmp_path)
    monkeypatch.setenv("LLM_BASE_URL", "https://wrong.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "wrong-environment-key")
    monkeypatch.setenv("LLM_MODEL", "wrong-model")
    settings = runner.control_source.file_settings()
    assert settings.llm_base_url == "https://fixture.invalid/v1" and settings.llm_api_key == "fake-file-key"
    assert settings.llm_model == "file-model" and settings.max_retries == 8


def test_preflight_is_read_only_and_rejects_changed_config_or_bank(tiny_control):
    sample = tiny_control
    assert len(sample.locked.control) == 2
    with pytest.raises(ValueError, match="gateway/model/generation"):
        runner.control_source.load_control(sample.source, replace(sample.settings, llm_base_url="https://other.invalid/v1"))
    with pytest.raises(ValueError, match="transport/concurrency"):
        runner.control_source.load_control(sample.source, replace(sample.settings, max_retries=99))
    path = next(iter(sample.locked.banks.values()))
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        runner.control_source.load_control(sample.source, sample.settings)


def test_original_prompt_and_query_only_payload():
    query = {"query_id": "secret-id", "content": "Current state", "memories": ["private"], "gold": ["private"]}
    body = runner.payload(query, "configured")
    assert body == runner.suite.rewrite_script.request_payload("configured", runner.GENERIC, "Current state")
    assert body["messages"][0]["content"] == runner.PROMPT
    assert json.loads(body["messages"][1]["content"]) == {"query": "Current state"}
    assert runner.suite.fingerprint_text(runner.PROMPT) == runner.PROMPT_SHA256


def test_first_four_rule_keeps_order_whitespace_and_full_response():
    result = response([" third ", "same", "same", "fourth", "fifth"])
    original = json.loads(json.dumps(result))
    assert runner.decode(result) == {"texts": [" third ", "same", "same", "fourth"], "returned_count": 5, "truncated_to_four": True}
    assert result == original
    assert runner.decode(response())["truncated_to_four"] is False


@pytest.mark.parametrize("returned", [response(["a", "b", "c"]), response(["a", "b", "c", "d", " "]),
                                      response(["a", "b", "c", "d", 3]), response(finish="length"),
                                      {"choices": [{"message": {"content": "{}"}}]},
                                      {"choices": [{"message": {"content": '{"queries":["a","b","c","d"],"queries":[]}'}}]}])
def test_structure_errors_are_rejected(returned):
    with pytest.raises((ValueError, KeyError, TypeError)):
        runner.decode(returned)


def test_historical_four_and_five_reused_with_original_failure_preserved(generic_archive):
    sample = generic_archive
    second = sample.locked.dataset.queries[1]
    original = add_history(sample.source, second, sample.settings, ["one", "two", "three", "four", "five"])
    locked = runner.load_source(sample.source, sample.settings)
    assert len(locked.history.records) == 2
    selected = locked.history.records[second["query_id"]]
    assert selected["texts"] == ["one", "two", "three", "four"] and selected["truncated_to_four"]
    assert selected["error"] is None and selected["historical_error"] == original["error"]
    assert selected["response"] == original["response"]
    assert runner.read(sample.source / "rewrite/requests" / runner.GENERIC / f"{second['query_id']}.json") == original
    sample.output.mkdir()
    settings = replace(sample.settings, cache_path=sample.output / "response_cache.sqlite3")
    runner.seed_history(locked, settings, sample.output)
    first_hashes = {path: sha256_file(path) for path in sample.source.rglob("*") if path.is_file()}
    runner.seed_history(locked, settings, sample.output)
    assert all(sha256_file(path) == digest for path, digest in first_hashes.items())
    copied = runner.read(sample.output / "history/requests" / f"{second['query_id']}.json")
    assert copied == original
    assert len(runner.suite.sqlite_records(settings.cache_path)) == 2


def test_config_and_request_fingerprint_mismatches_stop_before_requests(generic_archive):
    sample = generic_archive
    with pytest.raises(ValueError, match="current_env"):
        runner.load_source(sample.source, replace(sample.settings, llm_model="changed"))
    first = sample.locked.dataset.queries[0]
    path = sample.source / "rewrite/requests" / runner.GENERIC / f"{first['query_id']}.json"
    record = runner.read(path)
    record["request_fingerprint"] = "different-gateway"
    write_json(path, record)
    with pytest.raises(ValueError, match="fingerprint"):
        runner.load_source(sample.source, sample.settings)


def test_scoring_uses_core_positive_output_and_has_no_gold_input(generic_archive):
    locked = generic_archive.locked_generic
    query = locked.dataset.queries[0]
    scene = runner.suite.scene_dataset(locked.dataset, query["query_id"])
    bank = np.load(locked.banks[query["scenario_id"]])
    directory = locked.artifacts[query["scenario_id"]]
    q = np.load(directory / "vectors/bge/queries.npy")[0]
    transition = np.load(directory / "transition.npy")
    rewrites = np.eye(4, dtype=np.float32)
    scored, timing = runner.score_scene(scene, bank, q, rewrites, transition)
    expected = runner.compute_bipolar_diffusion_scores(q, rewrites, bank, transition, scene.memories, top_seeds=5, alpha=0.2, beta=0.3)
    for arm, source_arm in zip(runner.NEW_ARMS, runner.CONTROLS):
        assert scored[arm] == [runner.ranked_row(query, scene.memories, arm, expected[source_arm])]
    scene.gold = []
    assert runner.score_scene(scene, bank, q, rewrites, transition)[0] == scored
    assert timing["shared_score_seconds"] >= 0 and set(timing["methods"]) == set(runner.NEW_ARMS)


class FakeEncoder:
    identity = None
    calls = []
    interrupt_once = True

    def __init__(self, name, base):
        assert name == "bge"

    def encode_groups(self, groups):
        assert list(groups) == [runner.GROUP] and len(groups[runner.GROUP]) == 4
        self.calls.append(groups)
        if len(self.calls) == 2 and self.interrupt_once:
            self.__class__.interrupt_once = False
            raise OSError("mock interrupted encoding")
        return {runner.GROUP: np.eye(4, dtype=np.float32)}, self.identity, {runner.GROUP: 0.125}


def test_resume_shares_responses_vectors_and_scoring_and_rechecks_metrics(generic_archive, monkeypatch):
    sample = generic_archive
    locked = sample.locked_generic
    sample.output.mkdir()
    settings = replace(sample.settings, cache_path=sample.output / "response_cache.sqlite3")
    new_calls = []

    class Client:
        def __init__(self, settings):
            self.events = []

        def _post(self, url, key, body, variant):
            new_calls.append(body)
            result = response(["new one", "new two", "new three", "new four", "tail"])
            self.events.append({"cached": False, "status": "ok", "usage": result["usage"], "seconds": 1.0})
            return result

    monkeypatch.setattr(runner, "APIClient", Client)
    monkeypatch.setattr(runner.suite, "FrozenEncoder", FakeEncoder)
    monkeypatch.setattr(FakeEncoder, "identity", locked.model)
    monkeypatch.setattr(FakeEncoder, "calls", [])
    monkeypatch.setattr(FakeEncoder, "interrupt_once", True)
    hashes = {path: sha256_file(path) for path in sample.source.rglob("*") if path.is_file()}
    with pytest.raises(OSError, match="interrupted encoding"):
        runner.run(locked, settings, sample.output)
    assert len(new_calls) == 1 and len(FakeEncoder.calls) == 2
    comparison = runner.run(locked, settings, sample.output)
    assert len(new_calls) == 1 and len(FakeEncoder.calls) == 3
    assert comparison["verification"]["verified_query_rankings"] == 8
    assert comparison["verification"]["max_ndcg_error"] < 1e-12
    assert list(comparison["groups"]["Overall"]["methods"]) == list(runner.ARMS)
    assert comparison["costs"]["historical_llm"]["reused_responses"] == 1
    assert comparison["costs"]["historical_llm"]["api_attempts"] == 2
    assert comparison["costs"]["historical_llm"]["known_total_tokens"] == 15
    assert comparison["costs"]["new_llm"]["logical_requests"] == 1
    assert comparison["costs"]["new_llm"]["known_total_tokens"] == 15
    assert comparison["costs"]["encoding_seconds"] == 0.25
    assert comparison["costs"]["truncated_to_four"] == 1
    assert all(sha256_file(path) == digest for path, digest in hashes.items())
    for control in runner.CONTROLS:
        assert read_jsonl(sample.output / "arms" / f"{control}.jsonl") == locked.controls[control]
    for arm in runner.ARMS:
        rows = read_jsonl(sample.output / "arms" / f"{arm}.jsonl")
        measured = comparison["groups"]["Overall"]["methods"][arm]
        by_query = {gold["query_id"]: set(gold["conflict_old_memory_ids"]) for gold in locked.dataset.gold}
        gold_hits = sum(len({item["memory_id"] for item in row["ranked_candidates"][:10]} & by_query[row["query_id"]]) for row in rows)
        assert measured["mean_gold_at_10"] == gold_hits / 2


def test_bad_generation_is_preserved_and_never_reissued(tmp_path, monkeypatch):
    settings = runner.suite.Settings(llm_base_url="https://fake.invalid/v1", llm_model="fake", llm_api_key="test")
    query, calls = {"query_id": "q", "content": "new state"}, []

    class Client:
        events = []

        def __init__(self, settings):
            pass

        def _post(self, *args):
            calls.append(args)
            return response(["one", "two", "three"])

    monkeypatch.setattr(runner, "APIClient", Client)
    with pytest.raises(ValueError, match="Request failed"):
        runner.generate_one(query, settings, tmp_path)
    with pytest.raises(ValueError, match="regeneration disabled"):
        runner.generate_one(query, settings, tmp_path)
    assert len(calls) == 1 and runner.read(tmp_path / "requests/q.json")["response"] == response(["one", "two", "three"])


def test_check_is_read_only(generic_archive, tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    root = tmp_path / "project"
    output = root / "runs/experiments/generic-check"
    output.parent.mkdir(parents=True)
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "load_source", lambda source, settings: generic_archive.locked_generic)
    monkeypatch.setattr(runner.control_source, "file_settings", lambda: generic_archive.settings)
    called = []

    def no_run(*args):
        called.append(args)
        pytest.fail("Read-only check or report recovery cannot rerun the experiment")

    monkeypatch.setattr(runner, "run", no_run)
    runner.main(["--check", "--output", str(output)])
    assert not output.exists() and not called


def test_transport_failure_retries_same_request_and_service_json_failure_stops(tmp_path, monkeypatch):
    settings = runner.suite.Settings(llm_base_url="https://fake.invalid/v1", llm_model="fake", llm_api_key="test")
    query, calls = {"query_id": "q", "content": "new state"}, []

    class Client:
        def __init__(self, settings):
            self.events = []

        def _post(self, *args):
            calls.append(args)
            if len(calls) == 1:
                self.events.append({"status": "network_error", "cached": False})
                raise runner.APIError("Mock transport failure")
            return response()

    monkeypatch.setattr(runner, "APIClient", Client)
    with pytest.raises(ValueError, match="Request failed"):
        runner.generate_one(query, settings, tmp_path)
    runner.generate_one(query, settings, tmp_path)
    assert len(calls) == 2 and calls[0] == calls[1]
    record = runner.read(tmp_path / "requests/q.json")
    record.update(response=None, error={"type": "APIError"}, events=[{"status": "invalid_response"}])
    with pytest.raises(ValueError, match="regeneration disabled"):
        runner.valid_record(record, query, settings)


def test_completed_run_recovers_missing_report_without_requests_or_inference(generic_archive, tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    root, sample = tmp_path / "project", generic_archive
    output = root / "runs/experiments/generic-complete"
    output.parent.mkdir(parents=True)
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "load_source", lambda source, settings: sample.locked_generic)
    monkeypatch.setattr(runner.control_source, "file_settings", lambda: sample.settings)
    monkeypatch.setattr(runner.suite, "FrozenEncoder", FakeEncoder)
    monkeypatch.setattr(FakeEncoder, "identity", sample.locked_generic.model)
    monkeypatch.setattr(FakeEncoder, "calls", [])
    monkeypatch.setattr(FakeEncoder, "interrupt_once", False)
    snapshot = {path: sha256_file(path) for path in sample.source.rglob("*") if path.is_file()}

    def sources_unchanged(locked):
        assert all(sha256_file(path) == digest for path, digest in snapshot.items())

    monkeypatch.setattr(runner, "source_unchanged", sources_unchanged)

    class Client:
        events = []

        def __init__(self, settings):
            pass

        def _post(self, *args):
            return response()

    monkeypatch.setattr(runner, "APIClient", Client)
    runner.main(["--output", str(output)])
    assert runner.read(output / "completion.json")["scenes"] == 2
    report = root / "reports/generic_complete.md"
    assert report.read_bytes() == (output / "report.zh.md").read_bytes()
    attempts = (output / "attempts.json").read_bytes()
    report.unlink()

    def forbidden(*args):
        pytest.fail("A completed experiment must not regenerate, encode, score or accumulate time")

    monkeypatch.setattr(runner, "run", forbidden)
    runner.main(["--resume", "--output", str(output)])
    assert report.read_bytes() == (output / "report.zh.md").read_bytes()
    assert (output / "attempts.json").read_bytes() == attempts
    report.write_text("Keep different report", encoding="utf-8")
    with pytest.raises(FileExistsError):
        runner.main(["--resume", "--output", str(output)])

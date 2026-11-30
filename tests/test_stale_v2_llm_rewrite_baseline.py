"""Mocked checks for the STALE v2 rewrite runner; no API or encoder inference."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from memory_retrieval.data import Memory
from memory_retrieval.dataset import Dataset
from memory_retrieval.evaluation import grouped_ranking_metrics
from scripts import run_stale_v2_60scene_llm_rewrite_baseline as runner


def response(content, finish_reason="stop"):
    return {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}


class FakeClient:
    settings = SimpleNamespace(llm_model=runner.MODEL, llm_base_url="https://example.invalid", llm_api_key="mock-key")

    def __init__(self, responses):
        self.responses = responses
        self.events = []
        self.requests = []

    def _post(self, url, api_key, payload, stage):
        self.requests.append((stage, payload))
        self.events.append({"stage": stage, "status": "ok", "cached": False, "attempt": 1,
                            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}})
        return self.responses[stage]


def test_locked_prompts_and_two_fresh_query_only_requests_per_scene(tmp_path):
    expected_hashes = {runner.HYDE: "867680f2163912edf1a67a23e0605a59b142256d87c493ba11e851209f35b9be",
                       runner.GENERIC: "7c920000ce2675b573c0c892e8d359891baca31e0b56c02c0441af42270a2ff1"}
    assert {name: hashlib.sha256(prompt.encode()).hexdigest() for name, prompt in runner.PROMPTS.items()} == expected_hashes
    queries = [{"query_id": f"q{index}", "content": f"New fact {index}", "scenario_id": "private-scene",
                "gold_memory_id": "private-gold", "old_memories": ["private-old"]} for index in range(2)]
    client = FakeClient({runner.HYDE: response('{"rewrite":"  same rewrite  "}'),
                         runner.GENERIC: response('{"queries":["repeat","repeat","third","fourth"]}')})
    texts, times, usage = runner.collect_rewrites(client, queries, tmp_path)
    for variant in runner.PROMPTS:
        payloads = [payload for stage, payload in client.requests if stage == variant]
        assert len(payloads) == len(queries)
        assert {json.loads(payload["messages"][1]["content"])["query"] for payload in payloads} == {q["content"] for q in queries}
        for payload in payloads:
            assert payload["model"] == "deepseek-v4.1-flash" and payload["temperature"] == 0.0
            assert payload["reasoning_effort"] == "none" and payload["response_format"] == {"type": "json_object"}
            assert len(payload["messages"]) == 2 and set(json.loads(payload["messages"][1]["content"])) == {"query"}
            assert payload["messages"][0] == {"role": "system", "content": runner.PROMPTS[variant]}
        assert usage[variant]["known_total_tokens"] == 26 and usage[variant]["api_attempts"] == 2
        assert times[variant] >= 0 and usage[variant]["cache_hits"] == 0
    assert texts == {runner.HYDE: ["  same rewrite  "] * 2, runner.GENERIC: ["repeat", "repeat", "third", "fourth"] * 2}
    assert len(list((tmp_path / "llm_records").glob("*/*.json"))) == 4


@pytest.mark.parametrize(("variant", "raw"), [(runner.HYDE, '{"rewrite":""}'),
                                            (runner.HYDE, '{"rewrite":"valid","extra":true}'),
                                            (runner.HYDE, '{"rewrite":"first","rewrite":"second"}'),
                                            (runner.HYDE, '```json\n{"rewrite":"valid"}\n```'),
                                            (runner.GENERIC, '{"queries":["first","second","third"]}'),
                                            (runner.GENERIC, '{"queries":["first","second","third",4]}'),
                                            (runner.GENERIC, '{"queries":["first","second","third","  "]}')])
def test_invalid_schema_is_not_repaired_or_regenerated(tmp_path, variant, raw):
    client = FakeClient({variant: response(raw)})
    row = runner.request_once(client, {"query_id": "fixture", "content": "Current fact"}, variant, tmp_path)
    assert len(client.requests) == 1
    assert row["error"]["type"] in {"ValueError", "JSONDecodeError"} and "texts" not in row
    assert runner.read_json(tmp_path / "llm_records" / variant / "fixture.json")["response"] == response(raw)


def test_truncated_response_fails_even_when_its_json_parses():
    with pytest.raises(ValueError, match="truncated"):
        runner.response_texts(runner.HYDE, response('{"rewrite":"valid"}', "length"))


def test_incomplete_or_changed_generation_checkpoint_is_rejected(tmp_path):
    queries = [{"query_id": "fixture", "content": "Current fact"}]
    client = FakeClient({runner.HYDE: response('{"rewrite":"one"}'),
                         runner.GENERIC: response('{"queries":["one","two","three","four"]}')})
    with pytest.raises(ValueError, match="completed generation checkpoint"):
        runner.load_completed_generation(queries, tmp_path)
    runner.collect_rewrites(client, queries, tmp_path)
    path = tmp_path / "llm_records" / runner.HYDE / "fixture.json"
    record = runner.read_json(path)
    record["texts"] = ["different"]
    runner.write_json(path, record)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        runner.load_completed_generation(queries, tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="do not exactly cover"):
        runner.load_completed_generation(queries, tmp_path)
    assert len(client.requests) == 2


def test_resume_after_encoding_failure_without_new_requests(tmp_path, monkeypatch, capsys):
    pytest.importorskip("fcntl")
    queries = [{"query_id": kind, "scenario_id": kind, "content": f"New fact {kind}", "source_ref": {"type": kind}}
               for kind in ("T1", "T2")]
    docs = [Memory(f"native-{query['query_id']}", "old fact", "fixture", query["scenario_id"]) for query in queries]
    gold = [{"query_id": query["query_id"], "conflict_old_memory_ids": [doc.memory_id],
             "target_details": {doc.memory_id: {"source": "stale_native", "relation": "conflict"}}}
            for query, doc in zip(queries, docs, strict=True)]
    dataset = Dataset({}, docs, queries, gold)
    source, output = tmp_path / "source", tmp_path / "output"
    client = FakeClient({runner.HYDE: response('{"rewrite":"one"}'),
                         runner.GENERIC: response('{"queries":["one","two","three","four"]}')})
    settings = runner.Settings(llm_model=runner.MODEL, llm_temperature=0.0, llm_reasoning_effort="none",
                               llm_base_url=client.settings.llm_base_url, llm_api_key=client.settings.llm_api_key)
    rows, hashes = {}, {}
    for method in runner.HISTORICAL:
        rows[method] = [runner.ranked_row(query, [doc], method, [1.0]) for query, doc in zip(queries, docs, strict=True)]
        name = f"arms/{method}.jsonl"
        runner.write_jsonl(source / name, rows[method])
        hashes[name] = runner.sha256_file(source / name)
    rankings = {method: {query["query_id"]: [doc.memory_id] for query, doc in zip(queries, docs, strict=True)}
                for method in runner.HISTORICAL}
    historical = {"protocol": {"llm": settings.llm_identity()}, "usage": runner.usage_summary([]),
                  "timing": {"probe_generation_wall_seconds": 0.0,
                             "encoders": {"bge": {"timing_seconds": {"anchored_violation_probes": 0.0}}}},
                  "groups": grouped_ranking_metrics(rankings, queries, gold)}
    unit = np.eye(1, 768, dtype=np.float32)
    cached = {name: np.repeat(unit, len(queries), axis=0) for name in ("memories", "queries")}
    transitions = {query["scenario_id"]: np.zeros((1, 1), dtype=np.float32) for query in queries}
    locked = runner.LockedRun(dataset, historical, hashes, {}, {}, cached, transitions, rows)
    monkeypatch.setattr(runner, "load_locked_run", lambda: locked)
    monkeypatch.setattr(runner, "SOURCE", source)
    monkeypatch.setattr(runner, "OUTPUT", output)
    monkeypatch.setattr(runner.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(runner, "APIClient", lambda settings: client)

    def interrupted(_texts):
        raise OSError("mock encoding interrupted")

    def mock_encode(texts):
        assert texts == {runner.HYDE: ["one"] * 2, runner.GENERIC: ["one", "two", "three", "four"] * 2}
        return {name: np.repeat(unit, len(values), axis=0) for name, values in texts.items()}, {}, dict.fromkeys(texts, 0.0)

    encoder = SimpleNamespace(identity={}, encode_groups=interrupted)
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: encoder)
    with pytest.raises(OSError, match="mock encoding interrupted"):
        runner.main([])
    assert runner.read_json(output / "status.json")["status"] == "failed"
    assert len(client.requests) == 4 and not (output / "comparison.json").exists()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        runner.main([])

    def forbidden(*args, **kwargs):
        pytest.fail("Resume must not initialize the LLM client or read API settings")

    monkeypatch.setattr(runner, "APIClient", forbidden)
    monkeypatch.setattr(runner.Settings, "from_env", forbidden)
    protocol_path = output / "protocol.json"
    protocol = runner.read_json(protocol_path)
    runner.write_json(protocol_path, {**protocol, "prompts": {}})
    with pytest.raises(ValueError, match="Saved run protocol differs"):
        runner.main(["--resume"])
    runner.write_json(protocol_path, protocol)

    encoder.encode_groups = mock_encode
    (output / "arms").mkdir()
    checkpoint = runner.read_json(output / "generation.json")
    runner.main(["--resume"])
    assert runner.read_json(output / "generation.json") == checkpoint
    runner.verify_hashes(output, checkpoint["sha256"])
    runner.verify_hashes(source, hashes)
    assert runner.read_json(output / "status.json")["status"] == "complete"
    comparison = runner.read_json(output / "comparison.json")
    assert comparison["timing"]["resumed_after_generation"] is True
    assert comparison["timing"]["llm_wall_seconds_by_batch"] == checkpoint["wall_seconds"]
    assert comparison["new_api_usage"]["known_total_tokens"] == 52 and len(client.requests) == 4
    assert len(list((output / "arms").glob("*.jsonl"))) == 7
    assert "未新增 API 请求" in (output / "report.zh.md").read_text(encoding="utf-8")
    assert capsys.readouterr().out.startswith("Overall")
    with pytest.raises(ValueError, match="already complete"):
        runner.main(["--resume"])


def test_three_arms_score_the_same_bank_with_saved_graph_and_evaluate(monkeypatch):
    queries = [{"query_id": "q1", "scenario_id": "first", "source_ref": {"type": "T1"}},
               {"query_id": "q2", "scenario_id": "second", "source_ref": {"type": "T2"}}]
    memories = [Memory(mid, "text", "fixture", scene) for mid, scene in (
        ("s_native", "second"), ("s_other", "second"), ("f_native", "first"), ("f_other", "first"), ("f_near", "first"))]
    gold = [{"query_id": query["query_id"], "conflict_old_memory_ids": [mid],
             "target_details": {mid: {"source": "stale_native", "relation": "conflict"}}}
            for query, mid in zip(queries, ("f_native", "s_native"), strict=True)]
    dataset = Dataset({}, memories, queries, gold)
    cached = {"memories": np.array([[0, 1], [1, 0], [1, 0], [0, 1], [.6, .8]], dtype=np.float32),
              "queries": np.array([[0, 1], [1, 0]], dtype=np.float32)}
    transitions = {"first": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32),
                   "second": np.array([[0, 1], [1, 0]], dtype=np.float32)}
    generated = {runner.HYDE: np.array([[0, 1], [1, 0]], dtype=np.float32),
                 runner.GENERIC: np.array([[1, 0], [.8, .6], [1, 0], [1, 0]] + [[0, 1]] * 4, dtype=np.float32)}
    ticks = iter([0, 1, 2, 2, 4, 6, 6, 11, 14] * 2)
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    rows, timings = runner.score_new_arms(dataset, cached, transitions, generated)
    assert timings == {runner.HYDE: {"score_seconds": 2.0, "sort_seconds": 2.0},
                       runner.GENERIC_ONLY: {"score_seconds": 4.0, "sort_seconds": 4.0},
                       runner.GENERIC_BIPOLAR: {"score_seconds": 10.0, "sort_seconds": 6.0}}
    for method, expected in ((runner.HYDE, ["f_other", "f_near", "f_native"]),
                             (runner.GENERIC_ONLY, ["f_native", "f_near", "f_other"]),
                             (runner.GENERIC_BIPOLAR, ["f_near", "f_native", "f_other"])):
        assert [row["query_id"] for row in rows[method]] == ["q1", "q2"]
        assert [candidate["memory_id"] for candidate in rows[method][0]["ranked_candidates"]] == expected
    np.testing.assert_allclose([candidate["score"] for candidate in rows[runner.GENERIC_BIPOLAR][0]["ranked_candidates"]],
                               [.968, .896, .552], atol=1e-7)

    history = {method: rows[runner.HYDE] for method in runner.HISTORICAL}
    old_rankings = {method: {row["query_id"]: [item["memory_id"] for item in row["ranked_candidates"]] for row in method_rows}
                    for method, method_rows in history.items()}
    old_groups = grouped_ranking_metrics(old_rankings, queries, gold)
    groups, per_query, audit = runner.evaluate(dataset, {**history, **rows}, old_groups)
    assert audit["verified_rankings"] == 14 and audit["max_ndcg_error"] < 1e-12
    metrics = groups["T1"]["methods"][runner.GENERIC_BIPOLAR]
    assert metrics["macro_r_precision"] == 0.0 and metrics["map"] == 0.5
    assert metrics["ndcg_at_10"] == per_query[runner.GENERIC_BIPOLAR]["q1"] == 1 / np.log2(3)
    assert groups["Overall"]["methods"][runner.HYDE]["at_k"]["10"]["recall_by_source"]["stale_native"]["hits"] == 2


def test_paired_ci_preserves_strata_and_all_ties_have_p_one():
    queries = [{"query_id": f"q{index}", "source_ref": {"type": "T1" if index % 2 == 0 else "T2"}} for index in range(24)]
    methods = {method for pair in runner.CONTRASTS for method in pair}
    per_query = {method: {query["query_id"]: .5 for query in queries} for method in methods}
    for query in queries:
        if query["source_ref"]["type"] == "T1":
            per_query[runner.ANCHORED_BIPOLAR][query["query_id"]] = .75
    stats = runner.paired_statistics(queries, per_query)
    assert stats == runner.paired_statistics(queries, per_query)
    assert all(len(rows) == 4 for rows in stats.values())
    assert stats["Overall"][0]["wilcoxon_p_two_sided"] == 1 and stats["Overall"][0]["bootstrap_ci95"] == [0, 0]
    assert stats["Overall"][1]["bootstrap_ci95"] == [.125, .125]
    assert stats["Overall"][1]["wins"] == stats["Overall"][1]["ties"] == 12
    assert stats["T1"][1]["bootstrap_ci95"] == [.25, .25] and stats["T2"][1]["bootstrap_ci95"] == [0, 0]

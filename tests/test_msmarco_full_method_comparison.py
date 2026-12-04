"""Offline regressions for the full matched MS MARCO comparison."""

from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest

from memory_retrieval import api
from memory_retrieval.config import Settings
from scripts import run_msmarco_full_method_comparison as runner


@pytest.fixture
def settings():
    return replace(Settings(), llm_base_url="https://gateway.invalid/v1", llm_model="frozen-model", llm_api_key="unused")


@pytest.fixture
def queries():
    return [{"query_id": "query-a", "content": "first"},
            {"query_id": "query-b", "content": "first"},
            {"query_id": "query-c", "content": "second"}]


def response(probes):
    return {"choices": [{"message": {"content": json.dumps({"violation_probes": probes})}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 9, "total_tokens": 20}}


def test_request_identity_and_deduplication(queries, settings):
    jobs, by_query = runner.request_plan(queries, settings)
    assert len(jobs) == 2
    first = by_query["query-a"]
    assert first == by_query["query-b"] != by_query["query-c"]
    _, request = jobs[first]
    assert json.loads(request["body"]["messages"][1]["content"]) == {"query": "first"}
    for changed in (replace(settings, llm_model="different"),
                    replace(settings, llm_base_url="https://other.invalid/v1")):
        alternate, _ = runner.request_plan(queries, changed)
        assert jobs.keys().isdisjoint(alternate)


def test_cached_and_new_requests_resume_without_repeating(tmp_path, monkeypatch, queries, settings):
    jobs, mapping = runner.request_plan(queries, settings)
    probes = ["one", "two", "three", "four"]
    cached = {mapping["query-a"]: {"texts": probes, "query_id": "previous"}}
    sent = []

    def fake_transport(request, *, timeout):
        sent.append(json.loads(request.data)["messages"][1]["content"])
        return BytesIO(json.dumps(response(probes)).encode())

    monkeypatch.setattr(api, "urlopen", fake_transport)
    first, counts = runner.collect_probes(tmp_path, jobs, cached, settings)
    assert [json.loads(item) for item in sent] == [{"query": "second"}]
    assert counts["historical_responses"] == counts["new_responses"] == counts["api_attempts"] == 1
    assert counts["known_total_tokens"] == 20
    second, counts = runner.collect_probes(tmp_path, jobs, cached, settings)
    assert second == first
    assert counts["api_attempts"] == 1
    assert len(sent) == 1


def test_invalid_output_is_retained_and_never_resampled(tmp_path, monkeypatch, queries, settings):
    jobs, _ = runner.request_plan(queries[:1], settings)
    bad = response(["one", "two", "three"])
    sent = []

    def fake_transport(request, *, timeout):
        sent.append(request.full_url)
        return BytesIO(json.dumps(bad).encode())

    monkeypatch.setattr(api, "urlopen", fake_transport)
    with pytest.raises(RuntimeError, match="Probe request failed"):
        runner.collect_probes(tmp_path, jobs, {}, settings)
    saved = runner.read(runner.probe_path(tmp_path, next(iter(jobs))))
    assert saved["response"] == bad
    assert saved["error"]["type"] == "ValueError"
    with pytest.raises(ValueError, match="regeneration is disabled"):
        runner.collect_probes(tmp_path, jobs, {}, settings)
    assert len(sent) == 1


def test_resume_after_sqlite_commit_without_json(tmp_path, monkeypatch, queries, settings):
    jobs, _ = runner.request_plan(queries[:1], settings)
    probes = ["one", "two", "three", "four"]
    monkeypatch.setattr(api, "urlopen", lambda request, timeout: BytesIO(json.dumps(response(probes)).encode()))
    _, request = next(iter(jobs.values()))
    client = api.APIClient(replace(settings, cache_path=tmp_path / "response_cache.sqlite3"))
    client._post(request["url"], settings.llm_api_key, request["body"], runner.suite.ANCHOR)

    def unexpected(*args, **kwargs):
        pytest.fail("Network reused a committed response")

    monkeypatch.setattr(api, "urlopen", unexpected)
    records, counts = runner.collect_probes(tmp_path, jobs, {}, settings)
    assert next(iter(records.values()))["texts"] == probes
    assert counts["sqlite_recovered"] == counts["api_attempts"] == 1
    assert counts["known_total_tokens"] == 20


def test_evaluate_checks_coverage_and_exclusion():
    ids = [f"memory-{position}" for position in range(11)]
    query_id, *ranking = ids
    rows = [{"arm": arm, "query_id": query_id, "ranked": ranking, "scores": [0.0] * len(ranking)}
            for arm in runner.METHODS]
    qrels = {query_id: {ranking[0]: 1, ranking[-1]: 1}}
    metrics, details = runner.evaluate(rows, qrels, ids)
    assert len(details) == 3
    assert all(row["recall5"] == 0.5 and row["recall10"] == 1
               and row["max_pytrec_eval_ndcg_error"] < 1e-12 for row in metrics.values())
    with pytest.raises(ValueError, match="coverage"):
        runner.evaluate(rows[:-1], qrels, ids)
    with pytest.raises(ValueError, match="Invalid ranking"):
        runner.evaluate([{**rows[0], "ranked": ids[:10]}, *rows[1:]], qrels, ids)


def test_candidate_pool_rejects_leaks_and_duplicate_documents():
    runner.validate_pools(np.array([[1, 2, 3], [0, 2, 3]]), [0, 1], 4)
    with pytest.raises(ValueError, match="coverage"):
        runner.validate_pools(np.array([[1, 2, 3], [0, 1, 3]]), [0, 1], 4)
    with pytest.raises(ValueError, match="coverage"):
        runner.validate_pools(np.array([[1, 1, 3], [0, 2, 3]]), [0, 1], 4)

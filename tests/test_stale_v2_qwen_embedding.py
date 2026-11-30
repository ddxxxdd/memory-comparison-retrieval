from contextlib import closing
import io
import json
import sqlite3
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest

pytest.importorskip("pytrec_eval")

from memory_retrieval import api
from memory_retrieval.data import Memory, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.evaluation import grouped_ranking_metrics
from memory_retrieval.experiment import score_original_text
from scripts import run_stale_v2_60scene_qwen_embedding as runner


@pytest.fixture
def fixture_run(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    source, output = tmp_path / "bge", tmp_path / "qwen"
    scene_types = ("T1", "T2")
    memories = [Memory(f"{kind}-{doc}", f" Old statement {kind} {doc}. ", "text", kind)
                for doc in ("a", "b", "c") for kind in scene_types]
    queries = [{"query_id": f"q-{kind}", "scenario_id": kind, "source_ref": {"type": kind},
                "content": f" New statement {kind}. "} for kind in scene_types]
    gold, selection, probes = [], [], []
    for query in queries:
        kind, qid = query["scenario_id"], query["query_id"]
        native = f"{kind}-a"
        details = {native: {"source": "stale_native", "relation": "stale"}}
        if kind == "T1":
            details[f"{kind}-c"] = {"source": "synthetic_review", "relation": "stale"}
        gold.append({"query_id": qid, "conflict_old_memory_ids": list(details), "target_details": details})
        selection.append({"scenario_id": kind, "query_id": qid, "type": kind, "native_memory_id": native})
        probes.append({"query_id": qid, "query_content": query["content"],
                       "violation_probes": [f" Probe {kind} {index}. " for index in range(4)]})

    write_jsonl(source / "inputs" / "queries.jsonl", queries)
    write_jsonl(source / "inputs" / "memories.jsonl", [memory.to_dict() for memory in memories])
    write_jsonl(source / "inputs" / "gold.jsonl", gold)
    write_json(source / "selection.json", {"seed": runner.SEED, "scenarios": selection})
    write_json(source / "exclusions.json", {"records": []})
    write_json(source / "anchored_probes.json", probes)
    protocol = {"dataset_version": "v2", "graph": runner.GRAPH, "prompt_sha256": runner.ANCHORED_PROMPT_SHA256,
                "input_sha256": {f"{name}.jsonl": sha256_file(source / "inputs" / f"{name}.jsonl")
                                 for name in ("memories", "queries", "gold")},
                "selection_sha256": sha256_file(source / "selection.json"),
                "exclusions_sha256": sha256_file(source / "exclusions.json"), "code_sha256": {},
                "model_lock_sha256": sha256_file(runner.ROOT / "memory_retrieval/model_lock.json")}
    write_json(source / "protocol.json", protocol)
    dataset = runner.load_dataset(source / "inputs")
    bm25, _ = score_original_text(dataset, ["bm25"], {}, [], 0.65)
    write_jsonl(source / "arms/bm25.jsonl", bm25["bm25"].values())
    history = {qid: [item["memory_id"] for item in row["ranked_candidates"]] for qid, row in bm25["bm25"].items()}
    groups = grouped_ranking_metrics(dict.fromkeys(("bm25", "dense", runner.FULL), history), queries, gold)
    write_json(source / "comparison.json", {"groups": groups, "protocol": protocol})
    hashes = {path.relative_to(source).as_posix(): sha256_file(path) for path in source.rglob("*") if path.is_file()}
    write_json(source / "completion.json", {"status": "complete", "artifacts_sha256": hashes})

    vectors_by_doc = {"a": [3.0, 4.0], "b": [2.0, 0.0], "c": [0.0, 3.0]}
    embeddings = {doc.content.strip(): vectors_by_doc[doc.memory_id[-1]] for doc in memories}
    embeddings.update({query["content"].strip(): [2.0, 0.0] for query in queries})
    embeddings.update({text: [0.0, 4.0] for row in probes for text in row["violation_probes"]})
    requests, response_overrides = [], {}

    def fake_urlopen(request, timeout):
        assert request.full_url == "https://embedding.invalid/v1/embeddings"
        payload = json.loads(request.data)
        assert set(payload) == {"model", "input", "encoding_format"}
        assert payload["model"] == runner.MODEL and payload["encoding_format"] == "float"
        assert len(payload["input"]) <= 2
        requests.append(payload["input"])
        if len(requests) == 1:
            raise HTTPError(request.full_url, 429, "Limit", {"Retry-After": "0"}, io.BytesIO())
        data = [{"index": index, "embedding": embeddings[text]} for index, text in enumerate(payload["input"])]
        tokens = 3 * len(data)
        response = {"model": runner.MODEL, "data": data[::-1],
                    "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
        response.update(response_overrides.get(tuple(payload["input"]), {}))
        return io.BytesIO(json.dumps(response).encode())

    settings = runner.Settings(embedding_base_url="https://embedding.invalid/v1", embedding_api_key="test",
                               embedding_model=runner.MODEL, embedding_batch_size=2, max_retries=1, rate_limit_backoff=0)
    monkeypatch.setattr(api, "urlopen", fake_urlopen)
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(runner, "configured_dimensions", lambda: None)
    monkeypatch.setattr(runner, "SOURCE", source)
    monkeypatch.setattr(runner, "OUTPUT", output)
    monkeypatch.setattr(runner, "EXPECTED_TYPES", {"T1": 1, "T2": 1})
    monkeypatch.setattr(runner, "EXPECTED_MEMORIES", len(memories))
    monkeypatch.setattr(runner, "EXPECTED_TARGETS", 3)
    return SimpleNamespace(source=source, output=output, requests=requests, hashes=hashes,
                           embeddings=embeddings, response_overrides=response_overrides)


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
def test_resume_reuses_batches_and_produces_all_six_arms(fixture_run, monkeypatch, capsys):
    fixture = fixture_run
    encode_batch = runner.encode_batch
    first_texts = tuple(list(fixture.embeddings)[:2])
    fixture.response_overrides[first_texts] = {"model": "xop3qwen8bembedding"}

    def interrupted(name, offset, *args, **kwargs):
        if (name, offset) != ("memories", 0):
            raise RuntimeError("simulated interruption")
        return encode_batch(name, offset, *args, **kwargs)

    monkeypatch.setattr(runner, "encode_batch", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        runner.main([])
    batch = fixture.output / "batches/memories-000000.npy"
    assert batch.is_file() and len(fixture.requests) == 2
    assert runner.read(fixture.output / "status.json")["status"] == "failed"
    first_digest = sha256_file(batch)
    first_mtime = batch.stat().st_mtime_ns
    with pytest.raises(FileExistsError):
        runner.main([])

    monkeypatch.setattr(runner, "encode_batch", encode_batch)
    runner.main(["--resume"])
    assert len(fixture.requests) == 9 and fixture.requests.count(fixture.requests[0]) == 2
    assert sorted(text for payload in fixture.requests[1:] for text in payload) == sorted(fixture.embeddings)
    assert sha256_file(batch) == first_digest and batch.stat().st_mtime_ns == first_mtime
    assert runner.read(fixture.output / "status.json") == {"status": "complete"}
    with pytest.raises(ValueError, match="already complete"):
        runner.main(["--resume"])

    result = runner.read(fixture.output / "comparison.json")
    assert result["llm_calls"] == 0 and result["verification"]["max_ndcg_error"] < 1e-12
    assert result["verification"]["verified_rankings"] == 12
    assert result["usage"]["known_total_tokens"] == 48
    assert result["api_retry_stats"]["additional_network_attempts"] == 1
    assert result["api_retry_stats"]["http_status_counts"] == {"429": 1}
    assert result["embedding"]["actual_dimensions"] == 2
    assert result["embedding"]["response_models"] == [runner.MODEL, "xop3qwen8bembedding"]
    assert set(result["groups"]) == {"Overall", "T1", "T2"}
    for group in result["groups"].values():
        assert set(group["methods"]) == set(runner.METHODS)
    for contrasts in result["significance"].values():
        assert set(contrasts) == {"dense", "hybrid", "anchored_probes_only"}
    dense = result["groups"]["Overall"]["methods"]["dense"]
    assert dense["macro_r_precision"] == 0.25 and dense["map"] == pytest.approx(13 / 24)
    assert dense["at_k"]["10"]["recall_by_source"]["stale_native"]["hits"] == 2
    assert len(list((fixture.output / "arms").glob("*.jsonl"))) == 6
    assert (fixture.output / "arms/bm25.jsonl").read_bytes() == (fixture.source / "arms/bm25.jsonl").read_bytes()
    lexical, dense, hybrid = [read_jsonl(fixture.output / "arms" / f"{method}.jsonl")
                              for method in ("bm25", "dense", "hybrid")]
    for first, second, fused in zip(lexical, dense, hybrid, strict=True):
        ranks = [{item["memory_id"]: rank for rank, item in enumerate(row["ranked_candidates"], 1)}
                 for row in (first, second)]
        for item in fused["ranked_candidates"]:
            assert item["score"] == sum(1 / (60 + rank[item["memory_id"]]) for rank in ranks)
    probes = np.load(fixture.output / "vectors/violation_probes.npy", allow_pickle=False)
    np.testing.assert_array_equal(probes, np.tile(np.array([0, 1], dtype=np.float32), (8, 1)))
    runner.verify_hashes(fixture.source, fixture.hashes)
    runner.verify_hashes(fixture.output, {name: fixture.hashes[name] for name in runner.INPUTS})
    terminal = capsys.readouterr().out
    assert all(label in terminal for label in ("Overall", "Bootstrap 95% CI", "| Overall | BGE |", "| Overall | Qwen |"))
    assert "## T2" in (fixture.output / "report.zh.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("model", [None, "some-other-embedding"])
def test_unrecognized_response_model_fails_without_saving_vectors(fixture_run, model):
    fixture = fixture_run
    first_texts = tuple(list(fixture.embeddings)[:2])
    fixture.response_overrides[first_texts] = {"model": model}
    with pytest.raises(ValueError, match="memories-000000: Unexpected embedding response model"):
        runner.main([])
    assert runner.read(fixture.output / "status.json")["status"] == "failed"
    assert not (fixture.output / "batches").exists()
    assert not (fixture.output / "comparison.json").exists()


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
@pytest.mark.parametrize(("offset", "indices", "embedding", "error"), [
    (2, (0, 0), [1.0, 2.0], "Embedding indices are missing or duplicated"),
    (4, (0, 1), [1.0, 2.0, 3.0], "Embedding dimension changed between batches"),
])
def test_resume_refetches_only_unfinished_batches_after_invalid_response(fixture_run, offset, indices, embedding, error):
    fixture = fixture_run
    key = f"memories-{offset:06d}"
    bad_texts = tuple(list(fixture.embeddings)[offset:offset + 2])
    fixture.response_overrides[bad_texts] = {"data": [{"index": index, "embedding": embedding} for index in indices]}
    with pytest.raises(ValueError, match=f"{key}: {error}"):
        runner.main([])
    batches = fixture.output / "batches"
    assert not (batches / f"{key}.npy").exists()
    assert not (batches / f"{key}.json").exists()
    failure = runner.read(fixture.output / "api_events" / f"{key}.json")[-1]
    assert failure["status"] == "invalid_output"
    completed = list(batches.glob("*.json"))
    assert batches / "memories-000000.json" in completed
    completed_keys = {runner.read(path)["request_fingerprint"] for path in completed}
    saved_vectors = {path: (sha256_file(path), path.stat().st_mtime_ns) for path in batches.glob("*.npy")}
    with closing(sqlite3.connect(fixture.output / "embedding_cache.sqlite3")) as db:
        keys = {key for (key,) in db.execute("SELECT key FROM responses")}
    assert failure["request_fingerprint"] not in keys
    assert completed_keys <= keys

    del fixture.response_overrides[bad_texts]
    previous_requests = len(fixture.requests)
    runner.main(["--resume"])
    assert fixture.requests[previous_requests:].count(list(bad_texts)) == 1
    for texts in fixture.requests[previous_requests:]:
        assert texts == list(bad_texts) or texts not in fixture.requests[:previous_requests]
    assert all((sha256_file(path), path.stat().st_mtime_ns) == state for path, state in saved_vectors.items())
    assert runner.read(fixture.output / "status.json")["status"] == "complete"


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
def test_resume_rechecks_first_batch_after_unconfirmed_dimension_conflict(fixture_run):
    fixture = fixture_run
    first_texts = tuple(list(fixture.embeddings)[:2])
    second_texts = list(fixture.embeddings)[2:4]
    fixture.response_overrides[first_texts] = {"data": [{"index": index, "embedding": [1.0, 2.0, 3.0]}
                                                       for index in range(2)]}
    with pytest.raises(ValueError, match="Embedding dimension changed between batches"):
        runner.main([])
    assert runner.read(fixture.output / "status.json")["status"] == "failed"
    assert not (fixture.output / "comparison.json").exists()
    assert not (fixture.output / "batches/memories-000000.json").exists()
    assert not (fixture.output / "batches/memories-000000.npy").exists()
    with closing(sqlite3.connect(fixture.output / "embedding_cache.sqlite3")) as db:
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone() == (0,)
    assert fixture.requests == [list(first_texts), list(first_texts), second_texts]

    del fixture.response_overrides[first_texts]
    previous_requests = len(fixture.requests)
    runner.main(["--resume"])
    assert fixture.requests[previous_requests:previous_requests + 2] == [list(first_texts), second_texts]
    assert fixture.requests[previous_requests:].count(list(first_texts)) == 1
    assert runner.read(fixture.output / "status.json")["status"] == "complete"
    result = runner.read(fixture.output / "comparison.json")
    assert result["embedding"]["actual_dimensions"] == 2
    assert result["api_retry_stats"]["status_counts"]["dimension_recheck"] == 1


def test_changed_probe_file_is_rejected_before_any_api_call(fixture_run):
    fixture = fixture_run
    probes = fixture.source / "anchored_probes.json"
    probes.write_bytes(probes.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256 mismatch: .*anchored_probes.json"):
        runner.main([])
    assert not fixture.requests and not fixture.output.exists()


def test_bm25_score_mismatch_is_rejected_even_with_same_order(fixture_run, monkeypatch):
    fixture = fixture_run
    ranked_row = runner.ranked_row

    def drifted_score(query, docs, method, scores):
        row = ranked_row(query, docs, method, scores)
        if method == "bm25":
            row["ranked_candidates"][0]["score"] += 0.01
        return row

    monkeypatch.setattr(runner, "ranked_row", drifted_score)
    with pytest.raises(ValueError, match="BM25 rankings or scores differ"):
        runner.main([])
    assert not (fixture.output / "comparison.json").exists()
    assert runner.read(fixture.output / "status.json")["status"] == "failed"

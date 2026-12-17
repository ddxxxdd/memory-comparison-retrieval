"""Synthetic tests for the four STALE V2 module ablations. No experiment inputs required."""

import json
from pathlib import Path

import numpy as np
import pytest

from memory_retrieval.data import Memory, fingerprint, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset
from scripts import run_stale_v2_400scene_state_contrast_ablation as ablation


full, generic, suite = ablation.full, ablation.generic, ablation.suite


@pytest.mark.parametrize("event, args", [("socket.connect", ()), ("import", ("torch",))])
def test_offline_guard(event, args):
    with pytest.raises(RuntimeError, match="Offline"):
        ablation.offline(event, args)


def test_each_ablation_changes_only_its_component():
    generator = np.random.default_rng(20261215)
    vectors = generator.normal(size=(18, 7))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    bank, query, probes, rewrites = vectors[:9], vectors[9], vectors[10:14], vectors[14:]
    weights = np.diag(np.linspace(0.1, 0.8, 8), 1)
    weights = weights + weights.T
    laplacian = np.diag(weights.sum(axis=1)) - weights
    scores = ablation.score_ablations(query, probes, rewrites, bank, weights)
    assert set(scores) == {ablation.GENERIC, ablation.NO_CENTER, ablation.NO_CONTRAST, ablation.NO_GRAPH}
    for arm, actual in scores.items():
        texts = rewrites if arm == ablation.GENERIC else probes
        mean = 0.0 if arm == ablation.NO_CENTER else bank.mean(axis=0)
        old = ((bank - mean) @ (texts - mean).T).mean(axis=1)
        new = (bank - mean) @ (query - mean)
        initial = old - old.min()
        penalty = np.maximum(0.0, new - old)
        system = np.eye(len(bank))
        if arm != ablation.NO_GRAPH:
            system += 2.5 * laplacian
        if arm != ablation.NO_CONTRAST:
            system += 2.0 * np.diag(penalty)
        np.testing.assert_allclose(system @ actual, initial, atol=1e-12, rtol=0)


def save_generic(root, query, docs, vectors, llm, encoder):
    scene = root / "scenes" / query["scenario_id"]
    request = root / "requests" / f"{query['query_id']}.json"
    body = generic.payload(query, llm["model"])
    texts = [f"{query['scenario_id']} rewrite {index}" for index in range(5)]
    response = {"choices": [{"message": {"content": json.dumps({"queries": texts})}, "finish_reason": "stop"}]}
    write_json(request, {"query_id": query["query_id"], "variant": generic.GENERIC, "request": body,
                         "request_fingerprint": fingerprint({"url": llm["url"], "body": body}),
                         "response": response, "error": None, **generic.decode(response)})
    stem = f"vectors/bge/{generic.GROUP}"
    path = scene / (stem + ".npy")
    path.parent.mkdir(parents=True)
    np.save(path, vectors)
    write_json(scene / (stem + ".json"), {"model": encoder, "group": generic.GROUP,
               "text_sha256": fingerprint(texts[:4]), "sha256": sha256_file(path)})
    write_json(scene / "complete.json", {"query_sha256": fingerprint(query),
               "memory_ids": [doc.memory_id for doc in docs], "request_sha256": sha256_file(request),
               "sha256": suite.hash_files(scene, [stem + ".json", stem + ".npy"])})


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.setattr(ablation, "OUTPUT", tmp_path / "ablation")
    monkeypatch.setattr(ablation, "REPORT", tmp_path / "report.md")
    monkeypatch.setattr(full, "OUTPUT", tmp_path / "full")
    monkeypatch.setattr(full, "SOURCE", tmp_path / "source")
    monkeypatch.setattr(generic, "OUTPUT", tmp_path / "generic")
    monkeypatch.setattr(full, "TYPES", {"T1": 1, "T2": 1})
    monkeypatch.setattr(full, "CORPORA", {"augmented": (32, 4)})
    monkeypatch.setattr(suite, "DIMENSIONS", 12)
    llm = {"model": "mock", "url": "offline"}
    encoder = {"model": "mock-bge"}
    provenance = {"input_sha256": {"augmented": {"queries.jsonl": "test"}}}
    dataset = Dataset({}, [], [], [])
    generator = np.random.default_rng(19)
    scenes, rows = {}, []
    for scene in full.TYPES:
        query = {"query_id": f"query_{scene}", "scenario_id": scene, "source_ref": {"type": scene}, "content": scene}
        docs = [Memory(f"{scene}_{index}", f"text {index}", {"record_type": "history"}, scene)
                for index in range(16)]
        targets = {docs[0].memory_id: {"source": "stale_native"}, docs[1].memory_id: {"source": "synthetic_review"}}
        dataset.queries.append(query)
        dataset.memories.extend(docs)
        dataset.gold.append({"query_id": query["query_id"], "conflict_old_memory_ids": list(targets),
                             "target_details": targets})
        vectors = generator.normal(size=(25, 12)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        scenes[scene] = {"memories": vectors[:16], "queries": vectors[16:17],
                         "anchored_violation_probes": vectors[17:21]}
        weights = full.graph.build_state_contrast_graph(vectors[:16], docs)
        scores = full.graph.compute_state_contrast_scores(vectors[16], vectors[17:21], vectors[:16], weights)
        rows.append(full.ranked_row(query, docs, ablation.FULL, scores))
        save_generic(generic.OUTPUT, query, docs, vectors[21:], llm, encoder)

    def load_scene(stage, hashes, query, docs, gold, identity, model):
        assert stage == full.SOURCE / "main" and identity == llm and model == encoder
        assert all(doc["scenario_id"] == query["scenario_id"] for doc in docs)
        return None, scenes[query["scenario_id"]], None, None

    monkeypatch.setattr(full.cache, "load_scene", load_scene)
    monkeypatch.setattr(full, "load_inputs", lambda: ({"augmented": dataset}, {}, llm, provenance))
    write_jsonl(full.OUTPUT / "augmented/rankings.jsonl", rows)
    groups, _, _, _ = suite.evaluate_rankings(dataset, {ablation.FULL: rows})
    measured = groups["Overall"]["methods"][ablation.FULL]
    write_json(full.OUTPUT / "summary.json", {"corpora": {"augmented": {"metrics": {"Overall": measured}}}})
    write_json(full.OUTPUT / "protocol.json", {"method": ablation.FULL, "parameters": full.method_parameters(),
               "source": provenance, "scenario_ids": list(full.TYPES), "encoder": encoder,
               "scorer_sha256": sha256_file(Path(full.graph.__file__))})
    write_json(generic.OUTPUT / "protocol.json", {"source": {"protocol_sha256": full.SOURCE_HASHES["protocol.json"],
               "completion_sha256": full.SOURCE_HASHES["main/completion.json"], "input_sha256": {"queries.jsonl": "test"}},
               "llm": llm, "encoder": encoder, "prompt": generic.PROMPT, "prompt_sha256": generic.PROMPT_SHA256,
               "format_rule": generic.FORMAT_RULE})
    for root, key, scope in ((full.OUTPUT, "FULL_COMPLETION", {"scope": full.OUTPUT.name, "scenario_count": 2}),
                             (generic.OUTPUT, "GENERIC_COMPLETION", {"scenes": 2})):
        files = [path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()]
        write_json(root / "completion.json", {"status": "complete", **scope, "sha256": suite.hash_files(root, files)})
        monkeypatch.setattr(ablation, key, sha256_file(root / "completion.json"))
    return dataset, rows, llm, encoder


def test_five_aligned_arms_and_reference_reuse(replay, monkeypatch):
    dataset, reference, _, _ = replay
    original = full.graph.compute_state_contrast_scores
    calls = []

    def record_call(query, probes, bank, weights):
        calls.append(probes)
        return original(query, probes, bank, weights)

    monkeypatch.setattr(full.graph, "compute_state_contrast_scores", record_call)
    ablation.main([])
    output = ablation.OUTPUT
    assert len(calls) == len(dataset.queries)
    for query, values in zip(dataset.queries, calls, strict=True):
        path = generic.OUTPUT / "scenes" / query["scenario_id"] / "vectors/bge" / f"{generic.GROUP}.npy"
        np.testing.assert_array_equal(values, np.load(path, allow_pickle=False))
    rows = {arm: read_jsonl(output / "arms" / f"{arm}.jsonl") for arm in ablation.LABELS}
    suite.check_rows(dataset, rows, tuple(ablation.LABELS))
    assert rows[ablation.FULL] == reference
    summary = suite.read(output / "summary.json")
    assert summary["gold_pairs"] == 4 and summary["verification"]["verified_query_rankings"] == 10
    assert set(summary["metrics"]) == set(ablation.LABELS)
    assert all(set(values) == {"R@3", "R@5", "R@10", "NDCG@10"} for values in summary["metrics"].values())
    with pytest.raises(FileExistsError):
        ablation.main([])
    ablation.REPORT.unlink()
    monkeypatch.setattr(full, "load_inputs", lambda: pytest.fail("must not rescore"))
    ablation.main(["--publish-report"])
    assert ablation.REPORT.read_bytes() == (output / "report.zh.md").read_bytes()


@pytest.mark.parametrize("artifact", ["full", "request", "vectors"])
def test_cache_mismatch_never_publishes(replay, artifact):
    paths = {"full": full.OUTPUT / "augmented/rankings.jsonl",
             "request": generic.OUTPUT / "requests/query_T1.json",
             "vectors": generic.OUTPUT / "scenes/T2/vectors/bge" / f"{generic.GROUP}.npy"}
    paths[artifact].write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        ablation.main([])
    assert not ablation.OUTPUT.exists() and not ablation.REPORT.exists()


def test_rewrite_alignment_and_request_identity(replay):
    dataset, _, llm, encoder = replay
    query, docs = dataset.queries[0], dataset.memories[:16]
    hashes = suite.read(generic.OUTPUT / "completion.json")["sha256"]
    with pytest.raises(ValueError, match="bank order"):
        ablation.load_rewrites(query, docs[::-1], hashes, llm, encoder)
    with pytest.raises(ValueError, match="fingerprint"):
        ablation.load_rewrites(query, docs, hashes, {**llm, "url": "different"}, encoder)
    with pytest.raises(ValueError, match="BGE identity"):
        ablation.load_rewrites(query, docs, hashes, llm, {"model": "different"})

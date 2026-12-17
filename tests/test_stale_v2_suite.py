from contextlib import closing
from dataclasses import replace
import io
import json
import shutil
import sqlite3
import socket
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytrec_eval")
pytest.importorskip("fcntl")
pytest.importorskip("faiss")

from memory_retrieval import api, encoders
from memory_retrieval.data import Memory, canonical_json, fingerprint, write_json, write_jsonl
from memory_retrieval.dataset import load_dataset
from scripts import run_stale_v2_suite as runner


@pytest.fixture(autouse=True)
def forbid_real_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", lambda *args: pytest.fail("Real network is forbidden"))


def embed_text(text):
    seed = int(fingerprint(text)[:12], 16)
    vector = np.random.default_rng(seed).normal(size=runner.DIMENSIONS).astype(np.float32)
    return vector / np.linalg.norm(vector)


def model_identity(name):
    spec = runner.MODEL_LOCK[name]
    return {"model": spec["repo"], "revision": spec["revision"], "model_files_sha256": {name: fingerprint(name)},
            "pooling": "CLS" if name == "bge" else "avg", "normalize": "L2", "max_length": spec["max_seq_length"],
            "batch_size": 4, "cpu_threads": 4, "seed": 0, "device": "cpu", "precision": "float32"}


def response_for(query, variant):
    texts = [f"Earlier {index}: {query['content']}" for index in range(4)]
    if variant == runner.ANCHOR:
        value = {"violation_probes": texts}
    elif variant == runner.rewrite_script.HYDE:
        value = {"rewrite": texts[0]}
    else:
        value = {"queries": texts}
    return {"model": runner.rewrite_script.MODEL, "choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps(value)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


class FakeEncoder:
    def __init__(self, name, model_root):
        self.identity = model_identity(name)
        self.name = name

    def encode_groups(self, groups):
        vectors = {key: np.stack([embed_text(text) for text in texts]) for key, texts in groups.items()}
        return vectors, self.identity, dict.fromkeys(groups, 0.01)


def cache_response(path, request, response):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, request TEXT, response TEXT)")
        db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
                   (fingerprint(request), canonical_json(request), canonical_json(response)))


@pytest.fixture
def fixture_factory(tmp_path, monkeypatch):
    created = []
    activate = runner.activate_historical_implementation

    def activate_with_test_encoders(implementation):
        assert implementation.source == "current"
        with monkeypatch.context() as binding:
            binding.setattr(encoders, "FrozenEncoder", runner.FrozenEncoder)
            binding.setattr(encoders, "verify_assets", runner.verify_assets)
            activate(implementation)

    monkeypatch.setattr(runner, "ACTIVE_HISTORICAL_IMPLEMENTATION", None)
    monkeypatch.setattr(runner, "activate_historical_implementation", activate_with_test_encoders)

    def build(count=6, reused=2, *, new_gateway=False, request_model=None, response_model=runner.rewrite_script.MODEL):
        base = tmp_path / f"fixture-{len(created)}"
        data, output = base / "data", base / "suite"
        history = {stage: base / "history" / stage for stage in ("main", "rewrite", "qwen", "sensitivity")}
        queries, memories, gold = [], [], []
        for index in range(count):
            kind = "T1" if index < count // 2 else "T2"
            scene = f"scene-{index:03d}"
            query = {"query_id": f"q-{scene}", "scenario_id": scene, "content": f"New state for {scene}.",
                     "source_ref": {"type": kind}}
            queries.append(query)
            for label in ("a", "b", "c"):
                memories.append(Memory(f"m-{scene}-{label}", f"Old assertion {label} for {scene}.", "text", scene))
            details = {f"m-{scene}-a": {"source": "stale_native", "relation": "stale"}}
            if kind == "T1":
                details[f"m-{scene}-c"] = {"source": "synthetic_review", "relation": "stale"}
            gold.append({"query_id": query["query_id"], "conflict_old_memory_ids": list(details), "target_details": details})
        for name, records in zip(runner.INPUT_NAMES, (queries, [memory.to_dict() for memory in memories], gold)):
            write_jsonl(data / name, records)
        write_json(data / "manifest.json", {"extraction_version": "v2", "history_policy": "rule_only_background"})
        dataset = load_dataset(data)
        historical_queries = list(reversed(queries[:reused // 2] + queries[count // 2:count // 2 + reused // 2]))
        historical_ids = {query["query_id"] for query in historical_queries}
        historical_scenes = {query["scenario_id"] for query in historical_queries}
        for name, records in zip(runner.INPUT_NAMES, (historical_queries,
                [memory.to_dict() for memory in reversed(memories) if memory.scenario_id in historical_scenes],
                [next(row for row in gold if row["query_id"] == query["query_id"]) for query in historical_queries])):
            write_jsonl(history["main"] / "inputs" / name, records)
        previous = load_dataset(history["main"] / "inputs")
        settings = runner.Settings(llm_base_url="https://fixture.invalid/v1", llm_api_key="fake", llm_model=runner.rewrite_script.MODEL,
            llm_temperature=0.0, llm_reasoning_effort="none", embedding_base_url="https://fixture.invalid/v1",
            embedding_api_key="fake", embedding_model=runner.qwen_script.MODEL)
        monkeypatch.setattr(runner, "DATA", data)
        monkeypatch.setattr(runner, "HISTORY", history)
        monkeypatch.setattr(runner, "DEFAULT_OUTPUT", output)
        monkeypatch.setattr(runner, "REPORTS", base / "reports")
        monkeypatch.setattr(runner, "HISTORY_TYPES", {"T1": reused // 2, "T2": reused // 2})
        monkeypatch.setattr(runner, "EXPECTED_COUNTS", {"queries": count, "memories": len(memories),
            "targets": sum(len(row["conflict_old_memory_ids"]) for row in gold), "T1": count // 2, "T2": count // 2})
        monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: settings))
        monkeypatch.setattr(runner.qwen_script, "configured_dimensions", lambda: None)
        monkeypatch.setattr(runner, "verify_assets", lambda root, entries: {next(name for name, spec in runner.MODEL_LOCK.items()
                            if spec["directory"] == entries[0][0]): fingerprint(next(name for name, spec in runner.MODEL_LOCK.items()
                            if spec["directory"] == entries[0][0]))})
        monkeypatch.setattr(runner, "FrozenEncoder", FakeEncoder)
        source_hashes = runner.hash_files(data, runner.INPUT_NAMES)
        package_hashes = runner.hash_files(runner.ROOT / "memory_retrieval", [path.name for path in (runner.ROOT / "memory_retrieval").glob("*.py")])
        protocol = {"dataset_version": "v2", "graph": runner.GRAPH, "prompt_sha256": runner.ANCHORED_PROMPT_SHA256,
                    "probe_workers": runner.WORKERS, "methods": list(runner.MAIN_ARMS), "llm": settings.llm_identity(),
                    "source_inputs_sha256": source_hashes, "code_sha256": package_hashes,
                    "model_lock_sha256": runner.sha256_file(runner.ROOT / "memory_retrieval/model_lock.json")}
        probes, all_vectors = [], {}
        for query in previous.queries:
            response = response_for(query, runner.ANCHOR)
            texts = runner.decode_texts(response, runner.ANCHOR, settings.llm_model)
            probes.append({"query_id": query["query_id"], "query_content": query["content"], "violation_probes": texts})
            request = {"url": settings.llm_identity()["url"], "body": runner.llm_request(query, runner.ANCHOR, settings.llm_model)}
            cache_response(history["main"] / "probe_cache.sqlite3", request, response)
        write_json(history["main"] / "anchored_probes.json", probes)
        native_by_query = {row["query_id"]: next(memory for memory, detail in row["target_details"].items()
                                                if detail["source"] == "stale_native") for row in previous.gold}
        write_json(history["main"] / "selection.json", {"seed": runner.SEED, "scenarios": [
            {"scenario_id": query["scenario_id"], "query_id": query["query_id"], "type": query["source_ref"]["type"],
             "native_memory_id": native_by_query[query["query_id"]]} for query in previous.queries]})
        groups = {"memories": [memory.content for memory in previous.memories], "queries": [query["content"] for query in previous.queries]}
        for name in ("bge", "arguana", "msmarco", "hotpotqa"):
            contents = dict(groups)
            if name == "bge":
                contents["anchored_violation_probes"] = [text for probe in probes for text in probe["violation_probes"]]
            vectors, identity, _ = FakeEncoder(name, None).encode_groups(contents)
            hashes = {}
            for group, value in vectors.items():
                path = history["main"] / "encoders" / name / f"{group}.npy"
                runner.write_array(path, value)
                hashes[group] = runner.sha256_file(path)
                all_vectors[name, group] = value
            write_json(history["main"] / "encoders" / name / "identity.json", {"model": identity, "vector_sha256": hashes})
        main_rows = {arm: [] for arm in runner.MAIN_ARMS}
        rewrite_rows = {arm: [] for arm in runner.REWRITE_ARMS}
        generated = {variant: [] for variant in runner.rewrite_script.PROMPTS}
        generation_hashes = {}
        for index, query in enumerate(previous.queries):
            scene_data = runner.scene_dataset(previous, query["query_id"])
            indices, _ = previous.groups()[query["scenario_id"]]
            scene_vectors = {(name, group): value[indices if group == "memories" else [index]]
                for (name, group), value in all_vectors.items() if group != "anchored_violation_probes"}
            scene_vectors["bge", "anchored_violation_probes"] = all_vectors["bge", "anchored_violation_probes"][4 * index:4 * index + 4]
            transition = runner.build_knn_transition(scene_vectors["bge", "memories"], scene_data.memories, k=5)
            runner.write_array(history["main"] / "graphs" / f"{query['scenario_id']}.npy", transition)
            measured = runner.score_main_scene(scene_data, scene_vectors, transition)
            for arm, records in measured.items():
                main_rows[arm].extend(records)
            new_vectors = {}
            for variant in runner.rewrite_script.PROMPTS:
                response = response_for(query, variant)
                request = runner.llm_request(query, variant, settings.llm_model)
                texts = runner.decode_texts(response, variant, settings.llm_model)
                record = {"query_id": query["query_id"], "variant": variant, "request": request,
                          "response": response, "texts": texts, "error": None}
                path = history["rewrite"] / "llm_records" / variant / f"{query['query_id']}.json"
                write_json(path, record)
                generation_hashes[path.relative_to(history["rewrite"]).as_posix()] = runner.sha256_file(path)
                cache_response(history["rewrite"] / "rewrite_cache.sqlite3", {"url": settings.llm_identity()["url"], "body": request}, response)
                new_vectors[variant] = np.stack([embed_text(text) for text in texts])
                generated[variant].extend(new_vectors[variant])
            measured, _ = runner.rewrite_script.score_new_arms(scene_data, {"memories": scene_vectors["bge", "memories"],
                "queries": scene_vectors["bge", "queries"]}, {query["scenario_id"]: transition}, new_vectors)
            for arm, records in measured.items():
                rewrite_rows[arm].extend(records)
        main_groups, _, _, _ = runner.evaluate_rankings(previous, main_rows)
        for arm, records in main_rows.items():
            write_jsonl(history["main"] / "arms" / f"{arm}.jsonl", records)
        write_json(history["main"] / "protocol.json", protocol)
        write_json(history["main"] / "comparison.json", {"protocol": protocol,
            "groups": {"all" if name == "Overall" else name: row for name, row in main_groups.items()}, "usage": {"known_total_tokens": 30}, "timing": {}})
        source_files = [path.relative_to(history["main"]).as_posix() for path in history["main"].rglob("*") if path.is_file()]
        main_hashes = runner.hash_files(history["main"], source_files)
        write_json(history["main"] / "completion.json", {"status": "complete", "artifacts_sha256": main_hashes})
        main_hashes["completion.json"] = runner.sha256_file(history["main"] / "completion.json")
        rewrite_protocol = {"graph": runner.GRAPH, "llm": settings.llm_identity(), "workers": runner.WORKERS,
            "prompts": runner.rewrite_script.PROMPTS, "prompt_sha256": {variant: runner.fingerprint_text(prompt)
                for variant, prompt in runner.rewrite_script.PROMPTS.items()}, "new_arms": runner.rewrite_script.NEW_ARMS,
            "source_artifact_sha256": main_hashes}
        for arm, records in rewrite_rows.items():
            write_jsonl(history["rewrite"] / "arms" / f"{arm}.jsonl", records)
        for variant, vectors in generated.items():
            runner.write_array(history["rewrite"] / f"{variant}.npy", np.stack(vectors))
        write_json(history["rewrite"] / "protocol.json", rewrite_protocol)
        write_json(history["rewrite"] / "generation.json", {"sha256": generation_hashes})
        write_json(history["rewrite"] / "status.json", {"status": "complete"})
        write_json(history["rewrite"] / "comparison.json", {"protocol": rewrite_protocol, "encoder": model_identity("bge"),
            "new_api_usage": {"known_total_tokens": 60}, "timing": {}})
        qwen_vectors = {}
        for group in ("memories", "queries", "violation_probes"):
            value = all_vectors["bge", "anchored_violation_probes" if group == "violation_probes" else group]
            path = history["qwen"] / "vectors" / f"{group}.npy"
            runner.write_array(path, value)
            qwen_vectors[group] = {"sha256": runner.sha256_file(path)}
        embedding = {**settings.embedding_identity(), "workers": 4, "actual_dimensions": runner.DIMENSIONS,
            "response_models": [runner.qwen_script.MODEL], "requested_dimensions": None, "batch_size": settings.embedding_batch_size,
            "dtype": "float32", "normalization": "L2", "instruction_prefix": None, "vectors": qwen_vectors}
        qwen_protocol = {"graph": runner.GRAPH, "prompt_sha256": runner.ANCHORED_PROMPT_SHA256, "embedding": embedding,
            "source_artifact_sha256": main_hashes}
        write_json(history["qwen"] / "protocol.json", qwen_protocol)
        write_json(history["qwen"] / "comparison.json", {"protocol": qwen_protocol, "llm_calls": 0, "embedding": embedding,
            "usage": {"known_total_tokens": 0}, "timing": {}, "groups": {name: {**group,
                "methods": {arm: group["methods"][arm] for arm in runner.qwen_script.METHODS}} for name, group in main_groups.items()}})
        write_json(history["qwen"] / "status.json", {"status": "complete"})
        for name in runner.INPUT_NAMES:
            destination = history["qwen"] / "inputs" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(history["main"] / "inputs" / name, destination)
        for name in ("anchored_probes.json", "selection.json"):
            shutil.copyfile(history["main"] / name, history["qwen"] / name)
        write_json(history["qwen"] / "exclusions.json", {})
        for arm in runner.qwen_script.METHODS:
            write_jsonl(history["qwen"] / "arms" / f"{arm}.jsonl", main_rows[arm])
        shutil.copytree(history["main"] / "graphs", history["qwen"] / "graphs")
        cache_response(history["qwen"] / "embedding_cache.sqlite3", {"url": settings.embedding_identity()["url"],
            "body": {"model": runner.qwen_script.MODEL, "input": ["fixture"]}},
            {"model": runner.qwen_script.MODEL, "data": [{"index": 0, "embedding": embed_text("fixture").tolist()}]})
        defaults = {name: {"hits": {"10": row["methods"][runner.FULL]["at_k"]["10"]["hits"]},
                          "ndcg_at_10": row["methods"][runner.FULL]["ndcg_at_10"]} for name, row in main_groups.items()}
        write_json(history["sensitivity"] / "summary.json", {"defaults": runner.GRAPH, "prompt_sha256": runner.ANCHORED_PROMPT_SHA256,
            "seed": runner.SEED, "offline": {"llm_calls": 0, "encoder_inferences": 0},
            "verification": {"max_ndcg_error": 0, "identical_default_full_rankings": reused}, "source_sha256": main_hashes,
            "encoder": {key: model_identity("bge")[key] for key in ("model", "revision", "precision", "normalize")},
            "scoring_package_sha256": package_hashes, "default": {"groups": defaults}, "elapsed_seconds": 0.01})
        for stage in ("qwen", "sensitivity"):
            (history[stage] / "report.zh.md").write_text("60-scene fixture supplement", encoding="utf-8")
        calls = []
        historical_settings = settings
        if new_gateway:
            settings = replace(settings, llm_base_url="https://changed.invalid/v1", llm_api_key="new-gateway-fake")
        if request_model is not None:
            settings = replace(settings, llm_model=request_model)
        new_generation = settings.llm_identity() != historical_settings.llm_identity()
        queries_by_text = {query["content"]: query for query in queries}

        def fake_urlopen(request, timeout):
            assert request.full_url == settings.llm_identity()["url"]
            payload = json.loads(request.data)
            assert set(json.loads(payload["messages"][1]["content"])) == {"query"}
            query = queries_by_text[json.loads(payload["messages"][1]["content"])["query"]]
            assert new_generation or query["query_id"] not in historical_ids
            assert request.get_header("Authorization") == f"Bearer {settings.llm_api_key}"
            prompt = payload["messages"][0]["content"]
            variant = runner.ANCHOR if prompt == runner.ANCHORED_FOUR_DIM_PROMPT else next(
                variant for variant, expected in runner.rewrite_script.PROMPTS.items() if expected == prompt)
            assert payload == runner.llm_request(query, variant, settings.llm_model)
            calls.append((variant, query["query_id"]))
            generated_query = {**query, "content": f"New gateway: {query['content']}"} if new_generation else query
            response = response_for(generated_query, variant)
            if response_model is None:
                response.pop("model", None)
            else:
                response["model"] = response_model
            return io.BytesIO(json.dumps(response).encode())

        monkeypatch.setattr(api, "urlopen", fake_urlopen)
        fixture = SimpleNamespace(data=data, output=output, history=history, dataset=dataset, previous=previous,
                                  settings=settings, historical_settings=historical_settings,
                                  calls=calls, historical_ids=historical_ids, base=base)
        created.append(fixture)
        return fixture

    return build


def test_check_is_read_only_and_matches_60_plus_340(fixture_factory, monkeypatch, capsys):
    fixture = fixture_factory(400, 60)
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: pytest.fail("check must not infer"))
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("check must not call API"))
    runner.main(["--stage", "all", "--check", "--output", str(fixture.output)])
    result = json.loads(capsys.readouterr().out)
    assert result["main_rewrite_reused_scenes"] == 60 and result["main_rewrite_pending_scenes"] == 340
    assert result["new_api_calls"] == result["encoder_inferences"] == 0
    assert not fixture.output.exists()


def test_full_400_simulated_suite_has_60_reused_and_340_new_queries_in_each_arm(fixture_factory):
    fixture = fixture_factory(400, 60)
    runner.main(["--stage", "all", "--output", str(fixture.output)])
    assert len(fixture.calls) == len(set(fixture.calls)) == 340 * 3
    for stage, arms in (("main", runner.MAIN_ARMS), ("rewrite", runner.REWRITE_ARMS)):
        for arm in arms:
            rows = runner.read_jsonl(fixture.output / stage / "arms" / f"{arm}.jsonl")
            ids = {row["query_id"] for row in rows}
            assert len(rows) == len(ids) == 400
            assert len(ids.intersection(fixture.historical_ids)) == 60
            assert len(ids - fixture.historical_ids) == 340
    comparison = runner.read(fixture.output / "comparison.json")
    assert comparison["verification"]["verified_query_rankings"] == 4800
    assert comparison["costs"]["incremental_llm_totals"]["logical_requests"] == 1020


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
def test_all_stages_isolated_shared_and_report_can_be_rebuilt(fixture_factory, monkeypatch):
    fixture = fixture_factory()
    protected = {path: runner.sha256_file(path) for directory in (fixture.data, *fixture.history.values())
                 for path in directory.rglob("*") if path.is_file()}
    runner.main(["--stage", "all", "--output", str(fixture.output)])
    assert len(fixture.calls) == 3 * (len(fixture.dataset.queries) - len(fixture.historical_ids))
    assert len(set(fixture.calls)) == len(fixture.calls)
    comparison = runner.read(fixture.output / "comparison.json")
    assert comparison["scope_scenes"] == 6 and comparison["verification"]["verified_query_rankings"] == 72
    assert comparison["verification"]["max_ndcg_error"] < 1e-12
    assert comparison["costs"]["incremental_llm_totals"]["known_total_tokens"] == 15 * len(fixture.calls)
    assert comparison["supplementary"]["qwen"]["scope_scenes"] == 2
    assert all(set(group["methods"]) == set(runner.ALL_ARMS) for group in comparison["groups"].values())
    for stage, arms in (("main", runner.MAIN_ARMS), ("rewrite", runner.REWRITE_ARMS)):
        rows = {arm: runner.read_jsonl(fixture.output / stage / "arms" / f"{arm}.jsonl") for arm in arms}
        runner.check_rows(fixture.dataset, rows, arms)
        for arm in arms:
            historical = runner.read_jsonl(fixture.history[stage] / "arms" / f"{arm}.jsonl")
            assert [row for row in rows[arm] if row["query_id"] in fixture.historical_ids] == sorted(
                historical, key=lambda row: next(index for index, query in enumerate(fixture.dataset.queries) if query["query_id"] == row["query_id"]))
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("report/resume must not call API"))
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: pytest.fail("report/resume must not infer"))
    runner.main(["--stage", "all", "--resume", "--output", str(fixture.output)])
    runner.main(["--stage", "report", "--output", str(fixture.output)])
    assert runner.read(fixture.output / "comparison.json") == comparison
    assert all(runner.sha256_file(path) == digest for path, digest in protected.items())


def test_dependency_missing_and_incompatible_reuse_are_rejected(fixture_factory):
    fixture = fixture_factory()
    with pytest.raises(ValueError, match="Missing completed dependency: --stage main"):
        runner.main(["--stage", "rewrite", "--check", "--output", str(fixture.output)])
    path = fixture.history["rewrite"] / "protocol.json"
    protocol = runner.read(path)
    protocol["prompts"][runner.rewrite_script.HYDE] += " changed"
    write_json(path, protocol)
    with pytest.raises(ValueError, match="Historical rewrite prompt"):
        runner.main(["--stage", "all", "--check", "--output", str(fixture.output)])
    assert not fixture.output.exists() and not fixture.calls


def test_changed_gateway_check_requires_all_new_generation(fixture_factory, monkeypatch, capsys):
    fixture = fixture_factory(400, 60, new_gateway=True)
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: pytest.fail("check must not infer"))
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("check must not request"))
    runner.main(["--stage", "all", "--check", "--output", str(fixture.output)])
    result = json.loads(capsys.readouterr().out)
    assert result["main_rewrite_reused_scenes"] == 0 and result["main_rewrite_pending_scenes"] == 400
    assert result["reuse"]["baseline_reused_scenes"] == 60 and not result["reuse"]["llm_generated_history"]
    assert result["reuse"]["new_generation_scenes"] == 400
    assert result["effective_llm"] == fixture.settings.llm_identity()
    assert not fixture.output.exists() and not fixture.calls


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
@pytest.mark.parametrize(("new_gateway", "request_model"), [(True, None), (False, "user-selected-model")])
def test_changed_gateway_reuses_only_independent_artifacts_and_resumes(fixture_factory, monkeypatch, new_gateway, request_model):
    fixture = fixture_factory(new_gateway=new_gateway, request_model=request_model, response_model="provider-returned-name")
    protected = {path: runner.sha256_file(path) for directory in (fixture.data, *fixture.history.values())
                 for path in directory.rglob("*") if path.is_file()}
    encoded = []
    original_encode = FakeEncoder.encode_groups

    def track_encode(encoder, groups):
        for group, texts in groups.items():
            encoded.append((encoder.name, group, tuple(texts)))
            if group in {"anchored_violation_probes", *runner.rewrite_script.PROMPTS}:
                assert all("New gateway:" in text for text in texts)
            elif group in {"memories", "queries"}:
                assert not any(query["scenario_id"] in text for query in fixture.previous.queries for text in texts)
        return original_encode(encoder, groups)

    monkeypatch.setattr(FakeEncoder, "encode_groups", track_encode)
    finish = runner.complete_scene
    first_historical = next(query for query in fixture.dataset.queries if query["query_id"] in fixture.historical_ids)

    def stop_after_saved(directory, dataset, rows, provenance):
        finish(directory, dataset, rows, provenance)
        if dataset.queries[0]["query_id"] == first_historical["query_id"]:
            raise RuntimeError("gateway-switch checkpoint stop")

    monkeypatch.setattr(runner, "complete_scene", stop_after_saved)
    with pytest.raises(RuntimeError, match="gateway-switch checkpoint"):
        runner.main(["--stage", "main", "--output", str(fixture.output)])
    assert len(fixture.calls) == len(fixture.dataset.queries)
    saved = {path: (runner.sha256_file(path), path.stat().st_mtime_ns)
             for path in runner.scene_path(fixture.output / "main", first_historical).rglob("*") if path.is_file()}
    monkeypatch.setattr(runner, "complete_scene", finish)
    runner.main(["--stage", "all", "--resume", "--output", str(fixture.output)])
    assert len(fixture.calls) == len(set(fixture.calls)) == 3 * len(fixture.dataset.queries)
    assert len(encoded) == len(set(encoded))
    assert all((runner.sha256_file(path), path.stat().st_mtime_ns) == state for path, state in saved.items())
    for stage in ("main", "rewrite"):
        for path in (fixture.output / stage / "requests").rglob("*.json"):
            record = runner.read(path)
            assert record["origin"] == "new" and all("New gateway:" in text for text in record["texts"])
            assert record["request"]["model"] == fixture.settings.llm_model
            assert record["response"]["model"] == "provider-returned-name"
        for request, _ in runner.sqlite_records(fixture.output / stage / "response_cache.sqlite3").values():
            assert request["url"] == fixture.settings.llm_identity()["url"]
    for query in fixture.previous.queries:
        directory = runner.scene_path(fixture.output / "main", query)
        rows = runner.read(directory / "rankings.json")
        for arm in runner.main_script.BASELINES:
            old = runner.read_jsonl(fixture.history["main"] / "arms" / f"{arm}.jsonl")
            assert rows[arm] == [row for row in old if row["query_id"] == query["query_id"]]
        dataset = runner.scene_dataset(fixture.dataset, query["query_id"])
        vectors = {("bge", group): np.load(directory / "vectors/bge" / f"{group}.npy")
                   for group in ("memories", "queries", "anchored_violation_probes")}
        scores = runner.score_anchored_scene(dataset, vectors, np.load(directory / "transition.npy"))
        assert scores == {arm: rows[arm] for arm in runner.main_script.OUR}
        timing = runner.read(directory / "timing.json")
        assert timing["origin"] == "mixed"
        assert all(timing["methods"][arm]["score_seconds"] is None for arm in runner.main_script.BASELINES)
    comparison = runner.read(fixture.output / "comparison.json")
    assert comparison["costs"]["incremental_llm_totals"]["logical_requests"] == 18
    assert not comparison["costs"]["historical"]["main"]["llm_outputs_reused"]
    assert all(comparison["timing"]["new"]["main"]["methods"][arm]["new_scenes"] == 4 for arm in runner.main_script.BASELINES)
    assert all(comparison["timing"]["new"]["main"]["methods"][arm]["new_scenes"] == 6 for arm in runner.main_script.OUR)
    assert all(comparison["timing"]["new"]["rewrite"]["methods"][arm]["new_scenes"] == 6 for arm in runner.REWRITE_ARMS)
    for stage in ("qwen", "sensitivity"):
        supplement = runner.read(fixture.output / stage / "reuse.json")
        assert supplement["origin"] == "historical_supplement"
        assert supplement["source_llm"] == fixture.historical_settings.llm_identity()
    assert all(runner.sha256_file(path) == digest for path, digest in protected.items())
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("complete resume must not request"))
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: pytest.fail("complete resume must not infer"))
    runner.main(["--stage", "all", "--resume", "--output", str(fixture.output)])
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: fixture.historical_settings))
    with pytest.raises(ValueError, match="Saved suite protocol differs"):
        runner.main(["--stage", "all", "--resume", "--output", str(fixture.output)])


@pytest.mark.parametrize("changes", [{"llm_temperature": 0.5},
                                    {"llm_reasoning_effort": "high"}, {"llm_json_mode": False}])
def test_gateway_switch_still_rejects_sampling_changes(fixture_factory, monkeypatch, changes):
    fixture = fixture_factory(new_gateway=True)
    settings = replace(fixture.settings, **changes)
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: settings))
    with pytest.raises(ValueError, match="LLM generation parameters differ"):
        runner.main(["--stage", "all", "--check", "--output", str(fixture.output)])
    assert not fixture.output.exists() and not fixture.calls


@pytest.mark.parametrize("variant", [runner.ANCHOR, *runner.rewrite_script.PROMPTS])
@pytest.mark.parametrize("response_model", ["provider-returned-name", None])
def test_response_name_is_not_a_validation_condition(fixture_factory, monkeypatch, variant, response_model):
    fixture = fixture_factory(new_gateway=True, request_model="user-selected-model", response_model=response_model)
    suite = runner.preflight("main", fixture.output)
    query = fixture.dataset.queries[0]
    folder = fixture.base / "request-test"
    runner.collect_requests(suite, folder, [query], (variant,))
    path = runner.request_path(folder, variant, query["query_id"])
    record = runner.read(path)
    assert record["request"]["model"] == "user-selected-model"
    assert record["response"].get("model") == response_model
    assert runner.validate_request(record, query, variant, suite.settings)
    assert len(record["texts"]) == (1 if variant == runner.rewrite_script.HYDE else 4)
    digest = runner.sha256_file(path)
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("Saved response must be reused"))
    runner.collect_requests(suite, folder, [query], (variant,))
    assert runner.sha256_file(path) == digest and len(fixture.calls) == 1


@pytest.mark.parametrize("variant", [runner.ANCHOR, *runner.rewrite_script.PROMPTS])
@pytest.mark.parametrize("fault", ["json", "count", "empty", "truncated"])
def test_response_validation_still_preserves_and_rejects_bad_output(fixture_factory, monkeypatch, variant, fault):
    fixture = fixture_factory(new_gateway=True, request_model="user-selected-model")
    suite = runner.preflight("main", fixture.output)
    query = fixture.dataset.queries[0]
    response = response_for(query, variant)
    response.pop("model")
    choice = response["choices"][0]
    if fault == "truncated":
        choice["finish_reason"] = "length"
    elif fault == "json":
        choice["message"]["content"] = "{broken"
    else:
        key = "violation_probes" if variant == runner.ANCHOR else "rewrite" if variant == runner.rewrite_script.HYDE else "queries"
        value = (["first", "second"] if fault == "count" else "") if key == "rewrite" else (
            ["first", "second", "third"] if fault == "count" else ["first", "second", "third", " "])
        choice["message"]["content"] = json.dumps({key: value})
    calls = []

    def invalid_response(request, timeout):
        calls.append(json.loads(request.data))
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(api, "urlopen", invalid_response)
    folder = fixture.base / "invalid-output"
    with pytest.raises(ValueError, match="Request failed; response retained"):
        runner.collect_requests(suite, folder, [query], (variant,))
    path = runner.request_path(folder, variant, query["query_id"])
    record = runner.read(path)
    assert record["response"] == response and record["error"] is not None
    assert len(calls) == 1 and len(runner.sqlite_records(folder / "response_cache.sqlite3")) == 1
    digest = runner.sha256_file(path)
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("Invalid output must not be regenerated"))
    with pytest.raises(ValueError, match="Invalid generated response retained"):
        runner.collect_requests(suite, folder, [query], (variant,))
    assert runner.sha256_file(path) == digest


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
def test_interrupted_encoding_resumes_without_regenerating_or_reencoding_complete_groups(fixture_factory, monkeypatch):
    fixture = fixture_factory()
    encoder = runner.encoded_group
    failed = False

    def interrupt(suite, directory, name, group, texts):
        nonlocal failed
        if name == "arguana" and group == "memories" and not failed:
            failed = True
            raise RuntimeError("simulated interrupted inference")
        return encoder(suite, directory, name, group, texts)

    monkeypatch.setattr(runner, "encoded_group", interrupt)
    with pytest.raises(RuntimeError, match="simulated interrupted"):
        runner.main(["--stage", "main", "--output", str(fixture.output)])
    assert len(fixture.calls) == 4
    files = {path: (runner.sha256_file(path), path.stat().st_mtime_ns)
             for path in (fixture.output / "main/scenes").glob("*/vectors/bge/*.npy")}
    assert files
    monkeypatch.setattr(runner, "encoded_group", encoder)
    runner.main(["--stage", "main", "--resume", "--output", str(fixture.output)])
    assert len(fixture.calls) == 4
    assert all((runner.sha256_file(path), path.stat().st_mtime_ns) == state for path, state in files.items())
    rows = runner.read_jsonl(fixture.output / "main/arms/anchored_bipolar_diffusion.jsonl")
    assert len(rows) == len({row["query_id"] for row in rows}) == 6


@pytest.mark.parametrize(("gold_count", "expected_hits", "expected_depth"), [(1, 1, 2), (2, 2, 4), (5, 4, 8), (6, 5, 10)])
def test_recall_depth_is_the_smallest_rank_meeting_per_query_80_percent(gold_count, expected_hits, expected_depth):
    order = [f"m-{index}" for index in range(1, 13)]
    targets = [f"m-{2 * index}" for index in range(1, gold_count + 1)]
    measured = runner.recall_depth_80(order, targets)
    assert measured == {"gold_count": gold_count, "required_hits": expected_hits, "depth": expected_depth}


def test_cross_scene_candidate_is_rejected(fixture_factory):
    fixture = fixture_factory()
    rows = {"dense": runner.read_jsonl(fixture.history["main"] / "arms/dense.jsonl")}
    rows["dense"][0]["ranked_candidates"][0]["memory_id"] = rows["dense"][1]["ranked_candidates"][0]["memory_id"]
    with pytest.raises(ValueError, match="crosses scene boundaries"):
        runner.check_rows(fixture.previous, rows, ("dense",))


def test_metrics_and_80_percent_summaries_match_independent_calculation(fixture_factory):
    fixture = fixture_factory()
    rows = []
    for query in fixture.dataset.queries:
        kind = query["source_ref"]["type"]
        labels = ("c", "b", "a") if kind == "T1" else ("b", "a", "c")
        rows.append({"query_id": query["query_id"], "scenario_id": query["scenario_id"], "method": "dense",
                     "library_size": 3, "ranked_candidates": [{"memory_id": f"m-{query['scenario_id']}-{label}",
                                                               "score": float(3 - index)} for index, label in enumerate(labels)]})
    groups, _, depths, _ = runner.evaluate_rankings(fixture.dataset, {"dense": rows})
    measured = groups["Overall"]["methods"]["dense"]
    assert measured["at_k"]["3"]["micro_recall"] == 1
    assert measured["macro_r_precision"] == 0.25
    assert measured["map"] == pytest.approx(((1 + 2 / 3) / 2 + 1 / 2) / 2)
    expected_ndcg = ((1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3)) + 1 / np.log2(3)) / 2
    assert measured["ndcg_at_10"] == pytest.approx(expected_ndcg)
    assert measured["recall_depth_80"] == {"mean": 2.5, "median": 2.5}
    assert len(depths["dense"]) == 6


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
def test_transport_failure_can_resume_only_failed_query(fixture_factory, monkeypatch):
    from urllib.error import URLError
    fixture = fixture_factory()
    settings = replace(fixture.settings, max_retries=0)
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: settings))
    original = api.urlopen
    attempts = []
    failure_text = next(query["content"] for query in fixture.dataset.queries if query["query_id"] not in fixture.historical_ids)

    def fail_once(request, timeout):
        content = json.loads(json.loads(request.data)["messages"][1]["content"])["query"]
        attempts.append(content)
        if content == failure_text and attempts.count(content) == 1:
            raise URLError("simulated transport failure")
        return original(request, timeout)

    monkeypatch.setattr(api, "urlopen", fail_once)
    with pytest.raises(ValueError, match="Request failed"):
        runner.main(["--stage", "main", "--output", str(fixture.output)])
    runner.main(["--stage", "main", "--resume", "--output", str(fixture.output)])
    assert attempts.count(failure_text) == 2 and len(attempts) == 5
    assert len(fixture.calls) == len(set(fixture.calls)) == 4


def test_saved_successful_request_tampering_is_rejected_on_resume(fixture_factory, monkeypatch):
    fixture = fixture_factory()
    finish = runner.complete_scene
    query = next(query for query in fixture.dataset.queries if query["query_id"] not in fixture.historical_ids)

    def stop_after_completed_scene(directory, dataset, rows, provenance):
        finish(directory, dataset, rows, provenance)
        if dataset.queries[0]["query_id"] == query["query_id"]:
            raise RuntimeError("simulated post-checkpoint stop")

    monkeypatch.setattr(runner, "complete_scene", stop_after_completed_scene)
    with pytest.raises(RuntimeError, match="post-checkpoint"):
        runner.main(["--stage", "main", "--output", str(fixture.output)])
    path = runner.request_path(fixture.output / "main", runner.ANCHOR, query["query_id"])
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Artifacts changed"):
        runner.main(["--stage", "main", "--resume", "--output", str(fixture.output)])


class ControlledClock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.mark.filterwarnings("ignore:Sample size too small for normal approximation")
def test_rewrite_timings_are_checkpointed_aggregated_and_reused(fixture_factory, monkeypatch):
    fixture = fixture_factory()
    clock = ControlledClock()
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=clock.perf_counter))
    source = fixture.history["rewrite"] / "comparison.json"
    previous = runner.read(source)
    previous["timing"] = {"scoring_seconds_by_arm": {runner.rewrite_script.GENERIC_ONLY: {
        "score_seconds": 1000, "sort_seconds": 200}}}
    write_json(source, previous)
    original = runner.rewrite_script.score_new_arms
    scored_new = []

    def timed(dataset, vectors, transitions, generated):
        stamps = iter((0.0, 2.0, 3.0, 3.0, 6.0, 7.0, 7.0, 15.0, 17.0))
        with monkeypatch.context() as scoped:
            scoped.setattr(runner.rewrite_script, "time", SimpleNamespace(perf_counter=lambda: next(stamps)))
            result = original(dataset, vectors, transitions, generated)
        clock.advance(17.0)
        if dataset.queries[0]["query_id"] not in fixture.historical_ids:
            scored_new.append(dataset.queries[0]["query_id"])
        return result

    monkeypatch.setattr(runner.rewrite_script, "score_new_arms", timed)
    runner.main(["--stage", "all", "--output", str(fixture.output)])
    comparison = runner.read(fixture.output / "comparison.json")
    timing = comparison["timing"]["new"]["rewrite"]
    expected = {runner.rewrite_script.HYDE: {"score_seconds": 2.0, "sort_seconds": 1.0},
                runner.rewrite_script.GENERIC_ONLY: {"score_seconds": 3.0, "sort_seconds": 1.0},
                runner.rewrite_script.GENERIC_BIPOLAR: {"score_seconds": 8.0, "sort_seconds": 2.0}}
    for query in fixture.dataset.queries:
        directory = runner.scene_path(fixture.output / "rewrite", query)
        record = runner.read(directory / "timing.json")
        assert "timing.json" in runner.read(directory / "complete.json")["sha256"]
        if query["query_id"] in fixture.historical_ids:
            assert all(row["score_seconds"] is None and row["sort_seconds"] is None for row in record["methods"].values())
        else:
            assert record["methods"] == expected and record["extra_bipolar_score_seconds"] == 5.0
    assert len(scored_new) == len(set(scored_new)) == 4
    for arm, values in expected.items():
        assert timing["methods"][arm] == {"score_seconds": 4 * values["score_seconds"],
                                         "sort_seconds": 4 * values["sort_seconds"], "new_scenes": 4}
    assert timing["extra_bipolar_score_seconds"] == 20.0 and timing["unique_score_seconds"] == 52.0
    assert comparison["timing"]["historical"]["rewrite"] == previous["timing"]
    assert comparison["timing"]["stages"]["rewrite"]["wall_seconds"] == 68.0
    assert "+20.000000 秒" in (fixture.output / "report.zh.md").read_text(encoding="utf-8")
    assert comparison["costs"]["incremental_llm_totals"]["known_total_tokens"] == 180
    saved = {path: (runner.sha256_file(path), path.stat().st_mtime_ns)
             for path in (fixture.output / "rewrite/scenes").glob("*/timing.json")}
    completions = {stage: runner.sha256_file(fixture.output / stage / "completion.json") for stage in runner.STAGES}
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("Resume cannot regenerate"))
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: pytest.fail("Resume cannot encode"))
    runner.main(["--stage", "all", "--resume", "--output", str(fixture.output)])
    assert len(scored_new) == 4
    assert all((runner.sha256_file(path), path.stat().st_mtime_ns) == value for path, value in saved.items())
    assert all(runner.sha256_file(fixture.output / stage / "completion.json") == digest for stage, digest in completions.items())
    assert runner.read(fixture.output / "comparison.json") == comparison


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_stage_attempts_accumulate_without_waiting_or_replay_time(fixture_factory, monkeypatch, error_type):
    fixture = fixture_factory()
    clock = ControlledClock()
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=clock.perf_counter))
    original_replay = runner.check_historical_scores

    def replay(*args, **kwargs):
        result = original_replay(*args, **kwargs)
        clock.advance(200.0)
        return result

    monkeypatch.setattr(runner, "check_historical_scores", replay)
    original_finish = runner.complete_scene
    first_new = next(query for query in fixture.dataset.queries if query["query_id"] not in fixture.historical_ids)

    def stop(directory, dataset, rows, provenance):
        original_finish(directory, dataset, rows, provenance)
        if dataset.queries[0]["query_id"] == first_new["query_id"]:
            clock.advance(10.0)
            raise error_type("controlled interruption")

    monkeypatch.setattr(runner, "complete_scene", stop)
    with pytest.raises(error_type, match="controlled interruption"):
        runner.main(["--stage", "main", "--output", str(fixture.output)])
    folder = fixture.output / "main"
    attempts = runner.read(folder / "attempts.json")
    assert attempts == [{"status": "interrupted" if error_type is KeyboardInterrupt else "failed",
                         "elapsed_seconds": 10.0, "error_type": error_type.__name__}]
    status = runner.read(folder / "status.json")
    assert status["wall_seconds"] == status["last_attempt_seconds"] == 10.0 and status["attempt_count"] == 1
    saved = {path: (runner.sha256_file(path), path.stat().st_mtime_ns)
             for path in folder.glob("scenes/*/vectors/*/*.npy")}
    saved.update({path: (runner.sha256_file(path), path.stat().st_mtime_ns) for path in folder.glob("scenes/*/timing.json")})
    clock.advance(1000.0)
    original_run = runner.run_main

    def resumed(suite, directory):
        clock.advance(7.0)
        return original_run(suite, directory)

    monkeypatch.setattr(runner, "complete_scene", original_finish)
    monkeypatch.setattr(runner, "run_main", resumed)
    runner.main(["--stage", "main", "--resume", "--output", str(fixture.output)])
    complete = runner.read(folder / "completion.json")
    assert complete["wall_seconds"] == 17.0 and complete["last_attempt_seconds"] == 7.0 and complete["attempt_count"] == 2
    assert [row["elapsed_seconds"] for row in runner.read(folder / "attempts.json")] == [10.0, 7.0]
    assert "attempts.json" in complete["sha256"] and len(fixture.calls) == 4
    assert all((runner.sha256_file(path), path.stat().st_mtime_ns) == value for path, value in saved.items())
    digest = runner.sha256_file(folder / "completion.json")
    monkeypatch.setattr(runner, "run_main", lambda *args: pytest.fail("Completed stage must be skipped"))
    monkeypatch.setattr(api, "urlopen", lambda *args, **kwargs: pytest.fail("Completed stage must not request"))
    monkeypatch.setattr(runner, "FrozenEncoder", lambda *args: pytest.fail("Completed stage must not infer"))
    runner.main(["--stage", "main", "--resume", "--output", str(fixture.output)])
    assert runner.sha256_file(folder / "completion.json") == digest


def test_publication_failure_updates_the_same_attempt(fixture_factory, monkeypatch):
    fixture = fixture_factory()
    clock = ControlledClock()
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=clock.perf_counter))
    original_run, original_json = runner.run_main, runner.atomic_json

    def work(suite, folder):
        clock.advance(4.0)
        original_run(suite, folder)

    def fail_publish(path, value):
        if path == fixture.output / "main/completion.json":
            clock.advance(2.0)
            raise OSError("controlled publication failure")
        original_json(path, value)

    monkeypatch.setattr(runner, "run_main", work)
    monkeypatch.setattr(runner, "atomic_json", fail_publish)
    with pytest.raises(OSError, match="publication failure"):
        runner.main(["--stage", "main", "--output", str(fixture.output)])
    attempts = runner.read(fixture.output / "main/attempts.json")
    assert attempts == [{"status": "failed", "elapsed_seconds": 6.0, "error_type": "OSError"}]
    monkeypatch.setattr(runner, "atomic_json", original_json)

    def resumed(suite, folder):
        clock.advance(3.0)
        original_run(suite, folder)

    monkeypatch.setattr(runner, "run_main", resumed)
    runner.main(["--stage", "main", "--resume", "--output", str(fixture.output)])
    complete = runner.read(fixture.output / "main/completion.json")
    assert complete["wall_seconds"] == 9.0 and complete["last_attempt_seconds"] == 3.0 and complete["attempt_count"] == 2
    assert len(fixture.calls) == 4


def test_main_timing_instrumentation_preserves_scores_and_shares_one_call(fixture_factory, monkeypatch):
    fixture = fixture_factory()
    query = fixture.dataset.queries[0]
    dataset = runner.scene_dataset(fixture.dataset, query["query_id"])
    groups = {"memories": [doc.content for doc in dataset.memories], "queries": [query["content"]]}
    vectors = {}
    for name in ("bge", "arguana", "msmarco", "hotpotqa"):
        values, _, _ = FakeEncoder(name, None).encode_groups(groups)
        vectors.update({(name, group): value for group, value in values.items()})
    texts = runner.decode_texts(response_for(query, runner.ANCHOR), runner.ANCHOR, fixture.settings.llm_model)
    vectors["bge", "anchored_violation_probes"] = np.stack([embed_text(text) for text in texts])
    transition = runner.build_knn_transition(vectors["bge", "memories"], dataset.memories, k=5)
    original = runner.score_main_scene(dataset, vectors, transition)
    stamps = iter(float(index) for index in range(26))
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: next(stamps)))
    timing = {}
    measured = runner.score_main_scene(dataset, vectors, transition, timings=timing)
    assert measured == original and set(timing) == set(runner.MAIN_ARMS)
    assert all(row["score_seconds"] == row["sort_seconds"] == 1.0 for row in timing.values())
    assert all(timing[arm]["shared_score_group"] == "anchored_shared" for arm in runner.main_script.OUR)

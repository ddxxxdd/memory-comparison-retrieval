"""Two temporary scene archives for testing the 400-scene generic rewrite comparison."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from memory_retrieval.api import APIClient
from memory_retrieval.bipolar_graph import ANCHORED_FOUR_DIM_PROMPT, compute_bipolar_diffusion_scores
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, canonical_json, fingerprint, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.encoders import FrozenEncoder
from scripts import run_stale_v2_dev_30scene_error_taxonomy as audit
from scripts import run_stale_v2_free_four_probes as control


def ranked_record(query, arm, docs, scores):
    candidates = sorted(zip(scores, docs, strict=True), key=lambda item: (-float(item[0]), item[1]["memory_id"]))
    return [{"query_id": query["query_id"], "scenario_id": query["scenario_id"], "method": arm, "library_size": len(docs),
             "ranked_candidates": [{"memory_id": doc["memory_id"], "score": float(score)} for score, doc in candidates]}]


def fixture_scene(rows, kind):
    scene_id = f"dev_{kind}"
    query = {"query_id": f"q_{kind}", "scenario_id": scene_id, "content": f"Current query {kind}", "source_ref": {"type": kind}}
    ids = [f"{scene_id}_m{index:02}" for index in range(14)]
    native = ids[0 if kind == "T1" else 12]
    target_ids = [ids[index] for index in (0, 5, 11, 12)]
    gold = {"query_id": query["query_id"], "review_status": "model_reviewed", "conflict_old_memory_ids": target_ids,
            "target_details": {memory_id: {"source": "stale_native" if memory_id == native else "synthetic_review"}
                               for memory_id in target_ids}}
    docs = []
    for index, memory_id in enumerate(ids):
        source_ref = {"record_type": "history"}
        if index in (1, 4, 6):
            source_ref = {"record_type": "synthetic", "augmentation_group": "compatible"}
        docs.append({"memory_id": memory_id, "scenario_id": scene_id, "content": f"Old memory {kind} {index}", "source_ref": source_ref})
    rows["queries"].append(query)
    rows["memories"].extend(docs)
    rows["gold"].append(gold)
    return query, docs, gold, native


def fixture_checkpoint(stage, scene_data, llm, hashes):
    query, docs, gold, _ = scene_data
    scene_id, query_id = query["scenario_id"], query["query_id"]
    directory = stage / "scenes" / scene_id
    probes = [f"Current counterfactual probe {index}" for index in range(1, 5)]
    payload = {"model": llm["model"], "temperature": 0.0, "reasoning_effort": "none", "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": ANCHORED_FOUR_DIM_PROMPT},
                            {"role": "user", "content": canonical_json({"query": query["content"]})}]}
    response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"violation_probes": probes})}}]}
    request_path = stage / "requests" / audit.VARIANT / f"{query_id}.json"
    write_json(request_path, {"query_id": query_id, "variant": audit.VARIANT, "origin": "new", "error": None, "texts": probes,
                              "request": payload, "response": response,
                              "request_fingerprint": fingerprint({"url": llm["url"], "body": payload})})
    hashes[request_path.relative_to(stage).as_posix()] = sha256_file(request_path)
    unit = np.eye(4, dtype=np.float32)
    bank = np.asarray([*unit, unit[0], *([[0.8, 0.6, 0, 0]] * 5), *([[0.6, 0.6, np.sqrt(0.28), 0]] * 2),
                       *([[0.5, 0.5, 0.5, 0.5]] * 2)], dtype=np.float32)
    transition = np.zeros((len(docs), len(docs)), dtype=np.float32)
    transition[0, 12] = 1
    transition[5, 1] = 1
    transition[11, [1, 5]] = 0.5
    transition[12, 5] = 1
    identity = {**audit.BGE_IDENTITY, "model_files_sha256": {"fake": "mocked"}}
    score = compute_bipolar_diffusion_scores(unit[3], unit, bank, transition, [Memory.from_dict(doc) for doc in docs])
    for group, values, texts in (("memories", bank, [doc["content"] for doc in docs]), ("queries", unit[3:], [query["content"]]),
                                 ("anchored_violation_probes", unit, probes)):
        path = directory / "vectors" / "bge" / f"{group}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, values)
        write_json(path.with_suffix(".json"), {"sha256": sha256_file(path), "text_sha256": fingerprint(texts),
                                              "group": group, "model": identity})
    np.save(directory / "transition.npy", transition)
    write_json(directory / "rankings.json", {arm: ranked_record(query, arm, docs, score[arm]) for arm in (audit.PROBES, audit.POSITIVE)})
    scene_artifacts = {path.relative_to(directory).as_posix(): sha256_file(path) for path in directory.rglob("*") if path.is_file()}
    write_json(directory / "complete.json", {"query_id": query_id, "query_sha256": fingerprint(query), "gold_sha256": fingerprint(gold),
                                             "memory_ids": [doc["memory_id"] for doc in docs], "sha256": scene_artifacts,
                                             "request_sha256": {request_path.relative_to(stage).as_posix(): sha256_file(request_path)}})
    hashes.update({path.relative_to(stage).as_posix(): sha256_file(path) for path in directory.rglob("*") if path.is_file()})


@pytest.fixture
def archive(tmp_path, monkeypatch):
    source = tmp_path / "source"
    stage = source / "main"
    selection = tmp_path / "selection.json"
    output = tmp_path / "output"
    report = tmp_path / "report.md"
    rows = {name: [] for name in ("queries", "memories", "gold")}
    scenes = [fixture_scene(rows, kind) for kind in ("T1", "T2")]
    write_json(selection, {"selection": {"scenes": [{"query": query, "native_id": native, "violation_probes": ["legacy probe"]}
                                                    for query, _, _, native in scenes]}})
    rows["queries"].append({"query_id": "holdout_query", "scenario_id": "holdout", "source_ref": {"type": "T1"},
                            "content": 'holdout text with "scenario_id":"dev_T1" embedded'})
    rows["memories"].append({"memory_id": "holdout_memory", "scenario_id": "holdout", "source_ref": {}, "content": "holdout text"})
    rows["gold"].append({"query_id": "holdout_query", "review_status": "unknown"})
    input_hashes = {}
    for name, records in rows.items():
        path = source / "inputs" / f"{name}.jsonl"
        write_jsonl(path, records)
        input_hashes[path.name] = sha256_file(path)
    llm = {"model": "mocked", "url": "https://fixture.invalid/v1/chat/completions", "temperature": 0.0, "reasoning_effort": "none"}
    protocol = {"graph": audit.GRAPH, "prompt_sha256": {audit.VARIANT: audit.PROMPT_SHA256}, "llm": llm,
                "input_sha256": input_hashes, "reuse": {"llm_generated_history": False}}
    write_json(source / "protocol.json", protocol)
    write_json(stage / "protocol.json", {"stage": "main", "suite_protocol_sha256": fingerprint(protocol)})
    hashes = {"protocol.json": sha256_file(stage / "protocol.json")}
    for scene in scenes:
        fixture_checkpoint(stage, scene, llm, hashes)
    write_json(stage / "scenes/holdout/complete.json", {"unexpected": "must not open"})
    write_json(stage / "completion.json", {"stage": "main", "status": "complete", "sha256": hashes})

    def forbidden(*args, **kwargs):
        pytest.fail("The offline diagnostic must not call an API or encoder")

    hooks = []
    monkeypatch.setattr(audit.sys, "addaudithook", hooks.append)
    monkeypatch.setattr(APIClient, "_post", forbidden)
    monkeypatch.setattr(FrozenEncoder, "__init__", forbidden)
    monkeypatch.setattr(FrozenEncoder, "encode_groups", forbidden)
    for key, value in {"SOURCE": source, "DEV_SELECTION": selection, "DEV_SELECTION_SHA256": sha256_file(selection),
                       "OUTPUT": output, "REPORT": report, "DIMENSIONS": 4,
                       "EXPECTED_TYPES": {"T1": 1, "T2": 1}, "EXPECTED_MEMORIES": 28, "EXPECTED_TARGETS": 8}.items():
        monkeypatch.setattr(audit, key, value)
    return SimpleNamespace(source=source, selection=selection, output=output, report=report, hooks=hooks)


@pytest.fixture
def tiny_control(archive, monkeypatch):
    source, stage = archive.source, archive.source / "main"
    protocol = control.read(source / "protocol.json")
    settings = Settings(llm_base_url="https://fixture.invalid/v1", llm_model="mocked", llm_api_key="fake-key",
                        llm_temperature=0.0, llm_json_mode=True, llm_reasoning_effort="none")
    protocol["llm"] = settings.llm_identity()
    protocol["transport"] = {key: getattr(settings, key) for key in ("timeout", "max_retries", "rate_limit_backoff")}
    protocol["probe_workers"] = control.suite.WORKERS
    counts = {"T1": 1, "T2": 1, "queries": 2, "memories": 28, "targets": 8}
    protocol["dataset_counts"] = counts
    protocol["package_sha256"] = {path.name: sha256_file(path) for path in (control.ROOT / "memory_retrieval").glob("*.py")}
    write_json(source / "protocol.json", protocol)
    write_json(stage / "protocol.json", {"stage": "main", "suite_protocol_sha256": fingerprint(protocol)})
    complete = control.read(stage / "completion.json")
    complete["sha256"]["protocol.json"] = sha256_file(stage / "protocol.json")
    all_rows = []
    real_inputs = {name: read_jsonl(source / "inputs" / f"{name}.jsonl") for name in ("queries", "memories", "gold")}
    for gold in real_inputs["gold"]:
        for detail in gold.get("target_details", {}).values():
            detail["relation"] = "conflict"
    for name, rows in real_inputs.items():
        write_jsonl(source / "inputs" / f"{name}.jsonl", [row for row in rows if row.get("query_id") != "holdout_query" and row.get("scenario_id") != "holdout"])
        protocol["input_sha256"][name + ".jsonl"] = sha256_file(source / "inputs" / f"{name}.jsonl")
    spec = control.suite.MODEL_LOCK["bge"]
    identity = {"model": spec["repo"], "revision": spec["revision"], "model_files_sha256": {"fixture": "offline"},
                "pooling": "CLS", "normalize": "L2", "max_length": spec["max_seq_length"], "batch_size": 4,
                "cpu_threads": 4, "seed": 0, "device": "cpu", "precision": "float32"}
    for kind in ("T1", "T2"):
        directory = stage / "scenes" / f"dev_{kind}"
        checkpoint = control.read(directory / "complete.json")
        checkpoint["gold_sha256"] = fingerprint(next(gold for gold in real_inputs["gold"] if gold["query_id"] == f"q_{kind}"))
        meta_path = directory / "vectors/bge/memories.json"
        meta = control.read(meta_path)
        meta["model"] = identity
        write_json(meta_path, meta)
        checkpoint["sha256"]["vectors/bge/memories.json"] = sha256_file(meta_path)
        write_json(directory / "complete.json", checkpoint)
        for name in ("complete.json", "vectors/bge/memories.json"):
            complete["sha256"][f"scenes/dev_{kind}/{name}"] = sha256_file(directory / name)
        all_rows.extend(control.read(directory / "rankings.json")[control.CONTROL])
    write_jsonl(stage / "arms" / f"{control.CONTROL}.jsonl", all_rows)
    complete["sha256"][f"arms/{control.CONTROL}.jsonl"] = sha256_file(stage / "arms" / f"{control.CONTROL}.jsonl")
    write_json(source / "protocol.json", protocol)
    write_json(stage / "protocol.json", {"stage": "main", "suite_protocol_sha256": fingerprint(protocol)})
    complete["sha256"]["protocol.json"] = sha256_file(stage / "protocol.json")
    write_json(stage / "completion.json", complete)
    # Determine the fixture-only reference count; production remains frozen at 1500.
    dataset = control.load_dataset(source / "inputs")
    ranks = {row["query_id"]: [item["memory_id"] for item in row["ranked_candidates"]] for row in all_rows}
    hits = control.ranking_metrics(ranks, dataset.gold, (10,))["at_k"]["10"]["hits"]
    monkeypatch.setattr(control, "EXPECTED_COUNTS", counts)
    monkeypatch.setattr(control, "EXPECTED_CONTROL_HITS", hits)
    monkeypatch.setattr(control.suite, "DIMENSIONS", 4)
    monkeypatch.setattr(control, "SOURCE", source)
    monkeypatch.setattr(control, "file_settings", lambda: settings)
    locked = control.load_control(source, settings)
    return SimpleNamespace(locked=locked, settings=settings, source=source, output=archive.output, all_rows=all_rows)

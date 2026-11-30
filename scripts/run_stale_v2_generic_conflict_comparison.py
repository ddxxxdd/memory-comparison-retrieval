"""Resume generic conflict rewrites and compare probe-only/positive diffusion on STALE v2."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np

from memory_retrieval.api import APIClient, APIError, usage_summary
from memory_retrieval.bipolar_graph import compute_bipolar_diffusion_scores
from memory_retrieval.data import canonical_json, fingerprint, read_jsonl, sha256_file, write_jsonl
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_free_four_probes as control_source
from scripts import run_stale_v2_suite as suite
from scripts.run_stale_v2_dev_30scene_error_taxonomy import publish_once


SOURCE = control_source.SOURCE
OUTPUT = ROOT / "runs/experiments/stale-v2-400scene-generic-conflict-comparison"
GENERIC = suite.rewrite_script.GENERIC
ONLY = suite.rewrite_script.GENERIC_ONLY
POSITIVE = "llm_generic_4rewrite_pos_diffusion"
CONTROLS = ("anchored_probes_only", "anchored_pos_diffusion")
NEW_ARMS = (ONLY, POSITIVE)
ARMS = CONTROLS + NEW_ARMS
PROMPT = suite.rewrite_script.GENERIC_4REWRITE_PROMPT
PROMPT_SHA256 = "7c920000ce2675b573c0c892e8d359891baca31e0b56c02c0441af42270a2ff1"
FORMAT_RULE = "exact queries key; all items nonempty strings; count >= 4; first four in original order"
GROUP = "generic_conflict_rewrites"
require, read, atomic_json = suite.require, suite.read, suite.atomic_json


def payload(query, model):
    return suite.rewrite_script.request_payload(model, GENERIC, query["content"])


def decode(response):
    choice = response["choices"][0]
    require(choice.get("finish_reason") != "length", "Truncated response")
    value = json.loads(choice["message"]["content"], object_pairs_hook=suite.rewrite_script.unique_json_keys)
    require(isinstance(value, dict) and set(value) == {"queries"}, "Expected only the queries key")
    texts = value["queries"]
    require(isinstance(texts, list) and len(texts) >= 4
            and all(isinstance(text, str) and text.strip() for text in texts), "Expected at least four nonempty strings")
    return {"texts": texts[:4], "returned_count": len(texts), "truncated_to_four": len(texts) > 4}


def check_request(record, query, settings):
    body = payload(query, settings.llm_model)
    key = fingerprint({"url": settings.llm_identity()["url"], "body": body})
    require(record["query_id"] == query["query_id"] and record["variant"] == GENERIC
            and record["request"] == body and record["request_fingerprint"] == key, "Request fingerprint or query differs")


def valid_record(record, query, settings):
    check_request(record, query, settings)
    if record["response"] is None:
        require(record["error"] is not None, "Request has neither a response nor a failure record")
        require(not any(event["status"] == "invalid_response" for event in record["events"]),
                "Invalid service response retained; regeneration disabled")
        return False
    require(record["error"] is None, f"Invalid model output retained; regeneration disabled: {query['query_id']}")
    require(all(record[key] == value for key, value in decode(record["response"]).items()), "Saved first-four processing differs")
    return True


def load_history(source, locked, settings):
    folder = source / "rewrite"
    stage_protocol = read(folder / "protocol.json")
    main_protocol = read(source / "protocol.json")
    require(stage_protocol["stage"] == "rewrite" and stage_protocol["suite_protocol_sha256"] == fingerprint(main_protocol)
            and stage_protocol["sources"]["main_completion_sha256"] == locked.provenance["completion_sha256"],
            "Historical rewrite stage belongs to a different source protocol")
    cache_path = folder / "response_cache.sqlite3"
    cached = suite.sqlite_records(cache_path)
    query_map = {query["query_id"]: query for query in locked.dataset.queries}
    raw_records, source_hashes = {}, {"rewrite/protocol.json": sha256_file(folder / "protocol.json"),
                                    "rewrite/response_cache.sqlite3": sha256_file(cache_path)}
    for path in sorted((folder / "requests" / GENERIC).glob("*.json")):
        require(not path.is_symlink(), "Symlinked historical request")
        record = read(path)
        qid = record["query_id"]
        require(qid in query_map and path.stem == qid and qid not in raw_records, "Unexpected historical query ID")
        check_request(record, query_map[qid], settings)
        raw_records[qid] = record
        source_hashes[path.relative_to(source).as_posix()] = sha256_file(path)
    reusable = {}
    for qid, query in query_map.items():
        body = payload(query, settings.llm_model)
        request = {"url": settings.llm_identity()["url"], "body": body}
        key = fingerprint(request)
        cached_row = cached.get(key)
        old = raw_records.get(qid)
        if old is not None and old["response"] is not None:
            require(cached_row is not None and cached_row == (request, old["response"]), "Historical response/cache mismatch")
        if cached_row is None:
            continue
        require(cached_row[0] == request, "Historical cached payload differs")
        response = cached_row[1]
        try:
            processed = decode(response)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError(f"Historical response is invalid under the uniform first-four rule: {qid}") from error
        reusable[qid] = {"query_id": qid, "variant": GENERIC, "request": body, "request_fingerprint": key,
                         "response": response, **processed, "error": None, "events": [], "seconds": 0.0,
                         "origin": "historical", "historical_error": old["error"] if old else None,
                         "source_record": f"rewrite/requests/{GENERIC}/{qid}.json" if old else None}
    return SimpleNamespace(records=reusable, raw_records=raw_records, hashes=source_hashes)


def load_source(source, settings):
    expected_llm = read(source / "protocol.json")["llm"]
    actual_llm = settings.llm_identity()
    if expected_llm != actual_llm:
        differences = {key: {"source": expected_llm.get(key), "current_env": actual_llm.get(key)}
                       for key in expected_llm.keys() | actual_llm.keys() if expected_llm.get(key) != actual_llm.get(key)}
        raise ValueError("LLM configuration differs from source: " + canonical_json(differences))
    require(fingerprint(PROMPT) == fingerprint(suite.rewrite_script.PROMPTS[GENERIC])
            and suite.fingerprint_text(PROMPT) == PROMPT_SHA256, "Generic rewrite prompt changed")
    locked = control_source.load_control(source, settings)
    stage = source / "main"
    completion = read(stage / "completion.json")
    stage_hashes = completion["sha256"]
    other_arm = f"arms/{CONTROLS[1]}.jsonl"
    suite.hash_files(stage, (other_arm,), stage_hashes)
    controls = {CONTROLS[0]: locked.control, CONTROLS[1]: read_jsonl(stage / other_arm)}
    suite.check_rows(locked.dataset, controls, CONTROLS)
    artifacts, files = {}, {other_arm: stage_hashes[other_arm]}
    for scene_id, (_, query_indices) in locked.dataset.groups().items():
        query_index, = query_indices
        query = locked.dataset.queries[query_index]
        directory = stage / "scenes" / scene_id
        checkpoint = read(directory / "complete.json")
        names = ("vectors/bge/memories.json", "vectors/bge/memories.npy", "vectors/bge/queries.json", "vectors/bge/queries.npy", "transition.npy")
        for name in names:
            relative = f"scenes/{scene_id}/{name}"
            require(stage_hashes[relative] == checkpoint["sha256"][name], "Scene/stage source hashes differ")
            files[relative] = stage_hashes[relative]
        suite.hash_files(directory, names, checkpoint["sha256"])
        metadata = read(directory / "vectors/bge/queries.json")
        require(metadata["group"] == "queries" and metadata["model"] == locked.model
                and metadata["text_sha256"] == fingerprint([query["content"].strip()])
                and metadata["sha256"] == checkpoint["sha256"]["vectors/bge/queries.npy"], "Query-vector alignment differs")
        suite.unit_vectors(directory / "vectors/bge/queries.npy", (1, suite.DIMENSIONS))
        size = len(checkpoint["memory_ids"])
        transition = suite.array_file(directory / "transition.npy", (size, size))
        require((transition >= 0).all() and not np.any(np.diag(transition))
                and np.all(np.count_nonzero(transition, axis=1) <= suite.GRAPH["k"])
                and np.allclose(transition.sum(axis=1), transition.any(axis=1), rtol=0, atol=1e-6), "Invalid source graph")
        artifacts[scene_id] = directory
    locked.controls, locked.artifacts = controls, artifacts
    locked.provenance = {**locked.provenance, "additional_main_sha256": files}
    locked.history = load_history(source, locked, settings)
    locked.provenance["historical_rewrite_sha256"] = locked.history.hashes
    return locked


def seed_history(locked, settings, output):
    for qid, original in locked.history.raw_records.items():
        relative = f"rewrite/requests/{GENERIC}/{qid}.json"
        destination = output / "history" / "requests" / f"{qid}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        publish_once(destination, (SOURCE / relative).read_bytes())
    settings.cache_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(settings.cache_path, timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, request TEXT, response TEXT)")
        for qid, record in locked.history.records.items():
            request = {"url": settings.llm_identity()["url"], "body": record["request"]}
            key = record["request_fingerprint"]
            row = db.execute("SELECT request,response FROM responses WHERE key=?", (key,)).fetchone()
            require(row is None or (json.loads(row[0]), json.loads(row[1])) == (request, record["response"]), "Local cache conflicts with history")
            db.execute("INSERT OR IGNORE INTO responses VALUES (?, ?, ?)", (key, canonical_json(request), canonical_json(record["response"])))
            path = output / "requests" / f"{qid}.json"
            if path.exists():
                require(read(path) == record, "Historical processed record differs on resume")
            else:
                atomic_json(path, record)


def generate_one(query, settings, output):
    path = output / "requests" / f"{query['query_id']}.json"
    previous = read(path) if path.exists() else None
    if previous is not None and valid_record(previous, query, settings):
        return
    client = APIClient(settings)
    body = payload(query, settings.llm_model)
    request = {"url": settings.llm_identity()["url"], "body": body}
    record = {"query_id": query["query_id"], "variant": GENERIC, "request": body,
              "request_fingerprint": fingerprint(request), "response": None, "error": None, "origin": "new"}
    started = time.perf_counter()
    try:
        record["response"] = client._post(request["url"], settings.llm_api_key, body, GENERIC)
        record.update(decode(record["response"]))
    except (APIError, ValueError, KeyError, IndexError, TypeError) as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
    except KeyboardInterrupt:
        record["error"] = {"type": "KeyboardInterrupt", "message": "Request interrupted"}
        raise
    finally:
        record["events"] = (previous["events"] if previous else []) + client.events
        record["seconds"] = (previous["seconds"] if previous else 0.0) + time.perf_counter() - started
        atomic_json(path, record)
    require(record["error"] is None, f"Request failed; original response retained: {query['query_id']}")


def collect(locked, settings, output):
    pending = []
    for query in locked.dataset.queries:
        path = output / "requests" / f"{query['query_id']}.json"
        if not path.exists() or not valid_record(read(path), query, settings):
            pending.append(query)
    if not pending:
        return
    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=locked.workers) as pool:
            list(pool.map(lambda query: generate_one(query, settings, output), pending))
    finally:
        path = output / "generation_timing.json"
        attempts = read(path) if path.exists() else []
        attempts.append({"wall_seconds": time.perf_counter() - started, "pending_requests": len(pending)})
        atomic_json(path, attempts)


def score_scene(scene, bank, query_vector, rewrites, transition):
    started = time.perf_counter()
    scores = compute_bipolar_diffusion_scores(query_vector, rewrites, bank, transition, scene.memories, **{
        key: suite.GRAPH[key] for key in ("top_seeds", "alpha", "beta")})
    score_seconds = time.perf_counter() - started
    rows, timings = {}, {}
    for method, source_method in zip(NEW_ARMS, CONTROLS, strict=True):
        started = time.perf_counter()
        rows[method] = [ranked_row(scene.queries[0], scene.memories, method, scores[source_method])]
        timings[method] = {"sort_seconds": time.perf_counter() - started}
    return rows, {"shared_score_seconds": score_seconds, "methods": timings}


def evaluate(dataset, rows):
    require(tuple(rows) == ARMS, "Expected exactly the four comparison arms")
    groups, per_query, _, verification = suite.evaluate_rankings(dataset, rows)
    by_memory = {doc.memory_id: doc for doc in dataset.memories}
    gold = {record["query_id"]: set(record["conflict_old_memory_ids"]) for record in dataset.gold}
    types = {query["query_id"]: query["source_ref"]["type"] for query in dataset.queries}
    for group, summary in groups.items():
        for method, rankings in rows.items():
            occupied = 0
            for row in rankings:
                if group not in ("Overall", types[row["query_id"]]):
                    continue
                for candidate in row["ranked_candidates"][:10]:
                    mid = candidate["memory_id"]
                    ref = by_memory[mid].source_ref
                    occupied += int(mid not in gold[row["query_id"]] and isinstance(ref, dict)
                                    and ref.get("record_type") == "synthetic" and ref.get("augmentation_group") == "compatible")
            metrics = summary["methods"][method]
            metrics["mean_gold_at_10"] = metrics["at_k"]["10"]["hits"] / summary["queries"]
            metrics["labeled_compatible_at_10"] = occupied
            metrics["mean_labeled_compatible_at_10"] = occupied / summary["queries"]
    return {"groups": groups, "per_query_ndcg_at_10": per_query, "verification": verification}


def cost_summary(locked, output, timings):
    requests = [read(output / "requests" / f"{query['query_id']}.json") for query in locked.dataset.queries]
    new = [record for record in requests if record["origin"] == "new"]
    historical_events = [event for record in locked.history.raw_records.values() for event in record["events"]]
    new_events = [event for record in new for event in record["events"]]
    encoding_seconds = sum(read(output / "scenes" / query["scenario_id"] / "vectors/bge" / f"{GROUP}.json")["encoding_seconds"]
                           for query in locked.dataset.queries)
    path = output / "generation_timing.json"
    return {"historical_llm": {**usage_summary(historical_events), "raw_request_records": len(locked.history.raw_records),
                               "reused_responses": len(locked.history.records),
                               "request_seconds_sum": sum(record["seconds"] for record in locked.history.raw_records.values())},
            "new_llm": {**usage_summary(new_events), "logical_requests": len(new),
                        "request_seconds_sum": sum(record["seconds"] for record in new)},
            "truncated_to_four": sum(record["truncated_to_four"] for record in requests),
            "generation_wall_seconds": sum(attempt["wall_seconds"] for attempt in read(path)) if path.exists() else 0.0,
            "encoding_seconds": encoding_seconds, "unique_score_seconds": sum(row["shared_score_seconds"] for row in timings),
            "sort_seconds": {arm: sum(row["methods"][arm]["sort_seconds"] for row in timings) for arm in NEW_ARMS},
            "shared_by": list(NEW_ARMS), "accounting": "Generation, encoding and shared scoring counted once across the two new arms"}


def run(locked, settings, output):
    seed_history(locked, settings, output)
    collect(locked, settings, output)
    context = suite.Suite(locked.dataset, settings, {"main": SimpleNamespace(models={"bge": locked.model})}, {}, output)
    rows = {**locked.controls, **{arm: [] for arm in NEW_ARMS}}
    timings, probes = [], []
    for query in locked.dataset.queries:
        scene = suite.scene_dataset(locked.dataset, query["query_id"])
        request_path = output / "requests" / f"{query['query_id']}.json"
        record = read(request_path)
        require(valid_record(record, query, settings), "Missing completed rewrite request")
        probes.append({"query_id": query["query_id"], "scenario_id": query["scenario_id"],
                       **{key: record[key] for key in ("texts", "returned_count", "truncated_to_four", "origin")}})
        directory = output / "scenes" / query["scenario_id"]
        complete = directory / "complete.json"
        alignment = {"query_sha256": fingerprint(query), "memory_ids": [doc.memory_id for doc in scene.memories],
                     "request_sha256": sha256_file(request_path)}
        if complete.exists():
            checkpoint = read(complete)
            require(all(checkpoint[key] == value for key, value in alignment.items()), "Scene checkpoint input differs")
            suite.verify_files(directory, checkpoint["sha256"])
            scored = read(directory / "rankings.json")
            suite.check_rows(scene, scored, NEW_ARMS)
            timing = checkpoint["timing"]
        else:
            vectors = suite.encoded_group(context, directory, "bge", GROUP, record["texts"])
            size = len(scene.memories)
            source_dir = locked.artifacts[query["scenario_id"]]
            bank = suite.unit_vectors(locked.banks[query["scenario_id"]], (size, suite.DIMENSIONS))
            q = suite.unit_vectors(source_dir / "vectors/bge/queries.npy", (1, suite.DIMENSIONS))[0]
            transition = suite.array_file(source_dir / "transition.npy", (size, size))
            scored, timing = score_scene(scene, bank, q, vectors, transition)
            atomic_json(directory / "rankings.json", scored)
            names = ("rankings.json", f"vectors/bge/{GROUP}.json", f"vectors/bge/{GROUP}.npy")
            atomic_json(complete, {**alignment, "sha256": suite.hash_files(directory, names), "timing": timing})
        timings.append(timing)
        for arm in NEW_ARMS:
            rows[arm].extend(scored[arm])
    comparison = evaluate(locked.dataset, rows)
    comparison["costs"] = cost_summary(locked, output, timings)
    for arm, rankings in rows.items():
        write_jsonl(output / "arms" / f"{arm}.jsonl", rankings)
    atomic_json(output / "rewrites.json", probes)
    return comparison


def report(comparison):
    names = {CONTROLS[0]: "四维探针", CONTROLS[1]: "四维探针＋正扩散", ONLY: "通用冲突四改写", POSITIVE: "通用冲突四改写＋正扩散"}
    lines = ["# STALE V2 全量通用冲突改写对照", "",
             "同一批场景、旧库和冻结 BGE，复用原图，通用改写使用既有提示词。原始响应及首四条处理记录见 requests/。", "",
             "| 分组 | 方法 | R@3 | R@5 | R@10 | NDCG@10 | 官方 M_old@10 | 合成 R@10 | 前十平均金标 | 前十平均已标相容 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, result in comparison["groups"].items():
        for arm in ARMS:
            row = result["methods"][arm]
            recalls = [f"{row['at_k'][str(k)]['hits']}/{result['gold_pairs']} ({row['at_k'][str(k)]['micro_recall']:.2%})" for k in (3, 5, 10)]
            sources = row["at_k"]["10"]["recall_by_source"]
            native, synthetic = sources["stale_native"], sources["synthetic_review"]
            lines.append("| " + " | ".join([group, names[arm], *recalls, f"{row['ndcg_at_10']:.6f}",
                          f"{native['hits']}/{native['gold_pairs']} ({native['candidate_recall_micro']:.2%})",
                          f"{synthetic['hits']}/{synthetic['gold_pairs']} ({synthetic['candidate_recall_micro']:.2%})",
                          f"{row['mean_gold_at_10']:.3f}", f"{row['mean_labeled_compatible_at_10']:.3f}"]) + " |")
    cost = comparison["costs"]
    lines += ["", f"历史复用响应 {cost['historical_llm']['reused_responses']} 份，新逻辑请求 {cost['new_llm']['logical_requests']} 次，"
              f"按原顺序截取首四条的响应共 {cost['truncated_to_four']} 份。",
              "", "| 通用改写成本来源 | 物理请求次数 | 输入 Token | 输出 Token | 合计 Token |",
              "|---|---:|---:|---:|---:|"]
    for name, label in (("historical_llm", "已有请求记录"), ("new_llm", "本轮新增请求")):
        usage = cost[name]
        lines.append(f"| {label} | {usage['api_attempts']} | {usage['known_prompt_tokens']} | "
                     f"{usage['known_completion_tokens']} | {usage['known_total_tokens']} |")
    lines += ["",
              f"新增请求墙钟耗时 {cost['generation_wall_seconds']:.3f} 秒，探针编码耗时 {cost['encoding_seconds']:.3f} 秒，"
              f"共享打分耗时 {cost['unique_score_seconds']:.3f} 秒。",
              "生成、编码与共享打分由两个新增配置共用，成本各计一次。历史请求耗时为各请求耗时之和。",
              f"本轮各次执行累计耗时 {comparison['timing']['wall_seconds']:.3f} 秒，含中断前运行时间，恢复等待时间未计入。",
              f"逐查询 pytrec_eval 核验的最大 NDCG 误差为 {comparison['verification']['max_ndcg_error']:.3g}。", ""]
    return "\n".join(lines)


def source_unchanged(locked):
    suite.verify_files(SOURCE / "inputs", locked.provenance["input_sha256"])
    suite.verify_files(ROOT / "memory_retrieval", locked.provenance["package_sha256"])
    require(sha256_file(SOURCE / "protocol.json") == locked.provenance["protocol_sha256"]
            and sha256_file(SOURCE / "main/completion.json") == locked.provenance["completion_sha256"], "Source protocol changed")
    suite.verify_files(SOURCE / "main", {**locked.provenance["scene_checkpoint_sha256"], **locked.provenance["additional_main_sha256"],
                                        f"arms/{CONTROLS[0]}.jsonl": locked.provenance["control_rankings_sha256"]})
    suite.verify_files(SOURCE, locked.history.hashes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only cache and configuration checks")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    require(output.parent == (ROOT / "runs/experiments").resolve() and output != SOURCE.resolve()
            and not args.output.is_symlink(), "Output must be independent under runs/experiments")
    if output.exists():
        require((args.check or args.resume) and output.is_dir() and not any(path.is_symlink() for path in output.rglob("*")),
                "Existing output requires --resume and regular artifacts")
    else:
        require(not args.resume, "--resume requires an existing output")
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    settings = replace(control_source.file_settings(), cache_path=output / "response_cache.sqlite3")
    locked = load_source(SOURCE, settings)
    helpers = (Path(__file__), Path(suite.__file__), Path(control_source.__file__), Path(suite.rewrite_script.__file__))
    protocol = {"source": locked.provenance, "prompt": PROMPT, "prompt_sha256": PROMPT_SHA256, "format_rule": FORMAT_RULE,
                "llm": locked.llm, "transport": locked.transport, "workers": locked.workers, "graph": suite.GRAPH,
                "methods": list(ARMS), "encoder": locked.model, "historical_reused_query_ids": sorted(locked.history.records),
                "code_sha256": {path.name: sha256_file(path) for path in helpers}}
    if output.exists():
        require(read(output / "protocol.json") == protocol, "Saved protocol differs from current inputs/configuration")
    if args.check:
        print(json.dumps({"check": "passed", "scenes": len(locked.dataset.queries), "methods": list(ARMS),
                          "historical_exact_four": sum(row["returned_count"] == 4 for row in locked.history.records.values()),
                          "historical_first_four": sum(row["truncated_to_four"] for row in locked.history.records.values()),
                          "pending_requests": len(locked.dataset.queries) - len(locked.history.records),
                          "llm": locked.llm, "new_api_calls": 0, "encoder_loads": 0}, indent=2))
        return
    import fcntl
    if not output.exists():
        output.mkdir()
        atomic_json(output / "protocol.json", protocol)
        (output / "generic_prompt.txt").write_text(PROMPT, encoding="utf-8")
    report_path = ROOT / "reports" / (output.name.replace("-", "_") + ".md")
    with (output / "execution.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "completion.json").exists():
            suite.verify_files(output, read(output / "completion.json")["sha256"])
            report_path.parent.mkdir(parents=True, exist_ok=True)
            publish_once(report_path, (output / "report.zh.md").read_bytes())
            print(f"Reused completed experiment: {output}")
            return
        started, index = time.perf_counter(), len(suite.load_stage_attempts(output))
        try:
            atomic_json(output / "status.json", {"status": "running"})
            comparison = run(locked, settings, output)
            source_unchanged(locked)
            comparison["timing"] = suite.save_stage_attempt(output, "generic_conflict_comparison", started, index)
            atomic_json(output / "comparison.json", comparison)
            (output / "report.zh.md").write_text(report(comparison), encoding="utf-8")
            names = [path.relative_to(output).as_posix() for path in output.rglob("*")
                     if path.is_file() and path.name not in {"completion.json", "execution.lock"} and path.suffix != ".tmp"]
            atomic_json(output / "completion.json", {"status": "complete", "scenes": len(locked.dataset.queries),
                                                    "sha256": suite.hash_files(output, names)})
        except (Exception, KeyboardInterrupt) as error:
            suite.save_stage_attempt(output, "generic_conflict_comparison", started, index, error)
            raise
        report_path.parent.mkdir(parents=True, exist_ok=True)
        publish_once(report_path, (output / "report.zh.md").read_bytes())
        print((output / "report.zh.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

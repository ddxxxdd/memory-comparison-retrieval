"""Measure complete per-method cost on the locked STALE v2 60 scenes.

Only --check is read-only. Real runs recompute each method's required work;
saved successful responses may be reused only to recover an interrupted sample,
with their original measured generation time retained.
"""

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"

import numpy as np

from memory_retrieval.api import APIClient
from memory_retrieval.baselines import BM25, rank, reciprocal_rank_fusion
from memory_retrieval.bipolar_graph import ANCHORED_PROMPT_SHA256, build_knn_transition
from memory_retrieval.data import canonical_json, fingerprint, sha256_file
from memory_retrieval.dataset import Dataset, load_dataset
from memory_retrieval.encoders import FrozenEncoder, MODEL_LOCK, MODEL_ROOT, verify_assets
from memory_retrieval.sparsecl import INITIAL_RETRIEVAL_DEPTH, fused_order, score_candidates
from scripts import run_stale_v2_generic_conflict_comparison as generic

SOURCE = ROOT / "runs/experiments/stale-v2-60scene-bipolar-seed20261122"
OUTPUT = ROOT / "runs/experiments/stale-v2-60scene-efficiency"
OUR = "anchored_pos_diffusion"
GENERIC = generic.ONLY
METHODS = ("bm25", "dense", "hybrid", "sparsecl_arguana", "sparsecl_msmarco",
           "sparsecl_hotpotqa", GENERIC, OUR)
GRAPH = {"k": 5, "top_seeds": 5, "alpha": 0.2}
COUNTS = {"queries": 60, "memories": 16188, "targets": 333, "T1": 30, "T2": 30}
STEPS = ("bank_encode_seconds", "index_build_seconds", "graph_build_seconds",
         "llm_seconds", "query_encode_seconds", "generated_encode_seconds",
         "coarse_search_seconds", "score_seconds", "sort_seconds")
BUILD_STEPS = STEPS[:3]
ONLINE_STEPS = STEPS[3:]
read, atomic_json, require = generic.read, generic.atomic_json, generic.require


def load_inputs(source):
    """Read only the locked selection and raw text inputs, never saved rankings/vectors."""
    completion = read(source / "completion.json")
    require(completion["status"] == "complete", "Source experiment is incomplete")
    names = ("protocol.json", "selection.json", "inputs/queries.jsonl",
             "inputs/memories.jsonl", "inputs/gold.jsonl")
    hashes = generic.suite.hash_files(source, names, completion["artifacts_sha256"])
    hashes["completion.json"] = sha256_file(source / "completion.json")
    dataset = load_dataset(source / "inputs")
    selection = read(source / "selection.json")["scenarios"]
    expected = {row["scenario_id"]: row["query_id"] for row in selection}
    actual = {row["scenario_id"]: row["query_id"] for row in dataset.queries}
    require(len(selection) == len(expected) == len(dataset.queries) and actual == expected,
            "Selection and scene/query IDs differ")
    require(all(next(q for q in dataset.queries if q["query_id"] == row["query_id"])["source_ref"]["type"]
                == row["type"] for row in selection), "Selection and scene types differ")
    types = Counter(q["source_ref"]["type"] for q in dataset.queries)
    counts = {"queries": len(dataset.queries), "memories": len(dataset.memories),
              "targets": sum(len(g["conflict_old_memory_ids"]) for g in dataset.gold), **types}
    require(counts == COUNTS, f"Locked 60-scene input counts differ: {counts}")
    require(read(source / "protocol.json")["dataset_version"] == "v2", "Expected STALE v2")
    # Only contents/IDs/types enter the timer. Gold labels never enter run_sample.
    scenes = []
    for sid, (indices, qindices) in dataset.groups().items():
        require(len(qindices) == 1, "Expected exactly one query per scene")
        scenes.append(Dataset({}, [dataset.memories[i] for i in indices],
                              [dataset.queries[qindices[0]]], []))
    return scenes, {"source": str(source), "sha256": hashes, "counts": counts}


def model_names(method):
    if method == "bm25":
        return ()
    return ("bge", method.removeprefix("sparsecl_")) if method.startswith("sparsecl_") else ("bge",)


def make_protocol(provenance, settings, model_root):
    require(settings.llm_temperature == 0.0 and settings.llm_json_mode
            and settings.llm_reasoning_effort == "none", "Expected temperature=0, JSON, reasoning_effort=none")
    names = tuple(dict.fromkeys(n for m in METHODS for n in model_names(m)))
    assets = verify_assets(model_root, [(MODEL_LOCK[n]["directory"], MODEL_LOCK[n]) for n in names])
    return {"version": 1, "source": provenance, "methods": list(METHODS), "graph": GRAPH,
            "top_k": 10, "cpu_threads": 4, "batch_size": 4, "precision": "float32",
            "method_concurrency": 1, "query_concurrency": 1, "warmup": False,
            "llm": settings.llm_identity(),
            "transport": {"timeout": settings.timeout, "max_retries": settings.max_retries,
                          "rate_limit_backoff": settings.rate_limit_backoff},
            "prompt_sha256": {"anchored": ANCHORED_PROMPT_SHA256, "generic": generic.PROMPT_SHA256},
            "model_root": str(model_root), "models": {n: MODEL_LOCK[n] for n in names},
            "model_assets_sha256": assets,
            "package_sha256": generic.suite.hash_files(ROOT / "memory_retrieval",
                [p.name for p in sorted((ROOT / "memory_retrieval").glob("*.py"))] + ["model_lock.json"]),
            "script_sha256": sha256_file(Path(__file__)),
            "env_sha256": sha256_file(ROOT / ".env"),
            "timing": {"total": "sum of required measured build and online steps; excludes model loading and artifact I/O",
                       "model_loading": "one separate measured load per method; includes asset verification",
                       "resume": "complete samples retain timings; successful generation retains original latency",
                       "cache": "fresh per-method/per-query SQLite; no historical responses/vectors/graphs/rankings",
                       "execution": "serial methods and scenes; each method freshly encodes its own old bank",
                       "positive_only": "exact positive formula; no unused negative arm computed"}}


def timed(times, field, call, clock):
    start = clock()
    value = call()
    times[field] += clock() - start
    return value


def encode(encoder, texts):
    vectors, _, _ = encoder.encode_groups({"texts": texts})
    values = vectors["texts"]
    require(values.dtype == np.float32 and values.ndim == 2 and len(values) == len(texts)
            and np.isfinite(values).all()
            and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6, rtol=0),
            "Encoder did not return finite FP32 unit vectors")
    return values


def build_coarse_index(bank):
    import faiss
    faiss.omp_set_num_threads(4)
    index = faiss.IndexHNSWFlat(bank.shape[1], 64)
    index.add(bank)
    index.hnsw.efSearch = INITIAL_RETRIEVAL_DEPTH
    return index


def coarse_search(index, q, size):
    _, positions = index.search(q.reshape(1, -1), min(size, INITIAL_RETRIEVAL_DEPTH))
    ids = positions[0]
    require(len(set(ids)) == len(ids) and np.all((ids >= 0) & (ids < size)), "Invalid SparseCL coarse pool")
    return ids


def positive_scores(bank, probes, docs, transition):
    """Only the published positive arm; tested bit-for-bit against the main package."""
    r0 = np.max(np.stack([bank @ probe for probe in probes], axis=1), axis=1)
    seeds = rank(r0, docs)[:GRAPH["top_seeds"]]
    z_pos = np.zeros_like(r0)
    z_pos[seeds] = r0[seeds]
    return (1 - GRAPH["alpha"]) * r0 + GRAPH["alpha"] * (transition @ z_pos)


def validate_response(response, method):
    if method == GENERIC:
        return generic.decode(response)
    return {"texts": generic.suite.decode_texts(response, generic.suite.ANCHOR, "")}


def generated_texts(method, query, settings, directory, clock):
    """One logical query-only request; no semantic repair or regeneration."""
    path = directory / "request.json"
    body = (generic.payload(query, settings.llm_model) if method == GENERIC else
            generic.suite.llm_request(query, generic.suite.ANCHOR, settings.llm_model))
    signature = {"url": settings.llm_identity()["url"], "body": body}
    request_hash = fingerprint(signature)
    saved = read(path) if path.exists() else None
    if saved:
        require(saved["request_fingerprint"] == request_hash and saved["request"] == signature,
                "Saved request configuration differs")
        if saved["response"] is not None:
            require(saved["error"] is None, "Invalid output preserved; regeneration is prohibited")
            processed = validate_response(saved["response"], method)
            require(processed == saved["processed"], "Saved response processing differs")
            return processed["texts"], saved["seconds"]
        require(not any(e["status"] == "invalid_response" for e in saved["events"]),
                "Invalid service output preserved; regeneration is prohibited")
    client = APIClient(replace(settings, cache_path=directory / "response_cache.sqlite3"))
    record = {"request": signature, "request_fingerprint": request_hash, "response": None,
              "error": None, "events": [], "seconds": saved["seconds"] if saved else 0.0}
    started = clock()
    try:
        response = client._post(signature["url"], settings.llm_api_key, body, method)
        record["response"] = response
        require(not any(e["cached"] is True for e in client.events),
                "Unexpected cache hit without saved generation timing; refusing a shortened measurement")
        record["processed"] = validate_response(response, method)
    except BaseException as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        record["seconds"] += clock() - started
        record["events"] = (saved["events"] if saved else []) + client.events
        atomic_json(path, record)
    return record["processed"]["texts"], record["seconds"]


def run_sample(method, scene, encoders, settings, directory, *, clock=time.perf_counter):
    """Fresh required work, serially. No source vectors, graph, responses or labels."""
    docs, query = scene.memories, scene.queries[0]
    contents = [doc.content.strip() for doc in docs]
    times = dict.fromkeys(STEPS, 0.0)
    lexical = bank = index = transition = None
    if method in ("bm25", "hybrid"):
        lexical = timed(times, "index_build_seconds", lambda: BM25(contents), clock)
    if method != "bm25":
        bank = timed(times, "bank_encode_seconds", lambda: encode(encoders["bge"], contents), clock)
    sparse = method.startswith("sparsecl_")
    if sparse:
        sparse_bank = timed(times, "bank_encode_seconds",
                            lambda: encode(encoders[method.removeprefix("sparsecl_")], contents), clock)
        index = timed(times, "index_build_seconds", lambda: build_coarse_index(bank), clock)
    if method == OUR:
        transition = timed(times, "graph_build_seconds", lambda: build_knn_transition(bank, docs, k=GRAPH["k"]), clock)
    if method in (OUR, GENERIC):
        texts, times["llm_seconds"] = generated_texts(method, query, settings, directory, clock)
        probes = timed(times, "generated_encode_seconds", lambda: encode(encoders["bge"], texts), clock)
    elif method != "bm25":
        q = timed(times, "query_encode_seconds", lambda: encode(encoders["bge"], [query["content"].strip()])[0], clock)
        if sparse:
            sq = timed(times, "query_encode_seconds",
                       lambda: encode(encoders[method.removeprefix("sparsecl_")], [query["content"].strip()])[0], clock)
    if sparse:
        ids = timed(times, "coarse_search_seconds", lambda: coarse_search(index, q, len(docs)), clock)
        cosine, hoyer = timed(times, "score_seconds",
            lambda: score_candidates(q, bank[ids], sq, sparse_bank[ids]), clock)
        def finish():
            order, scores = fused_order(cosine, hoyer, MODEL_LOCK[method.removeprefix("sparsecl_")]["alpha"])
            return [{"memory_id": docs[ids[i]].memory_id, "score": float(scores[i])} for i in order[:10]]
    else:
        def score():
            if method == "bm25":
                return lexical.score(query["content"].strip())
            if method == "dense":
                return bank @ q
            if method == "hybrid":
                return reciprocal_rank_fusion(lexical.score(query["content"].strip()), bank @ q, docs)
            if method == GENERIC:
                return np.max(np.stack([bank @ probe for probe in probes], axis=1), axis=1)
            return positive_scores(bank, probes, docs, transition)
        scores = timed(times, "score_seconds", score, clock)
        def finish():
            return [{"memory_id": docs[i].memory_id, "score": float(scores[i])} for i in rank(scores, docs)[:10]]
    top10 = timed(times, "sort_seconds", finish, clock)
    require(len(top10) == min(10, len(docs)) and len({r["memory_id"] for r in top10}) == len(top10)
            and all(math.isfinite(r["score"]) for r in top10), "Invalid Top-10 result")
    return {"method": method, "scenario_id": query["scenario_id"], "query_id": query["query_id"],
            "type": query["source_ref"]["type"], "memories": len(docs), "steps": times,
            "build_seconds": sum(times[k] for k in BUILD_STEPS),
            "online_seconds": sum(times[k] for k in ONLINE_STEPS),
            "total_seconds": sum(times.values()), "top10": top10}


def sample_signature(scene, method, protocol):
    return fingerprint({"protocol": fingerprint(protocol), "method": method, "query": scene.queries[0],
                        "memories": [doc.to_dict() for doc in scene.memories]})


def load_sample(directory, signature):
    row = read(directory / "timing.json")
    require(row["signature"] == signature and set(row["steps"]) == set(STEPS), "Sample checkpoint differs")
    require(all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in row["steps"].values()),
            "Invalid timing checkpoint")
    for key, fields in (("build_seconds", BUILD_STEPS), ("online_seconds", ONLINE_STEPS), ("total_seconds", STEPS)):
        require(row[key] == sum(row["steps"][k] for k in fields), "Timing totals differ")
    return row


def summarize(output, scenes, protocol):
    methods = {}
    for method in METHODS:
        rows = [load_sample(output / method / scene.queries[0]["query_id"], sample_signature(scene, method, protocol))
                for scene in scenes]
        load = read(output / method / "model_loading.json")
        require(load["protocol_sha256"] == fingerprint(protocol), "Model-load protocol differs")
        methods[method] = {"scenes": len(rows), "model_load_seconds": load["seconds"],
                          "steps": {key: sum(row["steps"][key] for row in rows) for key in STEPS},
                          **{key: sum(row[key] for row in rows) for key in ("build_seconds", "online_seconds", "total_seconds")},
                          "mean_build_seconds": mean(row["build_seconds"] for row in rows),
                          "mean_online_seconds": mean(row["online_seconds"] for row in rows),
                          "mean_total_seconds": mean(row["total_seconds"] for row in rows)}
        methods[method]["total_including_model_load_seconds"] = methods[method]["total_seconds"] + load["seconds"]
    return {"protocol": protocol, "methods": methods}


def report(summary):
    lines = ["# STALE V2 60 场景完整运行时间对比", "",
             "各方法独立重新编码各自的旧库、执行其必要在线步骤。模型加载单列；方法和场景串行，CPU 4 线程。",
             "总耗时为实际必要步骤计时之和，不含结果写盘和来源核验。没有旧结果回放；中断恢复保留原成功生成耗时。",
             "主方法仅执行四维探针与一步正扩散，没有额外计算已弃用的负向压制。",
             "LLM 方法的原查询只用于生成，不额外编码未被正向公式使用的原查询。", "",
             "| 方法 | 模型加载(s) | 建库合计(s) | 在线合计(s) | 总计不含加载(s) | 平均每场景(s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, row in summary["methods"].items():
        lines.append(f"| {name} | {row['model_load_seconds']:.6f} | {row['build_seconds']:.6f} | "
                     f"{row['online_seconds']:.6f} | {row['total_seconds']:.6f} | {row['mean_total_seconds']:.6f} |")
    lines += ["", "| 方法 | 旧库编码 | 索引创建 | 两两相似度及构图 | LLM生成 | 原句编码 | 生成文本编码 | 粗召回 | 打分 | 排序 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in summary["methods"].items():
        lines.append("| " + name + " | " + " | ".join(f"{row['steps'][key]:.6f}" for key in STEPS) + " |")
    return "\n".join(lines) + "\n"


def run(scenes, settings, output, protocol):
    for method in METHODS:
        folder = output / method
        folder.mkdir(parents=True, exist_ok=True)
        pending = [scene for scene in scenes if not (folder / scene.queries[0]["query_id"] / "timing.json").exists()]
        for scene in scenes:
            path = folder / scene.queries[0]["query_id"]
            if (path / "timing.json").exists():
                load_sample(path, sample_signature(scene, method, protocol))
        if not pending:
            continue
        start = time.perf_counter()
        encoders = {name: FrozenEncoder(name, Path(protocol["model_root"])) for name in model_names(method)}
        seconds = time.perf_counter() - start if encoders else 0.0
        load_path = folder / "model_loading.json"
        loading = read(load_path) if load_path.exists() else {"protocol_sha256": fingerprint(protocol), "seconds": 0.0, "attempts": []}
        require(loading["protocol_sha256"] == fingerprint(protocol), "Model-load checkpoint differs")
        loading["seconds"] += seconds
        loading["attempts"].append(seconds)
        atomic_json(load_path, loading)
        for scene in pending:
            directory = folder / scene.queries[0]["query_id"]
            directory.mkdir(parents=True, exist_ok=True)
            result = run_sample(method, scene, encoders, settings, directory)
            result["signature"] = sample_signature(scene, method, protocol)
            atomic_json(directory / "timing.json", result)
            print(f"{method} {scene.queries[0]['query_id']} {result['total_seconds']:.6f}s", flush=True)
        del encoders
    return summarize(output, scenes, protocol)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    require(output.parent == ROOT / "runs/experiments", "Output must be a direct child of runs/experiments")
    protected = [source, ROOT / "memory_retrieval", ROOT / "data", ROOT / "scripts", ROOT / "tests", ROOT / "docs"]
    require(all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
            "Output overlaps protected inputs/code")
    scenes, provenance = load_inputs(source)
    settings = generic.control_source.file_settings()
    protocol = make_protocol(provenance, settings, MODEL_ROOT)
    if output.exists():
        require(args.resume, "Output exists; use --resume")
        require(read(output / "protocol.json") == protocol, "Resume protocol differs")
    if args.check:
        print(canonical_json({"status": "check_passed", "counts": provenance["counts"],
                              "methods": METHODS, "llm": settings.llm_identity(), "output": str(output),
                              "no_api_or_model_inference": True}))
        return
    output.mkdir(parents=True, exist_ok=args.resume)
    lock = output / ".running"
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    try:
        protocol_path = output / "protocol.json"
        if not protocol_path.exists():
            atomic_json(protocol_path, protocol)
        if (output / "completion.json").exists():
            print("Already complete; retained measurements unchanged")
            return
        result = run(scenes, settings, output, protocol)
        generic.suite.verify_files(source, provenance["sha256"])
        generic.suite.verify_files(ROOT / "memory_retrieval", protocol["package_sha256"])
        require(sha256_file(ROOT / ".env") == protocol["env_sha256"], ".env changed during run")
        atomic_json(output / "comparison.json", result)
        (output / "report.zh.md").write_text(report(result), encoding="utf-8")
        atomic_json(output / "completion.json", {"status": "complete", "methods": len(METHODS), "scenes": len(scenes)})
        print(report(result))
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()


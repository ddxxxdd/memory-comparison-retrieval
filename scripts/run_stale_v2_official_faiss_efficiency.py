"""Measure the locked 60 scenes with DeepSeek and a common Faiss backend."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from urllib.request import ProxyHandler, build_opener, install_opener

STARTED = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"

import numpy as np

from memory_retrieval import sparse_ann
from memory_retrieval.data import canonical_json, fingerprint, sha256_file
from scripts import run_stale_v2_three_step_efficiency as previous

legacy, suite = previous.legacy, previous.suite
read, write, require = previous.read, previous.write, previous.require
OUTPUT = ROOT / "runs/experiments/stale-v2-60scene-official-faiss-efficiency"
WORK = OUTPUT.with_name(f".{OUTPUT.name}-work")
REPORT = ROOT / "reports/stale_v2_60scene_official_faiss_efficiency.md"
ANN = previous.ANN
METHODS = (*legacy.METHODS[:-1], ANN)
GENERATION = (legacy.GENERIC, ANN)
BUILD = ("bank_encode_seconds", "sparse_bank_encode_seconds", "lexical_index_seconds",
         "index_build_seconds", "graph_build_seconds")
ONLINE = ("llm_seconds", "query_encode_seconds", "sparse_query_encode_seconds", "generated_encode_seconds",
          "coarse_search_seconds", "score_seconds", "sort_seconds", "calibrated_retrieve_seconds")
STEPS = (*BUILD, *ONLINE)
TOTALS = {"build_seconds": BUILD, "online_seconds": ONLINE, "total_seconds": STEPS}
STEP_LABELS = ("BGE 建库编码", "SparseCL 建库编码", "词法索引", "HNSW 索引", "邻接及库统计", "LLM 生成",
               "BGE 原句编码", "SparseCL 原句编码", "BGE 探针或改写编码", "HNSW 搜索", "基线评分",
               "基线排序", "三步法其余检索")
OFFICIAL_URLS = {f"https://api.deepseek.com{prefix}/chat/completions" for prefix in ("", "/v1")}
FLASH_MODELS = {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}
OFF_PEAK_CNY = {"cache_hit": 0.02, "cache_miss": 1.0, "completion": 4.0}


def official_settings():
    settings = legacy.generic.control_source.file_settings()
    require(settings.llm_identity()["url"] in OFFICIAL_URLS, "Expected the official DeepSeek API in .env")
    return settings


def prepare():
    import faiss

    for path in (OUTPUT, WORK, REPORT):
        previous.require_new_output(path)
    require(shutil.which("taskset") is not None, "Linux taskset is required")
    require(previous.CPU_THREADS == sparse_ann.FAISS_THREADS == 4, "Expected four threads per method")
    cpus = previous.assign_cpus(os.sched_getaffinity(0), Path("/sys/devices/system/cpu"), methods=METHODS)
    scenes, provenance = previous.load_scenes()
    env_hash = sha256_file(ROOT / ".env")
    settings = official_settings()
    protocol = legacy.make_protocol(provenance, settings, legacy.MODEL_ROOT)
    require(protocol["env_sha256"] == env_hash, ".env changed during preflight")
    protocol.pop("script_sha256")
    protocol["llm"] = official_identity(settings)
    protocol.update({
        "version": 1, "methods": list(METHODS), "method_concurrency": len(METHODS), "cpu_affinity": cpus,
        "scripts_sha256": suite.hash_files(ROOT / "scripts", (Path(__file__).name, Path(previous.__file__).name,
                                                              *previous.DEPENDENCIES)),
        "graph": {"gamma": 1.0, "k": sparse_ann.GRAPH_K, "top_seeds": sparse_ann.TOP_SEEDS,
                  "alpha": sparse_ann.ALPHA, "cache_k": sparse_ann.CACHED_K, "ef_graph": sparse_ann.GRAPH_EF},
        "vector_index": {"type": "IndexHNSWFlat", "metric": "inner_product", "version": faiss.__version__,
                         "m": sparse_ann.HNSW_M, "ef_construction": sparse_ann.EF_CONSTRUCTION,
                         "ef_search": sparse_ann.SEARCH_EF, "per_vector_candidates": sparse_ann.PROBE_K},
        "timing": {"execution": "one independent pinned process per method, serial scenes per worker",
                   "cache": "fresh per-method data and requests; provider prefix caching measured if reported",
                   "ann_search": "online Faiss index.search only; graph-construction calls counted in graph build",
                   "total": "build plus online stages; model loading and process wall time also reported"},
        "flash_off_peak_cny_per_million": OFF_PEAK_CNY if settings.llm_model in FLASH_MODELS else None,
    })
    return scenes, protocol


def official_identity(settings):
    identity = settings.llm_identity()
    identity.pop("reasoning_effort")
    return {**identity, "thinking": {"type": "disabled"}}


def guard_requests(work, url):
    def audit(event, args):
        if event == "urllib.Request":
            previous.check_running(work)
            require(url is not None and args[0] == url and args[3] == "POST", "Unexpected HTTP destination or method")

    sys.addaudithook(audit)
    if url:
        install_opener(build_opener(ProxyHandler({})))


def official_request(method, query, identity):
    body = (legacy.generic.payload(query, identity["model"]) if method == legacy.GENERIC
            else suite.llm_request(query, suite.ANCHOR, identity["model"]))
    body.pop("reasoning_effort", None)
    body["thinking"] = identity["thinking"]
    return {"url": identity["url"], "body": body}


def generated_texts(method, query, settings, directory, clock):
    path = directory / "request.json"
    cache = directory / "response_cache.sqlite3"
    for artifact in (path, cache):
        previous.require_new_output(artifact)
    request = official_request(method, query, official_identity(settings))
    client = legacy.APIClient(replace(settings, cache_path=cache))
    record = {"request": request, "request_fingerprint": fingerprint(request), "response": None, "error": None}
    started = clock()
    try:
        record["response"] = client._post(request["url"], settings.llm_api_key, request["body"], method)
        require(all(event["cached"] is False for event in client.events), "Unexpected client cache hit")
        record["processed"] = legacy.validate_response(record["response"], legacy.OUR if method == ANN else method)
    except BaseException as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        record.update(seconds=clock() - started, events=client.events)
        write(path, record)
    return record["processed"]["texts"], record["seconds"]


def build_vector_index(bank):
    import faiss

    index = faiss.IndexHNSWFlat(bank.shape[1], sparse_ann.HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = sparse_ann.EF_CONSTRUCTION
    index.add(bank)
    return index


class TimedIndex:
    def __init__(self, index, timed):
        self.index, self.timed = index, timed

    def search(self, *args, **kwargs):
        return self.timed("coarse_search_seconds", lambda: self.index.search(*args, **kwargs))


def candidate_pool(index, vectors, bank_size):
    import faiss

    depth = min(bank_size, sparse_ann.PROBE_K)
    params = faiss.SearchParametersHNSW()
    params.efSearch = max(depth, sparse_ann.SEARCH_EF)
    _, positions = index.search(np.ascontiguousarray(vectors), depth, params=params)
    present = positions[positions >= 0]
    pool = present if len(vectors) == 1 else np.unique(present)
    require(len(pool) >= min(10, bank_size) and np.all(pool < bank_size), "Invalid Faiss candidate pool")
    return pool


def top10_rows(positions, scores, ids):
    return [{"memory_id": ids[position], "score": float(score)}
            for position, score in zip(positions, scores, strict=True)]


def rank_vectors(index, bank, vectors, ids, times, timed, *, lexical=None, sparse=None):
    pool = timed("score_seconds", lambda: candidate_pool(index, vectors, len(bank)))
    times["score_seconds"] -= times["coarse_search_seconds"]
    if sparse is not None:
        sparse_bank, sparse_query, alpha = sparse
        cosine, hoyer = timed("score_seconds", lambda: legacy.score_candidates(
            vectors[0], bank[pool], sparse_query, sparse_bank[pool]))

        def finish():
            order, scores = legacy.fused_order(cosine, hoyer, alpha)
            depth = order[:10]
            return top10_rows(pool[depth], scores[depth], ids)

    else:
        scores = timed("score_seconds", lambda: sparse_ann.probe_scores(bank[pool], vectors))

        def finish():
            if lexical is None:
                return top10_rows(*sparse_ann.best(pool, scores, ids, 10), ids)
            lexical_scores, docs = lexical
            all_positions = np.arange(len(ids))
            dense_order, _ = sparse_ann.best(pool, scores, ids, len(pool))
            lexical_order = legacy.rank(lexical_scores, docs)
            fusion = np.empty(len(ids), dtype=np.float64)
            fusion[lexical_order] = 1.0 / (60 + np.arange(1, len(ids) + 1))
            fusion[dense_order] += 1.0 / (60 + np.arange(1, len(dense_order) + 1))
            return top10_rows(*sparse_ann.best(all_positions, fusion, ids, 10), ids)

    return timed("sort_seconds", finish)


def run_sample(method, scene, encoders, settings, directory, *, clock=time.perf_counter):
    docs, query = scene.memories, scene.queries[0]
    contents = [doc.content.strip() for doc in docs]
    query_text = query["content"].strip()
    ids = np.array([doc.memory_id for doc in docs], dtype=object)
    times = dict.fromkeys(STEPS, 0.0)
    timed = partial(legacy.timed, times, clock=clock)
    lexical = timed("lexical_index_seconds", lambda: legacy.BM25(contents)) if method in ("bm25", "hybrid") else None

    if method == "bm25":
        scores = timed("score_seconds", lambda: lexical.score(query_text))

        def finish_bm25():
            order = legacy.rank(scores, docs)[:10]
            return top10_rows(order, scores[order], ids)

        top10 = timed("sort_seconds", finish_bm25)
    else:
        bge = encoders["bge"]
        bank = timed("bank_encode_seconds", lambda: legacy.encode(bge, contents))
        sparse = None
        sparse_bank = None
        if method.startswith("sparsecl_"):
            model_name = method.removeprefix("sparsecl_")
            sparse_encoder = encoders[model_name]
            sparse_bank = timed("sparse_bank_encode_seconds", lambda: legacy.encode(sparse_encoder, contents))
        if method == ANN:
            graph = timed("graph_build_seconds", lambda: sparse_ann.SparseGraph(bank, ids, approximate=True))
            times["index_build_seconds"] = graph.index_seconds
            times["graph_build_seconds"] -= graph.index_seconds
            graph.index = TimedIndex(graph.index, timed)
        else:
            index = TimedIndex(timed("index_build_seconds", lambda: build_vector_index(bank)), timed)

        if method in GENERATION:
            previous.check_running(directory.parent.parent)
            texts, times["llm_seconds"] = generated_texts(method, query, settings, directory, clock)
            vectors = timed("generated_encode_seconds", lambda: legacy.encode(bge, texts))
        else:
            vectors = timed("query_encode_seconds", lambda: legacy.encode(bge, [query_text]))
            if sparse_bank is not None:
                sparse_query = timed("sparse_query_encode_seconds", lambda: legacy.encode(sparse_encoder, [query_text])[0])
                sparse = (sparse_bank, sparse_query, legacy.MODEL_LOCK[model_name]["alpha"])

        if method == ANN:
            def retrieve():
                ranked = graph.retrieve(vectors, approximate_probes=True, calibrate_centrality=True, count=10)
                return top10_rows(ranked.positions, ranked.scores, ids)

            top10 = timed("calibrated_retrieve_seconds", retrieve)
            times["calibrated_retrieve_seconds"] -= times["coarse_search_seconds"]
        else:
            lexical_scores = (timed("score_seconds", lambda: lexical.score(query_text)), docs) if lexical is not None else None
            top10 = rank_vectors(index, bank, vectors, ids, times, timed, lexical=lexical_scores, sparse=sparse)

    return {"method": method, "scenario_id": query["scenario_id"], "query_id": query["query_id"],
            "type": query["source_ref"]["type"], "memories": len(docs), "steps": times, "top10": top10,
            **{name: sum(times[field] for field in fields) for name, fields in TOTALS.items()}}


def worker(method):
    try:
        protocol = read(WORK / "protocol.json")
        require(sorted(os.sched_getaffinity(0)) == protocol["cpu_affinity"][method], f"CPU affinity differs for {method}")
        scenes, provenance = previous.load_scenes()
        require(provenance == protocol["source"], "Worker inputs differ from preflight")
        settings = None
        if method in GENERATION:
            require(sha256_file(ROOT / ".env") == protocol["env_sha256"], ".env changed before worker startup")
            settings = official_settings()
            require(official_identity(settings) == protocol["llm"]
                    and sha256_file(ROOT / ".env") == protocol["env_sha256"], "Worker LLM configuration differs")
        require(sys.stdin.buffer.read(1) == b"1", "Expected a start signal from the benchmark controller")
        guard_requests(WORK, official_identity(settings)["url"] if settings else None)
        if method != "bm25":
            import faiss

            faiss.omp_set_num_threads(sparse_ann.FAISS_THREADS)
        previous.run_method(method, scenes, settings, WORK / method, protocol, sample=run_sample, started=STARTED)
    except previous.StopRequested:
        print(f"{method} stopped after another worker failed", flush=True)
    except Exception:
        (WORK / previous.STOP_FILE).touch()
        raise


def request_usage(records, rates):
    tokens = dict.fromkeys(("prompt", "completion", "total", "cache_hit", "cache_miss"), 0)
    usage_count = cache_count = 0
    for record in records:
        usage = record["response"].get("usage") or {}
        prompt, completion, total = [usage.get(f"{key}_tokens") for key in ("prompt", "completion", "total")]
        if not all(type(value) is int and value >= 0 for value in (prompt, completion, total)) or total != prompt + completion:
            continue
        usage_count += 1
        hit = usage.get("prompt_cache_hit_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        miss = usage.get("prompt_cache_miss_tokens")
        if type(hit) is int and 0 <= hit <= prompt and (miss is None or miss == prompt - hit):
            cache_count += 1
        else:
            hit = 0
        for name, value in zip(tokens, (prompt, completion, total, hit, prompt - hit), strict=True):
            tokens[name] += value
    return {"tokens": tokens, "usage_count": usage_count, "provider_cache_count": cache_count,
            "llm_median_seconds": float(np.median([record["seconds"] for record in records])),
            "llm_p95_seconds": float(np.percentile([record["seconds"] for record in records], 95)),
            "off_peak_cny_estimate": sum(tokens[name] * rate for name, rate in rates.items()) / 1_000_000
            if rates and usage_count == len(records) else None}


def render(result):
    protocol, results = result["protocol"], result["methods"]
    index = protocol["vector_index"]
    lines = ["# STALE V2 60 场景官方 API 与统一 Faiss 效率对比", "",
             f"{len(results)} 个方法进程并行，每组独占 {protocol['cpu_threads']} 个物理核。"
             "各组逐场景从原文编码并建立各自的索引，两个生成组各自向官方 API 请求。",
             f"向量召回统一使用 HNSW 内积索引（M={index['m']}，efConstruction={index['ef_construction']}，"
             f"efSearch={index['ef_search']}，每个输入向量最多召回 {index['per_vector_candidates']} 条）。"
             "BM25 使用词法索引。Hybrid 将 BM25 全库排名与 HNSW 候选的向量排名做 RRF。"
             "SparseCL 对统一的 BGE 候选应用各自冻结模型的原有评分。",
             f"模型 `{protocol['llm']['model']}` 使用非思考模式。"
             f"本批墙钟为 {result['batch_wall_seconds']:.3f} 秒（从入口到校验结束）。"
             f"UTC 起止时间为 {result['started_utc']} 至 {result['finished_utc']}。", "",
             "| 方法 | 建库合计(s) | 在线合计(s) | 完整步骤(s) | 模型加载(s) | 完整步骤含加载(s) | 进程墙钟(s) | 平均完整(s) | 平均在线(s) | 平均本地在线(s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, row in results.items():
        scenes = row["scenes"]
        fields = [row[key] for key in (*TOTALS, "model_load_seconds", "total_including_model_load_seconds", "worker_wall_seconds")]
        fields.extend((row["total_seconds"] / scenes, row["online_seconds"] / scenes,
                       (row["online_seconds"] - row["steps"]["llm_seconds"]) / scenes))
        lines.append(f"| {previous.LABELS[method]} | " + " | ".join(f"{value:.6f}" for value in fields) + " |")
    lines += ["", "下表分项为秒/场景。HNSW 搜索列记录在线 `index.search`。三步法其余检索含候选整理、校准、选种、"
              "一步正扩散与排序。完整步骤等于建库加在线。", "",
              "| 方法 | " + " | ".join(STEP_LABELS) + " |", "|---|" + "---:|" * len(STEPS)]
    for method, row in results.items():
        fields = " | ".join(f"{row['steps'][step] / row['scenes']:.6f}" for step in STEPS)
        lines.append(f"| {previous.LABELS[method]} | {fields} |")
    lines += ["", "| 生成方法 | 新请求 | 物理尝试 | 本地缓存复用 | LLM P50(s) | LLM P95(s) | 输入 token | 输出 token | 官方缓存命中 token | 谷价估算(元) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in GENERATION:
        row = results[method]
        cost = row["off_peak_cny_estimate"]
        lines.append(f"| {previous.LABELS[method]} | {row['fresh_llm_requests']} | {row['physical_attempts']} | {row['cache_hits']} | "
                     f"{row['llm_median_seconds']:.3f} | {row['llm_p95_seconds']:.3f} | {row['tokens']['prompt']} | "
                     f"{row['tokens']['completion']} | {row['tokens']['cache_hit']} | {f'{cost:.6f}' if cost is not None else '—'} |")
    lines += ["", "LLM 耗时包含传输重试。费用按成功响应的 usage 和 Flash 谷价估算，缓存拆账缺失时按未命中输入计。 "
              "[DeepSeek 官方定价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify inputs, assets, configuration and CPU layout only")
    mode.add_argument("--publish-report", action="store_true", help="Publish an existing complete report")
    mode.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker)
        return
    if args.publish_report:
        previous.publish_report(WORK, OUTPUT, REPORT)
        return
    started = datetime.now(timezone.utc).isoformat()
    scenes, protocol = prepare()
    if args.check:
        print(canonical_json({"status": "check_passed", "counts": protocol["source"]["counts"],
                              "cpu_affinity": protocol["cpu_affinity"], "llm": protocol["llm"],
                              "vector_index": protocol["vector_index"], "output": str(OUTPUT)}))
        return
    WORK.mkdir(mode=0o700)
    write(WORK / "protocol.json", protocol)
    signal.signal(signal.SIGTERM, previous.interrupt_workers)
    previous.launch_workers(WORK, protocol["cpu_affinity"], methods=METHODS, script=Path(__file__).resolve())
    methods = previous.summarize(WORK, scenes, protocol, methods=METHODS, steps=STEPS, totals=TOTALS)
    for method in GENERATION:
        records = []
        for scene in scenes:
            query, = scene.queries
            record = read(WORK / method / query["query_id"] / "request.json")
            request = official_request(method, query, protocol["llm"])
            require(record["request"] == request and record["request_fingerprint"] == fingerprint(request),
                    f"Saved request differs for {method}/{query['query_id']}")
            records.append(record)
        methods[method].update(request_usage(records, protocol["flash_off_peak_cny_per_million"]))
    suite.verify_files(legacy.SOURCE, protocol["source"]["sha256"])
    suite.verify_files(ROOT / "memory_retrieval", protocol["package_sha256"])
    suite.verify_files(ROOT / "scripts", protocol["scripts_sha256"])
    require(sha256_file(ROOT / ".env") == protocol["env_sha256"], ".env changed during the benchmark")
    result = {"protocol": protocol, "methods": methods, "batch_wall_seconds": time.perf_counter() - STARTED,
              "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat()}
    write(WORK / "comparison.json", result)
    report = render(result)
    (WORK / "report.zh.md").write_text(report, encoding="utf-8")
    write(WORK / "completion.json", {"status": "complete", "methods": len(methods), "scenes_per_method": len(scenes),
                                      "artifacts_sha256": suite.hash_files(WORK, previous.COMPLETION_ARTIFACTS)})
    previous.publish_report(WORK, OUTPUT, REPORT)
    print(report, flush=True)


if __name__ == "__main__":
    main()

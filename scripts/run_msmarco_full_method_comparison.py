"""Compare the frozen two-step, three-step and SparseCL methods on all MS MARCO test queries."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, replace
from io import BytesIO
import json
from math import fsum, isfinite, log2
import os
from pathlib import Path
import pickle
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ in {"__main__", "__mp_main__"}:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "4"
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"

import faiss
import numpy as np
import pytrec_eval

from memory_retrieval.api import APIClient, usage_summary
from memory_retrieval.data import fingerprint, sha256_file, write_jsonl
from memory_retrieval.sparse_ann import SparseGraph
from scripts import run_msmarco_100_sparsecl_baseline as sparsecl
from scripts import run_sparse_ann_bank_centrality as centrality
from scripts import run_sparse_ann_conflict_retrieval as prior


suite, frozen, require = prior.suite, prior.frozen, prior.require
read, write = prior.READ, prior.WRITE
OUTPUT = frozen.EXPERIMENTS / "msmarco-sparsecl-full-method-comparison"
REPORT = ROOT / "reports" / "msmarco_sparsecl_full_method_comparison.md"
CENTRALITY_SOURCE = frozen.EXPERIMENTS / "msmarco-100-sparse-ann-bank-centrality"
SOURCE_HASHES = (
    centrality.SOURCES["msmarco"][1],
    "6b38721be8e7683f21d86a572184d14a46f1e07ce586a332aaed9c352199a89c",
    "5561a2658ca2a003598b06bcd0d933b1ac29fdffbf8445abaf181f85c9379ec1",
)
TWO, THREE, SPARSECL = "two_step", "three_step", sparsecl.ARM
METHODS = (TWO, THREE, SPARSECL)
CORPUS_SIZE, QUERY_COUNT = 110592, 22299


if __name__ == "__mp_main__":
    sys.addaudithook(frozen.forbid_network)


@dataclass
class Inputs:
    ids: list
    texts: list
    queries: list
    qrels: dict
    hashes: dict


def load_full_split():
    manifest = prior.SOURCE_DATA / "manifest.json"
    require(sha256_file(manifest) == prior.DATA_SHA256, "SparseCL dataset manifest differs")
    declared = {row["relative_path"]: row["sha256"] for row in read(manifest)["files"]}
    bank, hashes = {}, {}
    for split in ("train", "dev", "test"):
        name = f"msmarco/msmarco_{split}_retrieval_gpt4_final.pkl"
        with BytesIO(frozen.checked_bytes(prior.SOURCE_DATA / name, declared[name])) as stream:
            corpus, queries, qrels = (pickle.load(stream) for _ in range(3))
        require(bank.keys().isdisjoint(corpus), f"Duplicate document IDs across splits: {split}")
        bank.update(corpus)
        hashes[name] = declared[name]
    require(len(bank) == CORPUS_SIZE and len(queries) == QUERY_COUNT and queries.keys() == qrels.keys(),
            "Merged corpus or official test coverage differs")
    ids = sorted(bank)
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", qid) and qid in bank
                and bank[qid]["text"].strip() == queries[qid].strip()
                and len(qrels[qid]) == 3 and qid not in qrels[qid]
                and qrels[qid].keys() <= bank.keys() and set(qrels[qid].values()) == {1} for qid in queries),
            "Test query identity, same-ID text or binary qrels differ")
    return Inputs(ids, [bank[qid]["text"].strip() for qid in ids],
                  [{"query_id": qid, "content": queries[qid]} for qid in sorted(queries)], qrels, hashes)


def request_plan(queries, settings):
    url = settings.llm_identity()["url"]
    jobs, by_query = {}, {}
    for query in queries:
        request = {"url": url, "body": suite.llm_request(query, suite.ANCHOR, settings.llm_model)}
        key = fingerprint(request)
        jobs.setdefault(key, (query, request))
        by_query[query["query_id"]] = key
    return jobs, by_query


def historical_probes(inputs, source_protocol, source_hashes, source_summary):
    by_id = {query["query_id"]: query for query in inputs.queries}
    chosen = source_protocol["query_ids"]
    historical_queries = [by_id[qid] for qid in chosen]
    require(len(chosen) == len(set(chosen)) == prior.QUERY_COUNT
            and fingerprint(historical_queries) == source_protocol["query_texts_sha256"],
            "Historical probe query texts differ")
    historical_llm = source_protocol["llm"]
    history = {}
    cache_name = "response_cache.sqlite3"
    suite.hash_files(sparsecl.SOURCE, (cache_name,), source_hashes)
    sqlite_rows = suite.sqlite_records(sparsecl.SOURCE / cache_name)
    for query in historical_queries:
        qid = query["query_id"]
        source_qid = source_summary["provenance"]["generation"]["request_by_query"][qid]
        path = suite.request_path(sparsecl.SOURCE, suite.ANCHOR, source_qid)
        record = json.loads(centrality.read_asset(sparsecl.SOURCE, source_hashes,
                                                path.relative_to(sparsecl.SOURCE).as_posix()))
        request = {"url": historical_llm["url"], "body": suite.llm_request(query, suite.ANCHOR, historical_llm["model"])}
        key = fingerprint(request)
        require(record["query_id"] == source_qid and record["variant"] == suite.ANCHOR
                and record["request"] == request["body"] and record["request_fingerprint"] == key
                and record["error"] is None and sqlite_rows[key] == (request, record["response"])
                and record["texts"] == suite.decode_texts(record["response"], suite.ANCHOR, historical_llm["model"]),
                f"Historical probe provenance differs: {qid}")
        require(key not in history, f"Duplicate historical probe fingerprint: {qid}")
        history[key] = record
    return history


def load_frozen(inputs, jobs):
    dirs = (sparsecl.SOURCE, CENTRALITY_SOURCE, sparsecl.OUTPUT)
    ann, calibrated, sparse = (json.loads(frozen.checked_bytes(path / "summary.json", digest))
                               for path, digest in zip(dirs, SOURCE_HASHES, strict=True))
    ann_hashes, calibrated_hashes, sparse_hashes = (item["artifacts_sha256"] for item in (ann, calibrated, sparse))
    source_protocol, expected = ann["protocol"], prior.protocol("msmarco")
    require(source_protocol == json.loads(centrality.read_asset(sparsecl.SOURCE, ann_hashes, "protocol.json"))
            and source_protocol["dataset_sha256"] == inputs.hashes
            and source_protocol["corpus_ids_sha256"] == fingerprint(inputs.ids)
            and inputs.ids == json.loads(centrality.read_asset(sparsecl.SOURCE, ann_hashes, "corpus_ids.json"))
            and source_protocol["top_k"] == expected["top_k"] == 10
            and source_protocol["prompt_sha256"] == expected["prompt_sha256"] and
            source_protocol["graph"] == calibrated["protocol"]["graph"] == expected["graph"]
            and calibrated["source_summary_sha256"] == SOURCE_HASHES[0]
            and calibrated["protocol"]["centrality_gamma"] == 1.0
            and calibrated["protocol"]["implementation_sha256"]["sparse_ann"]
            == expected["implementation_sha256"]["sparse_ann"],
            "Frozen prompt, corpus or graph-scorer protocol differs")
    sparse_protocol = json.loads(centrality.read_asset(sparsecl.OUTPUT, sparse_hashes, "protocol.json"))
    require(sparse_protocol["source_summary_sha256"] == SOURCE_HASHES[0]
            and sparse_protocol["dataset_sha256"] == inputs.hashes
            and sparse_protocol["bge_checkpoint_sha256"] == source_protocol["bge_checkpoint_sha256"]
            and sparse_protocol["selection"]["query_ids"] == source_protocol["query_ids"]
            and sparse_protocol["sparsecl"] == {
                "repository": sparsecl.SPEC["repo"], "revision": sparsecl.SPEC["revision"],
                "files_sha256": sparse_protocol["sparsecl"]["files_sha256"],
                "upstream_commit": sparsecl.SPARSECL_UPSTREAM_COMMIT, "max_length": sparsecl.SPEC["max_seq_length"],
                "alpha": sparsecl.ALPHA, "score": sparsecl.SPARSECL_SCORE_FORMULA}
            and sparse_protocol["coarse"] == {
                "index": "IndexHNSWFlat/L2", "M": 64, "efConstruction": 40,
                "efSearch": sparsecl.INITIAL_RETRIEVAL_DEPTH, "depth": sparsecl.INITIAL_RETRIEVAL_DEPTH,
                "faiss": faiss.__version__},
            "Frozen SparseCL protocol differs")
    for name, hashes in (("bge", source_protocol["bge_checkpoint_sha256"]),
                         ("msmarco", sparse_protocol["sparsecl"]["files_sha256"])):
        spec = prior.MODEL_LOCK[name]
        require(prior.verify_assets(prior.MODEL_ROOT, [(spec["directory"], spec)]) == hashes,
                f"Local frozen encoder files differ: {name}")
    history = historical_probes(inputs, source_protocol, ann_hashes, ann)
    all_probe_texts = [text for record in history.values() for text in record["texts"]]
    old_probes = centrality.read_vectors(sparsecl.SOURCE, ann_hashes, source_protocol, "probes", all_probe_texts)
    probe_vectors = dict(zip(history, old_probes.reshape(len(history), 4, prior.DIMENSIONS), strict=True))
    bank = centrality.read_vectors(sparsecl.SOURCE, ann_hashes, source_protocol, "corpus", inputs.texts)
    graph_dir = sparsecl.SOURCE / "graphs" / prior.ANN_GRAPH
    graph_names = prior.graph_files(True)
    graph_assets = suite.hash_files(sparsecl.SOURCE, (f"graphs/{prior.ANN_GRAPH}/{name}" for name in graph_names), ann_hashes)
    neighbors, similarities = [np.load(graph_dir / name, mmap_mode="r", allow_pickle=False) for name in graph_names[:2]]
    graph_index = faiss.read_index(str(graph_dir / graph_names[2]))
    require(graph_index.hnsw.nb_neighbors(0) == 2 * prior.HNSW_M, "Saved graph HNSW M differs")
    graph = SparseGraph(bank, inputs.ids, approximate=True, snapshot=(neighbors, similarities, graph_index))
    suite.hash_files(sparsecl.OUTPUT, ("index.faiss", "coarse_rows.npy", "coarse.json", "sparsecl_vector_rows.json"),
                     sparse_hashes)
    coarse = faiss.read_index(str(sparsecl.OUTPUT / "index.faiss"))
    require(isinstance(coarse, faiss.IndexHNSWFlat) and coarse.d == prior.DIMENSIONS
            and coarse.ntotal == len(bank) and coarse.metric_type == faiss.METRIC_L2
            and coarse.hnsw.nb_neighbors(0) == 128 and coarse.hnsw.efConstruction == 40
            and coarse.hnsw.efSearch == sparsecl.INITIAL_RETRIEVAL_DEPTH, "Saved SparseCL index differs")
    old_rows = np.load(sparsecl.OUTPUT / "coarse_rows.npy", allow_pickle=False)
    chosen = source_protocol["query_ids"]
    validate_pools(old_rows, [graph.slots[qid] for qid in chosen], len(bank))
    cached_ids = read(sparsecl.OUTPUT / "sparsecl_vector_rows.json")
    cached_slots = np.unique(np.concatenate((old_rows.ravel(), [graph.slots[qid] for qid in chosen])))
    require(cached_ids == graph.ids[cached_slots].tolist(), "Saved SparseCL vector row mapping differs")
    old_sparse = np.empty((len(cached_slots), prior.DIMENSIONS), dtype=np.float32)
    for start in range(0, len(cached_slots), prior.SHARD_ROWS):
        prefix = f"vectors/{start:06d}"
        slots = cached_slots[start:start + prior.SHARD_ROWS]
        meta = json.loads(centrality.read_asset(sparsecl.OUTPUT, sparse_hashes, f"{prefix}.json"))
        name = f"{prefix}.npy"
        require(meta["texts_sha256"] == fingerprint([inputs.texts[slot] for slot in slots])
                and meta["sha256"] == sparse_hashes[name], "Saved SparseCL embedding provenance differs")
        suite.verify_model_identity(meta["encoder"], "msmarco", sparse_protocol["sparsecl"]["files_sha256"])
        suite.hash_files(sparsecl.OUTPUT, (name,), sparse_hashes)
        old_sparse[start:start + len(slots)] = suite.unit_vectors(sparsecl.OUTPUT / name, (len(slots), prior.DIMENSIONS))
    matching_history = {key: history[key] for key in jobs if key in history}
    references = {
        TWO: history_rankings(CENTRALITY_SOURCE, calibrated_hashes, "original_rankings.jsonl", prior.ANN_FULL, chosen),
        THREE: history_rankings(CENTRALITY_SOURCE, calibrated_hashes, "rankings.jsonl", prior.ANN_FULL, chosen),
        SPARSECL: history_rankings(sparsecl.OUTPUT, sparse_hashes, "rankings.jsonl", SPARSECL, chosen),
    }
    protocol = {"source_summaries_sha256": dict(zip([path.name for path in dirs], SOURCE_HASHES, strict=True)),
                "dataset_sha256": inputs.hashes, "manifest_sha256": prior.DATA_SHA256,
                "corpus_ids_sha256": fingerprint(inputs.ids), "query_texts_sha256": fingerprint(inputs.queries),
                "test_queries": len(inputs.queries), "unique_requests": len(jobs), "corpus_size": len(inputs.ids),
                "same_id_excluded": True, "prompt_sha256": expected["prompt_sha256"], "top_k": expected["top_k"],
                "graph": expected["graph"], "graph_artifacts_sha256": graph_assets, "centrality_gamma": 1.0,
                "bge_checkpoint_sha256": source_protocol["bge_checkpoint_sha256"],
                "sparsecl": sparse_protocol["sparsecl"], "sparsecl_coarse": sparse_protocol["coarse"],
                "request_workers": prior.REQUEST_WORKERS, "encoding_workers": prior.ENCODE_WORKERS,
                "historical_request_fingerprints": sorted(matching_history)}
    assets = {"bank": bank, "graph": graph, "coarse": coarse, "old_pools": dict(zip(chosen, old_rows, strict=True)),
              "sparse_vectors": old_sparse, "sparse_slots": cached_slots, "historical_probe_vectors": probe_vectors,
              "reference_probes": {row["query_id"]: key for key, row in history.items()}, "references": references}
    return protocol, matching_history, assets


def history_rankings(directory, hashes, name, arm, chosen):
    source_rows = [row for row in map(json.loads, centrality.read_asset(directory, hashes, name).splitlines())
                   if row["arm"] == arm]
    records = {row["query_id"]: (row["ranked"], row["scores"]) for row in source_rows}
    require(len(records) == len(source_rows) and records.keys() == set(chosen), f"Historical ranking coverage: {arm}")
    return records


def probe_path(work, key):
    return work / "requests" / f"{key}.json"


def collect_probes(work, jobs, history, settings):
    settings = replace(settings, cache_path=work / "response_cache.sqlite3")
    require(work.is_dir(), "A working directory is required")
    saved_cache = suite.sqlite_records(settings.cache_path) if settings.cache_path.exists() else {}
    require(saved_cache.keys() <= (jobs.keys() - history.keys()), "Unexpected requests in the new run cache")
    records, pending, recoveries = dict(history), [], {}

    def generate(key, *, recovered=None):
        query, request = jobs[key]
        path = probe_path(work, key)
        previous = read(path) if path.exists() else {}
        record = {"query_id": query["query_id"], "variant": suite.ANCHOR, "request": request["body"],
                  "request_fingerprint": key, "origin": "new", "response": recovered, "error": None,
                  "recovered_from_sqlite": recovered is not None}
        client = None
        began = perf_counter()
        try:
            if recovered is None:
                client = APIClient(settings)
                record["response"] = client._post(request["url"], settings.llm_api_key, request["body"], suite.ANCHOR)
            record["texts"] = suite.decode_texts(record["response"], suite.ANCHOR, settings.llm_model)
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            raise RuntimeError(f"Probe request failed for {query['query_id']}; inspect {path}") from None
        finally:
            record["events"] = previous.get("events", []) + (client.events if client is not None else [])
            record["seconds"] = previous.get("seconds", 0.0) + perf_counter() - began
            write(path, record)
        return record

    for key, (query, request) in jobs.items():
        if key in history:
            continue
        path = probe_path(work, key)
        cached_request, cached_response = saved_cache.get(key, (None, None))
        require(cached_request is None or cached_request == request, f"Saved SQLite request differs: {key}")
        if path.exists():
            record = read(path)
            require(record["origin"] == "new" and record["request_fingerprint"] == key, f"Saved request differs: {key}")
            if suite.validate_request(record, query, suite.ANCHOR, settings):
                require(cached_request is not None and record["response"] == cached_response,
                        f"Saved successful response differs from SQLite: {key}")
                records[key] = record
                continue
            require(not any(event["status"] in {"invalid_response", "invalid_output"} for event in record["events"]),
                    f"Invalid response already retained for {query['query_id']}")
        if cached_request is not None:
            require(cached_response is not None, f"No response in saved SQLite row: {key}")
            recoveries[key] = cached_response
        else:
            pending.append(key)

    for key, response in recoveries.items():
        records[key] = generate(key, recovered=response)

    started = perf_counter()
    print(f"Probes: {len(records)}/{len(jobs)} ready, {len(pending)} requests remaining", flush=True)
    try:
        keys = iter(pending)
        with ThreadPoolExecutor(max_workers=prior.REQUEST_WORKERS) as executor:
            active = {executor.submit(generate, next(keys)) for _ in range(min(len(pending), prior.REQUEST_WORKERS))}
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    record = future.result()
                    records[record["request_fingerprint"]] = record
                    if len(records) % 100 == 0 or len(records) == len(jobs):
                        print(f"Probes saved: {len(records)}/{len(jobs)}", flush=True)
                for _ in done:
                    key = next(keys, None)
                    if key is not None:
                        active.add(executor.submit(generate, key))
    finally:
        path = work / "generation_timing.json"
        invocations = read(path) if path.is_file() else []
        invocations.append({"wall_seconds": perf_counter() - started, "scheduled_missing": len(pending)})
        write(path, invocations)
    current = [record for key, record in records.items() if key not in history]
    events = [event for record in current for event in record["events"]]
    recovered_usage = [{"cached": False, "status": "ok", "usage": record["response"].get("usage")}
                       for record in current if record["recovered_from_sqlite"]]
    generation = {**usage_summary(events + recovered_usage), "historical_responses": len(history),
                  "new_responses": len(current), "sqlite_recovered": len(recovered_usage),
                  "wall_seconds_all_invocations": sum(row["wall_seconds"] for row in invocations)}
    return records, generation


def validate_pools(pools, positions, corpus_size):
    depth = min(corpus_size - 1, sparsecl.INITIAL_RETRIEVAL_DEPTH)
    require(pools.shape == (len(positions), depth) and np.issubdtype(pools.dtype, np.integer)
            and np.all((pools >= 0) & (pools < corpus_size)) and np.all(pools != np.asarray(positions)[:, None])
            and all(len(set(row)) == depth for row in pools), "SparseCL candidate coverage or same-ID exclusion differs")


def graph_rankings(graph, qid, probes):
    for arm, calibrate in ((TWO, False), (THREE, True)):
        started = perf_counter()
        result = graph.retrieve(probes, approximate_probes=True, calibrate_centrality=calibrate,
                                exclude_id=qid, count=prior.TOP_K)
        elapsed = perf_counter() - started
        ranked, seeds = graph.ids[result.positions].tolist(), graph.ids[result.seeds].tolist()
        require(qid not in ranked + seeds, f"Same-ID leak: {arm}/{qid}")
        yield {"arm": arm, "query_id": qid, "ranked": ranked, "scores": result.scores.tolist(), "seeds": seeds}, elapsed


def sparsecl_ranking(assets, sparse, lookup, position, candidates):
    started = perf_counter()
    ranked, scores = sparsecl.rerank(assets["bank"], sparse, lookup, position, candidates)
    elapsed = perf_counter() - started
    ids = assets["graph"].ids
    return {"arm": SPARSECL, "query_id": ids[position], "ranked": ids[ranked].tolist(),
            "scores": scores.tolist()}, elapsed


def verify_historical_sample(assets):
    graph = assets["graph"]
    lookup = np.full(graph.size, -1, dtype=np.int32)
    lookup[assets["sparse_slots"]] = np.arange(len(assets["sparse_slots"]))
    rankings = []
    for qid, key in assets["reference_probes"].items():
        rankings.extend(row for row, _ in graph_rankings(graph, qid, assets["historical_probe_vectors"][key]))
        position = graph.slots[qid]
        candidates = sparsecl.candidate_pool(assets["coarse"], assets["bank"][position], position)
        require(np.array_equal(candidates, assets["old_pools"][qid]), f"Saved SparseCL coarse ranking differs: {qid}")
        row, _ = sparsecl_ranking(assets, assets["sparse_vectors"], lookup, position, candidates)
        rankings.append(row)
    verified = compare_history(rankings, assets, assets["reference_probes"])
    require(all(count == prior.QUERY_COUNT for count in verified.values()), "Incomplete historical sample replay")
    return verified


def coarse_pools(work, inputs, assets):
    bank, graph, coarse = (assets[key] for key in ("bank", "graph", "coarse"))
    chosen = [query["query_id"] for query in inputs.queries]
    positions = [graph.slots[qid] for qid in chosen]
    path = work / "coarse_rows.npy"
    marker = work / "coarse.json"
    if marker.exists():
        meta = read(marker)
        suite.hash_files(work, ("coarse_rows.npy",), meta["sha256"])
        pools = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        pools = np.empty((len(chosen), sparsecl.INITIAL_RETRIEVAL_DEPTH), dtype=np.int32)
        started = perf_counter()
        for ordinal, (qid, position) in enumerate(zip(chosen, positions, strict=True)):
            saved = assets["old_pools"].get(qid)
            pools[ordinal] = saved if saved is not None else sparsecl.candidate_pool(coarse, bank[position], position)
        prior.atomic_npy(path, pools)
        meta = {"seconds": perf_counter() - started, "historical_pools": len(assets["old_pools"]),
                "sha256": suite.hash_files(work, ("coarse_rows.npy",))}
        write(marker, meta)
    validate_pools(pools, positions, len(bank))
    return positions, pools, meta


def score_all(work, inputs, assets, protocol, probe_vectors, by_query):
    positions, pools, coarse = coarse_pools(work, inputs, assets)
    bank, graph = assets["bank"], assets["graph"]
    needed = np.union1d(positions, np.unique(pools))
    missing = np.setdiff1d(needed, assets["sparse_slots"], assume_unique=True)
    retained = np.intersect1d(needed, assets["sparse_slots"], assume_unique=True)
    print(f"SparseCL vectors: reusing {len(retained)}, encoding {len(missing)}", flush=True)
    encoded = np.empty_like(bank)
    encoded[retained] = assets["sparse_vectors"][np.searchsorted(assets["sparse_slots"], retained)]
    directory = work / "sparsecl"
    directory.mkdir(exist_ok=True)
    started = perf_counter()
    if len(missing):
        encoded[missing] = sparsecl.encode_needed(directory, [inputs.texts[pos] for pos in missing],
                                                  protocol["sparsecl"]["files_sha256"])
    encoding_seconds = perf_counter() - started
    lookup = np.arange(len(bank), dtype=np.int32)
    rankings = []
    times = {arm: 0.0 for arm in METHODS}
    for ordinal, (query, position, candidates) in enumerate(zip(inputs.queries, positions, pools, strict=True), 1):
        qid = query["query_id"]
        for row, elapsed in graph_rankings(graph, qid, probe_vectors[by_query[qid]]):
            times[row["arm"]] += elapsed
            rankings.append(row)
        row, elapsed = sparsecl_ranking(assets, encoded, lookup, position, candidates)
        times[SPARSECL] += elapsed
        rankings.append(row)
        if ordinal % 1000 == 0 or ordinal == len(positions):
            print(f"Three rankings saved in memory: {ordinal}/{len(positions)}", flush=True)
    return rankings, {"coarse": coarse, "sparsecl_encoding_seconds_this_invocation": encoding_seconds,
                      "reused_sparsecl_vectors": len(retained), "additional_sparsecl_vectors": len(missing),
                      "retrieval_seconds_by_arm": times}


def compare_history(rankings, assets, by_query):
    verified = dict.fromkeys(METHODS, 0)
    for row in rankings:
        arm, qid = row["arm"], row["query_id"]
        baseline = assets["references"][arm].get(qid)
        if baseline is None or (arm != SPARSECL and assets["reference_probes"][qid] != by_query[qid]):
            continue
        ranked, scores = baseline
        require(row["ranked"] == ranked and np.allclose(row["scores"], scores, rtol=0, atol=1e-6),
                f"Saved 100-query Top-10 failed to replay: {arm}/{qid}")
        verified[arm] += 1
    return verified


def evaluate(rankings, qrels, ids):
    allowed = set(ids)
    buckets = {arm: {} for arm in METHODS}
    for row in rankings:
        qid, ranked = row["query_id"], row["ranked"]
        by_query = buckets[row["arm"]]
        require(qid in qrels and qid not in by_query and len(set(ranked)) == len(ranked) == prior.TOP_K
                and qid not in ranked and set(ranked) <= allowed and len(row["scores"]) == prior.TOP_K
                and all(isfinite(score) for score in row["scores"]), f"Invalid ranking: {row['arm']}/{qid}")
        by_query[qid] = ranked
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
    metrics, per_query = {}, []
    targets = sum(len(gold) for gold in qrels.values())
    for arm, by_query in buckets.items():
        require(by_query.keys() == qrels.keys(), f"Ranking coverage differs: {arm}")
        trec = evaluator.evaluate({qid: {doc: prior.TOP_K - rank for rank, doc in enumerate(ranked)}
                                   for qid, ranked in by_query.items()})
        rows, errors = [], []
        for qid, ranked in by_query.items():
            relevant = [doc in qrels[qid] for doc in ranked]
            ideal = fsum(1 / log2(rank + 2) for rank in range(min(prior.TOP_K, len(qrels[qid]))))
            ndcg = fsum(value / log2(rank + 2) for rank, value in enumerate(relevant)) / ideal
            errors.append(abs(ndcg - trec[qid]["ndcg_cut_10"]))
            rows.append({"arm": arm, "query_id": qid, "hits5": sum(relevant[:5]), "hits10": sum(relevant), "ndcg10": ndcg})
        max_error = max(errors)
        require(max_error < 1e-12, f"NDCG verification failed: {arm}")
        hits5, hits10 = (sum(row[key] for row in rows) for key in ("hits5", "hits10"))
        metrics[arm] = {"queries": len(rows), "targets": targets, "hits5": hits5, "hits10": hits10,
                        "recall5": hits5 / targets, "recall10": hits10 / targets,
                        "ndcg10": fsum(row["ndcg10"] for row in rows) / len(rows),
                        "max_pytrec_eval_ndcg_error": max_error}
        per_query.extend(rows)
    return metrics, per_query


def render(summary):
    protocol, generation = summary["protocol"], summary["generation"]
    lines = ["# SparseCL 改造版 MS MARCO 全量方法对比", "",
             f"全量官方 test 共 {protocol['test_queries']:,} 条查询。"
             f"沿用 train/dev/test 合并的 {protocol['corpus_size']:,} 条文档库，每次检索排除查询同 ID 文档。", "",
             "两步法为四维探针加有向一步正扩散。三步法在扩散前加入全局中心性校准。"
             "两组共用探针、冻结 BGE 与 Faiss HNSW 图，固定 k=5、Top-5 种子、α=0.2、γ=1.0。",
             "SparseCL 使用 MS MARCO 检查点，经 BGE HNSW/L2 粗召回 Top-1000 后，按余弦＋2.19 × Hoyer 重排。"
             "训练集和开发集文档只作为库内候选，评价采用官方 test 金标。", "",
             "| 方法 | Micro R@5 | Micro R@10 | NDCG@10 |", "|---|---:|---:|---:|"]
    labels = {TWO: "两步法", THREE: "三步法", SPARSECL: "SparseCL MS MARCO"}
    for arm, row in summary["metrics"].items():
        lines.append(f"| {labels[arm]} | {row['recall5']:.2%}（{row['hits5']}/{row['targets']}） | "
                     f"{row['recall10']:.2%}（{row['hits10']}/{row['targets']}） | {row['ndcg10']:.4f} |")
    two, three = (summary["metrics"][arm] for arm in (TWO, THREE))
    lines.extend(["", f"三步法相比两步法，Top-10 金标命中变化 {three['hits10'] - two['hits10']:+,} 条，"
                  f"NDCG@10 变化 {three['ndcg10'] - two['ndcg10']:+.4f}。"])
    lines.extend(["", f"共复用 {generation['historical_responses']} 份历史探针响应，新增 {generation['new_responses']:,} 份。"
                  f"记录到 {generation['api_attempts']:,} 次 API 尝试，已知 Token 共 {generation['known_total_tokens']:,}。"
                  "断点从 SQLite 找回的响应只计已知的最少一次 API 尝试。",
                  "逐查询 NDCG@10 已由 pytrec_eval 核验。历史 100 查询重放数、逐查询结果与缓存来源见汇总。", ""])
    return "\n".join(lines)


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify inputs, checkpoints and request identities offline")
    mode.add_argument("--resume", action="store_true", help="Resume the same frozen working directory")
    mode.add_argument("--publish-report", action="store_true", help="Publish the saved report without recomputing")
    args = parser.parse_args(argv)
    if args.check or args.publish_report:
        sys.addaudithook(frozen.forbid_network)
    if args.publish_report:
        prior.publish_report(OUTPUT, REPORT)
        return
    lock_path = OUTPUT.with_name(f".{OUTPUT.name}.lock")
    with (nullcontext() if args.check else lock_path.open("a")) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            frozen.require_new_output(OUTPUT)
            frozen.require_new_output(REPORT)
        started = perf_counter()
        settings = prior.msmarco_settings(ROOT / ".env")
        inputs = load_full_split()
        jobs, by_query = request_plan(inputs.queries, settings)
        protocol, history, assets = load_frozen(inputs, jobs)
        protocol["llm"] = {"url": settings.llm_identity()["url"],
                           "request": suite.llm_request({"content": ""}, suite.ANCHOR, settings.llm_model),
                           "timeout": settings.timeout, "max_retries": settings.max_retries,
                           "rate_limit_backoff": settings.rate_limit_backoff}
        files = [Path(__file__), Path(prior.__file__), Path(centrality.__file__), Path(sparsecl.__file__), Path(suite.__file__)]
        files.extend(ROOT / "memory_retrieval" / name for name in ("api.py", "bipolar_graph.py", "config.py", "data.py",
                                                                  "encoders.py", "sparse_ann.py", "sparsecl.py"))
        protocol["code_sha256"] = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in files}
        print(f"Verified {len(inputs.queries)} test queries, {len(inputs.ids)} corpus rows, "
              f"{len(jobs)} unique requests ({len(history)} reusable, {len(jobs) - len(history)} missing)", flush=True)
        checked = verify_historical_sample(assets)
        print(f"Replayed saved Top-10 rankings: {checked}", flush=True)
        if args.check:
            return
        work = OUTPUT.with_name(f".{OUTPUT.name}-work")
        if not args.resume:
            work.mkdir(mode=0o700)
        require(work.is_dir() and not work.is_symlink() and not any(path.is_symlink() for path in work.rglob("*")),
                "Expected an isolated working directory without symlinks")
        require(not args.resume or (work / "protocol.json").is_file(), "There is no saved protocol to resume")
        prior.save_protocol(work, protocol)
        write(work / "selection.json", {"split": "test", "query_ids": list(by_query), "corpus_size": len(inputs.ids)})
        records, generation = collect_probes(work, jobs, history, settings)
        sys.addaudithook(frozen.forbid_network)
        write(work / "probes.json", {"request_by_query": by_query, "requests": {
            key: {"query_id": record["query_id"], "texts": record["texts"],
                  "origin": sparsecl.SOURCE.name if key in history else "new"} for key, record in records.items()}})
        vectors = {key: assets["historical_probe_vectors"][key] for key in history}
        new_keys = [key for key in jobs if key not in vectors]
        if new_keys:
            text_rows = [text for key in new_keys for text in records[key]["texts"]]
            encoded, probe_timing = prior.encode_cached(work, "probes", text_rows, protocol["bge_checkpoint_sha256"])
            vectors.update(zip(new_keys, encoded.reshape(len(new_keys), 4, prior.DIMENSIONS), strict=True))
        else:
            probe_timing = {}
        rankings, timing = score_all(work, inputs, assets, protocol, vectors, by_query)
        replay = compare_history(rankings, assets, by_query)
        metrics, per_query = evaluate(rankings, inputs.qrels, inputs.ids)
        summary = {"protocol": protocol, "metrics": metrics, "generation": generation,
                   "historical_top10_replay": replay, "offline_historical_top10_replay": checked,
                   "timing": {**timing, "probe_encoding": probe_timing, "elapsed_seconds_this_invocation": perf_counter() - started}}
        write_jsonl(work / "rankings.jsonl", rankings)
        write_jsonl(work / "per_query_metrics.jsonl", per_query)
        (work / "report.zh.md").write_text(render(summary), encoding="utf-8")
        names = sorted(path.relative_to(work).as_posix() for path in work.rglob("*")
                       if path.is_file() and path.name != "summary.json")
        write(work / "summary.json", {**summary, "artifacts_sha256": suite.hash_files(work, names)})
        frozen.rename_directory_noreplace(work, OUTPUT)
        prior.publish_report(OUTPUT, REPORT)
    print(f"Report: {REPORT}", flush=True)


if __name__ == "__main__":
    main()

"""Compare fixed-corpus and incremental sparse ANN retrieval with frozen positive diffusion."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
from math import isfinite, log2
import multiprocessing
import os
from pathlib import Path
import pickle
import random
from resource import RUSAGE_SELF, getrusage
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "4"

import faiss
import numpy as np
import pytrec_eval
from dotenv import dotenv_values

from memory_retrieval.api import APIClient, usage_summary
from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import ANCHORED_PROMPT_SHA256, build_knn_transition
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, fingerprint, sha256_file, write_jsonl
from memory_retrieval.encoders import FrozenEncoder, MODEL_LOCK, MODEL_ROOT, verify_assets
from memory_retrieval.sparse_ann import (ALPHA, CACHED_K, EF_CONSTRUCTION, EXACT_BLOCK, FAISS_THREADS, GRAPH_EF,
    GRAPH_K, HNSW_M, PROBE_K, SEARCH_EF, TOP_SEEDS, UPDATE_K, SparseGraph)
from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
from scripts import run_stale_v2_suite as suite
from scripts.run_stale_v2_dev_facet_coverage import load_inputs
from scripts.run_stale_v2_dev_neg_sparse_mutex import LOCKED_TEST, native_hash
from scripts.run_stale_v2_efficiency import positive_scores
from scripts.run_stale_qwen_embedding import atomic_npy


BASELINE = "50c4c464f9440f40e29192551a78bdaadc08dd92"
SOURCE_DATA = ROOT / "data/sparsecl_modified_msmarco_hotpotqa"
DATA_SHA256 = "97ff084cd3d70bddf70dc7a476d30581f69184158ad663ddb56c266175091c9c"
SEED, QUERY_COUNT, EDGE_SAMPLES, UPDATE_COUNT = 20261122, 100, 1000, 100
ENCODE_WORKERS, SHARD_ROWS, REQUEST_WORKERS, TOP_K, DIMENSIONS = 16, 1024, 8, 10, 768
EXACT, ANN_GRAPH, ANN_FULL = "sparse_exact", "ann_graph_exact_probes", "ann_graph_ann_probes"
DENSE = frozen.POSITIVE
MODES = {"dev": "stale-v2-dev-sparse-ann", "msmarco": "msmarco-sparsecl-sparse-ann-100"}
READ, WRITE, require = suite.read, suite.atomic_json, suite.require


def protocol(mode):
    import memory_retrieval.sparse_ann as sparse_ann

    return {"mode": mode, "baseline_commit": BASELINE, "implementation_sha256": {
            "runner": sha256_file(__file__), "sparse_ann": sha256_file(sparse_ann.__file__)},
            "prompt_sha256": ANCHORED_PROMPT_SHA256, "seed": SEED, "top_k": TOP_K,
            "graph": {"k": GRAPH_K, "cache_k": CACHED_K, "top_seeds": TOP_SEEDS, "alpha": ALPHA,
                      "probe_k": PROBE_K, "local_insert_k": UPDATE_K, "hnsw_m": HNSW_M,
                      "ef_construction": EF_CONSTRUCTION, "ef_graph": GRAPH_EF, "ef_search": SEARCH_EF,
                      "exact_block_rows": EXACT_BLOCK, "threads": FAISS_THREADS, "faiss": faiss.__version__,
                      "numpy": np.__version__, "graph_cosine": "FP64 accumulation, rounded to FP32"},
            "encoding_workers": ENCODE_WORKERS if mode == "msmarco" else 0,
            "encoding_shard_rows": SHARD_ROWS, "llm_workers": REQUEST_WORKERS if mode == "msmarco" else 0,
            "query_count": QUERY_COUNT if mode == "msmarco" else 30,
            "edge_sample_count": EDGE_SAMPLES if mode == "msmarco" else "all",
            "update_pairs": UPDATE_COUNT if mode == "msmarco" else 30}


def graph_files(approximate):
    return ("neighbors.npy", "similarities.npy", "index.faiss") if approximate else ("neighbors.npy", "similarities.npy")


def load_or_build_graph(directory, bank, ids, updates, approximate, signature):
    files = graph_files(approximate)
    marker = directory / "checkpoint.json"
    started = perf_counter()
    if marker.exists():
        saved = READ(marker)
        require(saved["signature"] == signature and saved["sha256"].keys() == set(files),
                f"Graph checkpoint provenance differs: {directory}")
        suite.hash_files(directory, files, saved["sha256"])
        arrays = [np.load(directory / name, mmap_mode="r", allow_pickle=False) for name in files[:2]]
        index = faiss.read_index(str(directory / "index.faiss")) if approximate else None
        graph = SparseGraph(bank, ids, approximate=approximate, reserve=updates, snapshot=(*arrays, index))
        return graph, {**saved["build"], "restore_seconds": perf_counter() - started}

    graph = SparseGraph(bank, ids, approximate=approximate, reserve=updates)
    seconds = perf_counter() - started
    build = {"total_seconds": seconds, "index_seconds": graph.index_seconds,
             "adjacency_seconds": seconds - graph.index_seconds,
             "forward_cache_bytes": graph.neighbors.nbytes + graph.similarities.nbytes}
    atomic_npy(directory / "neighbors.npy", graph.neighbors[:len(ids)])
    atomic_npy(directory / "similarities.npy", graph.similarities[:len(ids)])
    if approximate:
        pending = directory / "index.partial"
        faiss.write_index(graph.index, str(pending))
        pending.replace(directory / "index.faiss")
    WRITE(marker, {"signature": signature, "build": build, "sha256": suite.hash_files(directory, files)})
    return graph, {**build, "restore_seconds": 0.0}


def build_graphs(bank, ids, updates, directory, signature):
    signature = fingerprint({"inputs": signature, "ids": fingerprint(ids),
                             "bank": sha256(np.ascontiguousarray(bank)).hexdigest(), "reserve": updates})
    graphs, timings = [], {}
    for arm, approximate in ((EXACT, False), (ANN_GRAPH, True)):
        graph, timings[arm] = load_or_build_graph(directory / arm, bank, ids, updates, approximate, signature)
        graphs.append(graph)
    return graphs, timings


def query_rows(graphs, query_id, probes, *, exclude_id=None):
    exact, ann = graphs
    results = {}
    for arm, graph in ((EXACT, exact), (ANN_GRAPH, ann), (ANN_FULL, ann)):
        started = perf_counter()
        result = graph.retrieve(probes, approximate_probes=arm == ANN_FULL, exclude_id=exclude_id, count=TOP_K)
        seconds = perf_counter() - started
        results[arm] = {"query_id": query_id, "ranked": [graph.ids[position] for position in result.positions],
                        "scores": result.scores.tolist(), "seeds": [graph.ids[position] for position in result.seeds],
                        "retrieval_seconds": seconds, "initial_candidates": result.initial_candidates,
                        "expanded_candidates": result.expanded_candidates}
    return results


def edge_matches(graphs, sources):
    exact, ann = graphs
    hits = total = 0
    for memory_id in sources:
        true = exact.top_edges(exact.slots[memory_id])
        found = ann.top_edges(ann.slots[memory_id])
        hits += len(true & found)
        total += len(true)
    return {"rows": len(sources), "matched": hits, "exact_edges": total}


def update_graphs(graphs, bank, ids, update_ids):
    selected = set(update_ids)
    vectors = {memory_id: bank[index] for index, memory_id in enumerate(ids) if memory_id in selected}
    events, storage = [], {}
    for graph, arm in zip(graphs, (EXACT, ANN_FULL), strict=True):
        for memory_id in update_ids:
            active_receivers = len(graph.incoming[graph.slots[memory_id]])
            started = perf_counter()
            deleted = graph.delete(memory_id)
            seconds = perf_counter() - started
            events.append({"arm": arm, "operation": "delete", "memory_id": memory_id,
                           "seconds": seconds, "affected_rows": deleted, "active_top5_receivers": active_receivers})
            started = perf_counter()
            inserted = graph.insert(memory_id, vectors[memory_id])
            seconds = perf_counter() - started
            missed = graph.missed_insertions(memory_id)
            require(graph.approximate or missed == 0, f"Exact insertion missed a current Top-{GRAPH_K} edge")
            events.append({"arm": arm, "operation": "insert", "memory_id": memory_id, "seconds": seconds,
                           "affected_rows": inserted, "missed_top5_against_current_rows": missed})
        storage[arm] = graph.size - graph.active_count
    return events, storage


def verify_exact_restore(graph, directory, ids):
    require(graph.active_count == graph.size == len(ids) and graph.ids[:len(ids)].tolist() == ids,
            "The exact delete-reinsert sequence changed the live bank or its row order")
    for name, values in (("neighbors", graph.neighbors), ("similarities", graph.similarities)):
        before = np.load(directory / EXACT / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        require(np.array_equal(values[:len(ids)], before), f"Exact maintenance changed the original fresh {name}")


def compare_top10(dense, sparse):
    dense_set, sparse_set = set(dense), set(sparse)
    return {"same_order": dense == sparse, "same_ids": dense_set == sparse_set,
            "dense_only": sorted(dense_set - sparse_set), "sparse_only": sorted(sparse_set - dense_set)}


def run_dev(work, run_protocol):
    sys.addaudithook(frozen.forbid_network)
    source, selection = frozen.SOURCE, frozen.DEV_SELECTION
    selected, queries, memories, golds, test_hashes, source_protocol, hashes = load_inputs(
        source, selection, frozen.EXPERIMENTS / LOCKED_TEST)
    stage = source / "main"
    metrics, after, events, builds = [], [], [], []
    qrels, native, compatible, groups, model, files = {}, {}, {}, {}, {}, {}
    edge_audit = {"static": [], "after_updates": []}
    max_difference = 0.0
    exact_rank_checks = []
    for scene_id, (locked_query, native_id) in selected.items():
        query, = queries[scene_id]
        query_id = query["query_id"]
        gold, = golds[query_id]
        docs = [Memory.from_dict(row) for row in memories[scene_id]]
        ids = [doc.memory_id for doc in docs]
        require(query == locked_query and native_hash(docs[ids.index(native_id)].content) not in test_hashes,
                f"Unexpected Dev query or native target: {scene_id}")
        _, vectors, saved_graph, saved = frozen.load_scene(stage, hashes, query, memories[scene_id],
                                                          gold, source_protocol["llm"], model)
        bank, probes = vectors["memories"], vectors["anchored_violation_probes"]
        _, saved_scores, saved_ids = frozen.read_ranking(saved[DENSE], DENSE, query, dict.fromkeys(ids))
        started = perf_counter()
        dense_graph = build_knn_transition(bank, docs, k=GRAPH_K)
        dense_build = perf_counter() - started
        np.testing.assert_array_equal(dense_graph, saved_graph)
        started = perf_counter()
        scores = positive_scores(bank, probes, docs, dense_graph)
        dense_positions = rank(scores, docs)[:TOP_K]
        dense_seconds = perf_counter() - started
        np.testing.assert_array_equal(scores, saved_scores)
        dense_ids = [ids[index] for index in dense_positions]
        require(dense_ids == saved_ids[:TOP_K], f"Historical Top-10 differs: {scene_id}")
        metrics.append({"arm": DENSE, "query_id": query_id, "ranked": dense_ids,
                        "scores": scores[dense_positions].tolist(), "retrieval_seconds": dense_seconds})
        marker = f"scenes/{scene_id}/complete.json"
        graph_directory = work / "graphs" / scene_id
        graphs, timing = build_graphs(bank, ids, 1, graph_directory,
                                      {"protocol": fingerprint(run_protocol), "source_checkpoint": hashes[marker]})
        builds.append({"scenario_id": scene_id, DENSE: {"total_seconds": dense_build}, **timing})
        rows = query_rows(graphs, query_id, probes)
        replay = graphs[0].retrieve(probes, count=len(bank))
        difference = float(np.max(np.abs(replay.scores - saved_scores[replay.positions])))
        require(difference < frozen.SCORE_ATOL, f"Sparse exact scores differ: {scene_id}")
        max_difference = max(max_difference, difference)
        exact_ids = rows[EXACT]["ranked"]
        exact_rank_checks.append({"query_id": query_id, "scenario_id": scene_id,
                                  **compare_top10(dense_ids, exact_ids)})
        metrics.extend({"arm": arm, **row} for arm, row in rows.items())
        edge_audit["static"].append(edge_matches(graphs, ids))
        chosen = random.Random(f"{SEED}:{scene_id}").choice(sorted(ids))
        changes, _ = update_graphs(graphs, bank, ids, [chosen])
        events.extend({"scenario_id": scene_id, **event} for event in changes)
        verify_exact_restore(graphs[0], graph_directory, ids)
        edge_audit["after_updates"].append(edge_matches(graphs, ids))
        post = query_rows(graphs, query_id, probes)
        require(post[EXACT]["ranked"] == exact_ids and post[EXACT]["scores"] == rows[EXACT]["scores"],
                f"Exact maintenance changed scores or Top-10 order: {scene_id}")
        after.extend({"arm": arm, **row} for arm, row in post.items())
        qrels[query_id] = dict.fromkeys(suite.target_ids(gold), 1)
        native[query_id] = native_id
        compatible[query_id] = {doc.memory_id for doc in docs if doc.source_ref.get("augmentation_group") == "compatible"}
        groups[query_id] = query["source_ref"]["type"]
        files[marker] = hashes[marker]
    hits = sum(len(set(row["ranked"]) & qrels[row["query_id"]].keys()) for row in metrics if row["arm"] == DENSE)
    require(hits == 134, "The frozen Dev historical positive baseline must have 134/173 Top-10 hits")
    provenance = {"suite": str(source), "scene_checkpoints_sha256": files, "selection_sha256": sha256_file(selection),
                  "suite_protocol_sha256": sha256_file(source / "protocol.json"), "encoder": model,
                  "api_attempts": 0, "encoder_loads": 0, "historical_top10_verified": len(selected),
                  "max_sparse_exact_score_delta": max_difference, "exact_top10_vs_dense": exact_rank_checks,
                  "exact_maintenance_arrays_verified": len(selected)}
    return metrics, after, events, builds, edge_audit, qrels, native, compatible, groups, provenance


def load_msmarco(root=SOURCE_DATA):
    manifest = root / "manifest.json"
    require(sha256_file(manifest) == DATA_SHA256, "SparseCL dataset manifest differs")
    checks = {row["relative_path"]: row["sha256"] for row in READ(manifest)["files"]}
    bank, hashes = {}, {}
    for split in ("train", "dev", "test"):
        name = f"msmarco/msmarco_{split}_retrieval_gpt4_final.pkl"
        with BytesIO(frozen.checked_bytes(root / name, checks[name])) as stream:
            corpus, queries, qrels = (pickle.load(stream) for _ in range(3))
        bank.update(corpus)
        hashes[name] = checks[name]
    require(len(bank) == 110592 and len(queries) == 22299, "Official merged corpus or test query count differs")
    ids = sorted(bank)
    chosen = sorted(random.Random(SEED).sample(sorted(queries), QUERY_COUNT))
    selected = [{"query_id": query_id, "content": queries[query_id]} for query_id in chosen]
    require(all(query_id in bank and bank[query_id]["text"].strip() == queries[query_id].strip()
                for query_id in chosen), "Test query and same-ID corpus text do not match")
    require(all(len(qrels.get(query_id, {})) == 3 and query_id not in qrels[query_id]
                and qrels[query_id].keys() <= bank.keys() and set(qrels[query_id].values()) == {1}
                for query_id in chosen), "Unexpected selected test qrels")
    return ids, [bank[memory_id]["text"].strip() for memory_id in ids], selected, {qid: qrels[qid] for qid in chosen}, hashes


def collect_probes(work, queries, settings):
    settings = replace(settings, cache_path=work / "response_cache.sqlite3")

    def generate(query):
        query_id = query["query_id"]
        path = suite.request_path(work, suite.ANCHOR, query_id)
        payload = suite.llm_request(query, suite.ANCHOR, settings.llm_model)
        request = {"url": settings.llm_identity()["url"], "body": payload}
        key = fingerprint(request)
        events = []
        previous_seconds = 0.0
        if path.exists():
            previous = READ(path)
            if suite.validate_request(previous, query, suite.ANCHOR, settings):
                return previous
            events = previous["events"]
            previous_seconds = previous["seconds"]
            require(not any(event["status"] in {"invalid_response", "invalid_output"} for event in events),
                    f"Invalid response already recorded for {query_id}")
        client = APIClient(settings)
        record = {"query_id": query_id, "variant": suite.ANCHOR, "request": payload, "request_fingerprint": key,
                  "origin": "new", "response": None, "error": None}
        started = perf_counter()
        try:
            record["response"] = client._post(request["url"], settings.llm_api_key, payload, suite.ANCHOR)
            record["texts"] = suite.decode_texts(record["response"], suite.ANCHOR, settings.llm_model)
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            record["events"] = events + client.events
            record["seconds"] = previous_seconds + perf_counter() - started
            WRITE(path, record)
        return record

    distinct = {query["content"]: query for query in queries}
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=REQUEST_WORKERS) as pool:
        records = list(pool.map(generate, distinct.values()))
    by_content = dict(zip(distinct, records, strict=True))
    all_events = [event for record in records for event in record["events"]]
    return [by_content[query["content"]]["texts"] for query in queries], {
        **usage_summary(all_events), "logical_requests": len(records), "wall_seconds_this_invocation": perf_counter() - started,
        "sum_request_seconds": sum(record["seconds"] for record in records),
        "request_by_query": {query["query_id"]: by_content[query["content"]]["query_id"] for query in queries}}


def msmarco_settings(path):
    require(path.is_file(), "MS MARCO requires the server .env file")
    values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)

    def setting(name, default=""):
        return (values.get(name) or str(default)).strip()

    defaults = Settings()
    settings = replace(defaults, llm_base_url=setting("LLM_BASE_URL"), llm_model=setting("LLM_MODEL"),
                       llm_api_key=setting("LLM_API_KEY"), timeout=float(setting("API_TIMEOUT_SECONDS", defaults.timeout)),
                       max_retries=int(setting("API_MAX_RETRIES", defaults.max_retries)),
                       rate_limit_backoff=float(setting("API_RATE_LIMIT_BACKOFF", defaults.rate_limit_backoff)))
    settings.require(llm=True)
    require(isfinite(settings.timeout) and settings.timeout > 0 and settings.max_retries >= 0
            and isfinite(settings.rate_limit_backoff) and settings.rate_limit_backoff >= 0,
            "Invalid API transport settings in server .env")
    return settings


def init_encoder():
    global worker_encoder
    worker_encoder = FrozenEncoder("bge", MODEL_ROOT)


def encode_shard(texts):
    with redirect_stdout(StringIO()):
        items, identity, seconds = worker_encoder.encode_groups({"texts": texts})
    return items["texts"], suite.identity_without_audit(identity), seconds["texts"]


def encode_cached(work, group, texts, model_files):
    base = work / "vectors" / group
    values = np.empty((len(texts), DIMENSIONS), dtype=np.float32)
    missing, encoding_seconds = {}, 0.0
    for start in range(0, len(texts), SHARD_ROWS):
        batch = texts[start:start + SHARD_ROWS]
        path = base / f"{start:06d}.npy"
        metadata = path.with_suffix(".json")
        signature = fingerprint(batch)
        if metadata.exists():
            saved = READ(metadata)
            require(saved["text_sha256"] == signature and sha256_file(path) == saved["sha256"],
                    f"Cached BGE rows differ: {path}")
            suite.verify_model_identity(saved["encoder"], "bge", model_files)
            values[start:start + len(batch)] = suite.unit_vectors(path, (len(batch), DIMENSIONS))
            encoding_seconds += saved["encoding_seconds"]
        else:
            missing[start] = batch, path, metadata, signature
    started = perf_counter()
    if missing:
        with ProcessPoolExecutor(max_workers=min(len(missing), ENCODE_WORKERS), initializer=init_encoder,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = {pool.submit(encode_shard, row[0]): start for start, row in missing.items()}
            for finished, future in enumerate(as_completed(pending), 1):
                start = pending[future]
                batch, path, metadata, signature = missing[start]
                vectors, identity, seconds = future.result()
                suite.verify_model_identity(identity, "bge", model_files)
                atomic_npy(path, vectors)
                values[start:start + len(batch)] = suite.unit_vectors(path, (len(batch), DIMENSIONS))
                WRITE(metadata, {"text_sha256": signature, "sha256": sha256_file(path),
                                 "encoder": identity, "encoding_seconds": seconds})
                encoding_seconds += seconds
                print(f"BGE {group} shards saved: {finished}/{len(missing)}", flush=True)
    return values, {"sum_forward_seconds": encoding_seconds, "wall_seconds_this_invocation": perf_counter() - started,
                    "reused_shards": (len(texts) + SHARD_ROWS - 1) // SHARD_ROWS - len(missing)}


def run_msmarco(work, settings, run_protocol):
    ids, texts, queries, qrels, hashes = load_msmarco()
    chosen = [row["query_id"] for row in queries]
    model = MODEL_LOCK["bge"]
    model_files = verify_assets(MODEL_ROOT, [(model["directory"], model)])
    run_protocol.update({"dataset_sha256": hashes, "manifest_sha256": DATA_SHA256, "query_ids": chosen,
                         "corpus_ids_sha256": fingerprint(ids), "query_texts_sha256": fingerprint(queries),
                         "llm": {"url": settings.llm_identity()["url"], "model": settings.llm_model,
                                 "temperature": 0.0, "reasoning_effort": "none", "json_mode": True,
                                 "timeout": settings.timeout, "max_retries": settings.max_retries,
                                 "rate_limit_backoff": settings.rate_limit_backoff},
                         "bge_checkpoint_sha256": model_files})
    save_protocol(work, run_protocol)
    WRITE(work / "selection.json", {"split": "test", "seed": SEED, "query_ids": chosen,
                                    "bank_size": len(ids), "excluded_same_id_per_query": True})
    probe_texts, generation = collect_probes(work, queries, settings)
    print(f"Saved probes for {len(queries)} queries", flush=True)
    bank, bank_timing = encode_cached(work, "corpus", texts, model_files)
    probes, probe_timing = encode_cached(work, "probes", [text for row in probe_texts for text in row], model_files)
    probes = probes.reshape(len(queries), 4, DIMENSIONS)
    graph_directory = work / "graphs"
    graphs, builds = build_graphs(bank, ids, UPDATE_COUNT, graph_directory, fingerprint(run_protocol))
    print("Exact and HNSW graphs ready", flush=True)
    WRITE(work / "corpus_ids.json", ids)
    index_path = graph_directory / ANN_GRAPH / "index.faiss"
    edge_ids = random.Random(SEED).sample(ids, EDGE_SAMPLES)

    def score_all():
        return [{"arm": arm, **row} for query_id, vectors in zip(chosen, probes, strict=True)
                for arm, row in query_rows(graphs, query_id, vectors, exclude_id=query_id).items()]

    before = score_all()
    static_edges = edge_matches(graphs, edge_ids)
    update_ids = random.Random(SEED + 1).sample(ids, UPDATE_COUNT)
    events, tombstones = update_graphs(graphs, bank, ids, update_ids)
    verify_exact_restore(graphs[0], graph_directory, ids)
    after = score_all()
    require(all((old["ranked"], old["scores"]) == (new["ranked"], new["scores"])
                for old, new in zip(before, after, strict=True) if old["arm"] == EXACT),
            "Exact MS MARCO maintenance changed scores or Top-10 order")
    require(all(row["query_id"] not in row["ranked"] + row["seeds"] for row in before + after),
            "Same-ID original text leaked into the ranking or seed pool")
    edges = {"static": [static_edges], "after_updates": [edge_matches(graphs, edge_ids)]}
    provenance = {"queries": chosen, "bank_size": len(ids), "indexed_documents_per_query": len(ids) - 1,
                  "edge_sample_ids": edge_ids, "static_index_bytes": index_path.stat().st_size,
                  "corpus_vector_bytes": bank.nbytes, "tombstones_after_updates": tombstones,
                  "exact_maintenance_arrays_verified": 1,
                  "generation": generation, "encoding": {"corpus": bank_timing, "probes": probe_timing}}
    return before, after, events, [builds], edges, qrels, {}, {}, {}, provenance


def metrics(rows, qrels, native, compatible, groups, static=None):
    scope_ids = {"Overall": set(qrels)}
    for group in sorted(set(groups.values())):
        scope_ids[group] = {query_id for query_id, value in groups.items() if value == group}
    by_arm = {}
    for row in rows:
        by_query = by_arm.setdefault(row["arm"], {})
        query_id = row["query_id"]
        require(query_id not in by_query and len(set(row["ranked"])) == len(row["ranked"]) == TOP_K,
                "Duplicate query/candidate or incomplete top ranking")
        by_query[query_id] = row
    original = {(row["arm"], row["query_id"]): row["ranked"] for row in static} if static is not None else None
    result = {scope: {} for scope in scope_ids}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
    for arm, by_query in by_arm.items():
        reference_arm = DENSE if arm in (DENSE, EXACT) and DENSE in by_arm else EXACT
        reference = by_arm[reference_arm]
        require(by_query.keys() == qrels.keys(), f"Query coverage differs: {arm}")
        trec = evaluator.evaluate({qid: {doc: TOP_K - ordinal for ordinal, doc in enumerate(row["ranked"])}
                                   for qid, row in by_query.items()})
        per_query = {}
        for qid, row in by_query.items():
            relevant = [doc in qrels[qid] for doc in row["ranked"]]
            ideal = sum(1 / log2(rank + 2) for rank in range(min(TOP_K, len(qrels[qid]))))
            ndcg = sum(value / log2(rank + 2) for rank, value in enumerate(relevant)) / ideal
            require(abs(ndcg - trec[qid]["ndcg_cut_10"]) < 1e-12, f"NDCG verification failed for {qid}")
            per_query[qid] = {"hits5": sum(relevant[:5]), "hits10": sum(relevant), "ndcg10": ndcg,
                              "top10_exact": row["ranked"] == reference[qid]["ranked"],
                              "top10_overlap": len(set(row["ranked"]) & set(reference[qid]["ranked"])),
                              "native": native.get(qid) in row["ranked"],
                              "compatible": len(set(row["ranked"]) & compatible.get(qid, set()))}
            if original is not None:
                per_query[qid]["top10_unchanged_after_updates"] = row["ranked"] == original[arm, qid]
        for scope, ids in scope_ids.items():
            selected = [per_query[query_id] for query_id in ids]
            totals = {key: sum(row[key] for row in selected) for key in next(iter(per_query.values()))}
            result[scope][arm] = {**totals, "ndcg10": totals["ndcg10"] / len(ids), "queries": len(ids),
                                  "targets": sum(len(qrels[query_id]) for query_id in ids), "reference": reference_arm,
                                  "retrieval": latency([by_query[query_id]["retrieval_seconds"] for query_id in ids])}
    return result


def latency(times):
    median, tail = np.percentile(times, (50, 95))
    return {"p50_ms": float(median) * 1000, "p95_ms": float(tail) * 1000}


def summarize(before, after, events, builds, edge_audit, qrels, native, compatible, groups, provenance):
    modes = {"static": metrics(before, qrels, native, compatible, groups),
             "after_updates": metrics(after, qrels, native, compatible, groups, static=before)}
    timings = {}
    for arm in builds[0]:
        if arm != "scenario_id":
            timings[arm] = {key: sum(row[arm][key] for row in builds) for key in builds[0][arm]}
    edge_totals = {phase: {key: sum(row[key] for row in audits) for key in audits[0]}
                   for phase, audits in edge_audit.items()}
    maintenance = {}
    for arm in (EXACT, ANN_FULL):
        maintenance[arm] = {}
        for action in ("insert", "delete"):
            items = [row for row in events if row["arm"] == arm and row["operation"] == action]
            maintenance[arm][action] = {**latency([row["seconds"] for row in items]), "operations": len(items),
                                      "affected_rows": sum(row["affected_rows"] for row in items),
                                      "active_top5_receivers": sum(row.get("active_top5_receivers", 0) for row in items),
                                      "missed_top5_against_current_rows": sum(
                                          row.get("missed_top5_against_current_rows", 0) for row in items)}
    return {"metrics": modes, "build": timings, "edges": edge_totals, "maintenance": maintenance,
            "provenance": provenance, "process_peak_rss_mib": getrusage(RUSAGE_SELF).ru_maxrss / 1024}


def markdown(summary):
    mode = summary["protocol"]["mode"]
    lines = ["# 稀疏近似图与冲突检索", "", f"实验范围为 {'STALE V2 锁定 Dev 30' if mode == 'dev' else 'SparseCL 改造版 MS MARCO test 100'}。",
             "各臂共享四条探针和 BGE 向量，使用有向 Top-5、五个种子和原一步正扩散公式。"
             "近似图保留最多 20 个正余弦候补，完全近似臂每条探针先检索 100 个候选，并对种子的反向邻居补算探针分。",
             "查询耗时包含检索、精排与扩散。向量编码、LLM 请求及建库各自计时。"
             "图余弦使用 FP64 累加后转回 FP32，探针和扩散仍用 FP32。HNSW 对照以分块精确图为参考。"
             "增删计时使用现成向量。新增的漏边数以当时的近似邻接门槛全库核对，邻边召回率以精确图为参考。", ""]
    for phase, groups in summary["metrics"].items():
        for scope, arms in groups.items():
            lines.extend([f"## {'原始库' if phase == 'static' else '同序增删后'} · {scope}", "",
                          "| 方法 | R@5 | R@10 | NDCG@10 | 原生@10 | 相容席位 | 前十同序 / 对照 | 增删前后前十同序 | 查询 p50 / p95（ms） |",
                          "|---|---:|---:|---:|---:|---:|---|---:|---:|"])
            for arm, row in arms.items():
                timing = row["retrieval"]
                official = f"{row['native']}/{row['queries']}" if mode == "dev" else "—"
                compatible = row["compatible"] if mode == "dev" else "—"
                unchanged = f"{row['top10_unchanged_after_updates']}/{row['queries']}" if phase == "after_updates" else "—"
                lines.append(f"| {arm} | {row['hits5']}/{row['targets']} | {row['hits10']}/{row['targets']} | "
                             f"{row['ndcg10']:.4f} | {official} | {compatible} | "
                             f"{row['top10_exact']}/{row['queries']} / `{row['reference']}` | {unchanged} | "
                             f"{timing['p50_ms']:.3f} / {timing['p95_ms']:.3f} |")
            lines.append("")
    lines.extend(["## 构图与维护", "", "精确臂删除时立即刷新所有受影响的 Top-20 候补行。"
                  "HNSW 臂立即修复受影响的 Top-5 行，其余候补在使用时过滤。删除耗时包含这两种不同的维护工作。", "",
                  "| 方法 | 建库合计（秒） | 其中 HNSW 索引（秒） | 本次恢复（秒） | 正向候补数组（MiB） |",
                  "|---|---:|---:|---:|---:|"])
    for arm, row in summary["build"].items():
        arrays = f"{row['forward_cache_bytes'] / 2**20:.3f}" if "forward_cache_bytes" in row else "—"
        lines.append(f"| {arm} | {row['total_seconds']:.3f} | {row.get('index_seconds', 0):.3f} | "
                     f"{row.get('restore_seconds', 0):.3f} | {arrays} |")
    lines.append("")
    for phase, row in summary["edges"].items():
        lines.append(f"- {'原始库' if phase == 'static' else '增删后'}审计 {row['rows']} 行，匹配 {row['matched']}/{row['exact_edges']} 条真实 Top-5 边。")
    for arm, stats in summary["maintenance"].items():
        lines.append(f"- `{arm}` 删除 p95 {stats['delete']['p95_ms']:.3f} ms，新增 p95 {stats['insert']['p95_ms']:.3f} ms，"
                     f"删除时处理 {stats['delete']['affected_rows']} 行，其中 {stats['delete']['active_top5_receivers']} 行原先在 Top-5 内引用被删项，"
                     f"累计遗漏 {stats['insert']['missed_top5_against_current_rows']} 条应插入的 Top-5 边。")
    data = summary["provenance"]
    if mode == "msmarco":
        generation, encoding = data["generation"], data["encoding"]
        lines.append(f"- 合并库 {data['bank_size']} 条，单查询排除同 ID 原文后 {data['indexed_documents_per_query']} 条。"
                     f"请求 {generation['logical_requests']} 个，实际尝试 {generation['api_attempts']} 次，"
                     f"已知 Token {generation['known_total_tokens']} 个。")
        lines.append(f"- 本次进程语料编码 {encoding['corpus']['wall_seconds_this_invocation']:.2f} 秒，"
                     f"探针编码 {encoding['probes']['wall_seconds_this_invocation']:.2f} 秒，"
                     f"探针生成阶段 {generation['wall_seconds_this_invocation']:.2f} 秒。")
        lines.append(f"- 序列化 HNSW 索引 {data['static_index_bytes'] / 2**20:.2f} MiB，"
                     f"语料向量 {data['corpus_vector_bytes'] / 2**20:.2f} MiB。")
    else:
        checks = data["exact_top10_vs_dense"]
        lines.append(f"- {data['historical_top10_verified']} 个历史场景的原方法 Top-10 对齐。"
                     f"分块精确图与原方法前十 ID 集一致 {sum(row['same_ids'] for row in checks)}/{len(checks)}，"
                     f"前十同序 {sum(row['same_order'] for row in checks)}/{len(checks)}，"
                     f"全库候选最大分差 {data['max_sparse_exact_score_delta']:.3g}。")
    lines.append(f"- {data['exact_maintenance_arrays_verified']} 个库的精确图在删后插回后与原始重建图逐项一致，"
                 "精确臂的 Top-10 ID、顺序和分数也通过逐查询核验。")
    lines.extend([f"- 评测主进程峰值 RSS {summary['process_peak_rss_mib']:.2f} MiB，覆盖所有对照，编码子进程另计。",
                  "", "逐查询排名、种子、耗时、变更记录及 SHA-256 见运行目录。", ""])
    return "\n".join(lines)


def save_protocol(work, value):
    path = work / "protocol.json"
    if path.exists():
        require(READ(path) == value, "Saved experiment protocol differs")
    else:
        WRITE(path, value)


def publish_report(output, report):
    value = READ(output / "summary.json")
    content = frozen.checked_bytes(output / "report.zh.md", value["artifacts_sha256"]["report.zh.md"])
    frozen.publish_once(report, content)


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--resume", action="store_true", help="Reuse the same fixed checkpoints after an interruption")
    parser.add_argument("--publish-report", action="store_true", help="Publish the saved report")
    args = parser.parse_args(argv)
    require(not (args.resume and args.publish_report), "Choose one recovery option")
    output = frozen.EXPERIMENTS / MODES[args.mode]
    report = ROOT / "reports" / f"{MODES[args.mode].replace('-', '_')}.md"
    if args.publish_report:
        publish_report(output, report)
        return
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    lock = output.with_name(f".{output.name}.lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen.require_new_output(output)
        frozen.require_new_output(report)
        work = output.with_name(f".{output.name}-work")
        if args.resume:
            require(work.is_dir() and not work.is_symlink() and not any(path.is_symlink() for path in work.rglob("*")),
                    "Resume requires the existing working directory without symlinks")
        else:
            work.mkdir()
        run_protocol = protocol(args.mode)
        started = perf_counter()
        if args.mode == "dev":
            save_protocol(work, run_protocol)
            results = run_dev(work, run_protocol)
        else:
            settings = msmarco_settings(ROOT / ".env")
            results = run_msmarco(work, settings, run_protocol)
        summary = {**summarize(*results), "protocol": run_protocol, "elapsed_seconds": perf_counter() - started}
        before, after, events, builds, *_ = results
        write_jsonl(work / "rankings.jsonl", before)
        write_jsonl(work / "rankings_after_updates.jsonl", after)
        write_jsonl(work / "updates.jsonl", events)
        WRITE(work / "build_timing.json", builds)
        (work / "report.zh.md").write_text(markdown(summary), encoding="utf-8")
        names = sorted(path.relative_to(work).as_posix() for path in work.rglob("*")
                       if path.is_file() and path.name != "summary.json")
        WRITE(work / "summary.json", {**summary, "artifacts_sha256": suite.hash_files(work, names)})
        frozen.rename_directory_noreplace(work, output)
        publish_report(output, report)
    print(f"Report: {report}", flush=True)


if __name__ == "__main__":
    main()

"""Replace BGE with Qwen on the locked STALE v2 60 scenes, with no LLM calls."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass, replace
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "4")

import numpy as np
import pytrec_eval

from memory_retrieval.api import APIClient, usage_summary
from memory_retrieval.baselines import reciprocal_rank_fusion
from memory_retrieval.bipolar_graph import (ANCHORED_PROMPT_SHA256, build_knn_transition,
                                           compute_bipolar_diffusion_scores)
from memory_retrieval.config import Settings
from memory_retrieval.data import canonical_json, fingerprint, read_jsonl, sha256_file, write_jsonl
from memory_retrieval.dataset import Dataset, load_dataset
from memory_retrieval.evaluation import grouped_ranking_metrics, target_ids
from memory_retrieval.experiment import ranked_row
from memory_retrieval.sparsecl import ndcg_at_10
from scripts.run_stale_qwen_embedding import (FULL, METHODS, NAMES, atomic_json, atomic_npy,
                                              configured_dimensions, decode_embeddings, paired_statistics, read)


SOURCE = ROOT / "runs/experiments/stale-v2-60scene-bipolar-seed20261122"
OUTPUT = ROOT / "runs/experiments/stale-v2-60scene-qwen-emb-seed20261122"
MODEL, SEED, WORKERS = "qwen3-embedding-8b", 20261122, 4
RESPONSE_MODELS = (MODEL, "xop3qwen8bembedding")
GRAPH = {"k": 5, "top_seeds": 5, "alpha": 0.2, "beta": 0.3}
INPUTS = ("inputs/queries.jsonl", "inputs/memories.jsonl", "inputs/gold.jsonl",
          "selection.json", "exclusions.json", "anchored_probes.json")
GROUPS = {"Overall": "all", "T1": "T1", "T2": "T2"}
EXPECTED_TYPES = {"T1": 30, "T2": 30}
EXPECTED_MEMORIES, EXPECTED_TARGETS = 16188, 333
CUTOFFS = (3, 5, 10)


class BatchDimensionMismatch(ValueError):
    pass


@dataclass(frozen=True)
class LockedRun:
    dataset: Dataset
    texts: dict
    bm25: dict
    historical: dict
    source_hashes: dict
    package_hashes: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hashes(directory, hashes):
    for name, expected in hashes.items():
        require(sha256_file(directory / name) == expected, f"SHA256 mismatch: {directory / name}")


def load_locked_source(source):
    completion_path = source / "completion.json"
    completion = read(completion_path)
    require(completion["status"] == "complete", "The v2 source experiment is not complete")
    manifest = completion["artifacts_sha256"]
    hashes = {name: manifest[name] for name in (*INPUTS, "protocol.json", "comparison.json", "arms/bm25.jsonl")}
    hashes["completion.json"] = sha256_file(completion_path)
    verify_hashes(source, hashes)
    historical = read(source / "comparison.json")
    protocol = read(source / "protocol.json")
    require(historical["protocol"] == protocol and protocol["dataset_version"] == "v2"
            and protocol["graph"] == GRAPH and protocol["prompt_sha256"] == ANCHORED_PROMPT_SHA256,
            "The source run does not match the locked v2 protocol")
    require(protocol["input_sha256"] == {Path(name).name: hashes[name] for name in INPUTS[:3]}
            and protocol["selection_sha256"] == hashes["selection.json"]
            and protocol["exclusions_sha256"] == hashes["exclusions.json"], "Conflicting source manifests")
    package_hashes = {**protocol["code_sha256"], "model_lock.json": protocol["model_lock_sha256"]}
    verify_hashes(ROOT / "memory_retrieval", package_hashes)

    dataset = load_dataset(source / "inputs")
    selection = read(source / "selection.json")
    observed = {(query["scenario_id"], query["query_id"], query["source_ref"]["type"]) for query in dataset.queries}
    selected = {(row["scenario_id"], row["query_id"], row["type"]) for row in selection["scenarios"]}
    require(selection["seed"] == SEED and len(selection["scenarios"]) == len(selected) == len(observed)
            and observed == selected and Counter(kind for _, _, kind in observed) == EXPECTED_TYPES
            and len(dataset.groups()) == len(dataset.queries) == len(observed)
            and all(len(query_indices) == 1 for _, query_indices in dataset.groups().values())
            and len(dataset.memories) == EXPECTED_MEMORIES and sum(len(target_ids(row)) for row in dataset.gold) == EXPECTED_TARGETS,
            "Source inputs do not match the locked STALE v2 selection")
    native_ids = {row["query_id"]: row["native_memory_id"] for row in selection["scenarios"]}
    for row in dataset.gold:
        native = [mid for mid, detail in row["target_details"].items() if detail["source"] == "stale_native"]
        require(native == [native_ids[row["query_id"]]] and native[0] in target_ids(row),
                f"Wrong official M_old target: {row['query_id']}")

    probes = read(source / "anchored_probes.json")
    require(isinstance(probes, list) and len(probes) == len(dataset.queries), "Incorrect cached probe count")
    probe_texts = []
    for query, row in zip(dataset.queries, probes, strict=True):
        texts = row["violation_probes"]
        require(row["query_id"] == query["query_id"] and row["query_content"] == query["content"]
                and isinstance(texts, list) and len(texts) == 4
                and all(isinstance(text, str) and text.strip() for text in texts),
                f"Cached probes do not match query {query['query_id']}")
        probe_texts.extend(texts)
    groups = {"memories": [doc.content.strip() for doc in dataset.memories],
              "queries": [query["content"].strip() for query in dataset.queries], "violation_probes": probe_texts}
    bm25_rows = read_jsonl(source / "arms/bm25.jsonl")
    bm25 = {row["query_id"]: row["ranked_candidates"] for row in bm25_rows}
    require(len(bm25) == len(bm25_rows) and bm25.keys() == native_ids.keys(), "Invalid source BM25 query coverage")
    return LockedRun(dataset, groups, bm25, historical, hashes, package_hashes)


def make_protocol(locked, settings, dimensions):
    return {"source": str(SOURCE), "dataset_version": "v2", "seed": SEED,
            "source_artifact_sha256": locked.source_hashes, "main_package_sha256": locked.package_hashes,
            "runner_sha256": sha256_file(Path(__file__)), "prompt_sha256": ANCHORED_PROMPT_SHA256,
            "qwen_protocol_helper_sha256": sha256_file(ROOT / "scripts/run_stale_qwen_embedding.py"),
            "graph": GRAPH, "methods": METHODS, "llm_calls": 0,
            "bm25": "Original v2 scores reused for BM25 and Hybrid; serialized ranking and metrics checked exactly",
            "embedding": {**settings.embedding_identity(), "requested_dimensions": dimensions,
                          "allowed_response_models": list(RESPONSE_MODELS),
                          "batch_size": settings.embedding_batch_size, "workers": WORKERS,
                          "dtype": "float32", "normalization": "L2", "instruction_prefix": None},
            "transport": {"max_retries": settings.max_retries, "timeout_seconds": settings.timeout,
                          "rate_limit_backoff_seconds": settings.rate_limit_backoff},
            "statistics": {"test": "two-sided Wilcoxon Pratt", "bootstrap_replicates": 20000,
                           "bootstrap_seed": SEED, "overall_strata": ["T1", "T2"]}}


def encode_batch(name, offset, texts, settings, dimensions, output, *, expected_dimensions=None):
    key = f"{name}-{offset:06d}"
    metadata_path = output / "batches" / f"{key}.json"
    vector_path = output / "batches" / f"{key}.npy"
    url = settings.embedding_identity()["url"]
    payload = {"model": settings.embedding_model, "input": texts, "encoding_format": "float"}
    if dimensions is not None:
        payload["dimensions"] = dimensions
    identity = fingerprint({"url": url, "body": payload})
    required_dimensions = dimensions if dimensions is not None else expected_dimensions
    if metadata_path.exists():
        record = read(metadata_path)
        require(record["request_fingerprint"] == identity and sha256_file(vector_path) == record["vector_sha256"],
                f"Cached batch fingerprint or vector hash mismatch: {key}")
        require(record["response_model"] in RESPONSE_MODELS, f"Unexpected cached embedding response model: {key}")
        require(required_dimensions is None or record["dimensions"] == required_dimensions,
                f"Cached embedding dimension mismatch: {key}")
        return record

    client = APIClient(settings)
    stage = f"qwen_embedding_{name}"
    event_path = output / "api_events" / f"{key}.json"
    events = read(event_path) if event_path.exists() else []
    started = time.perf_counter()
    try:
        response = client._post(url, settings.embedding_api_key, payload, stage)
        try:
            model = response.get("model")
            require(model in RESPONSE_MODELS, f"Unexpected embedding response model: {model!r}")
            vectors = decode_embeddings(response, len(texts), dimensions)
            if expected_dimensions is not None and vectors.shape[1] != expected_dimensions:
                raise BatchDimensionMismatch(f"Embedding dimension changed between batches: "
                                             f"expected {expected_dimensions}, got {vectors.shape[1]}")
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as error:
            client.events.append({"stage": stage, "status": "invalid_output", "cached": None, "seconds": 0,
                                  "usage": None, "request_fingerprint": identity, "detail": str(error)})
            with closing(sqlite3.connect(settings.cache_path, timeout=30)) as db, db:
                db.execute("DELETE FROM responses WHERE key = ? AND response = ?", (identity, canonical_json(response)))
            error_type = BatchDimensionMismatch if isinstance(error, BatchDimensionMismatch) else ValueError
            raise error_type(f"{key}: {error}") from error
    finally:
        events.extend(client.events)
        atomic_json(event_path, events)

    atomic_npy(vector_path, vectors)
    record = {"group": name, "offset": offset, "texts": len(texts), "dimensions": vectors.shape[1],
              "request_fingerprint": identity, "text_sha256": fingerprint(texts),
              "vector_sha256": sha256_file(vector_path), "response_model": model,
              "usage": response.get("usage"), "wall_seconds": time.perf_counter() - started,
              "l2_max_error": float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1)))}
    atomic_json(metadata_path, record)
    return record


def encode_batches(output, texts, settings, dimensions):
    batch_size = settings.embedding_batch_size
    batches = [(name, offset, group[offset:offset + batch_size]) for name, group in texts.items()
               for offset in range(0, len(group), batch_size)]

    def encode(batch, expected_dimensions=None):
        return encode_batch(*batch, settings, dimensions, output, expected_dimensions=expected_dimensions)

    first_batch = batches[0]
    first = encode(first_batch)
    actual_dimensions = first["dimensions"]
    records = {first_batch[:2]: first}
    confirmation = None
    if dimensions is None:
        confirmation = next((batch for batch in batches[1:] if batch[2] != first_batch[2]), None)
    if confirmation is not None:
        try:
            records[confirmation[:2]] = encode(confirmation, actual_dimensions)
        except BatchDimensionMismatch as error:
            name, offset, _ = first_batch
            key = f"{name}-{offset:06d}"
            identity = first["request_fingerprint"]
            with closing(sqlite3.connect(settings.cache_path, timeout=30)) as db, db:
                db.execute("DELETE FROM responses WHERE key = ?", (identity,))
            (output / "batches" / f"{key}.json").unlink()
            (output / "batches" / f"{key}.npy").unlink()
            event_path = output / "api_events" / f"{key}.json"
            events = read(event_path)
            events.append({"stage": f"qwen_embedding_{name}", "status": "dimension_recheck", "cached": None,
                           "seconds": 0, "usage": None, "request_fingerprint": identity, "detail": str(error)})
            atomic_json(event_path, events)
            raise
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(encode, batch, actual_dimensions): batch[:2] for batch in batches[1:]
                   if batch[:2] not in records}
        try:
            for future in as_completed(futures):
                record = future.result()
                records[futures[future]] = record
                if len(records) % 25 == 0 or len(records) == len(batches):
                    print(f"Embedding batches: {len(records)}/{len(batches)}", flush=True)
        except (Exception, KeyboardInterrupt):
            for future in futures:
                future.cancel()
            raise

    vectors, audit = {}, {}
    for name, group in texts.items():
        parts = []
        for offset in range(0, len(group), batch_size):
            path = output / "batches" / f"{name}-{offset:06d}.npy"
            record = records[name, offset]
            expected = (min(batch_size, len(group) - offset), actual_dimensions)
            part = np.load(path, allow_pickle=False)
            require((record["group"], record["offset"], record["texts"]) == (name, offset, expected[0])
                    and part.shape == expected and part.dtype == np.float32
                    and sha256_file(path) == record["vector_sha256"], f"Invalid cached batch: {path}")
            parts.append(part)
        matrix = np.concatenate(parts)
        norm_error = float(np.max(np.abs(np.linalg.norm(matrix, axis=1) - 1)))
        require(np.isfinite(matrix).all() and norm_error < 1e-6, f"Invalid normalized embeddings: {name}")
        path = output / "vectors" / f"{name}.npy"
        atomic_npy(path, matrix)
        vectors[name] = matrix
        audit[name] = {"shape": list(matrix.shape), "dtype": str(matrix.dtype), "l2_max_error": norm_error,
                       "sha256": sha256_file(path)}
    response_models = sorted({row["response_model"] for row in records.values()})
    return vectors, records, {"actual_dimensions": actual_dimensions, "response_models": response_models, "vectors": audit}


def score_all(output, dataset, vectors, bm25):
    rows = {method: {} for method in METHODS}
    probes = vectors["violation_probes"].reshape(len(dataset.queries), 4, vectors["queries"].shape[1])
    for scene, (memory_indices, query_indices) in dataset.groups().items():
        docs = [dataset.memories[index] for index in memory_indices]
        bank = vectors["memories"][memory_indices]
        transition = build_knn_transition(bank, docs, k=GRAPH["k"])
        atomic_npy(output / "graphs" / f"{scene}.npy", transition)
        query_index, = query_indices
        query = dataset.queries[query_index]
        query_id = query["query_id"]
        by_id = {row["memory_id"]: row["score"] for row in bm25[query_id]}
        require(len(by_id) == len(bm25[query_id]) and by_id.keys() == {doc.memory_id for doc in docs},
                f"Invalid source BM25 candidate coverage: {query_id}")
        lexical_scores = np.array([by_id[doc.memory_id] for doc in docs], dtype=np.float64)
        require(np.isfinite(lexical_scores).all(), f"Invalid source BM25 scores: {query_id}")
        query_vector = vectors["queries"][query_index]
        dense_scores = bank @ query_vector
        scores = compute_bipolar_diffusion_scores(query_vector, probes[query_index], bank,
                                                  transition, docs, top_seeds=GRAPH["top_seeds"],
                                                  alpha=GRAPH["alpha"], beta=GRAPH["beta"])
        scores.update(bm25=lexical_scores, dense=dense_scores,
                      hybrid=reciprocal_rank_fusion(lexical_scores, dense_scores, docs))
        for method in METHODS:
            rows[method][query_id] = ranked_row(query, docs, method, scores[method])
    for method, rankings in rows.items():
        write_jsonl(output / "arms" / f"{method}.jsonl", [rankings[query["query_id"]] for query in dataset.queries])
    return rows


def evaluate(dataset, rows, historical):
    rankings = {method: {query_id: [row["memory_id"] for row in result["ranked_candidates"]]
                         for query_id, result in by_query.items()} for method, by_query in rows.items()}
    grouped = grouped_ranking_metrics(rankings, dataset.queries, dataset.gold)
    groups = {name: grouped[source_name] for name, source_name in GROUPS.items()}
    qrels = {row["query_id"]: dict.fromkeys(target_ids(row), 1) for row in dataset.gold}
    native = {row["query_id"]: {mid: 1 for mid, detail in row["target_details"].items() if detail["source"] == "stale_native"}
              for row in dataset.gold}
    banks = {scene: {dataset.memories[index].memory_id for index in memory_indices}
             for scene, (memory_indices, _) in dataset.groups().items()}
    per_query, max_error = {}, 0.0
    for method, ranking in rankings.items():
        for query in dataset.queries:
            ids = ranking[query["query_id"]]
            require(len(ids) == len(set(ids)) and set(ids) == banks[query["scenario_id"]],
                    f"Incomplete scene ranking: {method}/{query['query_id']}")
        strict = {qid: {mid: float(len(ids) - index) for index, mid in enumerate(ids)} for qid, ids in ranking.items()}
        metrics = {"ndcg_cut_10", "Rprec", "map", "recall_3", "recall_5", "recall_10"}
        trec = pytrec_eval.RelevanceEvaluator(qrels, metrics).evaluate(strict)
        trec_native = pytrec_eval.RelevanceEvaluator(native, {"recall_10"}).evaluate(strict)
        require(trec.keys() == trec_native.keys() == qrels.keys(), f"pytrec_eval coverage mismatch: {method}")
        per_query[method] = {qid: result["ndcg_cut_10"] for qid, result in trec.items()}
        for qid, targets in qrels.items():
            own = ndcg_at_10([{"query_id": qid, "conflict_old_memory_ids": targets}], {qid: ranking[qid]})
            max_error = max(max_error, abs(own - per_query[method][qid]))
        for name, group in groups.items():
            qids = [query["query_id"] for query in dataset.queries if name == "Overall" or query["source_ref"]["type"] == name]
            result = group["methods"][method]
            if method == "bm25":
                require(result == historical[GROUPS[name]]["methods"][method], f"BM25 metrics changed: {name}")
            max_error = max(max_error, abs(result["ndcg_at_10"] - np.mean([trec[qid]["ndcg_cut_10"] for qid in qids])))
            for cutoff in CUTOFFS:
                hits = sum(round(trec[qid][f"recall_{cutoff}"] * len(qrels[qid])) for qid in qids)
                observed = result["at_k"][str(cutoff)]
                require(hits == observed["hits"] and hits / group["gold_pairs"] == observed["micro_recall"],
                        f"pytrec_eval recall mismatch: {name}/{method}@{cutoff}")
            native_hits = sum(round(trec_native[qid]["recall_10"] * len(native[qid])) for qid in qids)
            require(native_hits == result["at_k"]["10"]["recall_by_source"]["stale_native"]["hits"],
                    f"pytrec_eval M_old@10 mismatch: {name}/{method}")
            result["macro_r_precision"] = float(np.mean([trec[qid]["Rprec"] for qid in qids]))
            result["map"] = float(np.mean([trec[qid]["map"] for qid in qids]))
    require(max_error < 1e-12, f"pytrec_eval NDCG@10 mismatch: {max_error}")
    return groups, per_query, {"max_ndcg_error": float(max_error), "verified_rankings": len(qrels) * len(rows),
                               "topk_and_native_hits_exact": True, "full_scene_rankings_verified": True}


def backbone_comparison(bge, qwen):
    return {name: {backbone: {method: metrics["methods"][method] for method in ("dense", FULL)}
                   for backbone, metrics in (("BGE", bge[original]), ("Qwen", qwen[name]))}
            for name, original in GROUPS.items()}


def recall_cell(row, cutoff):
    value = row["at_k"][str(cutoff)]
    return f"{value['hits']}/{value['gold_pairs']} ({value['micro_recall']:.2%})"


def native_cell(row):
    native = row["at_k"]["10"]["recall_by_source"]["stale_native"]
    return f"{native['hits']}/{native['gold_pairs']}"


def metric_table(group):
    lines = ["| 方法 | R@3 | R@5 | R@10 | NDCG@10 | Macro R-Precision | MAP | 原生 M_old@10 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        row = group["methods"][method]
        cells = [recall_cell(row, cutoff) for cutoff in CUTOFFS]
        lines.append(f"| {NAMES[method]} | {' | '.join(cells)} | {row['ndcg_at_10']:.4f} | "
                     f"{row['macro_r_precision']:.4f} | {row['map']:.4f} | {native_cell(row)} |")
    return "\n".join(lines)


def significance_table(results):
    lines = ["| 分组 | Qwen 完整方法的对照 | ΔNDCG@10 | 双侧 p | Bootstrap 95% CI | 胜/平/负 |",
             "|---|---|---:|---:|---:|---:|"]
    for group, contrasts in results.items():
        for method, row in contrasts.items():
            low, high = row["bootstrap_ci95"]
            lines.append(f"| {group} | {NAMES[method]} | {row['mean_ndcg_difference']:+.4f} | "
                         f"{row['wilcoxon_p_two_sided']:.4g} | [{low:+.4f}, {high:+.4f}] | "
                         f"{row['wins']}/{row['ties']}/{row['losses']} |")
    return "\n".join(lines)


def backbone_table(comparison):
    lines = ["| 分组 | 底座 | Dense R@10 | Dense NDCG@10 | 完整方法 R@10 | 完整方法 NDCG@10 | 完整方法原生 M_old@10 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for group, backbones in comparison.items():
        for backbone, methods in backbones.items():
            dense, full = methods["dense"], methods[FULL]
            lines.append(f"| {group} | {backbone} | {recall_cell(dense, 10)} | {dense['ndcg_at_10']:.4f} | "
                         f"{recall_cell(full, 10)} | {full['ndcg_at_10']:.4f} | {native_cell(full)} |")
    return "\n".join(lines)


def report(comparison):
    encoder, timing, usage = (comparison[key] for key in ("embedding", "timing", "usage"))
    lines = ["# STALE v2：Qwen Embedding 底座对照", "",
             "复用 seed=20261122 的 60 场景（T1/T2 各 30）、16,188 条旧记忆、333 个目标和 240 条探针；LLM 调用 0 次。",
             f"请求模型 `{encoder['model']}`，返回模型标识 `{', '.join(encoder['response_models']) or '未提供'}`，"
             f"返回维度 {encoder['actual_dimensions']}，批大小 {encoder['batch_size']}、4 并发；"
             "三类文本均无指令前缀，FP32、L2 归一化；重建 Qwen 图，沿用 k=5、Top-5 种子、α=0.2、β=0.3。",
             f"探针文件 SHA256 `{comparison['protocol']['source_artifact_sha256']['anchored_probes.json']}`，与原实验逐字节一致。",
             f"BM25 与 Hybrid 复用原 v2 的 BM25 分数；BM25 排名文件逐字节、分组指标逐项与原结果一致。`pytrec_eval` NDCG@10 最大误差："
             f"{comparison['verification']['max_ndcg_error']:.3g}。R@k 为 Micro Recall，R-Precision / AP 按场景平均。", ""]
    for name, group in comparison["groups"].items():
        lines.extend([f"## {name}（{group['queries']} 场景，{group['gold_pairs']} 目标）", "", metric_table(group), ""])
    lines.extend(["## 配对显著性", "", "双侧 Wilcoxon Pratt，未校正 p 值；场景配对 Bootstrap 20,000 次，"
                  "种子 20261122，总体保持 T1/T2 分层。", "", significance_table(comparison["significance"]), "",
                  "## BGE 与 Qwen（同场景、同探针）", "", backbone_table(comparison["backbone_comparison"]), "",
                  "## 资源与复现", "",
                  f"本次进程耗时 {timing['wall_seconds']:.2f} 秒，其中批次编码与向量组装 {timing['embedding_wall_seconds']:.2f} 秒。"
                  f"累计已记录的 API 尝试 {usage['api_attempts']} 次（失败后重新尝试的额外请求、限流和网络错误见 `comparison.json`），"
                  f"已记录成功响应的输入/总 Token 为 {usage['known_prompt_tokens']}/{usage['known_total_tokens']}；"
                  f"{usage['responses_without_usage']} 个成功响应缺少 usage。断点续跑时进程耗时不含以前的进程。", "",
                  "完整排名、向量与接口响应分别见 `arms/`、`batches/` / `vectors/` 和 `embedding_cache.sqlite3`。", ""])
    return "\n".join(lines)


def run(output, locked, settings, dimensions, protocol, started):
    atomic_json(output / "status.json", {"status": "embedding"})
    embedding_started = time.perf_counter()
    vectors, records, embedding = encode_batches(output, locked.texts, settings, dimensions)
    embedding_seconds = time.perf_counter() - embedding_started
    atomic_json(output / "status.json", {"status": "scoring_evaluation"})
    scoring_started = time.perf_counter()
    rows = score_all(output, locked.dataset, vectors, locked.bm25)
    require(sha256_file(output / "arms/bm25.jsonl") == locked.source_hashes["arms/bm25.jsonl"],
            "BM25 rankings or scores differ from the original v2 file")
    historical = locked.historical["groups"]
    groups, per_query, verification = evaluate(locked.dataset, rows, historical)
    stats = paired_statistics(locked.dataset.queries, per_query)
    significance = {name: stats[original] for name, original in GROUPS.items()}
    backbones = backbone_comparison(historical, groups)
    scoring_seconds = time.perf_counter() - scoring_started

    events_by_batch = [read(path) for path in sorted((output / "api_events").glob("*.json"))]
    events = [event for batch in events_by_batch for event in batch]
    expected_stages = {f"qwen_embedding_{name}" for name in locked.texts}
    require(all(event["stage"] in expected_stages for event in events),
            "A non-embedding API event was recorded")
    usage = usage_summary(events)
    retries = {"logical_batches": len(records),
               "additional_network_attempts": sum(max(sum(event["cached"] is False for event in batch) - 1, 0)
                                                  for batch in events_by_batch),
               "status_counts": dict(Counter(event["status"] for event in events)),
               "http_status_counts": dict(Counter(str(event["http_status"]) for event in events if event["status"] == "http_error"))}
    verify_hashes(SOURCE, locked.source_hashes)
    verify_hashes(ROOT / "memory_retrieval", locked.package_hashes)
    verify_hashes(output, {name: locked.source_hashes[name] for name in INPUTS})
    verification.update(bm25_ranks_scores_metrics_exact=True, probes_reused_exactly=True, llm_calls=0)
    timing = {"wall_seconds": time.perf_counter() - started, "embedding_wall_seconds": embedding_seconds,
              "scoring_evaluation_seconds": scoring_seconds,
              "api_attempt_seconds_sum": sum(event["seconds"] for event in events if event["cached"] is False)}
    comparison = {"protocol": protocol, "groups": groups, "per_query_ndcg": per_query,
                  "significance": significance, "backbone_comparison": backbones, "verification": verification,
                  "embedding": {**protocol["embedding"], **embedding}, "usage": usage, "api_retry_stats": retries,
                  "timing": timing, "text_counts": {name: len(texts) for name, texts in locked.texts.items()}, "llm_calls": 0}
    atomic_json(output / "comparison.json", comparison)
    (output / "report.zh.md").write_text(report(comparison), encoding="utf-8")
    atomic_json(output / "status.json", {"status": "complete"})
    print("Overall\n\n" + metric_table(groups["Overall"]) + "\n\n" + significance_table(significance)
          + "\n\n" + backbone_table(backbones) + f"\n\nSaved to {output}", flush=True)


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed .npy batches and saved embedding responses")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    if args.resume:
        require(OUTPUT.is_dir() and not OUTPUT.is_symlink(), f"No resumable output directory: {OUTPUT}")
    elif OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}; use --resume for an incomplete run")

    locked = load_locked_source(SOURCE)
    settings = replace(Settings.from_env(), cache_path=OUTPUT / "embedding_cache.sqlite3",
                       llm_base_url="", llm_api_key="", llm_model="")
    settings.require(embedding=True)
    require(settings.embedding_model == MODEL, f"Expected EMBEDDING_MODEL={MODEL}")
    dimensions = configured_dimensions()
    protocol = make_protocol(locked, settings, dimensions)
    if not args.resume:
        OUTPUT.mkdir()
    lock = OUTPUT / "execution.lock"
    require(not lock.is_symlink(), "Refusing to use a symlinked execution lock")
    with lock.open("r" if args.resume else "x") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            require(not any(path.is_symlink() for path in OUTPUT.rglob("*")), "Refusing symlinked output artifacts")
            status = OUTPUT / "status.json"
            require(not status.exists() or read(status)["status"] != "complete", "Experiment already complete")
            require(read(OUTPUT / "protocol.json") == protocol, "Resume protocol differs from the saved configuration")
        else:
            for name in INPUTS:
                path = OUTPUT / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(SOURCE / name, path)
            atomic_json(OUTPUT / "protocol.json", protocol)
        verify_hashes(OUTPUT, {name: locked.source_hashes[name] for name in INPUTS})
        try:
            run(OUTPUT, locked, settings, dimensions, protocol, started)
        except (Exception, KeyboardInterrupt) as error:
            atomic_json(OUTPUT / "status.json", {"status": "failed", "error_type": type(error).__name__})
            raise


if __name__ == "__main__":
    main()

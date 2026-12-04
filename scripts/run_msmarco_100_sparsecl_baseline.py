"""Run frozen BGE + SparseCL on the same 100 MS MARCO queries as the graph experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO
from math import isclose
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ in {"__main__", "__mp_main__"}:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "4"
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"

import faiss
import numpy as np

from memory_retrieval.sparsecl import (INITIAL_RETRIEVAL_DEPTH, SPARSECL_SCORE_FORMULA,
                                       SPARSECL_UPSTREAM_COMMIT, fused_order, score_candidates)
from scripts import run_sparse_ann_conflict_retrieval as source_run
from scripts.run_stale_v2_efficiency import build_coarse_index


read, write, require = source_run.READ, source_run.WRITE, source_run.require
suite, frozen = source_run.suite, source_run.frozen
SOURCE = frozen.EXPERIMENTS / "msmarco-sparsecl-sparse-ann-100-current-env-20261204"
OUTPUT = frozen.EXPERIMENTS / "msmarco-sparsecl-100-matched-baseline"
REPORT = ROOT / "reports" / "msmarco_sparsecl_100_matched_baseline.md"
ARM = "sparsecl_msmarco"
SPEC = source_run.MODEL_LOCK["msmarco"]
ALPHA = SPEC["alpha"]
SOURCE_ARMS = (source_run.EXACT, source_run.ANN_FULL)


def load_inputs():
    source_summary = read(SOURCE / "summary.json")
    names = ("protocol.json", "selection.json", "corpus_ids.json", "rankings.jsonl")
    artifacts = source_summary["artifacts_sha256"]
    source_hashes = suite.hash_files(SOURCE, names, artifacts)
    original = read(SOURCE / "protocol.json")
    selection = read(SOURCE / "selection.json")
    ids, texts, queries, qrels, dataset_hashes = source_run.load_msmarco()
    chosen = [query["query_id"] for query in queries]
    require(original == source_summary["protocol"] and original["dataset_sha256"] == dataset_hashes
            and original["corpus_ids_sha256"] == source_run.fingerprint(ids)
            and original["query_texts_sha256"] == source_run.fingerprint(queries)
            and selection["query_ids"] == original["query_ids"] == chosen
            and read(SOURCE / "corpus_ids.json") == ids and selection["bank_size"] == len(ids)
            and selection["excluded_same_id_per_query"] is True, "Historical dataset or sample differs")
    bank = np.empty((len(ids), source_run.DIMENSIONS), dtype=np.float32)
    for start in range(0, len(ids), source_run.SHARD_ROWS):
        prefix = f"vectors/corpus/{start:06d}"
        source_hashes.update(suite.hash_files(SOURCE, (f"{prefix}.json", f"{prefix}.npy"), artifacts))
        metadata = read(SOURCE / f"{prefix}.json")
        batch = texts[start:start + source_run.SHARD_ROWS]
        require(metadata["text_sha256"] == source_run.fingerprint(batch)
                and metadata["sha256"] == artifacts[f"{prefix}.npy"], "Historical BGE shard rows differ")
        suite.verify_model_identity(metadata["encoder"], "bge", original["bge_checkpoint_sha256"])
        bank[start:start + len(batch)] = suite.unit_vectors(SOURCE / f"{prefix}.npy", (len(batch), source_run.DIMENSIONS))
    model_files = source_run.verify_assets(source_run.MODEL_ROOT, [(SPEC["directory"], SPEC)])
    protocol = {"dataset_sha256": dataset_hashes, "selection": selection, "source_files_sha256": source_hashes,
                "source_summary_sha256": source_run.sha256_file(SOURCE / "summary.json"),
                "runner_sha256": source_run.sha256_file(__file__), "bge_checkpoint_sha256": original["bge_checkpoint_sha256"],
                "sparsecl": {"repository": SPEC["repo"], "revision": SPEC["revision"], "files_sha256": model_files,
                             "upstream_commit": SPARSECL_UPSTREAM_COMMIT, "max_length": SPEC["max_seq_length"],
                             "alpha": ALPHA, "score": SPARSECL_SCORE_FORMULA},
                "coarse": {"index": "IndexHNSWFlat/L2", "M": 64, "efConstruction": 40,
                           "efSearch": INITIAL_RETRIEVAL_DEPTH, "depth": INITIAL_RETRIEVAL_DEPTH, "faiss": faiss.__version__},
                "encoding_scope": "coarse candidate union plus same-text query rows", "llm_requests": 0}
    slots = {memory_id: slot for slot, memory_id in enumerate(ids)}
    return protocol, ids, texts, chosen, np.array([slots[qid] for qid in chosen]), qrels, bank, source_summary


def candidate_pool(index, query_vector, exclude):
    params = faiss.SearchParametersHNSW()
    params.efSearch = INITIAL_RETRIEVAL_DEPTH
    blocked = faiss.IDSelectorBatch(np.array([exclude], dtype=np.int64))
    allowed = faiss.IDSelectorNot(blocked)
    params.sel = allowed
    depth = min(index.ntotal - 1, INITIAL_RETRIEVAL_DEPTH)
    _, matches = index.search(query_vector[None], depth, params=params)
    pool, = matches
    require(len(set(pool)) == depth and np.all((0 <= pool) & (pool < index.ntotal) & (pool != exclude)),
            "Incomplete, duplicate, or leaked SparseCL candidates")
    return pool


def get_coarse(work, bank, positions):
    marker = work / "coarse.json"
    names = ("index.faiss", "coarse_rows.npy")
    if marker.is_file():
        metadata = read(marker)
        suite.hash_files(work, names, metadata["sha256"])
        pools = np.load(work / names[1], allow_pickle=False)
    else:
        print(f"Building SparseCL's BGE index over {len(bank)} documents", flush=True)
        start = perf_counter()
        index = build_coarse_index(bank)
        build_seconds = perf_counter() - start
        require(index.hnsw.efConstruction == 40 and index.metric_type == faiss.METRIC_L2,
                "SparseCL index parameters differ from protocol")
        pools, times = [], []
        for position in positions:
            start = perf_counter()
            pools.append(candidate_pool(index, bank[position], position))
            times.append(perf_counter() - start)
        pools = np.stack(pools)
        faiss.write_index(index, str(work / names[0]))
        source_run.atomic_npy(work / names[1], pools)
        metadata = {"build_seconds": build_seconds, "query_seconds": times, "sha256": suite.hash_files(work, names)}
        write(marker, metadata)
    require(pools.shape == (len(positions), INITIAL_RETRIEVAL_DEPTH)
            and len(metadata["query_seconds"]) == len(positions) and np.all(pools != positions[:, None]),
            "Cached SparseCL pool coverage differs")
    return pools, metadata


def init_encoder():
    global worker_encoder
    sys.addaudithook(frozen.forbid_network)
    worker_encoder = source_run.FrozenEncoder("msmarco", source_run.MODEL_ROOT)


def encode_batch(texts):
    with redirect_stdout(StringIO()):
        return worker_encoder.encode_groups({"texts": texts})


def encode_needed(work, texts, model_files):
    directory = work / "vectors"
    directory.mkdir(exist_ok=True)
    vectors = np.empty((len(texts), source_run.DIMENSIONS), dtype=np.float32)
    pending = {}
    for start in range(0, len(texts), source_run.SHARD_ROWS):
        batch = texts[start:start + source_run.SHARD_ROWS]
        path = directory / f"{start:06d}.npy"
        marker = path.with_suffix(".json")
        key = source_run.fingerprint(batch)
        if marker.is_file():
            saved = read(marker)
            require(saved["texts_sha256"] == key and saved["sha256"] == source_run.sha256_file(path),
                    f"SparseCL shard differs: {path}")
            suite.verify_model_identity(saved["encoder"], "msmarco", model_files)
            vectors[start:start + len(batch)] = suite.unit_vectors(path, (len(batch), source_run.DIMENSIONS))
        else:
            pending[start] = batch, path, marker, key
    if pending:
        with ProcessPoolExecutor(max_workers=min(len(pending), source_run.ENCODE_WORKERS),
                                 initializer=init_encoder, mp_context=get_context("spawn")) as pool:
            submitted = {pool.submit(encode_batch, item[0]): start for start, item in pending.items()}
            for finished, future in enumerate(as_completed(submitted), 1):
                start = submitted[future]
                batch, path, marker, key = pending[start]
                encoded, identity, timing = future.result()
                suite.verify_model_identity(identity, "msmarco", model_files)
                source_run.atomic_npy(path, encoded["texts"])
                vectors[start:start + len(batch)] = suite.unit_vectors(path, (len(batch), source_run.DIMENSIONS))
                write(marker, {"texts_sha256": key, "encoder": identity, "seconds": timing["texts"],
                               "sha256": source_run.sha256_file(path)})
                if finished % 4 == 0 or finished == len(pending):
                    print(f"SparseCL shards saved: {finished}/{len(pending)}", flush=True)
    return vectors


def rerank(bank, sparse, lookup, position, candidates):
    cosine, hoyer = score_candidates(bank[position], bank[candidates], sparse[lookup[position]], sparse[lookup[candidates]])
    order, scores = fused_order(cosine, hoyer, ALPHA)
    top = order[:source_run.TOP_K]
    return candidates[top], scores[top]


def render(summary):
    lines = ["# MS MARCO 100：同集 SparseCL 基线对比", "",
             "沿用同一批 100 条测试查询、110,592 条文档和 300 个冲突金标；每条排除同 ID 文档。"
             "SparseCL 使用官方公开的 MS MARCO 检查点，以 BGE HNSW Top-1000 召回，再用余弦＋2.19 × Hoyer 重排。"
             "权重沿用项目已锁定值，没有在这批测试查询上选择。我们的两行读取已保存的原始库结果。", "",
             "| 方法 | R@5 | R@10 | NDCG@10 |", "|---|---:|---:|---:|"]
    for arm, row in summary["metrics"].items():
        lines.append(f"| `{arm}` | {row['hits5']}/{row['targets']} | {row['hits10']}/{row['targets']} | {row['ndcg10']:.4f} |")
    lines.extend(["", "BGE 旧库向量复用；没有 LLM/API 调用。仅编码所有粗召回候选的并集及查询文本，不改变全库粗召回范围。"
                  "检索、编码与索引实测耗时分别保存在汇总，不把本次批处理时间当端到端延迟。", ""])
    return "\n".join(lines)


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--publish-report", action="store_true")
    args = parser.parse_args(argv)
    require(sum((args.check, args.resume, args.publish_report)) <= 1, "Choose one run mode")
    sys.addaudithook(frozen.forbid_network)
    if args.publish_report:
        source_run.publish_report(OUTPUT, REPORT)
        return
    with OUTPUT.with_name(f".{OUTPUT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen.require_new_output(OUTPUT)
        frozen.require_new_output(REPORT)
        started = perf_counter()
        protocol, ids, texts, chosen, positions, qrels, bank, source_summary = load_inputs()
        print(f"Verified {len(chosen)} queries, {len(ids)} corpus vectors and frozen SparseCL assets", flush=True)
        if args.check:
            return
        work = OUTPUT.with_name(f".{OUTPUT.name}-work")
        if not args.resume:
            work.mkdir(mode=0o700)
        require(work.is_dir() and not work.is_symlink() and not any(path.is_symlink() for path in work.rglob("*")),
                "Expected an isolated work directory without symlinks")
        source_run.save_protocol(work, protocol)
        pools, coarse = get_coarse(work, bank, positions)
        needed = np.unique(np.concatenate((positions, pools.ravel())))
        print(f"Encoding {len(needed)} unique candidate/query texts with SparseCL", flush=True)
        encoding_started = perf_counter()
        sparse = encode_needed(work, [texts[position] for position in needed], protocol["sparsecl"]["files_sha256"])
        encoding_seconds = perf_counter() - encoding_started
        lookup = np.full(len(ids), -1, dtype=np.int32)
        lookup[needed] = np.arange(len(needed), dtype=np.int32)
        write(work / "sparsecl_vector_rows.json", [ids[position] for position in needed])
        rows = []
        for query_id, position, candidates, coarse_seconds in zip(chosen, positions, pools, coarse["query_seconds"], strict=True):
            start = perf_counter()
            ranked, scores = rerank(bank, sparse, lookup, position, candidates)
            rows.append({"arm": ARM, "query_id": query_id, "ranked": [ids[item] for item in ranked],
                         "scores": scores.tolist(), "retrieval_seconds": coarse_seconds + perf_counter() - start})
        references = [row for row in source_run.suite.read_jsonl(SOURCE / "rankings.jsonl") if row["arm"] in SOURCE_ARMS]
        metrics = source_run.metrics([*rows, *references], qrels, {}, {}, {})["Overall"]
        for arm in SOURCE_ARMS:
            expected = source_summary["metrics"]["static"]["Overall"][arm]
            require(all(metrics[arm][key] == expected[key] for key in ("hits5", "hits10", "targets"))
                    and isclose(metrics[arm]["ndcg10"], expected["ndcg10"], abs_tol=1e-12, rel_tol=0),
                    f"Historical metrics did not replay: {arm}")
        source_run.write_jsonl(work / "rankings.jsonl", rows)
        data = {"metrics": metrics, "encoded_texts": len(needed), "sparsecl_encoding_seconds": encoding_seconds,
                "coarse_index_seconds": coarse["build_seconds"], "elapsed_seconds": perf_counter() - started}
        (work / "report.zh.md").write_text(render(data), encoding="utf-8")
        files = sorted(path.relative_to(work).as_posix() for path in work.rglob("*") if path.is_file() and path.name != "summary.json")
        write(work / "summary.json", {**data, "artifacts_sha256": suite.hash_files(work, files)})
        frozen.rename_directory_noreplace(work, OUTPUT)
        source_run.publish_report(OUTPUT, REPORT)
        print(f"Report: {REPORT}", flush=True)


if __name__ == "__main__":
    main()

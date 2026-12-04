"""Swap SparseCL checkpoints on the already frozen MS MARCO candidate pools."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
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

import numpy as np

from scripts import run_msmarco_100_sparsecl_baseline as basis


run, suite, frozen = basis.source_run, basis.suite, basis.frozen
read, write, require = basis.read, basis.write, basis.require
OUTPUT = frozen.EXPERIMENTS / "msmarco-sparsecl-100-checkpoint-transfer"
REPORT = ROOT / "reports" / "msmarco_sparsecl_100_checkpoint_transfer.md"
CHECKPOINTS = ("arguana", "hotpotqa")
LENGTH = basis.SPEC["max_seq_length"]
TOKENIZER = run.MODEL_ROOT / basis.SPEC["directory"]


def load_inputs():
    original, ids, texts, chosen, positions, qrels, bank, ours = basis.load_inputs()
    reference = basis.OUTPUT
    previous = read(reference / "summary.json")
    paths = ("protocol.json", "coarse_rows.npy", "sparsecl_vector_rows.json", "rankings.jsonl")
    hashes = suite.hash_files(reference, paths, previous["artifacts_sha256"])
    require(original == read(reference / "protocol.json"), "Published MS MARCO baseline protocol differs")
    pools = np.load(reference / "coarse_rows.npy", allow_pickle=False)
    require(pools.shape == (len(chosen), basis.INITIAL_RETRIEVAL_DEPTH)
            and np.issubdtype(pools.dtype, np.integer) and np.all((0 <= pools) & (pools < len(ids)))
            and np.all(pools != positions[:, None]) and all(len(set(pool)) == len(pool) for pool in pools),
            "Invalid published candidate pools")
    needed = np.unique(np.concatenate((positions, pools.ravel())))
    require([ids[position] for position in needed] == read(reference / "sparsecl_vector_rows.json"),
            "Published text ordering differs")
    model_identity = {}
    for name in CHECKPOINTS:
        spec = run.MODEL_LOCK[name]
        files = run.verify_assets(run.MODEL_ROOT, [(spec["directory"], spec)])
        model_identity[name] = {"repo": spec["repo"], "revision": spec["revision"], "files_sha256": files}
    protocol = {"prior_baseline": reference.name, "prior_summary_sha256": run.sha256_file(reference / "summary.json"),
                "prior_artifacts_sha256": hashes, "our_summary_sha256": original["source_summary_sha256"],
                "runner_sha256": run.sha256_file(__file__), "selection": original["selection"], "models": model_identity,
                "hoyer_tokenizer": basis.SPEC["repo"], "hoyer_tokenizer_revision": basis.SPEC["revision"],
                "max_seq_length": LENGTH, "alpha": original["sparsecl"]["alpha"],
                "score": original["sparsecl"]["score"], "coarse": original["coarse"], "llm_requests": 0}
    lookup = np.full(len(ids), -1, dtype=np.int32)
    lookup[needed] = np.arange(len(needed), dtype=np.int32)
    return protocol, ids, [texts[position] for position in needed], chosen, positions, qrels, bank, pools, lookup, previous, ours


def verify_encoder(identity, model, files):
    require(identity["max_length"] == LENGTH, "SparseCL input length changed")
    suite.verify_model_identity({**identity, "max_length": run.MODEL_LOCK[model]["max_seq_length"]}, model, files)


def init_encoder(model, files):
    from transformers import AutoTokenizer

    sys.addaudithook(frozen.forbid_network)
    encoder = run.FrozenEncoder(model, run.MODEL_ROOT)
    suite.verify_model_identity(encoder.identity, model, files)
    encoder.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    encoder.length = LENGTH
    encoder.identity["max_length"] = LENGTH
    basis.worker_encoder = encoder


def encode_model(work, model, texts, files):
    started = perf_counter()
    folder = work / model
    folder.mkdir(exist_ok=True)
    vectors = np.empty((len(texts), run.DIMENSIONS), dtype=np.float32)
    pending = {}
    for start in range(0, len(texts), run.SHARD_ROWS):
        batch = texts[start:start + run.SHARD_ROWS]
        path = folder / f"{start:06d}.npy"
        marker = path.with_suffix(".json")
        key = run.fingerprint(batch)
        if marker.is_file():
            saved = read(marker)
            require(saved["text_sha256"] == key and saved["sha256"] == run.sha256_file(path), f"Changed shard: {path}")
            verify_encoder(saved["encoder"], model, files)
            vectors[start:start + len(batch)] = suite.unit_vectors(path, (len(batch), run.DIMENSIONS))
        else:
            pending[start] = batch, path, marker, key
    if pending:
        with ProcessPoolExecutor(max_workers=min(len(pending), run.ENCODE_WORKERS), mp_context=get_context("spawn"),
                                 initializer=init_encoder, initargs=(model, files)) as pool:
            jobs = {pool.submit(basis.encode_batch, item[0]): start for start, item in pending.items()}
            for completed, future in enumerate(as_completed(jobs), 1):
                start = jobs[future]
                batch, path, marker, key = pending[start]
                encoded, identity, timing = future.result()
                verify_encoder(identity, model, files)
                run.atomic_npy(path, encoded["texts"])
                vectors[start:start + len(batch)] = suite.unit_vectors(path, (len(batch), run.DIMENSIONS))
                write(marker, {"text_sha256": key, "encoder": identity, "seconds": timing["texts"], "sha256": run.sha256_file(path)})
                if completed % 4 == 0 or completed == len(pending):
                    print(f"{model} shards saved: {completed}/{len(pending)}", flush=True)
    return vectors, perf_counter() - started


def rank_model(model, ids, chosen, positions, bank, pools, lookup, sparse):
    rows = []
    for query, position, candidates in zip(chosen, positions, pools, strict=True):
        started = perf_counter()
        ranked, scores = basis.rerank(bank, sparse, lookup, position, candidates)
        rows.append({"arm": f"sparsecl_{model}", "query_id": query, "ranked": [ids[item] for item in ranked],
                     "scores": scores.tolist(), "retrieval_seconds": perf_counter() - started})
    return rows


def render(summary):
    lines = ["# MS MARCO 100：SparseCL 跨数据集检查点对照", "",
             "复用上次的 100 条测试查询、110,592 条文档、每条固定的 BGE Top-1000 候选及 300 个金标。"
             "三个 SparseCL 臂用相同的 MS MARCO tokenizer、256 tokens 截断、余弦＋2.19 × Hoyer；只换冻结检查点。"
             "没有在测试集为外域检查点重新选权重，因此结果不是它们重新校准后的最佳性能。", "",
             "| 方法 | R@5 | R@10 | NDCG@10 | 首位命中查询 | NDCG 差值（各臂减 MS MARCO） |",
             "|---|---:|---:|---:|---:|---:|"]
    metric = summary["metrics"]
    for arm in (basis.ARM, *(f"sparsecl_{name}" for name in CHECKPOINTS), run.EXACT, run.ANN_FULL):
        row = metric[arm]
        diff = row['ndcg10'] - metric[basis.ARM]['ndcg10']
        lines.append(f"| `{arm}` | {row['hits5']}/{row['targets']} | {row['hits10']}/{row['targets']} | "
                     f"{row['ndcg10']:.4f} | {row['first_hit']}/{row['queries']} | {diff:+.4f} |")
    lines.extend(["", "MS MARCO 检查点及我们的两臂由已发布排名逐条重算指标；不重新建索引或生成探针。"
                  "仅两个外域检查点执行本地推理。耗时口径不同，不用于比较端到端延迟。", ""])
    return "\n".join(lines)


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("--check", "--resume", "--publish-report"):
        modes.add_argument(mode, action="store_true")
    args = parser.parse_args(argv)
    sys.addaudithook(frozen.forbid_network)
    if args.publish_report:
        run.publish_report(OUTPUT, REPORT)
        return
    with OUTPUT.with_name(f".{OUTPUT.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen.require_new_output(OUTPUT)
        frozen.require_new_output(REPORT)
        started = perf_counter()
        protocol, ids, texts, chosen, positions, qrels, bank, pools, lookup, previous, ours = load_inputs()
        print(f"Verified {len(chosen)} queries, {len(ids)} documents, fixed {pools.shape[1]} candidates per query, "
              f"alpha={protocol['alpha']} and shared tokenizer (max={LENGTH})", flush=True)
        if args.check:
            return
        work = OUTPUT.with_name(f".{OUTPUT.name}-work")
        if not args.resume:
            work.mkdir(mode=0o700)
        require(work.is_dir() and not work.is_symlink() and not any(path.is_symlink() for path in work.rglob("*")),
                "Expected an isolated work directory without symlinks")
        run.save_protocol(work, protocol)
        print(f"Encoding {len(texts)} texts per checkpoint with {run.ENCODE_WORKERS} workers per model", flush=True)
        rows, timings = [], {}
        with ThreadPoolExecutor(max_workers=len(CHECKPOINTS)) as pool:
            futures = {pool.submit(encode_model, work, name, texts, protocol["models"][name]["files_sha256"]): name
                       for name in CHECKPOINTS}
            for future in as_completed(futures):
                name = futures[future]
                sparse, timings[name] = future.result()
                rows.extend(rank_model(name, ids, chosen, positions, bank, pools, lookup, sparse))
                print(f"Saved scores in memory for {name}: {len(chosen)} queries", flush=True)
        rows.sort(key=lambda row: (row["arm"], row["query_id"]))
        references = [row for row in suite.read_jsonl(basis.SOURCE / "rankings.jsonl") if row["arm"] in basis.SOURCE_ARMS]
        references += suite.read_jsonl(basis.OUTPUT / "rankings.jsonl")
        metrics = run.metrics([*rows, *references], qrels, {}, {}, {})["Overall"]
        for arm, expected in ((basis.ARM, previous["metrics"][basis.ARM]),
                              *((name, ours["metrics"]["static"]["Overall"][name]) for name in basis.SOURCE_ARMS)):
            require(all(metrics[arm][key] == expected[key] for key in ("hits5", "hits10", "targets"))
                    and isclose(metrics[arm]["ndcg10"], expected["ndcg10"], abs_tol=1e-12, rel_tol=0),
                    f"Published metrics did not replay: {arm}")
        for arm, metric in metrics.items():
            metric["first_hit"] = sum(row["ranked"][0] in qrels[row["query_id"]]
                                      for row in [*rows, *references] if row["arm"] == arm)
        run.write_jsonl(work / "rankings.jsonl", rows)
        summary = {"metrics": metrics, "encoded_texts_per_checkpoint": len(texts), "encode_seconds": timings,
                   "elapsed_seconds": perf_counter() - started}
        (work / "report.zh.md").write_text(render(summary), encoding="utf-8")
        names = sorted(path.relative_to(work).as_posix() for path in work.rglob("*") if path.is_file() and path.name != "summary.json")
        write(work / "summary.json", {**summary, "artifacts_sha256": suite.hash_files(work, names)})
        frozen.rename_directory_noreplace(work, OUTPUT)
        run.publish_report(OUTPUT, REPORT)
        print(f"Report: {REPORT}", flush=True)


if __name__ == "__main__":
    main()

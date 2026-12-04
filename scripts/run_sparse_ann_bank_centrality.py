"""Replay the frozen bank-centrality scorer on the prior sparse ANN benchmarks."""

import argparse
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "4"
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"

import numpy as np

from memory_retrieval.data import fingerprint, sha256_file, write_jsonl
from memory_retrieval.sparse_ann import SparseGraph
from scripts import run_sparse_ann_conflict_retrieval as previous


frozen, suite, require = previous.frozen, previous.suite, previous.require
EXACT, ANN_GRAPH, ANN_FULL = previous.EXACT, previous.ANN_GRAPH, previous.ANN_FULL
ARMS = (EXACT, ANN_GRAPH, ANN_FULL)
VARIANTS = {"original": False, "calibrated": True}
SOURCES = {
    "dev": ("stale-v2-dev-sparse-ann", "cb59606bccf6e4362c8aa7b714a653eee3781acd03d9bb44dbb5f556eff8e7f9"),
    "msmarco": ("msmarco-sparsecl-sparse-ann-100-current-env-20261204",
                "edc1172f6fce9f81c46b95802e4cdf5bc76ff2146130b21d09d9f90f23aa0958"),
}
RUNS = {"dev": "stale-v2-dev-sparse-ann-bank-centrality", "msmarco": "msmarco-100-sparse-ann-bank-centrality"}
DEV_ARM = "global_centrality_g10_post"
DEV_RANKINGS_SHA256 = "ff5a72aa5cf2d3f4b95b25f02cfa01c891277e250b6884f160b6e0548a0a425f"


def read_asset(source, hashes, name):
    return frozen.checked_bytes(source / name, hashes[name])


def restore_graphs(source, hashes, prefix, bank, ids, reserve):
    graphs = []
    for arm in (EXACT, ANN_GRAPH):
        approximate = arm == ANN_GRAPH
        folder = f"{prefix}/{arm}"
        files = previous.graph_files(approximate)
        suite.hash_files(source, (f"{folder}/{name}" for name in files), hashes)
        arrays = [np.load(source / folder / name, mmap_mode="r", allow_pickle=False) for name in files[:2]]
        index = previous.faiss.read_index(str(source / folder / "index.faiss")) if approximate else None
        graphs.append(SparseGraph(bank, ids, approximate=approximate, reserve=reserve, snapshot=(*arrays, index)))
    return graphs


def score_query(graphs, query_id, probes, exclude_id=None):
    exact, ann = graphs
    rows = {variant: [] for variant in VARIANTS}
    for arm, graph in ((EXACT, exact), (ANN_GRAPH, ann), (ANN_FULL, ann)):
        for variant, calibrated in VARIANTS.items():
            started = perf_counter()
            result = graph.retrieve(probes, approximate_probes=arm == ANN_FULL, calibrate_centrality=calibrated,
                                    exclude_id=exclude_id, count=previous.TOP_K)
            elapsed = perf_counter() - started
            ranked, seeds = graph.ids[result.positions].tolist(), graph.ids[result.seeds].tolist()
            require(exclude_id not in ranked + seeds, f"Excluded ID was retrieved: {query_id}/{arm}")
            rows[variant].append({"arm": arm, "query_id": query_id, "ranked": ranked, "scores": result.scores.tolist(),
                                  "seeds": seeds, "retrieval_seconds": elapsed, "initial_candidates": result.initial_candidates,
                                  "expanded_candidates": result.expanded_candidates})
    return rows


def verify_exact_update(before, after):
    def exact_rows(rows):
        return {row["query_id"]: (row["ranked"], row["scores"], row["seeds"]) for row in rows if row["arm"] == EXACT}

    require(exact_rows(before) == exact_rows(after), "Delete/reinsert changed calibrated exact scores, ranking or seeds")


def dev_run(source, summary):
    selected, queries, memories, golds, _, protocol, scene_hashes = previous.load_inputs(
        frozen.SOURCE, frozen.DEV_SELECTION, frozen.EXPERIMENTS / previous.LOCKED_TEST)
    prior = summary["provenance"]
    require(prior["selection_sha256"] == sha256_file(frozen.DEV_SELECTION)
            and prior["suite_protocol_sha256"] == sha256_file(frozen.SOURCE / "protocol.json")
            and prior["scene_checkpoints_sha256"] == {f"scenes/{scene}/complete.json": scene_hashes[f"scenes/{scene}/complete.json"]
                                                      for scene in selected}, "Dev vectors or scenarios differ from the prior ANN run")
    saved = frozen.checked_bytes(frozen.EXPERIMENTS / "stale-v2-dev-bank-centrality" / "arms" / f"{DEV_ARM}.jsonl",
                                 DEV_RANKINGS_SHA256)
    reference = {row["query_id"]: row for row in map(json.loads, saved.splitlines())}
    require(len(reference) == len(selected), "Incomplete calibrated Dev reference")
    before, after = ({variant: [] for variant in VARIANTS} for _ in range(2))
    updates = []
    qrels, native, compatible, groups, model = {}, {}, {}, {}, {}
    max_delta = 0.0
    for scene_id, (query, native_id) in selected.items():
        query_id = query["query_id"]
        gold, = golds[query_id]
        require(queries[scene_id] == [query], f"Dev query differs: {scene_id}")
        docs = [previous.Memory.from_dict(row) for row in memories[scene_id]]
        ids = [doc.memory_id for doc in docs]
        _, vectors, _, _ = frozen.load_scene(frozen.SOURCE / "main", scene_hashes, query, memories[scene_id], gold,
                                             protocol["llm"], model)
        bank, probes = vectors["memories"], vectors["anchored_violation_probes"]
        _, scores, order = frozen.read_ranking([reference[query_id]], DEV_ARM, query, dict.fromkeys(ids))
        graphs = restore_graphs(source, summary["artifacts_sha256"], f"graphs/{scene_id}", bank, ids, 1)
        rows = score_query(graphs, query_id, probes)
        replay = graphs[0].retrieve(probes, calibrate_centrality=True, count=len(bank))
        delta = float(np.max(np.abs(replay.scores - scores[replay.positions])))
        require(delta < frozen.SCORE_ATOL and rows["calibrated"][0]["ranked"] == order[:previous.TOP_K],
                f"Calibrated exact scores or Top-10 differ from the locked Dev reference: {scene_id} (max score delta {delta:g})")
        max_delta = max(max_delta, delta)
        for variant in VARIANTS:
            before[variant].extend(rows[variant])
        chosen = random.Random(f"{previous.SEED}:{scene_id}").choice(sorted(ids))
        events, _ = previous.update_graphs(graphs, bank, ids, [chosen])
        updates.extend({"scenario_id": scene_id, **event} for event in events)
        previous.verify_exact_restore(graphs[0], source / "graphs" / scene_id, ids)
        post = score_query(graphs, query_id, probes)
        for variant in VARIANTS:
            after[variant].extend(post[variant])
        qrels[query_id] = dict.fromkeys(suite.target_ids(gold), 1)
        native[query_id] = native_id
        compatible[query_id] = {doc.memory_id for doc in docs if doc.source_ref.get("augmentation_group") == "compatible"}
        groups[query_id] = query["source_ref"]["type"]
    return before, after, updates, qrels, native, compatible, groups, {"dev_reference_sha256": DEV_RANKINGS_SHA256,
                                                                      "max_dev_exact_score_delta": max_delta}


def read_vectors(source, hashes, protocol, group, texts):
    vectors = np.empty((len(texts), previous.DIMENSIONS), dtype=np.float32)
    for start in range(0, len(texts), previous.SHARD_ROWS):
        prefix = f"vectors/{group}/{start:06d}"
        batch = texts[start:start + previous.SHARD_ROWS]
        metadata = json.loads(read_asset(source, hashes, f"{prefix}.json"))
        name = f"{prefix}.npy"
        require(metadata["text_sha256"] == fingerprint(batch) and metadata["sha256"] == hashes[name],
                f"BGE rows differ: {prefix}")
        suite.hash_files(source, (name,), hashes)
        suite.verify_model_identity(metadata["encoder"], "bge", protocol["bge_checkpoint_sha256"])
        vectors[start:start + len(batch)] = suite.unit_vectors(source / name, (len(batch), previous.DIMENSIONS))
    return vectors


def msmarco_run(source, summary):
    protocol, hashes = summary["protocol"], summary["artifacts_sha256"]
    ids, texts, queries, qrels, dataset_hashes = previous.load_msmarco()
    chosen = [query["query_id"] for query in queries]
    selection = json.loads(read_asset(source, hashes, "selection.json"))
    require(dataset_hashes == protocol["dataset_sha256"] and chosen == protocol["query_ids"] == selection["query_ids"]
            and fingerprint(ids) == protocol["corpus_ids_sha256"] and fingerprint(queries) == protocol["query_texts_sha256"]
            and ids == json.loads(read_asset(source, hashes, "corpus_ids.json"))
            and selection["bank_size"] == len(ids) and selection["excluded_same_id_per_query"] is True,
            "Prior MS MARCO selection or corpus differs")
    model = protocol["llm"]["model"]
    request_ids = summary["provenance"]["generation"]["request_by_query"]
    probe_texts = []
    for query in queries:
        path = suite.request_path(source, suite.ANCHOR, request_ids[query["query_id"]])
        record = json.loads(read_asset(source, hashes, path.relative_to(source).as_posix()))
        payload = suite.llm_request(query, suite.ANCHOR, model)
        probes = suite.decode_texts(record["response"], suite.ANCHOR, model)
        require(record["request"] == payload and record["texts"] == probes and len(probes) == 4
                and record["request_fingerprint"] == fingerprint({"url": protocol["llm"]["url"], "body": payload}),
                f"Prior probes differ: {query['query_id']}")
        probe_texts.extend(probes)
    bank = read_vectors(source, hashes, protocol, "corpus", texts)
    probes = read_vectors(source, hashes, protocol, "probes", probe_texts).reshape(len(queries), 4, previous.DIMENSIONS)
    graphs = restore_graphs(source, hashes, "graphs", bank, ids, previous.UPDATE_COUNT)
    print(f"Restored prior MS MARCO graphs and vectors for {len(queries)} queries", flush=True)

    def score_all():
        scores = {variant: [] for variant in VARIANTS}
        for query_id, query_probes in zip(chosen, probes, strict=True):
            rows = score_query(graphs, query_id, query_probes, exclude_id=query_id)
            for variant in VARIANTS:
                scores[variant].extend(rows[variant])
        return scores

    before = score_all()
    update_ids = random.Random(previous.SEED + 1).sample(ids, previous.UPDATE_COUNT)
    updates, _ = previous.update_graphs(graphs, bank, ids, update_ids)
    previous.verify_exact_restore(graphs[0], source / "graphs", ids)
    return before, score_all(), updates, qrels, {}, {}, {}, {"query_ids": chosen, "bank_size": len(bank)}


def replay_history(source, hashes, name, rows):
    archived = [row for row in map(json.loads, read_asset(source, hashes, name).splitlines()) if row["arm"] in ARMS]
    history = {(row["arm"], row["query_id"]): row["ranked"] for row in archived}
    require(len(history) == len(archived) == len(rows) and history.keys() == {(row["arm"], row["query_id"]) for row in rows},
            f"Historical query or arm coverage differs: {name}")
    return {arm: sum(row["ranked"] == history[arm, row["query_id"]] for row in rows if row["arm"] == arm) for arm in ARMS}


def render(summary):
    dev = summary["protocol"]["mode"] == "dev"
    scope = "STALE V2 Dev 30" if dev else "改造版 MS MARCO 100"
    lines = [f"# {scope} 库内中心性校准复测", "",
             "使用已保存的探针、BGE 向量及构图快照。按可检索旧库计算均值，按校准分选取正扩散种子。"
             "Faiss 候选由减去库均值后的探针通过内积检索，扩散新增候选也按同一公式计分。"
             "每个实现的原方法和校准版在同一图实例上配对计分，耗时从已有向量和图起算。", ""]
    for phase, groups in summary["metrics"].items():
        for group, arms in groups.items():
            lines += [f"## {'原始库' if phase == 'static' else '同序增删后'} · {group}", "",
                      "| 实现 | Recall@10 原 → 校准 | NDCG@10 原 → 校准 | 原生@10 原 → 校准 | 校准与分块精确前十同序 | 查询 p50 原 → 校准（ms） |",
                      "|---|---:|---:|---:|---:|---:|"]
            for arm, current in arms.items():
                old = summary["matched_original_metrics"][phase][group][arm]
                native = f"{old['native']} → {current['native']}" if dev else "—"
                prior_p50, current_p50 = old["retrieval"]["p50_ms"], current["retrieval"]["p50_ms"]
                lines.append(f"| `{arm}` | {old['hits10']}/{old['targets']} → {current['hits10']}/{current['targets']} | "
                             f"{old['ndcg10']:.4f} → {current['ndcg10']:.4f} | {native} | "
                             f"{current['top10_exact']}/{current['queries']} | {prior_p50:.3f} → {current_p50:.3f} |")
            lines.append("")
    lines.append("本次原方法与历史排名的前十同序数见 `historical_top10_replay`。")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=RUNS)
    parser.add_argument("--publish-report", action="store_true", help="Publish the completed run's saved report")
    args = parser.parse_args(argv)
    sys.addaudithook(frozen.forbid_network)
    mode = args.mode
    output = frozen.EXPERIMENTS / RUNS[mode]
    report = ROOT / "reports" / f"{RUNS[mode].replace('-', '_')}.md"
    if args.publish_report:
        previous.publish_report(output, report)
        return
    frozen.require_new_output(output)
    frozen.require_new_output(report)
    old_name, old_digest = SOURCES[mode]
    source = frozen.EXPERIMENTS / old_name
    original = json.loads(frozen.checked_bytes(source / "summary.json", old_digest))
    protocol = previous.protocol(mode)
    require(original["protocol"]["mode"] == mode
            and original["protocol"]["graph"] == protocol["graph"]
            and original["protocol"]["prompt_sha256"] == protocol["prompt_sha256"], "Previous graph or prompt protocol differs")
    protocol["implementation_sha256"]["centrality_runner"] = sha256_file(__file__)
    protocol["centrality_gamma"] = 1.0
    protocol["encoding_workers"] = protocol["llm_workers"] = 0
    started = perf_counter()
    run = dev_run if mode == "dev" else msmarco_run
    before, after, updates, qrels, native, compatible, groups, checks = run(source, original)
    metrics = {}
    for variant in VARIANTS:
        verify_exact_update(before[variant], after[variant])
        metrics[variant] = {"static": previous.metrics(before[variant], qrels, native, compatible, groups),
                            "after_updates": previous.metrics(after[variant], qrels, native, compatible, groups,
                                                              static=before[variant])}
    historical_replay = {phase: replay_history(source, original["artifacts_sha256"], name, rows["original"])
                         for phase, name, rows in (("static", "rankings.jsonl", before),
                                                   ("after_updates", "rankings_after_updates.jsonl", after))}
    summary = {"protocol": protocol, "source": str(source), "source_summary_sha256": old_digest, "verification": checks,
               "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0,
               "metrics": metrics["calibrated"], "matched_original_metrics": metrics["original"],
               "historical_metrics": original["metrics"], "historical_build": original["build"],
               "historical_top10_replay": historical_replay,
               "elapsed_seconds": perf_counter() - started}
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as folder:
        staged = Path(folder) / "results"
        staged.mkdir()
        write_jsonl(staged / "rankings.jsonl", before["calibrated"])
        write_jsonl(staged / "rankings_after_updates.jsonl", after["calibrated"])
        write_jsonl(staged / "original_rankings.jsonl", before["original"])
        write_jsonl(staged / "original_rankings_after_updates.jsonl", after["original"])
        write_jsonl(staged / "updates.jsonl", updates)
        (staged / "report.zh.md").write_text(render(summary), encoding="utf-8")
        artifacts = suite.hash_files(staged, sorted(path.name for path in staged.iterdir()))
        previous.WRITE(staged / "summary.json", {**summary, "artifacts_sha256": artifacts})
        frozen.rename_directory_noreplace(staged, output)
    previous.publish_report(output, report)
    print(f"Report: {report}", flush=True)


if __name__ == "__main__":
    main()

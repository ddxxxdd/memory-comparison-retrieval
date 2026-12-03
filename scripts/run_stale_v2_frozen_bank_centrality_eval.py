"""Evaluate the single frozen STALE V2 bank-centrality candidate from cached vectors."""

import argparse
from collections import Counter
from io import BytesIO
import os
from pathlib import Path
import re
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np

from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import build_knn_transition, validate_anchored_probe_structure
from memory_retrieval.data import fingerprint, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import load_dataset
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
from scripts import run_stale_v2_dev_bank_centrality as dev
from scripts import run_stale_v2_suite as suite
from scripts.run_stale_v2_dev_neg_sparse_mutex import LOCKED_TEST, native_hash
from scripts.summarize_stale_v2_paper_evidence import BOOTSTRAPS, SEED, aggregate, paired_statistics, per_scene_metrics


OUTPUT = frozen.EXPERIMENTS / "stale-v2-frozen-bank-centrality-eval"
REPORT = ROOT / "reports/stale_v2_frozen_bank_centrality_eval.md"
DEV_SUMMARY = frozen.EXPERIMENTS / "stale-v2-dev-bank-centrality/summary.json"
DEV_SUMMARY_SHA256 = "1cee08fb7eb75b74a4672dc1375a793d47d5ef63ccb8a8d4fb14cf3b615e63ad"
DEV_SCORER_SHA256 = "fe8abc86138578ced71ba38004d9fec41e09003c7488d7aa3b4ccbc495d77828"
BASE = ROOT / "data/stale_scenarios_v2/base"
QWEN = frozen.EXPERIMENTS / "stale-v2-60scene-qwen-emb-seed20261122"
QWEN_PUBLISHED_SHA256 = "87c5286ae3c454620e914941157283ca3ee04622d6ac62389e7f744e513e7dc5"
QWEN_VECTOR_GROUPS = ("memories", "queries", "violation_probes")
PROBES, POSITIVE = frozen.PROBES, frozen.POSITIVE
PRE, POST = "global_centrality_g10_pre", "global_centrality_g10_post"
ARMS = (PROBES, POSITIVE, PRE, POST)
CONTROLS = (PROBES, POSITIVE)
CONTRASTS = ((POST, POSITIVE), (PRE, POSITIVE))
GROUPS = ("Overall", "T1", "T2")
CLASSES = ("gold", "compatible", "history")
GAMMA, GRAPH_K, TOP_SEEDS, ALPHA, TOP_K = 1.0, 5, 5, 0.2, 10
SCOPE = "frozen_bank_centrality_stale_v2"
require = frozen.require


def unique_index(rows, key):
    indexed = {row[key]: row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate {key}")
    return indexed


def check_corpus(dataset, types, memories, targets):
    query_types = Counter(query["source_ref"]["type"] for query in dataset.queries)
    require(query_types == types and len(dataset.groups()) == len(dataset.queries)
            and len(dataset.memories) == memories and len(dataset.gold) == len(dataset.queries)
            and sum(len(suite.target_ids(row)) for row in dataset.gold) == targets
            and all(len(indices) == 1 for _, indices in dataset.groups().values())
            and all(re.fullmatch(r"[A-Za-z0-9_-]+", query[key])
                    for query in dataset.queries for key in ("query_id", "scenario_id")),
            "Frozen corpus size or scene isolation differs")
    for gold in dataset.gold:
        details = gold["target_details"]
        require(set(suite.target_ids(gold)) == details.keys()
                and sum(detail["source"] == "stale_native" for detail in details.values()) == 1
                and all(detail["source"] in frozen.SOURCES for detail in details.values()),
                f"Invalid frozen target sources: {gold['query_id']}")


def split_queries(queries, dev_scene_ids):
    by_scene = unique_index(queries, "scenario_id")
    unique_index(queries, "query_id")
    require(Counter(query["source_ref"]["type"] for query in queries) == {"T1": 200, "T2": 200}
            and dev_scene_ids <= by_scene.keys()
            and Counter(by_scene[scene]["source_ref"]["type"] for scene in dev_scene_ids) == {"T1": 15, "T2": 15},
            "Locked Dev split or T1/T2 coverage differs")
    all_ids = {query["query_id"] for query in queries}
    dev_ids = {by_scene[scene]["query_id"] for scene in dev_scene_ids}
    return {"holdout370": all_ids - dev_ids, "all400": all_ids}


def base_positions(augmented, native):
    index = {doc.memory_id: position for position, doc in enumerate(augmented)}
    native_ids = {doc.memory_id for doc in native}
    non_synthetic = {doc.memory_id for doc in augmented if doc.source_ref["record_type"] != "synthetic"}
    kinds = Counter(doc.source_ref["record_type"] for doc in native)
    require(len(index) == len(augmented) and len(native_ids) == len(native) and native_ids == non_synthetic
            and kinds["M_old"] == 1 and not (kinds.keys() - {"M_old", "history"}),
            "Base bank is not exactly the non-synthetic bank")
    positions = [index[doc.memory_id] for doc in native]
    require(all(augmented[position] == doc for position, doc in zip(positions, native, strict=True)),
            "Base memory content or provenance differs from the cached bank")
    return positions


def score_scene(query_id, scene_id, memory_ids, bank, probes, transition=None):
    """Score using only scene-local vectors, graph and tie-breaking IDs."""
    docs = [SimpleNamespace(memory_id=memory_id) for memory_id in memory_ids]
    query = {"query_id": query_id, "scenario_id": scene_id}
    require(len(docs) == len(bank) == len(set(memory_ids)) and probes.shape == (4, bank.shape[1]),
            f"Vector and ID alignment differs: {scene_id}")
    if transition is None:
        transition = build_knn_transition(bank, docs, k=GRAPH_K)
    initial = dev.max_probe_cosine(bank, probes)
    old_seeds = rank(initial, docs)[:TOP_SEEDS]
    old_values = np.zeros_like(initial)
    old_values[old_seeds] = initial[old_seeds]
    positive = (1 - ALPHA) * initial + ALPHA * (transition @ old_values)
    centrality = bank @ bank.mean(axis=0, dtype=np.float64)
    calibrated = dev.calibrate(initial, centrality, GAMMA)
    new_seeds, new_values, _, final = dev.diffuse(calibrated, transition, docs)
    rows = {arm: ranked_row(query, docs, arm, scores)
            for arm, scores in zip(ARMS, (initial, positive, calibrated, final), strict=True)}
    trace = dict(query)
    for arm, seeds, scores, values in ((POSITIVE, old_seeds, initial, old_values),
                                        (POST, new_seeds, calibrated, new_values)):
        trace[arm] = [{"memory_id": memory_ids[position], "initial_score": float(scores[position]),
                       "seed_value": float(values[position]),
                       "clipped_nonpositive": bool(arm == POST and scores[position] <= 0)} for position in seeds]
    return rows, trace


def check_baselines(rows, published, checkpoint=None):
    for arm in CONTROLS:
        row = rows[arm]
        saved = published[arm][row["query_id"]]
        require(row == saved and (checkpoint is None or checkpoint[arm] == [saved]),
                f"Historical baseline mismatch (score or full rank order): {row['query_id']}/{arm}")


def load_controls(directory, hashes):
    controls = {}
    for arm in CONTROLS:
        name = f"arms/{arm}.jsonl"
        suite.hash_files(directory, (name,), hashes)
        controls[arm] = unique_index(read_jsonl(directory / name), "query_id")
    return controls


def collect_bge():
    locked = frozen.load_selection(frozen.DEV_SELECTION)
    suite.verify_files(Path(dev.__file__).parent, {Path(dev.__file__).name: DEV_SCORER_SHA256})
    suite.hash_files(DEV_SUMMARY.parent, ("summary.json",), {"summary.json": DEV_SUMMARY_SHA256})
    decision = suite.read(DEV_SUMMARY)
    require(set(decision["scenario_ids"]) == locked.keys()
            and decision["selection_sha256"] == frozen.DEV_SELECTION_SHA256
            and decision["prompt_sha256"] == frozen.PROMPT_SHA256
            and (dev.TOP_SEEDS, dev.ALPHA) == (TOP_SEEDS, ALPHA)
            and decision["parameters"]["graph_k"] == GRAPH_K
            and decision["parameters"]["top_seeds"] == TOP_SEEDS and decision["parameters"]["alpha"] == ALPHA
            and decision["parameters"]["global_gammas"]["global_centrality_g10"] == GAMMA
            and decision["parameters"]["clip_nonpositive_seeds"] is True,
            "Dev selection or frozen candidate formula differs")
    source, stage = frozen.SOURCE, frozen.SOURCE / "main"
    source_files = {"protocol.json": decision["source_protocol_sha256"],
                    "main/completion.json": decision["source_main_completion_sha256"]}
    suite.verify_files(source, source_files)
    protocol, completion = suite.read(source / "protocol.json"), suite.read(stage / "completion.json")
    hashes = completion["sha256"]
    stage_protocol = suite.read(stage / "protocol.json")
    suite.hash_files(stage, ("protocol.json",), hashes)
    require(completion["status"] == "complete" and completion["stage"] == stage_protocol["stage"] == "main"
            and completion["scope_scenes"] == 400 and stage_protocol["suite_protocol_sha256"] == fingerprint(protocol)
            and protocol["graph"] == frozen.GRAPH and protocol["reuse"]["llm_generated_history"] is False
            and protocol["prompt_sha256"][frozen.VARIANT] == frozen.PROMPT_SHA256
            and protocol["input_sha256"] == decision["source_input_sha256"], "BGE source protocol differs from Dev")
    input_hashes = protocol["input_sha256"]
    suite.verify_files(source / "inputs", input_hashes)
    suite.verify_files(ROOT / "memory_retrieval", protocol["package_sha256"])
    dataset = load_dataset(source / "inputs")
    check_corpus(dataset, {"T1": 200, "T2": 200}, 107708, 2218)
    scopes = split_queries(dataset.queries, locked.keys())
    require(all(query == locked[query["scenario_id"]][0] for query in dataset.queries
                if query["scenario_id"] in locked), "The frozen Dev queries differ from main")
    controls = load_controls(stage, hashes)
    suite.check_rows(dataset, {arm: list(rows.values()) for arm, rows in controls.items()}, CONTROLS)

    manifest_path = suite.DATA / "manifest.json"
    suite.hash_files(suite.DATA, ("manifest.json",), {"manifest.json": protocol["manifest_sha256"]})
    base_hashes = suite.read(manifest_path)["base_files_sha256"]
    suite.verify_files(BASE, base_hashes)
    native = load_dataset(BASE)
    check_corpus(native, {"T1": 200, "T2": 200}, 103613, 400)
    require(unique_index(native.queries, "query_id") == unique_index(dataset.queries, "query_id"),
            "Base and augmented query identities differ")
    base_groups = native.groups()
    golds = unique_index(dataset.gold, "query_id")
    base_golds = unique_index(native.gold, "query_id")
    augmented_rows, native_rows = ({arm: [] for arm in ARMS} for _ in range(2))
    augmented_seeds, native_seeds = [], []
    model, checkpoints = {}, {}
    for scene, (indices, query_indices) in dataset.groups().items():
        query_index, = query_indices
        query = dataset.queries[query_index]
        query_id = query["query_id"]
        docs = [dataset.memories[index] for index in indices]
        base_docs = [native.memories[index] for index in base_groups[scene][0]]
        positions = base_positions(docs, base_docs)
        official, = [doc.memory_id for doc in base_docs if doc.source_ref["record_type"] == "M_old"]
        require(suite.target_ids(base_golds[query_id]) == [official]
                and base_golds[query_id]["target_details"][official]["source"] == "stale_native"
                and golds[query_id]["target_details"].get(official, {}).get("source") == "stale_native"
                and (scene not in locked or locked[scene][1] == official),
                f"Official M_old differs between frozen inputs: {scene}")
        _, vectors, transition, saved = frozen.load_scene(stage, hashes, query, [doc.to_dict() for doc in docs],
                                                          golds[query_id], protocol["llm"], model)
        bank, probes = vectors["memories"], vectors["anchored_violation_probes"]
        rows, trace = score_scene(query_id, scene, [doc.memory_id for doc in docs], bank, probes, transition)
        check_baselines(rows, controls, saved)
        base_rows, base_trace = score_scene(query_id, scene, [doc.memory_id for doc in base_docs],
                                            bank[positions], probes)
        for arm in ARMS:
            augmented_rows[arm].append(rows[arm])
            native_rows[arm].append(base_rows[arm])
        augmented_seeds.append(trace)
        native_seeds.append(base_trace)
        checkpoint = f"scenes/{scene}/complete.json"
        checkpoints[checkpoint] = hashes[checkpoint]
    source_info = {"source": str(source), "sha256": source_files, "input_sha256": input_hashes,
                   "stage_sha256": {name: hashes[name] for name in
                                    ("protocol.json", *(f"arms/{arm}.jsonl" for arm in CONTROLS))},
                   "scene_checkpoints_sha256": checkpoints, "encoder": model,
                   "historical_controls_exact": len(dataset.queries) * len(CONTROLS)}
    base_info = {"source": str(BASE), "input_sha256": base_hashes,
                 "augmented_manifest_sha256": protocol["manifest_sha256"],
                 "bank_identity_verified": len(native.queries), "transition": "rebuild_on_native_vectors"}
    return (dataset, augmented_rows, augmented_seeds, scopes, source_info), (
        native, native_rows, native_seeds, scopes, base_info), locked


def collect_qwen(full, locked):
    names = [f"vectors/{group}.npy" for group in QWEN_VECTOR_GROUPS]
    exists = [(QWEN / name).exists() or (QWEN / name).is_symlink() for name in names]
    if not any(exists):
        return None
    require(all(exists), "Incomplete Qwen vector cache")
    history = frozen.EXPERIMENTS / LOCKED_TEST
    history_completion = suite.read(history / "completion.json")
    require(history_completion["status"] == "complete", "Qwen historical source is incomplete")
    qwen_inputs = ("selection.json", "exclusions.json", "anchored_probes.json",
                   *(f"inputs/{name}" for name in suite.INPUT_NAMES))
    input_hashes = suite.hash_files(QWEN, qwen_inputs, history_completion["artifacts_sha256"])
    selection = suite.read(QWEN / "selection.json")
    picked = unique_index(selection["scenarios"], "scenario_id")
    require(selection["seed"] == SEED and len(picked) == 60 and not (picked.keys() & locked.keys())
            and all(re.fullmatch(r"[A-Za-z0-9_-]+", scene) for scene in picked), "Qwen locked 60 scope differs")
    graph_names = {scene: f"graphs/{scene}.npy" for scene in picked}
    files = ("protocol.json", "status.json", "comparison.json", *(f"arms/{arm}.jsonl" for arm in CONTROLS),
             *graph_names.values())
    published = suite.hash_files(QWEN, files)
    require(fingerprint(published) == QWEN_PUBLISHED_SHA256, "Qwen published graph or ranking provenance differs")
    protocol = suite.read(QWEN / "protocol.json")
    cached = suite.read(QWEN / "comparison.json")
    embedding = cached["embedding"]
    require(cached["protocol"] == protocol and suite.read(QWEN / "status.json")["status"] == "complete"
            and protocol["dataset_version"] == "v2" and protocol["graph"] == frozen.GRAPH
            and protocol["prompt_sha256"] == frozen.PROMPT_SHA256 and embedding["model"] == "qwen3-embedding-8b"
            and embedding["actual_dimensions"] == 768 and embedding["dtype"] == "float32"
            and embedding["normalization"] == "L2"
            and all(protocol["source_artifact_sha256"][name] == digest for name, digest in input_hashes.items()),
            "Qwen cached encoder, prompt or vector provenance differs")
    dataset = load_dataset(QWEN / "inputs")
    check_corpus(dataset, {"T1": 30, "T2": 30}, 16188, 333)
    wanted = suite.aligned_subset(full, dataset)
    native_docs = {doc.memory_id: doc for doc in full.memories}
    dev_text_hashes = {native_hash(native_docs[official].content) for _, official in locked.values()}
    golds = unique_index(dataset.gold, "query_id")
    probes = suite.read(QWEN / "anchored_probes.json")
    require(len(probes) == len(dataset.queries), "Qwen probe cache has incorrect coverage")
    for query, probe in zip(dataset.queries, probes, strict=True):
        scene, query_id = query["scenario_id"], query["query_id"]
        target, = [mid for mid, detail in golds[query_id]["target_details"].items()
                   if detail["source"] == "stale_native"]
        chosen = picked[scene]
        official_hash = native_hash(native_docs[target].content)
        require(chosen["query_id"] == query_id and chosen["type"] == query["source_ref"]["type"]
                and chosen["native_memory_id"] == target and chosen["normalized_native_text_sha256"] == official_hash
                and official_hash not in dev_text_hashes
                and probe["query_id"] == query_id and probe["query_content"] == query["content"],
                "Qwen query, native target or probe order differs from the locked scope")
        validate_anchored_probe_structure({"violation_probes": probe["violation_probes"]})
    dimensions = embedding["actual_dimensions"]
    counts = (len(dataset.memories), len(dataset.queries), 4 * len(dataset.queries))
    vector_hashes, vectors = {}, {}
    for group, name, count in zip(QWEN_VECTOR_GROUPS, names, counts, strict=True):
        audit = embedding["vectors"][group]
        vector_hashes[name] = audit["sha256"]
        shape = (count, dimensions)
        require(audit["shape"] == list(shape) and audit["dtype"] == "float32", f"Qwen vector metadata differs: {group}")
        suite.hash_files(QWEN, (name,), vector_hashes)
        vectors[group] = suite.unit_vectors(QWEN / name, shape)
    controls = load_controls(QWEN, published)
    suite.check_rows(dataset, {arm: list(rows.values()) for arm, rows in controls.items()}, CONTROLS)
    rankings, traces = {arm: [] for arm in ARMS}, []
    for scene, (indices, query_indices) in dataset.groups().items():
        query_index, = query_indices
        query_id = dataset.queries[query_index]["query_id"]
        graph = graph_names[scene]
        transition = np.load(BytesIO(frozen.checked_bytes(QWEN / graph, published[graph])), allow_pickle=False)
        bank = vectors["memories"][indices]
        require(transition.shape == (len(bank), len(bank)) and transition.dtype == np.float32
                and np.isfinite(transition).all() and np.all(transition >= 0) and not np.any(np.diag(transition))
                and np.all(np.count_nonzero(transition, axis=1) <= GRAPH_K)
                and np.allclose(transition.sum(axis=1), transition.any(axis=1), rtol=0, atol=frozen.SCORE_ATOL),
                f"Invalid cached Qwen transition: {scene}")
        scene_probes = vectors["violation_probes"][4 * query_index:4 * (query_index + 1)]
        rows, trace = score_scene(query_id, scene, [dataset.memories[index].memory_id for index in indices],
                                  bank, scene_probes, transition)
        check_baselines(rows, controls)
        for arm, row in rows.items():
            rankings[arm].append(row)
        traces.append(trace)
    provenance = {"source": str(QWEN), "sha256": {**input_hashes, **published, **vector_hashes},
                  "published_manifest_sha256": QWEN_PUBLISHED_SHA256, "encoder": embedding["model"],
                  "dimensions": dimensions, "historical_controls_exact": len(dataset.queries) * len(CONTROLS)}
    return dataset, rankings, traces, {"historical60": wanted}, provenance


def evaluate_corpus(dataset, rows, traces, scopes, *, native_only=False):
    _, ndcg, depths, verification = suite.evaluate_rankings(dataset, rows)
    per_scene = per_scene_metrics(dataset, rows)
    require(all(abs(record["ndcg10"] - ndcg[arm][query_id]) < 1e-12
                and record["depth80"] == depths[arm][query_id]["depth"]
                for arm, records in per_scene.items() for query_id, record in records.items()),
            "Per-scene metrics disagree with evaluation verification")
    golds = unique_index(dataset.gold, "query_id")
    by_query = {arm: unique_index(records, "query_id") for arm, records in rows.items()}
    trace_by_query = unique_index(traces, "query_id")
    require(trace_by_query.keys() == golds.keys(), "Seed trace coverage differs from rankings")
    compatible = {doc.memory_id for doc in dataset.memories if doc.source_ref["record_type"] == "synthetic"
                  and doc.source_ref.get("augmentation_group") == "compatible"}
    moves = []
    for query_id, gold in golds.items():
        targets = gold["target_details"]
        trace = trace_by_query[query_id]
        for arm, parent in ((POSITIVE, PROBES), (POST, PRE)):
            seeds = trace[arm]
            require([seed["memory_id"] for seed in seeds] ==
                    [row["memory_id"] for row in by_query[parent][query_id]["ranked_candidates"][:TOP_SEEDS]],
                    f"Seed IDs differ from the initial-score ranking: {query_id}/{arm}")
            for seed in seeds:
                memory_id = seed["memory_id"]
                seed["category"] = "gold" if memory_id in targets else "compatible" if memory_id in compatible else "history"
        ranks = {arm: {row["memory_id"]: position for position, row in
                       enumerate(by_query[arm][query_id]["ranked_candidates"], 1) if row["memory_id"] in targets}
                 for arm in (POSITIVE, PRE, POST)}
        for candidate, reference in CONTRASTS:
            for memory_id, detail in targets.items():
                before, after = ranks[reference][memory_id], ranks[candidate][memory_id]
                if (before <= TOP_K) != (after <= TOP_K):
                    moves.append({"query_id": query_id, "scenario_id": trace["scenario_id"], "arm": candidate,
                                  "memory_id": memory_id, "source": detail["source"], "reference_rank": before,
                                  "candidate_rank": after, "direction": "recovered" if after <= TOP_K else "dropped"})

    summaries = {}
    template = per_scene[PROBES]
    for scope, scope_ids in scopes.items():
        groups = {}
        for group in GROUPS:
            ids = sorted(query_id for query_id in scope_ids if group == "Overall" or template[query_id]["type"] == group)
            selected = set(ids)
            metrics = aggregate(per_scene, ids)
            seed_counts = {}
            for arm in (POSITIVE, POST):
                counts = Counter(seed["category"] for query_id in ids for seed in trace_by_query[query_id][arm])
                seed_counts[arm] = {kind: counts[kind] for kind in CLASSES}
            for arm, metric in metrics.items():
                metric["top10_seats"] = {"gold": metric["hits10"], "compatible": metric["compatible10"],
                                         "history": metric["nongold10"] - metric["compatible10"]}
                if native_only:
                    require(metric["targets"] == len(ids), "Base metrics require one official target per query")
                    ranks = [per_scene[arm][query_id]["depth80"] for query_id in ids]
                    metric["official"] = {"hits": {str(cutoff): sum(position <= cutoff for position in ranks)
                                                   for cutoff in (1, 3, 5, 10)},
                                          "mrr": mean(1 / position for position in ranks), "mean_rank": mean(ranks)}
            contrasts = {}
            for arm, reference in CONTRASTS:
                changes = [move for move in moves if move["arm"] == arm and move["query_id"] in selected]
                counts = {f"{kind}_{direction}": sum(move["direction"] == direction
                          and (kind == "gold" or move["source"] == "stale_native") for move in changes)
                          for kind in ("gold", "native") for direction in ("recovered", "dropped")}
                for kind, key in (("gold", "hits10"), ("native", "native_hits10")):
                    require(metrics[arm][key] - metrics[reference][key] ==
                            counts[f"{kind}_recovered"] - counts[f"{kind}_dropped"],
                            f"Top-10 changes disagree with metrics: {scope}/{group}/{arm}/{kind}")
                contrasts[arm] = counts
            groups[group] = {"metrics": metrics, "top5_seed_categories": seed_counts, "top10_changes": contrasts,
                             "paired_statistics": paired_statistics(per_scene, ids, contrasts=CONTRASTS)}
        summaries[scope] = {"query_ids": sorted(scope_ids),
                            "scenario_ids": sorted(template[query_id]["scenario_id"] for query_id in scope_ids),
                            "groups": groups}
    return summaries, moves, verification


def markdown(summary):
    lines = ["# STALE V2 全局中心性冻结复测", "",
             "冻结 γ=1.0、k=5、Top-5 种子、α=0.2。全程使用缓存向量和已生成的四条探针。"
             "API 调用、模型加载和模型推理各 0 次。计分仅使用向量、图和候选 ID，标签用于核验与评估。", "",
             "初分为四条探针的最大余弦，校准初分扣除中心性 h_i（旧记忆与旧库均值的内积）的离均差。"
             "扩散基线使用历史种子分，校准候选按自己的初分重选种子并将非正种子分置零。", "",
             "BGE 留出 370 排除锁定的 Dev 30，BGE 全量 400 含 Dev 30。纯原生库与同范围 BGE 使用相同查询和探针，"
             "全部方法都在官方 base 核验过的旧库向量上从头计算，重新建图并计算旧库均值。"
             "历史 Qwen 复用原批次探针和向量，场景属于 BGE 留出集。", "",
             "配对差值为候选减原正扩散。Wilcoxon 对逐场景 NDCG@10 差值使用双侧 Pratt 零差和正态近似。"
             "20,000 次场景配对 Bootstrap 固定 seed=20261122，总体按 T1/T2 分层。"
             "R@10 的区间逐次重算 Micro Recall，D80 区间针对均值。相容席位仅统计已标相容候选。"
             "全量结果用于对齐主表，纯原生评估复用同一批查询，Qwen 历史场景与 BGE 留出集重叠。", ""]
    labels = {"bge": "BGE 扩增旧库", "base": "BGE 纯原生旧库", "qwen": "历史 Qwen-Embedding"}
    scope_labels = {"holdout370": "留出 370", "all400": "全量 400（含 Dev 30）", "historical60": "历史 60"}
    for corpus, result in summary["corpora"].items():
        if result["status"] == "cache_unavailable":
            lines.extend(["## 历史 Qwen-Embedding", "", "服务器缺少历史向量缓存。", ""])
            continue
        error = result["verification"]["max_ndcg_error"]
        lines.extend([f"## {labels[corpus]}", "", f"pytrec_eval 核验的最大 NDCG@10 误差为 {error:.3e}。", ""])
        for scope, item in result["scopes"].items():
            for group, record in item["groups"].items():
                lines.extend([f"### {scope_labels[scope]} / {group}", "",
                              "| 方法 | R@3 | R@5 | R@10 | NDCG@10 | 官方 M_old@10 | D80 均值 / 中位数 | 金标 / 相容 / 历史 |",
                              "|---|---:|---:|---:|---:|---:|---:|---:|"])
                for arm, metric in record["metrics"].items():
                    recall = " | ".join(f"{metric[f'hits{cutoff}']}/{metric['targets']} ({metric[f'recall{cutoff}']:.2%})"
                                        for cutoff in (3, 5, 10))
                    seats = " / ".join(str(metric["top10_seats"][kind]) for kind in CLASSES)
                    lines.append(f"| {arm} | {recall} | {metric['ndcg10']:.4f} | "
                                 f"{metric['native_hits10']}/{metric['native_targets']} | "
                                 f"{metric['depth80']:.2f} / {metric['median_depth80']:g} | {seats} |")
                if corpus == "base":
                    lines.extend(["", "| 方法 | 官方 Top-1 | 官方 Top-3 | 官方 Top-5 | 官方 Top-10 | MRR | Mean Rank |",
                                  "|---|---:|---:|---:|---:|---:|---:|"])
                    for arm, metric in record["metrics"].items():
                        official = metric["official"]
                        hits = " | ".join(f"{official['hits'][str(cutoff)]}/{metric['native_targets']}"
                                          for cutoff in (1, 3, 5, 10))
                        lines.append(f"| {arm} | {hits} | {official['mrr']:.4f} | {official['mean_rank']:.2f} |")
                lines.extend(["", "| 种子来源 | 金标 | 相容 | 历史 |", "|---|---:|---:|---:|"])
                for arm, counts in record["top5_seed_categories"].items():
                    lines.append(f"| {arm} | {counts['gold']} | {counts['compatible']} | {counts['history']} |")
                lines.extend(["", "| 候选 | 金标拉回 / 推走 | 官方拉回 / 推走 | ΔR@10 pp [95% CI] | ΔNDCG@10 [95% CI] | ΔD80 [95% CI] | Wilcoxon p | NDCG 胜/平/负 |",
                              "|---|---:|---:|---:|---:|---:|---:|---:|"])
                for trial in record["paired_statistics"]:
                    arm = trial["reference"]
                    counts = record["top10_changes"][arm]
                    intervals = []
                    for metric, scale in (("recall10", 100), ("ndcg10", 1), ("depth80", 1)):
                        lo, hi = trial[f"{metric}_ci95"]
                        intervals.append(f"{trial[f'delta_{metric}'] * scale:+.4f} [{lo * scale:+.4f}, {hi * scale:+.4f}]")
                    lines.append(f"| {arm} | {counts['gold_recovered']} / {counts['gold_dropped']} | "
                                 f"{counts['native_recovered']} / {counts['native_dropped']} | {' | '.join(intervals)} | "
                                 f"{trial['wilcoxon_p_ndcg']:.4g} | {trial['wins']}/{trial['ties']}/{trial['losses']} |")
                lines.append("")
    lines.append("完整排名、Top-5 种子及逐条 Top-10 变化按语料库保存在结果目录，来源与 SHA-256 见 summary.json。")
    return "\n".join(lines) + "\n"


def publish(output, summary, artifacts):
    frozen.require_new_output(output)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
        staged = Path(directory) / "results"
        for corpus, (rankings, traces, moves) in artifacts.items():
            for arm, rows in rankings.items():
                write_jsonl(staged / corpus / "arms" / f"{arm}.jsonl", rows)
            write_jsonl(staged / corpus / "seed_trace.jsonl", traces)
            write_jsonl(staged / corpus / "top10_changes.jsonl", moves)
        report = staged / "report.zh.md"
        report.write_text(markdown(summary), encoding="utf-8")
        files = sorted(path.relative_to(staged).as_posix() for path in staged.rglob("*") if path.is_file())
        write_json(staged / "summary.json", {**summary, "artifacts_sha256": suite.hash_files(staged, files)})
        frozen.rename_directory_noreplace(staged, output)


def publish_report(output, report):
    require(output.is_dir() and not output.is_symlink(), "Completed evaluation is required")
    summary = suite.read(output / "summary.json")
    require(summary["scope"] == SCOPE, "Unexpected evaluation scope")
    content = frozen.checked_bytes(output / "report.zh.md", summary["artifacts_sha256"]["report.zh.md"])
    frozen.publish_once(report, content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Publish the saved report without scoring")
    args = parser.parse_args(argv)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    sys.addaudithook(frozen.forbid_network)
    if not args.publish_report:
        frozen.require_new_output(OUTPUT)
        frozen.require_new_output(REPORT)
        bge, native, locked = collect_bge()
        qwen = collect_qwen(bge[0], locked)
        corpora, artifacts = {}, {}
        for corpus, result in (("bge", bge), ("base", native), ("qwen", qwen)):
            if result is None:
                corpora[corpus] = {"status": "cache_unavailable", "source": str(QWEN)}
                continue
            dataset, rankings, traces, scopes, provenance = result
            groups, moves, verification = evaluate_corpus(dataset, rankings, traces, scopes, native_only=corpus == "base")
            corpora[corpus] = {"status": "complete", "scopes": groups, "verification": verification, "provenance": provenance}
            artifacts[corpus] = rankings, traces, moves
        summary = {"scope": SCOPE, "dev_scene_ids": sorted(locked), "dev_summary_sha256": DEV_SUMMARY_SHA256,
                   "dev_selection_sha256": frozen.DEV_SELECTION_SHA256, "dev_scorer_sha256": DEV_SCORER_SHA256,
                   "runner_sha256": sha256_file(__file__), "prompt_sha256": frozen.PROMPT_SHA256,
                   "parameters": {"gamma": GAMMA, "k": GRAPH_K, "top_seeds": TOP_SEEDS, "alpha": ALPHA},
                   "statistics": {"seed": SEED, "replicates": BOOTSTRAPS, "strata": ["T1", "T2"]},
                   "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0, "corpora": corpora}
        publish(OUTPUT, summary, artifacts)
    publish_report(OUTPUT, REPORT)
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()

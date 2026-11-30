"""Audit the frozen two-step method on the locked 30 Dev scenes, using saved artifacts only."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np

from memory_retrieval.bipolar_graph import validate_anchored_probe_structure
from memory_retrieval.data import canonical_json, fingerprint, sha256_file, write_json
from scripts.run_stale_v2_dev_neg_sparse_mutex import forbid_network, rename_directory_noreplace, require_new_output


EXPERIMENTS = ROOT / "runs/experiments"
DEV_SELECTION = EXPERIMENTS / "stale-v2-dev-pos-diffusion-ablation/summary.json"
DEV_SELECTION_SHA256 = "b274b6aed68da7fc4fb05382e590f381dd84f5a27a2acec744fc71446f087819"
SOURCE = EXPERIMENTS / "stale-v2-400scene-suite-current-env-20261125"
OUTPUT = EXPERIMENTS / "stale-v2-dev-30scene-error-taxonomy"
REPORT = ROOT / "reports/stale_v2_dev_30scene_error_taxonomy.md"
PROMPT_SHA256 = "a38b198018c62846780914f1ef90fe2461ee1554c421d42996f54525f93217bf"
VARIANT = "anchored_four_dimension"
PROBES, POSITIVE = "anchored_probes_only", "anchored_pos_diffusion"
GRAPH = {"k": 5, "top_seeds": 5, "alpha": 0.2, "beta": 0.3}
EXPECTED_TYPES = {"T1": 15, "T2": 15}
EXPECTED_MEMORIES, EXPECTED_TARGETS, DIMENSIONS = 8203, 173, 768
TOP_K, SCORE_ATOL = 10, 1e-6
BGE_IDENTITY = {"model": "BAAI/bge-base-en-v1.5", "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
                "normalize": "L2", "pooling": "CLS", "device": "cpu", "precision": "float32", "max_length": 512,
                "batch_size": 4, "cpu_threads": 4, "seed": 0}
SOURCES = ("stale_native", "synthetic_review")
CLASSES = ("gold", "synthetic_compatible", "history")
CATEGORIES = {"probe_coverage_gap": "探针漏覆盖", "probe_attracts_distractors": "探针吸干扰",
              "encoder_mismatch": "编码器匹配不足", "graph_limitation": "图扩散局限",
              "label_or_semantic_boundary": "标签/语义边界"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_bytes(path, expected):
    require(path.is_file() and not path.is_symlink(), f"Missing or symlinked artifact: {path}")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"Artifact SHA256 mismatch: {path}")
    return data


def load_selection(path):
    data = checked_bytes(path, DEV_SELECTION_SHA256)
    rows = json.loads(data)["selection"]["scenes"]
    selected = {row["query"]["scenario_id"]: (row["query"], row["native_id"]) for row in rows}
    query_ids = [query["query_id"] for query, _ in selected.values()]
    require(len(rows) == len(selected) == len(set(query_ids))
            and Counter(query["source_ref"]["type"] for query, _ in selected.values()) == EXPECTED_TYPES
            and all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in (*selected, *query_ids)),
            "Expected the locked, unique Dev scene/query IDs")
    return selected


def selected_jsonl(path, key, next_key, wanted, expected_sha256):
    """Select by the top-level ID in the saved canonical JSONL, before JSON decoding."""
    require(path.is_file() and not path.is_symlink(), f"Missing or symlinked input: {path}")
    identifiers = {canonical_json(value).encode(): value for value in wanted}
    marker, following = f',"{key}":'.encode(), f',"{next_key}":'.encode()
    digest = sha256()
    selected = defaultdict(list)
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            prefix, separator, _ = line.partition(following)
            _, field, encoded_id = prefix.rpartition(marker)
            if separator and field and encoded_id in identifiers:
                row = json.loads(line)
                identifier = identifiers[encoded_id]
                require(row[key] == identifier, f"Input ID does not match the Dev slice: {path}")
                selected[identifier].append(row)
    require(digest.hexdigest() == expected_sha256, f"Input SHA256 mismatch: {path}")
    require(selected.keys() == wanted, f"Missing selected Dev IDs in {path}")
    return selected


def saved_probes(record, query, llm):
    payload = record["request"]
    system, user = payload["messages"]
    require(record["query_id"] == query["query_id"] and record["variant"] == VARIANT
            and record["origin"] == "new" and record["error"] is None
            and system["role"] == "system" and sha256(system["content"].encode()).hexdigest() == PROMPT_SHA256
            and user == {"role": "user", "content": canonical_json({"query": query["content"]})}
            and payload["response_format"] == {"type": "json_object"}
            and all(payload[key] == llm[key] for key in ("model", "temperature", "reasoning_effort"))
            and record["request_fingerprint"] == fingerprint({"url": llm["url"], "body": payload}),
            f"Saved probes are not from the frozen query-only request: {query['query_id']}")
    choice = record["response"]["choices"][0]
    require(choice.get("finish_reason") != "length", "Saved probe response was truncated")
    probes = validate_anchored_probe_structure(json.loads(choice["message"]["content"]))["violation_probes"]
    require(record["texts"] == probes, "Saved probe texts differ from the raw response")
    return probes


def load_scene(stage, stage_hashes, query, docs, gold, llm, model):
    scene_id, query_id = query["scenario_id"], query["query_id"]
    prefix = f"scenes/{scene_id}/"
    checkpoint = json.loads(checked_bytes(stage / (prefix + "complete.json"), stage_hashes[prefix + "complete.json"]))
    require(checkpoint["query_id"] == query_id and checkpoint["query_sha256"] == fingerprint(query)
            and checkpoint["gold_sha256"] == fingerprint(gold)
            and checkpoint["memory_ids"] == [doc["memory_id"] for doc in docs],
            f"Frozen text, gold, or vector row order differs: {scene_id}")

    def scene_file(name):
        digest = checkpoint["sha256"][name]
        require(stage_hashes[prefix + name] == digest, f"Scene/stage hash mismatch: {scene_id}/{name}")
        return checked_bytes(stage / (prefix + name), digest)

    request_name = f"requests/{VARIANT}/{query_id}.json"
    require(checkpoint["request_sha256"][request_name] == stage_hashes[request_name], f"Request hash mismatch: {scene_id}")
    probes = saved_probes(json.loads(checked_bytes(stage / request_name, stage_hashes[request_name])), query, llm)
    texts = {"memories": [doc["content"].strip() for doc in docs], "queries": [query["content"].strip()],
             "anchored_violation_probes": probes}
    vectors = {}
    for group, contents in texts.items():
        stem = f"vectors/bge/{group}"
        meta = json.loads(scene_file(stem + ".json"))
        identity = meta["model"]
        require(all(identity.get(key) == value for key, value in BGE_IDENTITY.items())
                and (not model or identity == model) and meta["group"] == group
                and meta["text_sha256"] == fingerprint(contents) and meta["sha256"] == checkpoint["sha256"][stem + ".npy"],
                f"Frozen BGE identity or text-vector alignment differs: {scene_id}/{group}")
        model.update(identity)
        values = np.load(BytesIO(scene_file(stem + ".npy")), allow_pickle=False)
        require(values.shape == (len(contents), DIMENSIONS) and values.dtype == np.float32
                and np.isfinite(values).all() and np.all(np.abs(np.linalg.norm(values, axis=1) - 1) < SCORE_ATOL),
                f"Invalid BGE unit vectors: {scene_id}/{group}")
        vectors[group] = values
    transition = np.load(BytesIO(scene_file("transition.npy")), allow_pickle=False)
    size = len(docs)
    require(transition.shape == (size, size) and transition.dtype == np.float32
            and np.isfinite(transition).all() and np.all(transition >= 0) and not np.any(np.diag(transition))
            and np.all(np.count_nonzero(transition, axis=1) <= GRAPH["k"])
            and np.allclose(transition.sum(axis=1), transition.any(axis=1), rtol=0, atol=SCORE_ATOL),
            f"Invalid frozen directed transition: {scene_id}")
    rankings = json.loads(scene_file("rankings.json"))
    return probes, vectors, transition, {arm: rankings[arm] for arm in (PROBES, POSITIVE)}


def read_ranking(records, arm, query, index):
    row, = records
    candidates = row["ranked_candidates"]
    ids = [item["memory_id"] for item in candidates]
    scores = [item["score"] for item in candidates]
    sort_keys = [(-score, memory_id) for score, memory_id in zip(scores, ids, strict=True)]
    require(row["query_id"] == query["query_id"] and row["scenario_id"] == query["scenario_id"]
            and row["method"] == arm and row["library_size"] == len(index) == len(ids) and set(ids) == index.keys()
            and np.isfinite(scores).all() and sort_keys == sorted(sort_keys),
            f"Invalid or cross-scene ranking: {query['query_id']}/{arm}")
    by_id = dict(zip(ids, scores, strict=True))
    return ({memory_id: rank for rank, memory_id in enumerate(ids, 1)},
            np.asarray([by_id[item] for item in index], dtype=np.float32), ids)


def count_classes(values):
    counts = Counter(values)
    return {label: counts[label] for label in CLASSES}


def scene_diagnostics(query, docs, gold, native_id, probes, vectors, transition, rankings):
    index = {doc["memory_id"]: position for position, doc in enumerate(docs)}
    targets = gold["conflict_old_memory_ids"]
    details = gold["target_details"]
    require(len(index) == len(docs) >= TOP_K and all(doc["scenario_id"] == query["scenario_id"] for doc in docs)
            and len(targets) == len(set(targets)) and set(targets) == details.keys() and set(targets) <= index.keys()
            and all(detail["source"] in SOURCES for detail in details.values())
            and [target for target in targets if details[target]["source"] == "stale_native"] == [native_id],
            f"Invalid Dev bank or gold mapping: {query['scenario_id']}")
    classes = {doc["memory_id"]: "gold" if doc["memory_id"] in details else "synthetic_compatible"
               if doc["source_ref"]["record_type"] == "synthetic" and doc["source_ref"].get("augmentation_group") == "compatible"
               else "history" for doc in docs}
    probe_ranks, r0, probe_ids = read_ranking(rankings[PROBES], PROBES, query, index)
    positive_ranks, positive, ordered_ids = read_ranking(rankings[POSITIVE], POSITIVE, query, index)
    bank = vectors["memories"]
    similarities = np.stack([bank @ probe for probe in vectors["anchored_violation_probes"]], axis=1)
    s_plus = bank @ vectors["queries"][0]
    seed_ids = probe_ids[:GRAPH["top_seeds"]]
    seed_indices = [index[seed_id] for seed_id in seed_ids]
    seeds = np.zeros_like(r0)
    seeds[seed_indices] = r0[seed_indices]
    gain = GRAPH["alpha"] * (transition @ seeds)
    replayed = (1 - GRAPH["alpha"]) * r0 + gain
    require(np.allclose(r0, similarities.max(axis=1), atol=SCORE_ATOL, rtol=0)
            and np.allclose(positive, replayed, atol=SCORE_ATOL, rtol=0),
            f"Saved vectors, graph, and rankings disagree: {query['scenario_id']}")
    top_ids = ordered_ids[:TOP_K]
    cutoff = float(positive[index[top_ids[-1]]])

    def context(memory_id):
        position = index[memory_id]
        return {"memory_id": memory_id, "text": docs[position]["content"], "node_class": classes[memory_id],
                "probes_only_rank": probe_ranks[memory_id], "pos_diffusion_rank": positive_ranks[memory_id],
                "pos_diffusion_score": float(positive[position]), "r0": float(r0[position]), "s_plus": float(s_plus[position]),
                "diffusion_gain": float(gain[position]), "probe_cosines": similarities[position].tolist(),
                "winning_probe_index": int(similarities[position].argmax()) + 1}

    non_gold = [context(memory_id) for memory_id in top_ids if memory_id not in details]
    top_gold_ids = [memory_id for memory_id in top_ids if memory_id in details]
    cases = []
    scope = {"scenario_id": query["scenario_id"], "query_id": query["query_id"], "type": query["source_ref"]["type"]}
    for target in sorted(set(targets) - set(top_ids), key=positive_ranks.__getitem__):
        position = index[target]
        neighbor_ids = sorted((memory_id for memory_id in index if transition[position, index[memory_id]] > 0),
                              key=lambda memory_id: (-float(transition[position, index[memory_id]]), memory_id))
        neighbor_seeds = [memory_id for memory_id in neighbor_ids if memory_id in seed_ids]
        neighbor_top_gold = [memory_id for memory_id in neighbor_ids if memory_id in top_gold_ids]
        cases.append({**scope, **context(target), "source": details[target]["source"], "gold_label": details[target],
                      "query": query["content"], "violation_probes": probes, "top10_non_gold": non_gold,
                      "positive_seed_ids": seed_ids, "rank_10_score": cutoff,
                      "gap_to_rank_10": cutoff - float(positive[position]),
                      "neighbors": [{**context(memory_id), "edge_weight": float(transition[position, index[memory_id]]),
                                     "is_positive_seed": memory_id in seed_ids, "is_top10_gold": memory_id in top_gold_ids}
                                    for memory_id in neighbor_ids],
                      "has_positive_seed_neighbor": bool(neighbor_seeds),
                      "has_top10_gold_neighbor": bool(neighbor_top_gold),
                      "reverse_only_positive_seed_ids": [seed_id for seed_id in seed_ids if seed_id not in neighbor_seeds
                                                         and transition[index[seed_id], position] > 0],
                      "reverse_only_top10_gold": [context(memory_id) for memory_id in top_gold_ids
                                                  if memory_id not in neighbor_top_gold and transition[index[memory_id], position] > 0],
                      "two_hop_only_seed_paths": [{"via_memory_id": memory_id, "seed_memory_id": seed_id}
                                                  for memory_id in neighbor_ids for seed_id in seed_ids
                                                  if seed_id != target and seed_id not in neighbor_seeds
                                                  and transition[index[memory_id], index[seed_id]] > 0]})
    return {**scope, "memory_count": len(docs), "target_sources": [details[target]["source"] for target in targets],
            "top10_sources": [details[target]["source"] for target in top_gold_ids],
            "top10_classes": count_classes(classes[memory_id] for memory_id in top_ids),
            "positive_seeds": [context(memory_id) for memory_id in seed_ids]}, cases


def miss_distribution(cases):
    ranks = [case["pos_diffusion_rank"] for case in cases]
    gaps = [case["gap_to_rank_10"] for case in cases]
    return {"rank_buckets": {"11-15": sum(11 <= rank <= 15 for rank in ranks),
                             "16-20": sum(16 <= rank <= 20 for rank in ranks),
                             "21-50": sum(21 <= rank <= 50 for rank in ranks), ">50": sum(rank > 50 for rank in ranks)},
            "score_gap_quantiles": dict(zip(("min", "p25", "median", "p75", "max"),
                                            np.quantile(gaps, [0, 0.25, 0.5, 0.75, 1]).tolist(), strict=True)) if gaps else None}


def summarize(scenes, cases):
    groups = {}
    scenes_with_misses = {case["scenario_id"] for case in cases}
    for group in ("Overall", "T1", "T2"):
        rows = [row for row in scenes if group in ("Overall", row["type"])]
        missed = [case for case in cases if group in ("Overall", case["type"])]
        occupied = [row for row in rows if row["scenario_id"] in scenes_with_misses]
        seeds = [seed for row in occupied for seed in row["positive_seeds"]]
        targets = Counter(source for row in rows for source in row["target_sources"])
        hits = Counter(source for row in rows for source in row["top10_sources"])
        sources = {}
        for source in ("all", *SOURCES):
            total = targets.total() if source == "all" else targets[source]
            hit = hits.total() if source == "all" else hits[source]
            source_misses = [case for case in missed if source in ("all", case["source"])]
            require(total == hit + len(source_misses), f"Miss count does not reconcile: {group}/{source}")
            sources[source] = {"targets": total, "hits": hit, "misses": len(source_misses), **miss_distribution(source_misses)}
        seed_counts = count_classes(seed["node_class"] for seed in seeds)
        groups[group] = {"scenes": len(rows), "scenes_with_misses": len(occupied), "sources": sources,
                         "occupied_top10_by_class": {label: sum(row["top10_classes"][label] for row in occupied) for label in CLASSES},
                         "seeds_by_class": seed_counts,
                         "seed_class_shares": {label: count / len(seeds) if seeds else 0.0 for label, count in seed_counts.items()},
                         "seed_classes_by_winning_probe": {str(probe): count_classes(seed["node_class"] for seed in seeds
                                                                                    if seed["winning_probe_index"] == probe)
                                                           for probe in range(1, 5)},
                         "misses_with_positive_seed_neighbor": sum(case["has_positive_seed_neighbor"] for case in missed),
                         "misses_with_top10_gold_neighbor": sum(case["has_top10_gold_neighbor"] for case in missed),
                         "misses_with_two_hop_only_seed_path": sum(bool(case["two_hop_only_seed_paths"]) for case in missed)}
    return groups


def diagnose(source, selection_path):
    selected = load_selection(selection_path)
    stage = source / "main"
    protocol_data = (source / "protocol.json").read_bytes()
    completion_data = (stage / "completion.json").read_bytes()
    protocol, completion = json.loads(protocol_data), json.loads(completion_data)
    stage_hashes = completion["sha256"]
    stage_protocol = json.loads(checked_bytes(stage / "protocol.json", stage_hashes["protocol.json"]))
    require(completion["status"] == "complete" and completion["stage"] == stage_protocol["stage"] == "main"
            and stage_protocol["suite_protocol_sha256"] == fingerprint(protocol)
            and protocol["graph"] == GRAPH and protocol["prompt_sha256"][VARIANT] == PROMPT_SHA256
            and protocol["reuse"]["llm_generated_history"] is False, "Main checkpoint is not the frozen current-prompt stage")
    input_hashes = protocol["input_sha256"]
    queries = selected_jsonl(source / "inputs/queries.jsonl", "scenario_id", "source_ref", selected.keys(), input_hashes["queries.jsonl"])
    memories = selected_jsonl(source / "inputs/memories.jsonl", "scenario_id", "source_ref", selected.keys(), input_hashes["memories.jsonl"])
    query_ids = {query["query_id"] for query, _ in selected.values()}
    golds = selected_jsonl(source / "inputs/gold.jsonl", "query_id", "review_status", query_ids, input_hashes["gold.jsonl"])
    require(sum(map(len, memories.values())) == EXPECTED_MEMORIES
            and sum(len(row["conflict_old_memory_ids"]) for rows in golds.values() for row in rows) == EXPECTED_TARGETS,
            "Frozen Dev memory/target counts differ")
    cases, scenes, sources, model = [], [], {}, {}
    for scene_id, (selected_query, native_id) in selected.items():
        query, = queries[scene_id]
        require(query == selected_query, f"Dev query differs from the locked selection: {scene_id}")
        gold, = golds[query["query_id"]]
        docs = memories[scene_id]
        artifacts = load_scene(stage, stage_hashes, query, docs, gold, protocol["llm"], model)
        stats, misses = scene_diagnostics(query, docs, gold, native_id, *artifacts)
        scenes.append(stats)
        cases.extend(misses)
        for name in (f"scenes/{scene_id}/complete.json", f"requests/{VARIANT}/{query['query_id']}.json"):
            sources[name] = stage_hashes[name]
    summary = {"scope": "locked_30_dev_only", "source": str(source), "selection": str(selection_path),
               "selection_sha256": DEV_SELECTION_SHA256, "suite_protocol_sha256": sha256(protocol_data).hexdigest(),
               "stage_completion_sha256": sha256(completion_data).hexdigest(), "input_sha256": input_hashes,
               "selected_checkpoints_sha256": sources, "scenario_ids": list(selected), "prompt_sha256": PROMPT_SHA256,
               "graph": GRAPH, "model": model, "score_replay_atol": SCORE_ATOL, "api_calls": 0, "encoder_loads": 0,
               "groups": summarize(scenes, cases), "per_scene": scenes}
    return summary, cases


def case_key(row):
    return row["scenario_id"], row["memory_id"]


def validate_review(review, cases, digest):
    require(set(review) == {"missed_cases_sha256", "cases"} and review["missed_cases_sha256"] == digest,
            "Review is not bound to this missed_cases.json")
    records = review["cases"]
    expected = {case_key(case) for case in cases}
    require(len(records) == len(expected) and {case_key(record) for record in records} == expected,
            "Review must cover every missed target exactly once")
    representatives = Counter()
    for record in records:
        require(set(record) == {"scenario_id", "memory_id", "category", "reason", "representative"}
                and record["category"] in CATEGORIES and isinstance(record["reason"], str) and record["reason"].strip()
                and type(record["representative"]) is bool, f"Invalid review entry: {case_key(record)}")
        if record["representative"]:
            representatives[record["category"]] += 1
    require(all(1 <= representatives[category] <= 2 for category in {row["category"] for row in records}),
            "Select one or two representative cases for each nonempty category")
    by_key = {case_key(record): record for record in records}
    return [by_key[case_key(case)] for case in cases]


def markdown(summary, cases, reviews=None):
    lines = ["# STALE V2 Dev：现行两步法漏项诊断", "",
             "只分析锁定 Dev 集，复用现行提示词的四条探针、BGE 向量与有向一步正扩散排名；未调用 API、未加载编码器，未改金标。",
             "正种子按已存仅探针排名前 5 选取。探针覆盖统计指哪个探针给出最高余弦分，平局取编号最小者，不代表语义覆盖。"
             "分差为正扩散第 10 名得分减漏项得分，分差为 0 仍可能因并列排序而漏掉。", "",
             "| 分组 | 金标来源 | 金标 | Top-10 命中 | 漏项 | 名次 11–15 / 16–20 / 21–50 / >50 | 分差 min / p25 / 中位 / p75 / max |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for group, stats in summary["groups"].items():
        for source, row in stats["sources"].items():
            ranks = "/".join(map(str, row["rank_buckets"].values()))
            gaps = " / ".join(f"{row['score_gap_quantiles'][key]:.6f}" for key in ("min", "p25", "median", "p75", "max")) if row["score_gap_quantiles"] else "—"
            lines.append(f"| {group} | {source} | {row['targets']} | {row['hits']} | {row['misses']} | {ranks} | {gaps} |")
    lines += ["", "## 占坑、种子和图连接", "",
              "下表仅统计有漏项的场景。类别顺序为金标 / 合成相容 / 其余背景；连边按漏项行拉取邻居的方向统计。", "",
              "| 分组 | 场景数 | Top-10 席位 | 正种子数量 | 正种子占比 | 漏项数：连种子 / 连前十金标 / 有需走两跳的种子 |",
              "|---|---:|---:|---:|---:|---:|"]
    for group, row in summary["groups"].items():
        seats = "/".join(str(row["occupied_top10_by_class"][label]) for label in CLASSES)
        seeds = "/".join(str(row["seeds_by_class"][label]) for label in CLASSES)
        shares = "/".join(f"{row['seed_class_shares'][label]:.1%}" for label in CLASSES)
        links = "/".join(str(row[key]) for key in ("misses_with_positive_seed_neighbor", "misses_with_top10_gold_neighbor",
                                                   "misses_with_two_hop_only_seed_path"))
        lines.append(f"| {group} | {row['scenes_with_misses']} | {seats} | {seeds} | {shares} | {links} |")
    lines += ["", "| 分组 | 探针 1 种子 | 探针 2 种子 | 探针 3 种子 | 探针 4 种子 |", "|---|---:|---:|---:|---:|"]
    for group, row in summary["groups"].items():
        counts = ["/".join(str(row["seed_classes_by_winning_probe"][str(probe)][label]) for label in CLASSES)
                  for probe in range(1, 5)]
        lines.append("| " + " | ".join([group, *counts]) + " |")
    lines += ["", "## 逐条语义归因", ""]
    if reviews is None:
        return "\n".join(lines + ["待逐条审读 `missed_cases.json` 后填写 `review_template.json`。机械分数不能替代语义归因。", ""])

    audited = list(zip(cases, reviews, strict=True))
    by_category = Counter(review["category"] for review in reviews)
    breakdown = {"Overall": cases, "T1": [case for case in cases if case["type"] == "T1"],
                 "T2": [case for case in cases if case["type"] == "T2"],
                 **{source: [case for case in cases if case["source"] == source] for source in SOURCES}}
    lines += ["每条漏项只标一个主因；占比以相应列的漏项数为分母。归因来自 Dev 文本与图证据的逐条审读，不是因果检验。", "",
              "| 主因 | 总体 | T1 | T2 | 原生 M_old | 合成 |", "|---|---:|---:|---:|---:|---:|"]
    for category, label in CATEGORIES.items():
        values = []
        for subset in breakdown.values():
            ids = {case_key(case) for case in subset}
            hits = sum(review["category"] == category and case_key(case) in ids for case, review in audited)
            values.append(f"{hits}/{len(subset)} ({hits / len(subset):.1%})" if subset else "—")
        lines.append("| " + " | ".join([label, *values]) + " |")
    for category, label in CATEGORIES.items():
        lines += ["", f"### {label}", ""]
        if not by_category[category]:
            lines.append("本轮未归入此类。")
        for case, review in audited:
            if review["category"] == category and review["representative"]:
                lines += [f"- `{case['scenario_id']}` / `{case['memory_id']}`（{case['type']}，{case['source']}，"
                          f"第 {case['pos_diffusion_rank']} 名，距第 10 名 {case['gap_to_rank_10']:.6f}）",
                          "  - 新记忆：" + " ".join(case["query"].split()),
                          "  - 漏项：" + " ".join(case["text"].split()),
                          "  - 判定理由：" + " ".join(review["reason"].split())]
    lines += ["", "## 结论", ""]
    if by_category:
        maximum = max(by_category.values())
        leading = "、".join(CATEGORIES[category] for category in CATEGORIES if by_category[category] == maximum)
        lines.append(f"本批 Dev 漏项中，占比最高的主因是{leading}（各 {maximum}/{len(cases)}，{maximum / len(cases):.1%}）。"
                     "该结论只描述此次开发集的漏项，不外推到留出集。")
    else:
        lines.append("此次没有 Top-10 漏项，无法判定主要瓶颈。")
    return "\n".join(lines + [""])


def publish_objective(output, summary, cases):
    require_new_output(output)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as folder:
        staged = Path(folder) / "results"
        artifacts = staged / "missed_cases.json"
        write_json(artifacts, cases)
        digest = sha256_file(artifacts)
        write_json(staged / "summary.json", {**summary, "missed_cases_sha256": digest})
        write_json(staged / "review_template.json", {"missed_cases_sha256": digest,
                   "cases": [{"scenario_id": case["scenario_id"], "memory_id": case["memory_id"],
                              "category": "", "reason": "", "representative": False} for case in cases]})
        (staged / "report.objective.zh.md").write_text(markdown(summary, cases), encoding="utf-8")
        rename_directory_noreplace(staged, output)


def publish_once(path, content):
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_bytes(content)
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
                raise FileExistsError(f"Refusing to overwrite a different artifact: {path}") from None


def finalize(output, report, review_path):
    require(output.is_dir() and not output.is_symlink(), "Run the objective diagnostic before submitting a review")
    summary = json.loads((output / "summary.json").read_bytes())
    require(summary["scope"] == "locked_30_dev_only", "Review must refer to the locked Dev diagnostic")
    digest = summary["missed_cases_sha256"]
    cases = json.loads(checked_bytes(output / "missed_cases.json", digest))
    reviews = validate_review(json.loads(review_path.read_bytes()), cases, digest)
    text = markdown(summary, cases, reviews).encode("utf-8")
    attribution = (json.dumps({"missed_cases_sha256": digest, "cases": reviews}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    publish_once(output / "attributions.json", attribution)
    publish_once(output / "report.zh.md", text)
    publish_once(report, text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, help="Finalize the report from a filled review template without rerunning the diagnostic")
    args = parser.parse_args(argv)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    sys.addaudithook(forbid_network)
    if args.review:
        finalize(OUTPUT, REPORT, args.review)
        print(f"Reviewed report: {REPORT}")
        return
    require_new_output(OUTPUT)
    require_new_output(REPORT)
    summary, cases = diagnose(SOURCE, DEV_SELECTION)
    publish_objective(OUTPUT, summary, cases)
    print(f"Dev-only objective diagnostic: {OUTPUT}; {len(cases)} misses pending semantic review")
    print("Review categories: " + ", ".join(CATEGORIES))


if __name__ == "__main__":
    main()

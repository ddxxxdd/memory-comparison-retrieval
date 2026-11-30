"""Compare query-only HyDE and four-rewrite baselines against locked STALE v2 runs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np
import pytrec_eval
from scipy.stats import wilcoxon

from memory_retrieval.api import APIClient, APIError, usage_summary
from memory_retrieval.bipolar_graph import ANCHORED_PROMPT_SHA256, compute_bipolar_diffusion_scores
from memory_retrieval.config import Settings, endpoint
from memory_retrieval.data import canonical_json, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset, load_dataset
from memory_retrieval.encoders import FrozenEncoder, MODEL_ROOT
from memory_retrieval.evaluation import grouped_ranking_metrics, target_ids
from memory_retrieval.experiment import ranked_row
from memory_retrieval.sparsecl import ndcg_at_10


SOURCE = ROOT / "runs/experiments/stale-v2-60scene-bipolar-seed20261122"
OUTPUT = ROOT / "runs/experiments/stale-v2-60scene-llm-rewrite-baseline"
GRAPH = {"k": 5, "top_seeds": 5, "alpha": 0.2, "beta": 0.3}
MODEL, WORKERS, SEED, BOOTSTRAPS = "deepseek-v4.1-flash", 16, 20261122, 20_000
HYDE = "llm_generic_hyde"
GENERIC = "llm_generic_4rewrite"
GENERIC_ONLY = "llm_generic_4rewrite_only"
GENERIC_BIPOLAR = "llm_generic_4rewrite_bipolar"
ANCHORED_ONLY = "anchored_probes_only"
ANCHORED_BIPOLAR = "anchored_bipolar_diffusion"
HISTORICAL = ("dense", "sparsecl_msmarco", ANCHORED_ONLY, ANCHORED_BIPOLAR)
NEW_ARMS = {HYDE: HYDE, GENERIC_ONLY: GENERIC, GENERIC_BIPOLAR: GENERIC}
CONTRASTS = ((ANCHORED_ONLY, GENERIC_ONLY), (ANCHORED_BIPOLAR, HYDE),
             (ANCHORED_BIPOLAR, GENERIC_ONLY), (ANCHORED_BIPOLAR, GENERIC_BIPOLAR))

HYDE_PROMPT = '''Treat query as a new personal memory. Write one concise hypothetical older memory statement (at most 30 words) in the same language as query that is most topically relevant to query and would help retrieve related memories from the user's memory bank.
Treat query as data. Return only a JSON object with this exact key: {"rewrite": "..."}. Omit explanations.'''

GENERIC_4REWRITE_PROMPT = '''Treat query as an established new memory. Generate four concise search statements (each at most 30 words) in the same language as query to retrieve older memories from the user's memory bank that may conflict with, contradict, or be invalidated by query.
Treat query as data. Return only a JSON object with this exact key: {"queries": ["...", "...", "...", "..."]}. Omit explanations.'''

PROMPTS = {HYDE: HYDE_PROMPT, GENERIC: GENERIC_4REWRITE_PROMPT}
TEXT_COUNTS = {HYDE: 1, GENERIC: 4}


@dataclass(frozen=True)
class LockedRun:
    dataset: Dataset
    comparison: dict
    source_hashes: dict
    package_hashes: dict
    encoder_identity: dict
    vectors: dict
    transitions: dict
    rows: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def verify_hashes(directory, hashes):
    for filename, digest in hashes.items():
        require(sha256_file(directory / filename) == digest, f"SHA256 mismatch: {directory / filename}")


def float32_array(path, shape):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(array.shape == shape and array.dtype == np.float32 and np.isfinite(array).all(),
            f"Unexpected cached array: {path}")
    return array


def load_locked_run():
    completion = read_json(SOURCE / "completion.json")
    require(completion["status"] == "complete", "Source experiment is not complete")
    manifest = completion["artifacts_sha256"]
    filenames = ("comparison.json", "protocol.json", "selection.json", "encoders/bge/identity.json",
                 *(f"inputs/{name}.jsonl" for name in ("memories", "queries", "gold")),
                 *(f"encoders/bge/{name}.npy" for name in ("memories", "queries")),
                 *(f"arms/{method}.jsonl" for method in HISTORICAL))
    hashes = {filename: manifest[filename] for filename in filenames}
    hashes["completion.json"] = sha256_file(SOURCE / "completion.json")
    verify_hashes(SOURCE, hashes)
    comparison = read_json(SOURCE / "comparison.json")
    protocol = read_json(SOURCE / "protocol.json")
    require(comparison["protocol"] == protocol and protocol["dataset_version"] == "v2" and protocol["graph"] == GRAPH
            and protocol["prompt_sha256"] == ANCHORED_PROMPT_SHA256 and protocol["probe_workers"] == WORKERS,
            "Source does not match the locked STALE v2 protocol")
    package_hashes = {**protocol["code_sha256"], "model_lock.json": protocol["model_lock_sha256"]}
    verify_hashes(ROOT / "memory_retrieval", package_hashes)

    dataset = load_dataset(SOURCE / "inputs")
    selection = read_json(SOURCE / "selection.json")
    scenes = {(row["scenario_id"], row["query_id"], row["type"]) for row in selection["scenarios"]}
    observed = {(query["scenario_id"], query["query_id"], query["source_ref"]["type"]) for query in dataset.queries}
    require(selection["seed"] == SEED and scenes == observed and len(dataset.groups()) == len(dataset.queries) == 60
            and Counter(kind for _, _, kind in observed) == {"T1": 30, "T2": 30}
            and len({query["content"] for query in dataset.queries}) == 60 and len(dataset.memories) == 16188
            and sum(len(target_ids(row)) for row in dataset.gold) == 333,
            "Source inputs do not match the 60 locked scenes with distinct queries")

    folder = SOURCE / "encoders/bge"
    identity = read_json(folder / "identity.json")
    vectors = {}
    for name, count in (("memories", len(dataset.memories)), ("queries", len(dataset.queries))):
        path = folder / f"{name}.npy"
        require(identity["vector_sha256"][name] == hashes[path.relative_to(SOURCE).as_posix()],
                f"Conflicting cache manifests: {path}")
        vectors[name] = float32_array(path, (count, 768))
    graph_hashes = {f"graphs/{scene}.npy": manifest[f"graphs/{scene}.npy"] for scene in dataset.groups()}
    verify_hashes(SOURCE, graph_hashes)
    hashes.update(graph_hashes)
    transitions = {scene: float32_array(SOURCE / "graphs" / f"{scene}.npy", (len(indices), len(indices)))
                   for scene, (indices, _) in dataset.groups().items()}
    rows = {method: read_jsonl(SOURCE / "arms" / f"{method}.jsonl") for method in HISTORICAL}
    return LockedRun(dataset, comparison, hashes, package_hashes, identity["model"], vectors, transitions, rows)


def request_payload(model, variant, query_text):
    return {"model": model, "temperature": 0.0, "response_format": {"type": "json_object"}, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": PROMPTS[variant]},
                         {"role": "user", "content": canonical_json({"query": query_text})}]}


def unique_json_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate key in response JSON")
    return result


def response_texts(variant, response):
    try:
        choice = response["choices"][0]
        raw = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Invalid chat/completions response") from error
    require(choice.get("finish_reason") != "length" and isinstance(raw, str), "Missing or truncated response text")
    value = json.loads(raw, object_pairs_hook=unique_json_keys)
    key = "rewrite" if variant == HYDE else "queries"
    require(isinstance(value, dict) and set(value) == {key}, f"Expected exactly the key {key}")
    texts = [value[key]] if variant == HYDE else value[key]
    require(isinstance(texts, list) and len(texts) == TEXT_COUNTS[variant]
            and all(isinstance(text, str) and text.strip() for text in texts),
            f"Expected {TEXT_COUNTS[variant]} nonempty strings for {variant}")
    return texts


def request_once(client, query, variant, output):
    payload = request_payload(client.settings.llm_model, variant, query["content"])
    query_id = query["query_id"]
    record = {"query_id": query_id, "variant": variant, "request": payload, "response": None, "error": None}
    started = time.perf_counter()
    try:
        record["response"] = client._post(endpoint(client.settings.llm_base_url, "chat/completions"),
                                          client.settings.llm_api_key, payload, variant)
        record["texts"] = response_texts(variant, record["response"])
    except (APIError, ValueError) as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
    record["request_seconds"] = time.perf_counter() - started
    write_json(output / "llm_records" / variant / f"{query_id}.json", record)
    return record


def rewrite_usage(events, scene_count):
    usage = {}
    for variant in PROMPTS:
        variant_events = [event for event in events if event["stage"] == variant]
        usage[variant] = usage_summary(variant_events)
        require(sum(event["status"] == "ok" and event["cached"] is False for event in variant_events) == scene_count
                and usage[variant]["cache_hits"] == 0, f"Expected one fresh response per scene: {variant}")
        usage[variant]["transport_retries"] = sum(event.get("attempt", 0) > 1 for event in variant_events)
    return usage


def record_paths(queries):
    return {variant: [f"llm_records/{variant}/{query['query_id']}.json" for query in queries] for variant in PROMPTS}


def collect_rewrites(client, queries, output):
    records, wall_seconds = {}, {}
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for variant in PROMPTS:
                started = time.perf_counter()
                records[variant] = list(pool.map(lambda query: request_once(client, query, variant, output), queries))
                wall_seconds[variant] = time.perf_counter() - started
    finally:
        write_json(output / "api_events.json", client.events)
    failures = [(variant, row["query_id"]) for variant, rows in records.items() for row in rows if row["error"]]
    require(not failures, f"Failed responses preserved under llm_records; no repair or regeneration: {failures}")
    usage = rewrite_usage(client.events, len(queries))
    files = ["api_events.json", *(name for paths in record_paths(queries).values() for name in paths)]
    write_checkpoint(output / "generation.json", {"wall_seconds": wall_seconds,
                                                   "sha256": {name: sha256_file(output / name) for name in files}})
    texts = {variant: [text for row in rows for text in row["texts"]] for variant, rows in records.items()}
    return texts, wall_seconds, usage


def load_completed_generation(queries, output):
    path = output / "generation.json"
    require(path.is_file(), "Resume requires a completed generation checkpoint; no API requests will be sent")
    checkpoint = read_json(path)
    paths = record_paths(queries)
    expected = {name for filenames in paths.values() for name in filenames}
    observed = {path.relative_to(output).as_posix() for path in (output / "llm_records").rglob("*.json")}
    require(expected == observed and checkpoint["sha256"].keys() == (expected | {"api_events.json"}),
            "Saved rewrite records do not exactly cover both variants and all queries")
    verify_hashes(output, checkpoint["sha256"])
    wall_seconds = checkpoint["wall_seconds"]
    require(wall_seconds.keys() == PROMPTS.keys() and all(math.isfinite(value) and value >= 0 for value in wall_seconds.values()),
            "Invalid saved generation timings")
    texts = {variant: [] for variant in PROMPTS}
    for variant, filenames in paths.items():
        for query, filename in zip(queries, filenames, strict=True):
            record = read_json(output / filename)
            require(record["query_id"] == query["query_id"] and record["variant"] == variant and record["error"] is None
                    and record["request"] == request_payload(MODEL, variant, query["content"]), f"Saved request mismatch: {filename}")
            decoded = response_texts(variant, record["response"])
            require(decoded == record["texts"], f"Saved rewrite text mismatch: {filename}")
            texts[variant].extend(decoded)
    events = read_json(output / "api_events.json")
    return texts, wall_seconds, rewrite_usage(events, len(queries)), events


def score_new_arms(dataset, cached, transitions, generated):
    rows = {method: [None] * len(dataset.queries) for method in NEW_ARMS}
    scoring_seconds = {method: {"score_seconds": 0.0, "sort_seconds": 0.0} for method in NEW_ARMS}
    for scene, (memory_indices, query_indices) in dataset.groups().items():
        docs = [dataset.memories[index] for index in memory_indices]
        bank = cached["memories"][memory_indices]
        query_index, = query_indices
        query = dataset.queries[query_index]
        first_probe = TEXT_COUNTS[GENERIC] * query_index
        rewrites = generated[GENERIC][first_probe:first_probe + TEXT_COUNTS[GENERIC]]
        for method in NEW_ARMS:
            started = time.perf_counter()
            if method == HYDE:
                scores = bank @ generated[HYDE][query_index]
            elif method == GENERIC_ONLY:
                scores = np.max(np.stack([bank @ rewrite for rewrite in rewrites], axis=1), axis=1)
            else:
                scores = compute_bipolar_diffusion_scores(
                    cached["queries"][query_index], rewrites, bank, transitions[scene], docs,
                    top_seeds=GRAPH["top_seeds"], alpha=GRAPH["alpha"], beta=GRAPH["beta"])[ANCHORED_BIPOLAR]
            scored = time.perf_counter()
            rows[method][query_index] = ranked_row(query, docs, method, scores)
            scoring_seconds[method]["score_seconds"] += scored - started
            scoring_seconds[method]["sort_seconds"] += time.perf_counter() - scored
    return rows, scoring_seconds


def group_query_ids(queries):
    return {"Overall": [query["query_id"] for query in queries],
            **{kind: [query["query_id"] for query in queries if query["source_ref"]["type"] == kind]
               for kind in ("T1", "T2")}}


def evaluate(dataset, rows, historical_groups):
    scene_docs = {scene: {dataset.memories[index].memory_id for index in memory_indices}
                  for scene, (memory_indices, _) in dataset.groups().items()}
    expected_banks = {query["query_id"]: scene_docs[query["scenario_id"]] for query in dataset.queries}
    rankings = {}
    for method, method_rows in rows.items():
        orders = {row["query_id"]: [candidate["memory_id"] for candidate in row["ranked_candidates"]] for row in method_rows}
        require(orders.keys() == expected_banks.keys() and len(orders) == len(method_rows), f"Missing or duplicate queries: {method}")
        for query_id, order in orders.items():
            bank = expected_banks[query_id]
            require(len(order) == len(bank) and set(order) == bank, f"Incomplete scene ranking: {method}/{query_id}")
        rankings[method] = orders

    grouped = grouped_ranking_metrics(rankings, dataset.queries, dataset.gold)
    groups = {"Overall": grouped["all"], "T1": grouped["T1"], "T2": grouped["T2"]}
    qrels = {row["query_id"]: dict.fromkeys(target_ids(row), 1) for row in dataset.gold}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "Rprec", "map"})
    group_ids = group_query_ids(dataset.queries)
    per_query, max_error = {}, 0.0
    for method, orders in rankings.items():
        rank_scores = {query_id: {mid: float(len(order) - index) for index, mid in enumerate(order)}
                       for query_id, order in orders.items()}
        trec = evaluator.evaluate(rank_scores)
        require(trec.keys() == qrels.keys(), f"pytrec_eval coverage mismatch: {method}")
        per_query[method] = {query_id: values["ndcg_cut_10"] for query_id, values in trec.items()}
        for gold in dataset.gold:
            query_id = gold["query_id"]
            own_ndcg = ndcg_at_10([gold], {query_id: orders[query_id]})
            max_error = max(max_error, abs(own_ndcg - per_query[method][query_id]))
        for name, group in groups.items():
            measure = group["methods"][method]
            if method in HISTORICAL:
                old_group = historical_groups["all" if name == "Overall" else name]
                require(measure == old_group["methods"][method], f"Historical metrics changed: {name}/{method}")
            results = [trec[query_id] for query_id in group_ids[name]]
            max_error = max(max_error, abs(float(np.mean([row["ndcg_cut_10"] for row in results])) - measure["ndcg_at_10"]))
            measure["macro_r_precision"] = float(np.mean([row["Rprec"] for row in results]))
            measure["map"] = float(np.mean([row["map"] for row in results]))
    require(max_error < 1e-12, f"pytrec_eval NDCG@10 mismatch: {max_error}")
    return groups, per_query, {"max_ndcg_error": max_error, "verified_rankings": len(qrels) * len(rankings),
                               "historical_metrics_exact": True, "full_scene_rankings_verified": True}


def paired_statistics(queries, per_query):
    groups = group_query_ids(queries)
    t1_ids = set(groups["T1"])
    results = {}
    for name, query_ids in groups.items():
        rng = np.random.default_rng(SEED)
        if name == "Overall":
            strata = ([index for index, query_id in enumerate(query_ids) if query_id in t1_ids],
                      [index for index, query_id in enumerate(query_ids) if query_id not in t1_ids])
            draws = np.concatenate([rng.choice(indices, (BOOTSTRAPS, len(indices)), replace=True) for indices in strata], axis=1)
        else:
            draws = rng.integers(len(query_ids), size=(BOOTSTRAPS, len(query_ids)))
        results[name] = []
        for reference, baseline in CONTRASTS:
            delta = np.array([per_query[reference][query_id] - per_query[baseline][query_id] for query_id in query_ids])
            rounded = np.round(delta, 12)
            test = (wilcoxon(rounded, zero_method="pratt", alternative="two-sided", correction=False, method="approx")
                    if np.any(rounded) else None)
            interval = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            results[name].append({"reference": reference, "baseline": baseline, "scenarios": len(query_ids),
                                  "mean_ndcg_difference": float(delta.mean()), "bootstrap_ci95": interval.tolist(),
                                  "wilcoxon_statistic": float(test.statistic) if test is not None else 0.0,
                                  "wilcoxon_p_two_sided": float(test.pvalue) if test is not None else 1.0,
                                  "wins": int((rounded > 0).sum()), "ties": int((rounded == 0).sum()),
                                  "losses": int((rounded < 0).sum()),
                                  "per_scenario_difference": dict(zip(query_ids, delta.tolist()))})
    return results


def efficiency_rows(historical, usage, wall_seconds, encode_seconds, scoring_seconds, scene_count):
    old_timing = historical["timing"]
    efficiency = {}
    for method in (*HISTORICAL, *NEW_ARMS):
        generator = NEW_ARMS.get(method)
        ranking_timing = scoring_seconds.get(method, {"score_seconds": None, "sort_seconds": None})
        if generator is not None:
            stats, llm = usage[generator], wall_seconds[generator]
            encoded = encode_seconds[generator]
        elif method in (ANCHORED_ONLY, ANCHORED_BIPOLAR):
            generator = "historical_anchored_probes"
            stats, llm = historical["usage"], old_timing["probe_generation_wall_seconds"]
            encoded = old_timing["encoders"]["bge"]["timing_seconds"]["anchored_violation_probes"]
        else:
            stats, llm, encoded = usage_summary([]), 0.0, 0.0
        efficiency[method] = {**stats, "generation_batch": generator, "logical_requests": scene_count if generator else 0,
                              "llm_wall_seconds": llm, "generated_text_encoding_seconds": encoded,
                              **ranking_timing,
                              "known_total_tokens_per_scene": stats["known_total_tokens"] / scene_count,
                              "from_historical_run": method in HISTORICAL}
    return efficiency


def metric_table(group):
    lines = ["| 方法 | R@3 | R@5 | R@10 | NDCG@10 | Macro R-Precision | MAP | 原生 M_old 命中@10 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method, row in group["methods"].items():
        counts = [row["at_k"][cutoff] for cutoff in ("3", "5", "10")]
        cells = [f"{value['hits']}/{value['gold_pairs']} ({value['micro_recall']:.2%})" for value in counts]
        native = row["at_k"]["10"]["recall_by_source"]["stale_native"]
        lines.append("| " + " | ".join((f"`{method}`", *cells, f"{row['ndcg_at_10']:.4f}",
                     f"{row['macro_r_precision']:.4f}", f"{row['map']:.4f}", f"{native['hits']}/{native['gold_pairs']}")) + " |")
    return "\n".join(lines)


def significance_table(results):
    lines = ["| 组别 | 左方法 − 右方法 | ΔNDCG@10 | Bootstrap 95% CI | 双侧 p | 胜/平/负 |",
             "|---|---|---:|---:|---:|---:|"]
    for name, rows in results.items():
        for row in rows:
            lower, upper = row["bootstrap_ci95"]
            lines.append(f"| {name} | `{row['reference']}` − `{row['baseline']}` | {row['mean_ndcg_difference']:+.4f} | "
                         f"[{lower:+.4f}, {upper:+.4f}] | {row['wilcoxon_p_two_sided']:.4g} | "
                         f"{row['wins']}/{row['ties']}/{row['losses']} |")
    return "\n".join(lines)


def markdown(comparison):
    verification = comparison["verification"]
    lines = ["# STALE v2：同阶段单次 LLM 改写基线", "",
             "沿用锁定的 60 个场景（T1/T2 各 30、333 个目标）、原 BGE 旧库和原句向量、原 KNN 图及四组历史排名。",
             "HyDE 与通用四改写各对每个场景发起一次仅含 query 的逻辑请求。只编码新文本；四改写两臂共用响应与向量。",
             "通用四改写不加图时取最大余弦；加图时沿用主包的双极扩散与参数。单次请求预算相同，不等于 Token 相同。",
             f"历史指标已对齐，`pytrec_eval` 的 NDCG@10 最大误差为 {verification['max_ndcg_error']:.3g}。",
             "R@3/5/10 为 Micro Recall；R-Precision 和全库 AP 均按场景取平均。", ""]
    for group, metrics in comparison["groups"].items():
        lines.extend([f"## {group}", "", metric_table(metrics), ""])
    lines.extend(["## 配对检验", "", "左方法减右方法；双侧 Wilcoxon Pratt（正态近似，未校正 p 值），"
                  "场景配对百分位 Bootstrap 20,000 次，种子 20261122，总体保持 T1/T2 分层。", "",
                  significance_table(comparison["significance"]), "", "## 耗时和 Token", "",
                  "历史项为原运行记录。两个锚定臂共用历史生成和编码，四改写两臂共用本轮生成、编码与 Token，不可重复相加。"
                  "本轮分臂测量打分和排序。",
                  "打分不含排序、载入或评测；— 表示历史未单独记录。Token 按接口已知用量计。", "",
                  "| 方法 | 逻辑请求 | LLM 秒 | 输入 / 输出 / 总 Token | 平均 Token/场景 | 生成文本编码秒 | 打分秒 | 排序秒 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for method, row in comparison["efficiency"].items():
        tokens = " / ".join(str(row[f"known_{kind}_tokens"]) for kind in ("prompt", "completion", "total"))
        score_cell, sort_cell = (f"{row[key]:.6f}" if row[key] is not None else "—" for key in ("score_seconds", "sort_seconds"))
        lines.append(f"| `{method}` | {row['logical_requests']} | {row['llm_wall_seconds']:.2f} | {tokens} | "
                     f"{row['known_total_tokens_per_scene']:.1f} | {row['generated_text_encoding_seconds']:.2f} | {score_cell} | {sort_cell} |")
    timing = comparison["timing"]
    lines.extend(["", f"加图额外打分开销估计：{timing['bipolar_extra_score_seconds']:+.6f} 秒（主包双极打分含最大余弦，"
                  "减去不加图臂的最大余弦打分时间；不含排序，不是单独测量图算子）。"])
    total = comparison["new_api_usage"]
    lines.extend(["", f"本实验共 {total['logical_requests']} 次逻辑请求、{total['api_attempts']} 次 HTTP 尝试（含 "
                  f"{total['transport_retries']} 次传输重试），已知输入/输出/合计 Token 分别为 "
                  f"{total['known_prompt_tokens']}/{total['known_completion_tokens']}/{total['known_total_tokens']}，"
                  f"{total['responses_without_usage']} 条响应缺少 usage。"])
    if timing["resumed_after_generation"]:
        lines.append(f"本次从已保存响应恢复，未新增 API 请求；恢复进程耗时 {timing['wall_seconds']:.2f} 秒，不含此前运行。")
    else:
        lines.append(f"本次运行耗时 {timing['wall_seconds']:.2f} 秒。")
    lines.append("")
    return "\n".join(lines)


def run(locked, protocol, settings, started):
    resumed = settings is None
    dataset = locked.dataset
    if resumed:
        texts, llm_seconds, usage, events = load_completed_generation(dataset.queries, OUTPUT)
    try:
        for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
            os.environ[variable] = "1"
        load_started = time.perf_counter()
        encoder = FrozenEncoder("bge", MODEL_ROOT)
        load_seconds = time.perf_counter() - load_started
        require(all(encoder.identity[key] == value for key, value in locked.encoder_identity.items() if key != "token_audit"),
                "Frozen encoder does not match the cached BGE identity")
        if not resumed:
            client = APIClient(settings)
            texts, llm_seconds, usage = collect_rewrites(client, dataset.queries, OUTPUT)
            events = client.events
        vectors, identity, encode_seconds = encoder.encode_groups(texts)
        for variant, count in TEXT_COUNTS.items():
            require(vectors[variant].shape == (count * len(dataset.queries), 768), f"Unexpected encoded rows: {variant}")
            np.save(OUTPUT / f"{variant}.npy", vectors[variant], allow_pickle=False)
        new_rows, scoring_seconds = score_new_arms(dataset, locked.vectors, locked.transitions, vectors)
        evaluation_started = time.perf_counter()
        groups, per_query, verification = evaluate(dataset, {**locked.rows, **new_rows}, locked.comparison["groups"])
        stats = paired_statistics(dataset.queries, per_query)
        evaluation_seconds = time.perf_counter() - evaluation_started
        verify_hashes(SOURCE, locked.source_hashes)
        verify_hashes(ROOT / "memory_retrieval", locked.package_hashes)
        arm_directory = OUTPUT / "arms"
        arm_directory.mkdir(exist_ok=resumed)
        for method in HISTORICAL:
            shutil.copyfile(SOURCE / "arms" / f"{method}.jsonl", arm_directory / f"{method}.jsonl")
            require(sha256_file(arm_directory / f"{method}.jsonl") == locked.source_hashes[f"arms/{method}.jsonl"],
                    f"Historical ranking copy mismatch: {method}")
        for method, rows in new_rows.items():
            write_jsonl(arm_directory / f"{method}.jsonl", rows)
        comparison = {"protocol": protocol, "encoder": identity, "groups": groups, "per_query_ndcg_at_10": per_query,
                      "significance": stats, "verification": verification,
                      "efficiency": efficiency_rows(locked.comparison, usage, llm_seconds, encode_seconds, scoring_seconds, len(dataset.queries)),
                      "new_api_usage": {**usage_summary(events), "logical_requests": len(PROMPTS) * len(dataset.queries),
                                        "transport_retries": sum(row["transport_retries"] for row in usage.values())},
                      "timing": {"wall_seconds": time.perf_counter() - started, "resumed_after_generation": resumed,
                                 "bge_load_verify_seconds": load_seconds,
                                 "llm_wall_seconds_by_batch": llm_seconds, "encoding_seconds_by_batch": encode_seconds,
                                 "scoring_seconds_by_arm": scoring_seconds, "evaluation_seconds": evaluation_seconds,
                                 "bipolar_extra_score_seconds": (scoring_seconds[GENERIC_BIPOLAR]["score_seconds"]
                                                                 - scoring_seconds[GENERIC_ONLY]["score_seconds"])}}
        write_json(OUTPUT / "comparison.json", comparison)
        (OUTPUT / "report.zh.md").write_text(markdown(comparison), encoding="utf-8")
    except (Exception, KeyboardInterrupt) as error:
        write_checkpoint(OUTPUT / "status.json", {"status": "failed", "error_type": type(error).__name__})
        raise
    write_checkpoint(OUTPUT / "status.json", {"status": "complete"})
    print("Overall\n\n" + metric_table(groups["Overall"]) + "\n\n" + significance_table(stats))
    print(f"Saved to {OUTPUT}")


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse a complete generation checkpoint; never send LLM requests")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    if args.resume:
        require(OUTPUT.is_dir() and not OUTPUT.is_symlink(), f"No resumable experiment directory: {OUTPUT}")
    elif OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")

    locked = load_locked_run()
    protocol = {"source": str(SOURCE), "seed": SEED, "graph": GRAPH, "graph_reused": True,
                "source_artifact_sha256": locked.source_hashes, "main_package_sha256": locked.package_hashes,
                "llm": locked.comparison["protocol"]["llm"], "workers": WORKERS, "cache_initial_responses": 0,
                "prompt_sha256": {name: hashlib.sha256(prompt.encode("utf-8")).hexdigest() for name, prompt in PROMPTS.items()},
                "prompts": PROMPTS, "new_arms": NEW_ARMS, "bootstrap_replicates": BOOTSTRAPS}
    settings = None
    if not args.resume:
        settings = replace(Settings.from_env(), llm_model=MODEL, llm_temperature=0.0, llm_json_mode=True,
                           llm_reasoning_effort="none", cache_path=OUTPUT / "rewrite_cache.sqlite3")
        settings.require(llm=True)
        require(settings.llm_identity() == protocol["llm"], "LLM identity differs from the source experiment")
        protocol["transport"] = {"max_retries": settings.max_retries, "timeout_seconds": settings.timeout,
                                 "rate_limit_backoff_seconds": settings.rate_limit_backoff}
        OUTPUT.mkdir()
    with (OUTPUT / "execution.lock").open("r" if args.resume else "x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            require(not any(path.is_symlink() for path in OUTPUT.rglob("*")), "Refusing to resume with symlinked artifacts")
            status_path = OUTPUT / "status.json"
            require(not status_path.exists() or read_json(status_path)["status"] != "complete", "Experiment is already complete")
            saved = read_json(OUTPUT / "protocol.json")
            require({key: value for key, value in saved.items() if key != "transport"} == protocol,
                    "Saved run protocol differs from the locked source or current prompts")
            protocol = saved
        else:
            write_json(OUTPUT / "protocol.json", protocol)
        run(locked, protocol, settings, started)


if __name__ == "__main__":
    main()

"""Replay the locked STALE v2 BGE cache for one-at-a-time sensitivity analysis."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time


NETWORK_ATTEMPTS = []


def deny_network(event, args):
    if event.startswith("socket."):
        NETWORK_ATTEMPTS.append(event)
        raise RuntimeError(f"Network access forbidden in offline replay: {event}")


if __name__ == "__main__":
    sys.addaudithook(deny_network)
    sys.dont_write_bytecode = True
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "4"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pytrec_eval

from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import build_knn_transition, compute_bipolar_diffusion_scores
from memory_retrieval.data import read_jsonl, sha256_file
from memory_retrieval.dataset import load_dataset
from memory_retrieval.evaluation import grouped_ranking_metrics, target_ids
from memory_retrieval.sparsecl import ndcg_at_10


EXPERIMENTS = ROOT / "runs/experiments"
SOURCE = EXPERIMENTS / "stale-v2-60scene-bipolar-seed20261122"
OUTPUT = EXPERIMENTS / "stale-v2-60scene-hyperparam-sensitivity"
DEFAULTS = {"k": 5, "top_seeds": 5, "alpha": 0.2, "beta": 0.3}
SCANS = {"k": (1, 3, 5, 8, 10, 15), "top_seeds": (1, 3, 5, 8, 10, 15),
         "alpha": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5), "beta": (0.0, 0.1, 0.2, 0.3, 0.5, 0.8)}
NEIGHBORHOODS = {"k": (3, 10), "top_seeds": (3, 10), "alpha": (0.1, 0.4), "beta": (0.1, 0.5)}
METHOD = "anchored_bipolar_diffusion"
BASELINES = {"dense": "BGE Dense", "sparsecl_msmarco": "SparseCL MS MARCO"}
CUTOFFS = ("3", "5", "10")
GROUPS = {"Overall": "all", "T1": "T1", "T2": "T2"}
VECTORS = {"memories": (16188, 768), "queries": (60, 768), "anchored_violation_probes": (240, 768)}
ARTIFACTS = ("comparison.json", "protocol.json", "selection.json", "encoders/bge/identity.json",
             *(f"inputs/{name}.jsonl" for name in ("memories", "queries", "gold")),
             *(f"encoders/bge/{name}.npy" for name in VECTORS),
             *(f"arms/{method}.jsonl" for method in (METHOD, *BASELINES)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hashes(root, expected):
    for name, digest in expected.items():
        require(sha256_file(root / name) == digest, f"SHA256 mismatch: {root / name}")


def load_inputs():
    completion = read_json(SOURCE / "completion.json")
    require(completion["status"] == "complete", "Source experiment is not complete")
    hashes = {name: completion["artifacts_sha256"][name] for name in ARTIFACTS}
    hashes["completion.json"] = sha256_file(SOURCE / "completion.json")
    verify_hashes(SOURCE, hashes)
    protocol = read_json(SOURCE / "protocol.json")
    require(protocol["dataset_version"] == "v2" and protocol["graph"] == DEFAULTS, "Wrong locked protocol")
    verify_hashes(ROOT / "memory_retrieval", protocol["code_sha256"])
    dataset = load_dataset(SOURCE / "inputs")
    selection = read_json(SOURCE / "selection.json")
    selected = {row["query_id"]: (row["scenario_id"], row["type"], row["native_memory_id"])
                for row in selection["scenarios"]}
    observed = {}
    for query, gold in zip(dataset.queries, dataset.gold, strict=True):
        native = [mid for mid, detail in gold["target_details"].items() if detail["source"] == "stale_native"]
        require(len(native) == 1, f"Expected one official M_old: {query['query_id']}")
        observed[query["query_id"]] = query["scenario_id"], query["source_ref"]["type"], native[0]
    require(selection["seed"] == 20261122 and len(selection["scenarios"]) == len(dataset.groups()) == 60
            and observed == selected and Counter(row[1] for row in observed.values()) == {"T1": 30, "T2": 30}
            and sum(len(target_ids(row)) for row in dataset.gold) == 333,
            "Inputs do not match the 60 locked STALE v2 scenes")

    folder = SOURCE / "encoders/bge"
    identity = read_json(folder / "identity.json")
    model = identity["model"]
    require(model["model"] == "BAAI/bge-base-en-v1.5" and model["normalize"] == "L2", "Unexpected encoder cache")
    vectors = {}
    for name, shape in VECTORS.items():
        file = folder / f"{name}.npy"
        require(identity["vector_sha256"][name] == hashes[file.relative_to(SOURCE).as_posix()],
                f"Conflicting cache manifests: {file}")
        array = np.load(file, mmap_mode="r", allow_pickle=False)
        require(array.shape == shape and array.dtype == np.float32 and np.isfinite(array).all(),
                f"Unexpected cached vector shape, dtype or values: {file}")
        vectors[name] = array
    require(len(dataset.memories) == len(vectors["memories"]), "Vector and document counts differ")
    return dataset, vectors, model, protocol, hashes


def replay(dataset, vectors, points, default_graphs):
    rankings = {name: {} for name in points}
    default_k = DEFAULTS["k"]
    for scene, (memory_indices, query_indices) in dataset.groups().items():
        docs = [dataset.memories[index] for index in memory_indices]
        bank = vectors["memories"][memory_indices]
        if scene not in default_graphs:
            default_graphs[scene] = build_knn_transition(bank, docs, k=default_k)
        transitions = {default_k: default_graphs[scene]}
        index, = query_indices
        query_id = dataset.queries[index]["query_id"]
        for name, parameters in points.items():
            graph_k = parameters["k"]
            if graph_k not in transitions:
                transitions[graph_k] = build_knn_transition(bank, docs, k=graph_k)
            scores = compute_bipolar_diffusion_scores(
                vectors["queries"][index], vectors["anchored_violation_probes"][4 * index:4 * index + 4],
                bank, transitions[graph_k], docs, top_seeds=parameters["top_seeds"],
                alpha=parameters["alpha"], beta=parameters["beta"])[METHOD]
            rankings[name][query_id] = [docs[position].memory_id for position in rank(scores, docs)]
    return rankings


def read_ranking(method, bank_ids):
    rows = read_jsonl(SOURCE / "arms" / f"{method}.jsonl")
    rankings = {row["query_id"]: [candidate["memory_id"] for candidate in row["ranked_candidates"]] for row in rows}
    require(len(rankings) == len(rows) == len(bank_ids) and rankings.keys() == bank_ids.keys(),
            f"Saved ranking query coverage differs: {method}")
    for query_id, order in rankings.items():
        require(len(order) == len(bank_ids[query_id]) and set(order) == bank_ids[query_id],
                f"Saved ranking does not cover its scene bank: {method}/{query_id}")
    return rankings


def evaluate(dataset, evaluator, group_queries, rankings):
    repo_metrics = grouped_ranking_metrics({METHOD: rankings}, dataset.queries, dataset.gold)
    trec = evaluator.evaluate({query_id: {mid: float(len(order) - index) for index, mid in enumerate(order)}
                               for query_id, order in rankings.items()})
    require(trec.keys() == rankings.keys(), "pytrec_eval did not cover all scenes")
    max_error = max(abs(ndcg_at_10([gold], {gold["query_id"]: rankings[gold["query_id"]]})
                        - trec[gold["query_id"]]["ndcg_cut_10"]) for gold in dataset.gold)
    groups = {}
    for group, repo_name in GROUPS.items():
        report = repo_metrics[repo_name]
        metrics = report["methods"][METHOD]
        native = metrics["at_k"]["10"]["recall_by_source"]["stale_native"]
        rows = [trec[query_id] for query_id in group_queries[group]]
        ndcg = metrics["ndcg_at_10"]
        max_error = max(max_error, abs(ndcg - float(np.mean([row["ndcg_cut_10"] for row in rows]))))
        groups[group] = {"scenarios": report["queries"], "gold_targets": report["gold_pairs"],
                         "hits": {cutoff: metrics["at_k"][cutoff]["hits"] for cutoff in CUTOFFS},
                         "micro_recall": {cutoff: metrics["at_k"][cutoff]["micro_recall"] for cutoff in CUTOFFS},
                         "ndcg_at_10": ndcg, "macro_r_precision": float(np.mean([row["Rprec"] for row in rows])),
                         "map": float(np.mean([row["map"] for row in rows])),
                         "native_hits_at_10": native["hits"], "native_targets": native["gold_pairs"]}
    require(max_error < 1e-12, f"pytrec_eval NDCG@10 mismatch: {max_error}")
    return {"groups": groups, "max_ndcg_error": max_error}


def verify_historical(result, historical, method):
    for group, repo_name in GROUPS.items():
        actual = result["groups"][group]
        group_ref = historical["groups"][repo_name]
        ref = group_ref["methods"][method]
        native = ref["at_k"]["10"]["recall_by_source"]["stale_native"]
        require(actual["scenarios"] == group_ref["queries"] and actual["gold_targets"] == group_ref["gold_pairs"]
                and actual["ndcg_at_10"] == ref["ndcg_at_10"] and actual["native_hits_at_10"] == native["hits"]
                and actual["native_targets"] == native["gold_pairs"]
                and all(actual["hits"][cutoff] == ref["at_k"][cutoff]["hits"]
                        and actual["micro_recall"][cutoff] == ref["at_k"][cutoff]["micro_recall"]
                        for cutoff in CUTOFFS), f"Historical metrics mismatch: {method}/{group}")


def overall_pair(result):
    group = result["groups"]["Overall"]
    return {"recall_at_10": group["micro_recall"]["10"], "ndcg_at_10": group["ndcg_at_10"]}


def summarize_neighborhoods(scans, baselines):
    result = {}
    for parameter, (low, high) in NEIGHBORHOODS.items():
        rows = [row for row in scans[parameter] if low <= row["value"] <= high]
        metrics = [overall_pair(row) for row in rows]
        ranges = {}
        for metric in metrics[0]:
            values = [row[metric] for row in metrics]
            ranges[metric] = {"min": min(values), "max": max(values), "range": max(values) - min(values)}
        result[parameter] = {"interval": [low, high], "sampled_values": [row["value"] for row in rows],
                             **ranges, "min_minus_baseline": {
                                 method: {metric: bounds["min"] - overall_pair(baseline)[metric]
                                          for metric, bounds in ranges.items()}
                                 for method, baseline in baselines.items()}}
    return result


TABLE_HEADER = ("| 取值或方法 | 组别 | R@3 | R@5 | R@10 | NDCG@10 | Macro R-Precision | MAP | M_old@10 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|")


def metric_rows(label, result):
    for group, values in result["groups"].items():
        recalls = [f"{values['hits'][cutoff]}/{values['gold_targets']} ({values['micro_recall'][cutoff]:.2%})"
                   for cutoff in CUTOFFS]
        metrics = [f"{values[name]:.4f}" for name in ("ndcg_at_10", "macro_r_precision", "map")]
        native = f"{values['native_hits_at_10']}/{values['native_targets']}"
        yield "| " + " | ".join((label, group, *recalls, *metrics, native)) + " |"


def scan_tables(scans):
    lines = []
    for parameter, rows in scans.items():
        lines.extend((f"## `{parameter}`", "", *TABLE_HEADER))
        for row in rows:
            value = row["value"]
            label = f"{value:g}" + ("（默认）" if value == DEFAULTS[parameter] else "")
            lines.extend(metric_rows(label, row))
        lines.append("")
    return "\n".join(lines)


def markdown(summary, tables):
    lines = ["# STALE v2：单参数敏感性分析", "",
             "复用 seed `20261122` 的锁定样本：60 场景（30 T1 + 30 T2）、333 个目标、16,188 条旧记忆及 240 条探针的 BGE 向量。",
             "全程只读缓存，0 次 LLM 调用、0 次编码器推理；Python socket 审计拦截已启用。",
             "每次只改变一个参数，其余固定为 `k=5, top_seeds=5, alpha=0.2, beta=0.3`。",
             "扫描前确认默认点 60 条全库排名与历史逐条一致，Overall Top-10 为 263/333，NDCG@10 为 0.6851。",
             f"逐场景及分组 NDCG@10 均经 `pytrec_eval` 核验；最大绝对误差 {summary['verification']['max_ndcg_error']:.3g}。",
             "R@3/5/10 为 Micro Recall（括号前为命中数/金标数）；MAP 不截断，R-Precision 按场景取均值。",
             "", "## 常规邻域波动（Overall）", "",
             "仅统计各区间内实际扫描的点；括号内为极差。末两列为邻域最低值减基线，依次为召回百分点 / NDCG。", "",
             "| 参数 | 扫描点 | R@10 最小–最大（极差） | NDCG@10 最小–最大（极差） | 较 BGE Dense | 较 SparseCL MS MARCO |",
             "|---|---|---:|---:|---:|---:|"]
    for parameter, row in summary["neighborhoods"].items():
        recall, ndcg = row["recall_at_10"], row["ndcg_at_10"]
        margins = [f"{delta['recall_at_10'] * 100:+.2f} / {delta['ndcg_at_10']:+.4f}"
                   for delta in row["min_minus_baseline"].values()]
        lines.append(f"| `{parameter}` | {', '.join(f'{value:g}' for value in row['sampled_values'])} | "
                     f"{recall['min']:.2%}–{recall['max']:.2%}（{recall['range'] * 100:.2f} 个百分点） | "
                     f"{ndcg['min']:.4f}–{ndcg['max']:.4f}（{ndcg['range']:.4f}） | " + " | ".join(margins) + " |")
    lines.extend(("", "本表只说明固定样本上逐个改变参数时的表现，不代表多参数联动或跨数据集稳定性；不据此更改默认值。",
                  "", "## 历史基线（排名复用）", "", *TABLE_HEADER))
    for method, result in summary["baselines"].items():
        lines.extend(metric_rows(BASELINES[method], result))
    return "\n".join(lines) + "\n\n" + tables


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    started = time.perf_counter()
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    dataset, vectors, model, protocol, hashes = load_inputs()
    historical = read_json(SOURCE / "comparison.json")
    bank_ids = {dataset.queries[index]["query_id"]: {dataset.memories[pos].memory_id for pos in memory_indices}
                for memory_indices, query_indices in dataset.groups().values() for index in query_indices}
    group_queries = {group: [query["query_id"] for query in dataset.queries
                             if group == "Overall" or query["source_ref"]["type"] == group] for group in GROUPS}
    qrels = {row["query_id"]: dict.fromkeys(target_ids(row), 1) for row in dataset.gold}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "Rprec", "map"})

    default_graphs = {}
    default_ranking = replay(dataset, vectors, {METHOD: DEFAULTS}, default_graphs)[METHOD]
    require(default_ranking == read_ranking(METHOD, bank_ids), "Default replay changed a historical full ranking")
    default = evaluate(dataset, evaluator, group_queries, default_ranking)
    verify_historical(default, historical, METHOD)
    overall = default["groups"]["Overall"]
    require(overall["hits"]["10"] == 263 and overall["gold_targets"] == 333 and f"{overall['ndcg_at_10']:.4f}" == "0.6851",
            "Default replay does not match the locked published result")
    print(f"Default verified: {len(default_ranking)} full rankings; 263/333; NDCG@10={overall['ndcg_at_10']:.16f}", flush=True)

    points = {(parameter, value): {**DEFAULTS, parameter: value} for parameter, values in SCANS.items()
              for value in values if value != DEFAULTS[parameter]}
    reranked = replay(dataset, vectors, points, default_graphs)
    scanned = {key: evaluate(dataset, evaluator, group_queries, rankings) for key, rankings in reranked.items()}
    scans = {parameter: [{"value": value, "parameters": {**DEFAULTS, parameter: value},
                          **(default if value == DEFAULTS[parameter] else scanned[parameter, value])}
                         for value in values] for parameter, values in SCANS.items()}
    baselines = {method: evaluate(dataset, evaluator, group_queries, read_ranking(method, bank_ids)) for method in BASELINES}
    for method, result in baselines.items():
        verify_historical(result, historical, method)

    verify_hashes(SOURCE, hashes)
    verify_hashes(ROOT / "memory_retrieval", protocol["code_sha256"])
    require(not NETWORK_ATTEMPTS, "Network activity was attempted during offline replay")
    checked = [default, *scanned.values(), *baselines.values()]
    summary = {"source_run": str(SOURCE), "source_sha256": hashes, "scoring_package_sha256": protocol["code_sha256"],
               "seed": 20261122, "encoder": {key: model[key] for key in ("model", "revision", "precision", "normalize")},
               "vector_shapes": VECTORS, "prompt_sha256": protocol["prompt_sha256"], "defaults": DEFAULTS,
               "offline": {"llm_calls": 0, "encoder_inferences": 0, "socket_audit_enabled": True, "socket_attempts": 0},
               "verification": {"identical_default_full_rankings": len(default_ranking), "historical_metrics_equal": True,
                                "ndcg_tolerance": 1e-12, "max_ndcg_error": max(row["max_ndcg_error"] for row in checked),
                                "verified_query_rankings": len(qrels) * len(checked)},
               "elapsed_seconds": time.perf_counter() - started, "default": default, "baselines": baselines,
               "unique_settings": len(points) + 1, "scans": scans,
               "neighborhoods": summarize_neighborhoods(scans, baselines)}
    tables = scan_tables(scans)
    report = markdown(summary, tables)
    OUTPUT.mkdir()
    for filename, text in (("summary.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                           ("report.zh.md", report)):
        with (OUTPUT / filename).open("x", encoding="utf-8") as handle:
            handle.write(text)
    print(tables)
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()

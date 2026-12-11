"""Replay frozen PARW on the 400 STALE V2 scene checkpoints."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[variable] = "1"

from scripts import run_stale_v2_dev_parw_ablation as parw

import numpy as np
from memory_retrieval.data import fingerprint, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import load_dataset
from memory_retrieval.experiment import ranked_row


cache, old, require = parw.cache, parw.old, parw.require
suite = old.suite
OUTPUT = cache.EXPERIMENTS / "stale-v2-400scene-parw-eval"
REPORT = ROOT / "reports/stale_v2_400scene_parw_eval.md"
DEV_PROTOCOL_SHA = "832f51e72509505381f5bc5255efa0da797e2d9e8bb99079645c6c220fd6a860"
BASELINE_SUMMARY_SHA = "a6218d58202c8bd690efcfbc619d9f7b2b73ab6fa8b3419488179494b0c842a0"
HISTORY_SELECTION_SHA = "f591a7ce9b443d73f53c271b5fd433e96f65846637ce5c416d0d668b4fc2b447"
ABLATIONS = {"no_centering": "去掉双中心化（初分与降分）",
             "max_instead_of_logmeanexp": "探针改取最大值（仅初分）",
             "no_graph": "去掉图传播", "no_absorption": "去掉吸收"}
PARW_METHODS = (parw.FULL, *ABLATIONS)
METHODS = (old.POST, *PARW_METHODS)
CONTRASTS = tuple((parw.FULL, method) for method in (old.POST, *ABLATIONS))
CORPORA = {"augmented": ("bge", 107708, 2218), "native": ("base", 103613, 400)}


def load_inputs():
    dev_protocol = json.loads(cache.checked_bytes(parw.OUT / "protocol.json", DEV_PROTOCOL_SHA))
    require(dev_protocol["scope"] == "locked_dev30" and dev_protocol["source"] == cache.SOURCE.name
            and dev_protocol["parameters"] == parw.PARAMS and dev_protocol["reference_sha256"] == parw.REFERENCE_SHA
            and dev_protocol["runner_sha256"] == sha256_file(Path(parw.__file__)), "Frozen PARW implementation differs")
    source_hashes = {"protocol.json": dev_protocol["protocol_sha256"],
                     "main/completion.json": dev_protocol["main_completion_sha256"]}
    protocol = json.loads(cache.checked_bytes(cache.SOURCE / "protocol.json", source_hashes["protocol.json"]))
    completion = json.loads(cache.checked_bytes(cache.SOURCE / "main/completion.json", source_hashes["main/completion.json"]))
    stage_hashes = completion["sha256"]
    stage = cache.SOURCE / "main"
    stage_protocol = json.loads(cache.checked_bytes(stage / "protocol.json", stage_hashes["protocol.json"]))
    require(completion["status"] == "complete" and completion["scope_scenes"] == 400
            and completion["stage"] == stage_protocol["stage"] == "main"
            and stage_protocol["suite_protocol_sha256"] == fingerprint(protocol)
            and protocol["reuse"]["llm_generated_history"] is False and protocol["graph"] == cache.GRAPH
            and protocol["prompt_sha256"][cache.VARIANT] == dev_protocol["prompt_sha256"] == cache.PROMPT_SHA256,
            "Frozen 400-scene source protocol differs")
    suite.verify_files(ROOT / "memory_retrieval", protocol["package_sha256"])
    manifest = json.loads(cache.checked_bytes(suite.DATA / "manifest.json", protocol["manifest_sha256"]))
    inputs = {"augmented": (cache.SOURCE / "inputs", protocol["input_sha256"]),
              "native": (old.BASE, manifest["base_files_sha256"])}
    baseline = json.loads(cache.checked_bytes(old.OUTPUT / "summary.json", BASELINE_SUMMARY_SHA))
    require(baseline["parameters"] == {"gamma": old.GAMMA, "k": old.GRAPH_K, "top_seeds": old.TOP_SEEDS, "alpha": old.ALPHA}
            and baseline["corpora"]["bge"]["provenance"]["sha256"] == source_hashes
            and baseline["corpora"]["base"]["provenance"]["bank_identity_verified"] == 400,
            "Saved three-step baseline differs")
    datasets, rankings, baseline_hashes = {}, {}, {}
    for corpus, (saved_corpus, memory_count, target_count) in CORPORA.items():
        path, input_hashes = inputs[corpus]
        suite.verify_files(path, input_hashes)
        saved = baseline["corpora"][saved_corpus]
        require(saved["status"] == "complete" and saved["provenance"]["input_sha256"] == input_hashes,
                f"Saved baseline inputs differ: {corpus}")
        dataset = load_dataset(path)
        old.check_corpus(dataset, {"T1": 200, "T2": 200}, memory_count, target_count)
        name = f"{saved_corpus}/arms/{old.POST}.jsonl"
        baseline_hashes[name] = baseline["artifacts_sha256"][name]
        data = cache.checked_bytes(old.OUTPUT / name, baseline_hashes[name])
        rankings[corpus] = {method: [] for method in METHODS}
        rankings[corpus][old.POST] = [json.loads(line) for line in data.splitlines()]
        suite.check_rows(dataset, {old.POST: rankings[corpus][old.POST]}, (old.POST,))
        datasets[corpus] = dataset

    by_scene = old.unique_index(datasets["augmented"].queries, "scenario_id")
    require(by_scene == old.unique_index(datasets["native"].queries, "scenario_id"), "Native query identities differ")
    dev = cache.load_selection(cache.DEV_SELECTION)
    require(set(dev) == set(dev_protocol["dev_scenes"]) and dev.keys() <= by_scene.keys()
            and all(by_scene[scene] == locked_query for scene, (locked_query, _) in dev.items()), "Locked Dev scope differs")
    history_path = suite.HISTORY["main"] / "selection.json"
    history = old.unique_index(json.loads(cache.checked_bytes(history_path, HISTORY_SELECTION_SHA))["scenarios"], "scenario_id")
    require(len(history) == 60 and history.keys() <= by_scene.keys() and not history.keys() & dev.keys()
            and all(record["query_id"] == by_scene[scene]["query_id"] for scene, record in history.items()),
            "Historical PARW scope differs")
    partition = old.split_queries(datasets["augmented"].queries, dev.keys())
    scopes = {"all400": partition["all400"], "remaining310": partition["holdout370"] - {record["query_id"] for record in history.values()}}
    require(len(dev) == 30 and len(scopes["remaining310"]) == 310, "Expected 310 scenes outside Dev and historical validation")
    provenance = {"suite": cache.SOURCE.name, "suite_sha256": source_hashes, "prompt_sha256": cache.PROMPT_SHA256,
                  "augmented_input_sha256": inputs["augmented"][1], "native_input_sha256": inputs["native"][1],
                  "baseline_source": old.OUTPUT.name, "baseline_summary_sha256": BASELINE_SUMMARY_SHA,
                  "baseline_rankings_sha256": baseline_hashes, "dev_protocol_sha256": DEV_PROTOCOL_SHA,
                  "historical_selection_sha256": HISTORY_SELECTION_SHA, "reference_sha256": parw.REFERENCE_SHA,
                  "dev_scenes": sorted(dev), "historical_scenes": sorted(history)}
    return datasets, rankings, scopes, (stage, stage_hashes, protocol["llm"]), provenance


def score_parw_arms(bank, query, probes, reference):
    params = parw.PARAMS
    cosines = bank @ bank.T
    others = cosines[~np.eye(len(bank), dtype=bool)]
    cutoff = float(others.mean() + params["edge_sigma"] * others.std())
    propagation = np.eye(len(bank)) + params["lambda"] * parw.laplacian(cosines, cutoff)
    bank_mean = parw.kernel(cosines).mean(axis=1)
    raw_probes, raw_query = parw.kernel(bank @ probes.T), parw.kernel(bank @ query)
    centered_probes = raw_probes - bank_mean[:, None] - raw_probes.mean(axis=0)[None, :] + bank_mean.mean()
    centered_query = raw_query - bank_mean - raw_query.mean() + bank_mean.mean()
    source, penalty = parw.source_and_penalty(centered_probes, centered_query)
    raw_source, raw_penalty = parw.source_and_penalty(raw_probes, raw_query)
    max_source, _ = parw.source_and_penalty(centered_probes, centered_query, smooth=False)
    strength = params["beta"] * penalty
    return {
        parw.FULL: reference(bank, query, probes, eta=params["eta"], beta_kill=params["beta"],
                            lam_L=params["lambda"], ts=params["edge_sigma"]),
        "no_centering": np.linalg.solve(propagation + np.diag(params["beta"] * raw_penalty), raw_source),
        "max_instead_of_logmeanexp": np.linalg.solve(propagation + np.diag(strength), max_source),
        "no_graph": source / (1. + strength),
        "no_absorption": np.linalg.solve(propagation, source),
    }


def score_scenes(datasets, rankings, source):
    stage, stage_hashes, llm = source
    augmented, native = datasets["augmented"], datasets["native"]
    native_groups = native.groups()
    golds, native_golds = (old.unique_index(dataset.gold, "query_id") for dataset in (augmented, native))
    model = {}
    reference = parw.reference_function()
    for scene, (indices, query_indices) in augmented.groups().items():
        query_index, = query_indices
        query = augmented.queries[query_index]
        query_id = query["query_id"]
        docs = [augmented.memories[index] for index in indices]
        native_docs = [native.memories[index] for index in native_groups[scene][0]]
        positions = old.base_positions(docs, native_docs)
        official, = (doc.memory_id for doc in native_docs if doc.source_ref["record_type"] == "M_old")
        require(suite.target_ids(native_golds[query_id]) == [official]
                and golds[query_id]["target_details"].get(official, {}).get("source") == "stale_native",
                f"Official target differs: {scene}")
        _, vectors, _, _ = cache.load_scene(stage, stage_hashes, query, [doc.to_dict() for doc in docs], golds[query_id], llm, model)
        query_vector = parw.normalized(vectors["queries"][0])
        probes = parw.normalized(vectors["anchored_violation_probes"])
        bank = vectors["memories"]
        for corpus, bank_docs, bank_vectors in (("augmented", docs, bank), ("native", native_docs, bank[positions])):
            require(len(bank_docs) > parw.PARAMS["graph_k"], f"Frozen Top-5 graph needs more candidates: {corpus}/{scene}")
            arm_scores = score_parw_arms(parw.normalized(bank_vectors), query_vector, probes, reference)
            require(set(arm_scores) == set(PARW_METHODS), "Unexpected PARW scoring arms")
            for method, scores in arm_scores.items():
                require(scores.shape == (len(bank_docs),) and np.isfinite(scores).all(), f"Invalid score: {corpus}/{scene}/{method}")
                rankings[corpus][method].append(ranked_row(query, bank_docs, method, scores))
    return model


def paired_comparisons(per_scene, ids):
    pairs = old.paired_statistics(per_scene, ids, contrasts=CONTRASTS)
    ids = sorted(ids)
    full = per_scene[parw.FULL]
    kinds = np.array([full[query_id]["type"] for query_id in ids])
    strata = [np.flatnonzero(kinds == kind) for kind in ("T1", "T2")]
    rng = np.random.default_rng(old.SEED)
    draws = np.concatenate([rng.choice(stratum, (old.BOOTSTRAPS, len(stratum)), replace=True)
                            for stratum in strata if len(stratum)], axis=1)
    target_counts = np.array([full[query_id]["gold_count"] for query_id in ids])
    boot_targets = target_counts[draws].sum(axis=1)
    for pair in pairs:
        control = per_scene[pair["baseline"]]
        for cutoff in (3, 5):
            hits = f"hits{cutoff}"
            delta = np.array([full[query_id][hits] - control[query_id][hits] for query_id in ids])
            pair[f"delta_recall{cutoff}"] = float(delta.sum() / target_counts.sum())
            pair[f"recall{cutoff}_ci95"] = np.quantile(delta[draws].sum(axis=1) / boot_targets, [0.025, 0.975]).tolist()
    return pairs


def evaluate(dataset, rankings, scopes):
    _, ndcg, depths, verification = suite.evaluate_rankings(dataset, rankings)
    per_scene = old.per_scene_metrics(dataset, rankings)
    require(all(abs(row["ndcg10"] - ndcg[method][query_id]) < 1e-12
                and row["depth80"] == depths[method][query_id]["depth"]
                for method, records in per_scene.items() for query_id, row in records.items()), "Per-scene metric verification failed")
    results = {}
    for scope, ids in scopes.items():
        groups = {group: old.aggregate(per_scene, {query_id for query_id in ids
                  if group == "Overall" or per_scene[old.POST][query_id]["type"] == group}) for group in old.GROUPS}
        results[scope] = {"query_ids": sorted(ids), "groups": groups, "paired": paired_comparisons(per_scene, ids)}
    return {"verification": verification, "scopes": results}, per_scene


def format_interval(pair, metric, *, scale=1, decimals=4):
    values = (pair[f"delta_{metric}"], *pair[f"{metric}_ci95"])
    point, lower, upper = (f"{value * scale:+.{decimals}f}" for value in values)
    return f"{point} [{lower}, {upper}]"


def markdown(results):
    labels = {old.POST: "原三步法", parw.FULL: "完整 PARW", **ABLATIONS}
    scope_labels = {"all400": "全量 400 场景", "remaining310": "排除 Dev 30 与历史 60 后的 310 场景"}
    lines = ["# STALE V2 400 场景：PARW 冻结离线复测", "",
             "使用同批已保存的 BGE 向量和四条探针。原三步法复用完整排名，PARW 在两种旧库中分别按场景建图和评分。",
             "API 调用、模型加载和推理均为 0。95% 配对区间以场景为单位按 T1/T2 分层抽样 20,000 次。",
             f"NDCG@10 双侧 Wilcoxon p 值在每个库与范围内的 {len(CONTRASTS)} 个总体对比中分别做 Holm 校正。", ""]
    for corpus, name in (("augmented", "扩增库"), ("native", "纯原生库")):
        lines.extend((f"## {name}", ""))
        for scope, result in results[corpus]["scopes"].items():
            lines.extend((f"### {scope_labels[scope]}", ""))
            for heading, methods in (("主比较", (old.POST, parw.FULL)), ("主体消融", PARW_METHODS)):
                lines.extend((f"#### {heading}", "",
                              "| 分组 | 方法 | R@3 | R@5 | R@10 | NDCG@10 | 官方目标@10 | 已标相容@10 |",
                              "|---|---|---:|---:|---:|---:|---:|---:|"))
                for group, metrics in result["groups"].items():
                    for method in methods:
                        metric = metrics[method]
                        compatible = str(metric["compatible10"]) if corpus == "augmented" else "—"
                        lines.append(f"| {group} | {labels[method]} | {metric['recall3']:.2%} | {metric['recall5']:.2%} | "
                                     f"{metric['recall10']:.2%} | {metric['ndcg10']:.4f} | "
                                     f"{metric['native_hits10']}/{metric['scenes']} | {compatible} |")
                lines.append("")
            lines.extend(("#### 总体配对比较", "",
                          "| 完整 PARW 减去的对照 | ΔR@3（百分点） | ΔR@5（百分点） | ΔR@10（百分点） | ΔNDCG@10 | Holm 校正 p |",
                          "|---|---:|---:|---:|---:|---:|"))
            for pair in result["paired"]:
                recall = [format_interval(pair, f"recall{cutoff}", scale=100, decimals=2) for cutoff in (3, 5, 10)]
                ndcg = format_interval(pair, "ndcg10")
                lines.append("| " + " | ".join([labels[pair["baseline"]], *recall, ndcg, f"{pair['holm_p_ndcg']:.4g}"]) + " |")
            lines.append("")
    return "\n".join(lines)


def run(output):
    datasets, rankings, scopes, source, provenance = load_inputs()
    encoder = score_scenes(datasets, rankings, source)
    results = {}
    for corpus, dataset in datasets.items():
        results[corpus], per_scene = evaluate(dataset, rankings[corpus], scopes)
        write_jsonl(output / corpus / "rankings.jsonl", (row for method in METHODS for row in rankings[corpus][method]))
        write_json(output / corpus / "per_scene.json", per_scene)
    write_json(output / "protocol.json", {"methods": METHODS, "primary_ablations": tuple(ABLATIONS), "contrasts": CONTRASTS,
               "parw_parameters": parw.PARAMS, "encoder": encoder,
               "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0, "provenance": provenance,
               "runner_sha256": sha256_file(Path(__file__)), "bootstrap": {"seed": old.SEED, "draws": old.BOOTSTRAPS, "strata": ["T1", "T2"]},
               "wilcoxon_holm_family": {"metric": "ndcg10", "scope": "within_each_corpus_and_scope_overall", "comparisons": len(CONTRASTS)}})
    write_json(output / "summary.json", results)
    (output / "report.zh.md").write_text(markdown(results), encoding="utf-8")
    files = [path.relative_to(output).as_posix() for path in sorted(output.rglob("*")) if path.is_file()]
    write_json(output / "completion.json", {"status": "complete", "scope": OUTPUT.name, "sha256": suite.hash_files(output, files)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Publish the saved report from a completed run")
    args = parser.parse_args()
    if not args.publish_report:
        cache.require_new_output(OUTPUT)
        cache.require_new_output(REPORT)
        with TemporaryDirectory(dir=OUTPUT.parent, prefix=f".{OUTPUT.name}-") as temporary:
            staged = Path(temporary) / "result"
            run(staged)
            cache.rename_directory_noreplace(staged, OUTPUT)
    completion = suite.read(OUTPUT / "completion.json")
    require(completion["status"] == "complete" and completion["scope"] == OUTPUT.name, "Completed evaluation required")
    cache.publish_once(REPORT, cache.checked_bytes(OUTPUT / "report.zh.md", completion["sha256"]["report.zh.md"]))
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()

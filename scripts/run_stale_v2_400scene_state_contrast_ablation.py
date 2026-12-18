"""Replay four single-module ablations against the completed STALE V2 400-scene full method."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def offline(event, args):
    blocked = {"torch", "transformers", "sentence_transformers", "onnxruntime", "openai"}
    if event.startswith("socket.") or (event == "import" and args[0].split(".")[0] in blocked):
        raise RuntimeError(f"Offline ablation blocked {event}")


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.addaudithook(offline)
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"

import numpy as np

from memory_retrieval import bipolar_graph as graph
from memory_retrieval.data import fingerprint, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_400scene_state_contrast_eval as full
from scripts import run_stale_v2_dev30_state_contrast_fresh as dev
from scripts import run_stale_v2_generic_conflict_comparison as generic
from scripts import run_stale_v2_suite as suite


cache, require = full.cache, full.require
OUTPUT = cache.EXPERIMENTS / "stale-v2-400scene-state-contrast-ablation-directed-20261218"
REPORT = ROOT / "reports/stale_v2_400scene_state_contrast_ablation_directed.md"
FULL_COMPLETION = "39fec08126a8d7f55b40bb1ce5a8177c6fd5dc49b9d26b55fa5317d5e3d1b6e8"
GENERIC_COMPLETION = "4cca3a8a6afd2d0c743bc8078319c69dad16bbd0441e62ddf670f8137f88b276"
FULL = full.METHOD
GENERIC = "generic_four_rewrites"
NO_CENTER = "without_double_centering"
NO_CONTRAST, NO_GRAPH = dev.NO_CONTRAST, dev.NO_GRAPH
LABELS = {
    FULL: "完整方法",
    GENERIC: "四维违例探针换为通用冲突四改写",
    NO_CENTER: "去掉双中心化校准",
    NO_CONTRAST: "去掉状态对照惩罚",
    NO_GRAPH: "去掉强关联图传播",
}
ARTIFACTS = ["protocol.json", "summary.json", "report.zh.md", *(f"arms/{arm}.jsonl" for arm in LABELS)]


def load_reference(dataset, provenance):
    root = full.OUTPUT
    completion = json.loads(cache.checked_bytes(root / "completion.json", FULL_COMPLETION))
    require(completion["status"] == "complete" and completion["scope"] == root.name
            and completion["scenario_count"] == len(dataset.queries), "Incomplete full-method reference")
    hashes = completion["sha256"]
    suite.hash_files(root, ["protocol.json", "summary.json", "augmented/rankings.jsonl"], hashes)
    protocol = suite.read(root / "protocol.json")
    require(protocol["method"] == FULL and protocol["parameters"] == full.method_parameters()
            and protocol["source"] == provenance
            and protocol["scenario_ids"] == [query["scenario_id"] for query in dataset.queries]
            and protocol["scorer_sha256"] == sha256_file(Path(graph.__file__)),
            "Full-method inputs, scorer or parameters differ")
    rows = read_jsonl(root / "augmented/rankings.jsonl")
    suite.check_rows(dataset, {FULL: rows}, (FULL,))
    for row in rows:
        keys = [(-item["score"], item["memory_id"]) for item in row["ranked_candidates"]]
        require(keys == sorted(keys), f"Full-method order differs: {row['query_id']}")
    reference = suite.read(root / "summary.json")["corpora"]["augmented"]["metrics"]["Overall"]
    return rows, reference, protocol["encoder"]


def generic_hashes(dataset, llm, encoder, provenance):
    root = generic.OUTPUT
    completion = json.loads(cache.checked_bytes(root / "completion.json", GENERIC_COMPLETION))
    require(completion["status"] == "complete" and completion["scenes"] == len(dataset.queries),
            "Incomplete generic rewrite cache")
    hashes = completion["sha256"]
    protocol = json.loads(cache.checked_bytes(root / "protocol.json", hashes["protocol.json"]))
    source = protocol["source"]
    require(source["protocol_sha256"] == full.SOURCE_HASHES["protocol.json"]
            and source["completion_sha256"] == full.SOURCE_HASHES["main/completion.json"]
            and source["input_sha256"] == provenance["input_sha256"]["augmented"]
            and protocol["llm"] == llm and protocol["encoder"] == encoder
            and protocol["prompt"] == generic.PROMPT and protocol["prompt_sha256"] == generic.PROMPT_SHA256
            and protocol["format_rule"] == generic.FORMAT_RULE, "Generic rewrite protocol differs")
    return hashes


def load_rewrites(query, docs, hashes, llm, encoder):
    root = generic.OUTPUT
    prefix = f"scenes/{query['scenario_id']}/"
    request = f"requests/{query['query_id']}.json"
    checkpoint = json.loads(cache.checked_bytes(root / (prefix + "complete.json"), hashes[prefix + "complete.json"]))
    require(checkpoint["query_sha256"] == fingerprint(query)
            and checkpoint["memory_ids"] == [doc.memory_id for doc in docs]
            and checkpoint["request_sha256"] == hashes[request], "Generic query, request or bank order differs")
    record = json.loads(cache.checked_bytes(root / request, hashes[request]))
    settings = SimpleNamespace(llm_model=llm["model"], llm_identity=lambda: llm)
    require(generic.valid_record(record, query, settings), "Missing successful generic response")
    stem = f"vectors/bge/{generic.GROUP}"
    names = (stem + ".json", stem + ".npy")
    for name in names:
        require(checkpoint["sha256"][name] == hashes[prefix + name], "Generic vector checkpoint differs")
    suite.hash_files(root / prefix, names, checkpoint["sha256"])
    meta = suite.read(root / prefix / (stem + ".json"))
    require(meta["model"] == encoder and meta["group"] == generic.GROUP
            and meta["text_sha256"] == fingerprint(record["texts"])
            and meta["sha256"] == hashes[prefix + stem + ".npy"], "Generic BGE identity or text alignment differs")
    return suite.unit_vectors(root / prefix / (stem + ".npy"), (4, suite.DIMENSIONS))


def score_ablations(query, probes, rewrites, bank, weights):
    centered = dev.state_components(bank, query, probes)
    initial, penalty = centered["old_initial"], centered["penalty"]
    unit_bank = dev.unit_rows(bank)
    raw_old = unit_bank @ dev.unit_rows(probes).mean(axis=0)
    raw_new = unit_bank @ dev.unit_rows(query[None, :])[0]

    def solve(signal, difference, adjacency):
        scores, _ = dev.solve_state(signal, difference, adjacency,
                                    beta=graph.STATE_CONTRAST_BETA, lam=graph.STATE_CONTRAST_LAMBDA)
        return scores

    return {
        GENERIC: graph.compute_state_contrast_scores(query, rewrites, bank, weights),
        NO_CENTER: solve(raw_old - raw_old.min(), np.maximum(0.0, raw_new - raw_old), weights),
        NO_CONTRAST: solve(initial, np.zeros_like(penalty), weights),
        NO_GRAPH: solve(initial, penalty, np.zeros_like(weights)),
    }


def score_scenes(dataset, hashes, rewrite_hashes, llm, encoder):
    golds = full.checks.unique_index(dataset.gold, "query_id")
    rows = {arm: [] for arm in LABELS if arm != FULL}
    for indices, query_indices in dataset.groups().values():
        query_index, = query_indices
        query = dataset.queries[query_index]
        docs = [dataset.memories[index] for index in indices]
        _, vectors, _, _ = cache.load_scene(full.SOURCE / "main", hashes, query,
                                           [doc.to_dict() for doc in docs], golds[query["query_id"]], llm, encoder)
        rewrites = load_rewrites(query, docs, rewrite_hashes, llm, encoder)
        bank = vectors["memories"]
        weights = graph.build_state_contrast_graph(bank, docs)
        scores = score_ablations(vectors["queries"][0], vectors["anchored_violation_probes"], rewrites, bank, weights)
        for arm, values in scores.items():
            rows[arm].append(ranked_row(query, docs, arm, values))
    return rows


def metrics(values):
    return {**{f"R@{cutoff}": values["at_k"][cutoff]["micro_recall"] for cutoff in ("3", "5", "10")},
            "NDCG@10": values["ndcg_at_10"]}


def markdown(summary):
    lines = ["# STALE V2 全量模块消融（有向强关联图）", "",
             f"扩增库 {summary['scenario_count']} 个场景、{summary['gold_pairs']} 个金标，含 Dev30。"
             "比较各模块对检索的影响。召回率按金标微平均，NDCG@10 按查询平均，均经 pytrec_eval 复核。",
             "完整方法复用已完成排名。消融复用同源 DeepSeek 文本与 BGE 向量，不新增 API 调用、模型加载或推理。",
             "探针替换使用历史通用冲突改写的前四条，同时用于初分与状态对照，不是取消生成。"
             "去双中心化时，新旧状态均使用未中心化的单位向量点积。"
             "去惩罚只置零对照项，去图只置零图项。其余保持 β=2、λ=2.5、有向非自身 Top-5（不做对称化）、边阈值系数 2。",
             "", "| 方法 | R@3 | R@5 | R@10 | NDCG@10 |", "|---|---:|---:|---:|---:|"]
    for arm, label in LABELS.items():
        values = summary["metrics"][arm]
        lines.append(f"| {label} | {values['R@3']:.2%} | {values['R@5']:.2%} | "
                     f"{values['R@10']:.2%} | {values['NDCG@10']:.4f} |")
    return "\n".join(lines) + "\n"


def run(output):
    datasets, hashes, llm, provenance = full.load_inputs()
    dataset = datasets["augmented"]
    reference, expected, encoder = load_reference(dataset, provenance)
    rewrite_hashes = generic_hashes(dataset, llm, encoder, provenance)
    rows = {FULL: reference, **score_scenes(dataset, hashes, rewrite_hashes, llm, encoder)}
    count = sum(full.TYPES.values())
    require(rows.keys() == LABELS.keys(), "Unexpected ablation arms")
    groups, _, _, verification = suite.evaluate_rankings(dataset, rows)
    overall = groups["Overall"]
    measured = {arm: metrics(overall["methods"][arm]) for arm in LABELS}
    require(verification["verified_query_rankings"] == count * len(LABELS)
            and overall["gold_pairs"] == full.CORPORA["augmented"][1]
            and measured[FULL] == metrics(expected), "Coverage or saved full-method metrics differ")
    summary = {"scenario_count": count, "gold_pairs": overall["gold_pairs"],
               "metrics": measured, "verification": verification}
    protocol = {"corpus": "augmented", "methods": LABELS, "parameters": full.method_parameters(),
                "source": provenance, "encoder": encoder, "scenario_ids": [item["scenario_id"] for item in dataset.queries],
                "full_rankings_source": full.OUTPUT.name, "full_completion_sha256": FULL_COMPLETION,
                "generic_source": generic.OUTPUT.name, "generic_completion_sha256": GENERIC_COMPLETION,
                "generic_prompt_sha256": generic.PROMPT_SHA256, "generic_format": generic.FORMAT_RULE,
                "code_sha256": {path.name: sha256_file(path) for path in map(Path, (
                    __file__, graph.__file__, dev.__file__, generic.__file__, full.__file__, suite.__file__, cache.__file__))},
                "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0, "no_parameter_search": True}
    for arm, records in rows.items():
        write_jsonl(output / "arms" / f"{arm}.jsonl", records)
    write_json(output / "protocol.json", protocol)
    write_json(output / "summary.json", summary)
    (output / "report.zh.md").write_text(markdown(summary), encoding="utf-8")
    write_json(output / "completion.json", {"status": "complete", "scope": OUTPUT.name, "scenario_count": count,
               "ranking_count": count * len(LABELS), "sha256": suite.hash_files(output, ARTIFACTS)})


def publish_report():
    require(OUTPUT.is_dir() and not OUTPUT.is_symlink(), "Completed output directory required")
    completion = suite.read(OUTPUT / "completion.json")
    count = sum(full.TYPES.values())
    require(completion["status"] == "complete" and completion["scope"] == OUTPUT.name
            and completion["scenario_count"] == count and completion["ranking_count"] == count * len(LABELS)
            and set(completion["sha256"]) == set(ARTIFACTS), "Completed ablation required")
    suite.verify_files(OUTPUT, completion["sha256"])
    cache.publish_once(REPORT, cache.checked_bytes(OUTPUT / "report.zh.md", completion["sha256"]["report.zh.md"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Publish only the completed run's saved report")
    args = parser.parse_args(argv)
    if not args.publish_report:
        cache.require_new_output(OUTPUT)
        cache.require_new_output(REPORT)
        with TemporaryDirectory(dir=OUTPUT.parent, prefix=f".{OUTPUT.name}-") as temporary:
            staged = Path(temporary) / "result"
            run(staged)
            cache.rename_directory_noreplace(staged, OUTPUT)
    publish_report()
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()

"""Offline evaluation of the full state-contrast method on all STALE V2 scenes."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def offline(event, args):
    blocked = {"torch", "transformers", "sentence_transformers", "onnxruntime", "openai"}
    if event.startswith("socket.") or (event == "import" and args[0].split(".")[0] in blocked):
        raise RuntimeError(f"Offline evaluation blocked {event}")


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.addaudithook(offline)
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"

from memory_retrieval import bipolar_graph as graph
from memory_retrieval.data import fingerprint, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import load_dataset
from memory_retrieval.experiment import ranked_row
from scripts import historical_v2_compat
from scripts import run_stale_v2_dev_30scene_error_taxonomy as cache
from scripts import run_stale_v2_frozen_bank_centrality_eval as checks
from scripts import run_stale_v2_suite as suite


require = cache.require
METHOD = graph.STATE_CONTRAST_METHOD
SOURCE = cache.SOURCE
SOURCE_HASHES = {
    "protocol.json": "9335d5091991d86b8d36239c6e62d63baf261d0ad6e8ed7e751ad953afb1416a",
    "main/completion.json": "9b58779fc8bc24713064cfe9fe003556710fd9bb21692ba24d46a7493e98bc7a",
}
OUTPUT = cache.EXPERIMENTS / "stale-v2-400scene-state-contrast-eval-directed-20261218"
REPORT = ROOT / "reports/stale_v2_400scene_state_contrast_eval_directed.md"
TYPES = {"T1": 200, "T2": 200}
CORPORA = {"augmented": (107708, 2218), "native": (103613, 400)}
PARAMETERS = {"beta": 2.0, "lambda": 2.5, "graph_k": 5, "edge_sigma": 2.0}


def load_inputs():
    suite.verify_files(SOURCE, SOURCE_HASHES)
    protocol = suite.read(SOURCE / "protocol.json")
    completion = suite.read(SOURCE / "main/completion.json")
    hashes = completion["sha256"]
    stage = json.loads(cache.checked_bytes(SOURCE / "main/protocol.json", hashes["protocol.json"]))
    require(completion["status"] == "complete" and completion["scope_scenes"] == sum(TYPES.values())
            and completion["stage"] == stage["stage"] == "main"
            and stage["suite_protocol_sha256"] == fingerprint(protocol)
            and protocol["reuse"]["llm_generated_history"] is False
            and protocol["prompt_sha256"][cache.VARIANT] == cache.PROMPT_SHA256 == graph.ANCHORED_PROMPT_SHA256,
            "Frozen main stage or probe protocol differs")
    historical = historical_v2_compat.select_implementation(protocol["package_sha256"], ROOT / "memory_retrieval")
    historical.verify()
    manifest = json.loads(cache.checked_bytes(suite.DATA / "manifest.json", protocol["manifest_sha256"]))
    inputs = {"augmented": (SOURCE / "inputs", protocol["input_sha256"]),
              "native": (checks.BASE, manifest["base_files_sha256"])}
    datasets = {}
    for corpus, (path, expected) in inputs.items():
        suite.verify_files(path, expected)
        datasets[corpus] = load_dataset(path)
        checks.check_corpus(datasets[corpus], TYPES, *CORPORA[corpus])
    require(checks.unique_index(datasets["augmented"].queries, "scenario_id")
            == checks.unique_index(datasets["native"].queries, "scenario_id"), "Query identities differ")
    provenance = {"source": SOURCE.name, "source_sha256": SOURCE_HASHES,
                  "historical_package_source": historical.source, "source_package_sha256": protocol["package_sha256"],
                  "input_sha256": {name: expected for name, (_, expected) in inputs.items()},
                  "request_model": protocol["llm"]["model"], "prompt_sha256": cache.PROMPT_SHA256}
    return datasets, hashes, protocol["llm"], provenance


def score_scenes(datasets, hashes, llm):
    augmented, native = datasets["augmented"], datasets["native"]
    native_groups = native.groups()
    golds = checks.unique_index(augmented.gold, "query_id")
    native_golds = checks.unique_index(native.gold, "query_id")
    rankings = {corpus: [] for corpus in CORPORA}
    encoder = {}
    for scene, (indices, query_indices) in augmented.groups().items():
        query_index, = query_indices
        query = augmented.queries[query_index]
        query_id = query["query_id"]
        docs = [augmented.memories[index] for index in indices]
        native_docs = [native.memories[index] for index in native_groups[scene][0]]
        positions = checks.base_positions(docs, native_docs)
        official, = (doc.memory_id for doc in native_docs if doc.source_ref["record_type"] == "M_old")
        require(suite.target_ids(native_golds[query_id]) == [official]
                and golds[query_id]["target_details"].get(official, {}).get("source") == "stale_native",
                f"Official target differs: {scene}")
        _, vectors, _, _ = cache.load_scene(SOURCE / "main", hashes, query, [doc.to_dict() for doc in docs],
                                           golds[query_id], llm, encoder)
        for corpus, bank_docs, bank in (("augmented", docs, vectors["memories"]),
                                        ("native", native_docs, vectors["memories"][positions])):
            weights = graph.build_state_contrast_graph(bank, bank_docs)
            scores = graph.compute_state_contrast_scores(vectors["queries"][0],
                                                         vectors["anchored_violation_probes"], bank, weights)
            rankings[corpus].append(ranked_row(query, bank_docs, METHOD, scores))
    return rankings, encoder


def method_parameters():
    parameters = {"beta": graph.STATE_CONTRAST_BETA, "lambda": graph.STATE_CONTRAST_LAMBDA,
                  "graph_k": graph.STATE_CONTRAST_K, "edge_sigma": graph.STATE_CONTRAST_EDGE_SIGMA}
    require(METHOD == "state_contrast_graph" and parameters == PARAMETERS, "Frozen state-contrast method differs")
    return parameters


def markdown(summary):
    lines = ["# STALE V2 全量 400 场景：完整状态对照方法（有向强关联图）", "",
             "复用历史 DeepSeek 四探针及冻结 BGE 向量。两库独立建图、评分。全量结果包含 Dev30。",
             "采用双中心化四探针均值初分、状态对照惩罚和有向强关联图联立求解（不做对称化）。β=2，λ=2.5，"
             "非自身 Top-5，边阈值为非对角余弦均值加两倍总体标准差。",
             "召回率按金标数微平均，NDCG@10 按查询平均，经 pytrec_eval 复核。"
             "本次 API 调用、模型加载和推理均为 0。", ""]
    for corpus, title in (("augmented", "扩增库"), ("native", "纯原生库")):
        lines.extend([f"## {title}", "", "| 范围 | R@3 | R@5 | R@10 | NDCG@10 |", "|---|---:|---:|---:|---:|"])
        for group in checks.GROUPS:
            metric = summary["corpora"][corpus]["metrics"][group]
            recalls = " | ".join(f"{metric['at_k'][key]['micro_recall']:.2%}" for key in ("3", "5", "10"))
            lines.append(f"| {group} | {recalls} | {metric['ndcg_at_10']:.4f} |")
        lines.append("")
    return "\n".join(lines)


def run(output):
    parameters = method_parameters()
    datasets, hashes, llm, provenance = load_inputs()
    rankings, encoder = score_scenes(datasets, hashes, llm)
    count = sum(TYPES.values())
    summary = {"method": METHOD, "scenario_count": count, "scenario_types": TYPES,
               "ranking_count": sum(map(len, rankings.values())), "corpora": {}}
    for corpus, dataset in datasets.items():
        rows = rankings[corpus]
        groups, _, _, verification = suite.evaluate_rankings(dataset, {METHOD: rows})
        require(verification["verified_query_rankings"] == count and groups["Overall"]["gold_pairs"] == CORPORA[corpus][1],
                f"Unexpected evaluated scope: {corpus}")
        summary["corpora"][corpus] = {"verification": verification,
                                      "metrics": {group: groups[group]["methods"][METHOD] for group in checks.GROUPS}}
        write_jsonl(output / corpus / "rankings.jsonl", rows)
    protocol = {"method": METHOD, "parameters": parameters, "source": provenance, "encoder": encoder,
                "scenario_ids": [query["scenario_id"] for query in datasets["augmented"].queries],
                "runner_sha256": sha256_file(Path(__file__)), "scorer_sha256": sha256_file(Path(graph.__file__)),
                "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0, "no_parameter_search": True}
    write_json(output / "protocol.json", protocol)
    write_json(output / "summary.json", summary)
    (output / "report.zh.md").write_text(markdown(summary), encoding="utf-8")
    artifacts = ["summary.json", "protocol.json", "report.zh.md", *(f"{name}/rankings.jsonl" for name in CORPORA)]
    write_json(output / "completion.json", {"status": "complete", "scope": OUTPUT.name,
               "scenario_count": count, "ranking_count": summary["ranking_count"],
               "sha256": suite.hash_files(output, artifacts)})


def publish_report():
    require(OUTPUT.is_dir() and not OUTPUT.is_symlink(), "Completed output directory required")
    completion = suite.read(OUTPUT / "completion.json")
    require(completion["status"] == "complete" and completion["scope"] == OUTPUT.name
            and completion["scenario_count"] == sum(TYPES.values())
            and completion["ranking_count"] == sum(TYPES.values()) * len(CORPORA), "Completed evaluation required")
    suite.verify_files(OUTPUT, completion["sha256"])
    cache.publish_once(REPORT, cache.checked_bytes(OUTPUT / "report.zh.md", completion["sha256"]["report.zh.md"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Only publish a completed run's saved report")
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

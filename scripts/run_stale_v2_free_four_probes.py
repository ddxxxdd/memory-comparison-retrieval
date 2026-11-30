"""Ablate the four prescribed conflict-probe dimensions on all 400 STALE v2 scenes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import difflib
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np
import pytrec_eval
from dotenv import dotenv_values

from memory_retrieval.api import APIClient, APIError, usage_summary
from memory_retrieval.bipolar_graph import ANCHORED_FOUR_DIM_PROMPT, ANCHORED_PROMPT_SHA256
from memory_retrieval.config import Settings
from memory_retrieval.data import canonical_json, fingerprint, read_jsonl, sha256_file, write_jsonl
from memory_retrieval.dataset import load_dataset
from memory_retrieval.evaluation import ranking_metrics
from memory_retrieval.experiment import ranked_row
from memory_retrieval.sparsecl import ndcg_at_10
from scripts import run_stale_v2_suite as suite


SOURCE = ROOT / "runs/experiments/stale-v2-400scene-suite-current-env-20261125"
OUTPUT = ROOT / "runs/experiments/stale-v2-400scene-free-four-probes"
CONTROL, FREE = "anchored_probes_only", "free_four_probes_only"
VARIANT = "free_four_conflict_probes"
EXPECTED_COUNTS = suite.EXPECTED_COUNTS
EXPECTED_CONTROL_HITS = 1500
ORIGINAL_PROMPT_SHA256 = "a38b198018c62846780914f1ef90fe2461ee1554c421d42996f54525f93217bf"
SEED, BOOTSTRAPS = 20261122, 20000
require, read, atomic_json = suite.require, suite.read, suite.atomic_json


def remove_dimensions(prompt):
    lines = prompt.splitlines(keepends=True)
    start = lines.index("Use one probe for each dimension, in this order:\n")
    require(len(lines[start + 1:start + 5]) == 4 and all(
        line.startswith(f"({letter}) ") for line, letter in zip(lines[start + 1:start + 5], "abcd", strict=True)),
        "The frozen prompt must contain exactly the four expected dimension definitions")
    return "".join(lines[:start] + lines[start + 5:])


FREE_PROMPT = remove_dimensions(ANCHORED_FOUR_DIM_PROMPT)
FREE_PROMPT_SHA256 = hashlib.sha256(FREE_PROMPT.encode()).hexdigest()


def prompt_diff():
    return "".join(difflib.unified_diff(ANCHORED_FOUR_DIM_PROMPT.splitlines(keepends=True),
                                       FREE_PROMPT.splitlines(keepends=True), fromfile="four_dimensions", tofile="free_four"))


def file_settings():
    """Read the project's current .env without inheriting process overrides or logging credentials."""
    values = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False)

    def value(name, default=""):
        return (values.get(name) or default).strip()

    mode, temperature = value("LLM_JSON_MODE", "true").lower(), value("LLM_TEMPERATURE")
    require(mode in {"true", "false"}, "Invalid LLM_JSON_MODE in .env")
    settings = Settings(llm_base_url=value("LLM_BASE_URL"), llm_api_key=value("LLM_API_KEY"), llm_model=value("LLM_MODEL"),
                        llm_temperature=float(temperature) if temperature else None, llm_json_mode=mode == "true",
                        llm_reasoning_effort=value("LLM_REASONING_EFFORT").lower() or None,
                        timeout=float(value("API_TIMEOUT_SECONDS", "120")), max_retries=int(value("API_MAX_RETRIES", "4")),
                        rate_limit_backoff=float(value("API_RATE_LIMIT_BACKOFF", "8")))
    settings.require(llm=True)
    require(settings.timeout > 0 and settings.max_retries >= 0 and settings.rate_limit_backoff >= 0, "Invalid API transport settings")
    return settings


def request_payload(query, model):
    payload = suite.llm_request(query, suite.ANCHOR, model)
    payload["messages"][0]["content"] = FREE_PROMPT
    return payload


def decode(response, model):
    # Identical structure/truncation checks to the four-dimension control; no semantic regeneration.
    return suite.decode_texts(response, suite.ANCHOR, model)


def load_control(source, settings):
    source = source.resolve()
    stage = source / "main"
    protocol, completion = read(source / "protocol.json"), read(stage / "completion.json")
    hashes = completion["sha256"]
    suite.hash_files(stage, ("protocol.json", f"arms/{CONTROL}.jsonl"), hashes)
    stage_protocol = read(stage / "protocol.json")
    require(completion["status"] == "complete" and completion["stage"] == stage_protocol["stage"] == "main"
            and stage_protocol["suite_protocol_sha256"] == fingerprint(protocol), "Incomplete or inconsistent main control")
    require(ANCHORED_PROMPT_SHA256 == ORIGINAL_PROMPT_SHA256
            == protocol["prompt_sha256"][suite.ANCHOR] and protocol["graph"] == suite.GRAPH,
            "Frozen control prompt or graph parameters differ")
    require(protocol["llm"] == settings.llm_identity(), "Current .env gateway/model/generation settings differ from the control")
    transport = {key: getattr(settings, key) for key in ("timeout", "max_retries", "rate_limit_backoff")}
    require(protocol["transport"] == transport and protocol["probe_workers"] == suite.WORKERS,
            "Current transport/concurrency differs from the control")
    suite.verify_files(source / "inputs", protocol["input_sha256"])
    suite.verify_files(ROOT / "memory_retrieval", protocol["package_sha256"])
    dataset = load_dataset(source / "inputs")
    counts = {"queries": len(dataset.queries), "memories": len(dataset.memories),
              "targets": sum(len(row["conflict_old_memory_ids"]) for row in dataset.gold),
              **Counter(query["source_ref"]["type"] for query in dataset.queries)}
    require(counts == protocol["dataset_counts"] == EXPECTED_COUNTS
            and len(dataset.groups()) == len(dataset.queries), "Expected all 400 frozen STALE v2 scenes")
    control = read_jsonl(stage / "arms" / f"{CONTROL}.jsonl")
    suite.check_rows(dataset, {CONTROL: control}, (CONTROL,))
    rows = {row["query_id"]: row for row in control}
    banks, model, selected_hashes = {}, {}, {}
    for scene_id, (memory_indices, query_indices) in dataset.groups().items():
        query_index, = query_indices
        query, gold = dataset.queries[query_index], dataset.gold[query_index]
        docs = [dataset.memories[index] for index in memory_indices]
        checkpoint_name = f"scenes/{scene_id}/complete.json"
        request_name = f"requests/{suite.ANCHOR}/{query['query_id']}.json"
        suite.hash_files(stage, (checkpoint_name, request_name), hashes)
        checkpoint = read(stage / checkpoint_name)
        require(checkpoint["query_id"] == query["query_id"] and checkpoint["query_sha256"] == fingerprint(query)
                and checkpoint["gold_sha256"] == fingerprint(gold) and checkpoint["memory_ids"] == [doc.memory_id for doc in docs]
                and checkpoint["request_sha256"][request_name] == hashes[request_name], f"Scene input alignment differs: {scene_id}")
        require(suite.validate_request(read(stage / request_name), query, suite.ANCHOR, settings), "Missing valid control probes")
        directory = stage / "scenes" / scene_id
        for name in ("vectors/bge/memories.json", "vectors/bge/memories.npy"):
            require(checkpoint["sha256"][name] == hashes[f"scenes/{scene_id}/{name}"], "Scene and stage hashes differ")
            suite.hash_files(directory, (name,), checkpoint["sha256"])
        metadata = read(directory / "vectors/bge/memories.json")
        identity = metadata["model"]
        suite.verify_model_identity(identity, "bge", identity["model_files_sha256"])
        require((not model or model == identity) and metadata["group"] == "memories"
                and metadata["text_sha256"] == fingerprint([doc.content.strip() for doc in docs])
                and metadata["sha256"] == checkpoint["sha256"]["vectors/bge/memories.npy"], "BGE bank identity or text alignment differs")
        model.update(identity)
        bank_path = directory / "vectors/bge/memories.npy"
        suite.unit_vectors(bank_path, (len(docs), suite.DIMENSIONS))
        bank_scores = rows[query["query_id"]]["ranked_candidates"]
        keys = [(-item["score"], item["memory_id"]) for item in bank_scores]
        require(keys == sorted(keys), "Control ranking breaks score/ID tie ordering")
        banks[scene_id] = bank_path
        selected_hashes[checkpoint_name] = hashes[checkpoint_name]
        selected_hashes[request_name] = hashes[request_name]
    scores = ranking_metrics({qid: [item["memory_id"] for item in row["ranked_candidates"]] for qid, row in rows.items()}, dataset.gold, (10,))
    require(scores["at_k"]["10"]["hits"] == EXPECTED_CONTROL_HITS, "Control must reproduce 1500/2218 Top-10 hits")
    provenance = {"source": str(source), "protocol_sha256": sha256_file(source / "protocol.json"),
                  "completion_sha256": sha256_file(stage / "completion.json"), "control_rankings_sha256": hashes[f"arms/{CONTROL}.jsonl"],
                  "input_sha256": protocol["input_sha256"], "package_sha256": protocol["package_sha256"],
                  "scene_checkpoint_sha256": selected_hashes}
    return SimpleNamespace(dataset=dataset, control=control, banks=banks, model=model, provenance=provenance,
                           llm=protocol["llm"], transport=transport, workers=protocol["probe_workers"])


def validate_record(record, query, settings):
    payload = request_payload(query, settings.llm_model)
    require(record["query_id"] == query["query_id"] and record["variant"] == VARIANT and record["request"] == payload
            and record["request_fingerprint"] == fingerprint({"url": settings.llm_identity()["url"], "body": payload}),
            "Saved logical request differs")
    if record["response"] is not None:
        require(record["error"] is None, f"Invalid response retained; regeneration disabled: {query['query_id']}")
        require(record["texts"] == decode(record["response"], settings.llm_model), "Saved probes differ from response")
        return True
    require(record["error"] is not None, "Missing response and failure record")
    return False


def generate_one(query, settings, output):
    path = output / "requests" / f"{query['query_id']}.json"
    previous = read(path) if path.exists() else None
    if previous is not None and validate_record(previous, query, settings):
        return
    client = APIClient(settings)
    payload = request_payload(query, settings.llm_model)
    request = {"url": settings.llm_identity()["url"], "body": payload}
    record = {"query_id": query["query_id"], "variant": VARIANT, "request": payload,
              "request_fingerprint": fingerprint(request), "response": None, "error": None}
    started = time.perf_counter()
    try:
        record["response"] = client._post(request["url"], settings.llm_api_key, payload, VARIANT)
        record["texts"] = decode(record["response"], settings.llm_model)
    except (APIError, ValueError, KeyError, IndexError, TypeError) as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        record["events"] = (previous["events"] if previous else []) + client.events
        record["seconds"] = (previous["seconds"] if previous else 0.0) + time.perf_counter() - started
        atomic_json(path, record)
    require(record["error"] is None, f"Request failed; original response retained: {query['query_id']}")


def paired_bootstrap(per_scene):
    rng = np.random.default_rng(SEED)
    strata = [[i for i, row in enumerate(per_scene) if row["type"] == kind] for kind in ("T1", "T2")]
    require(all(strata) and sum(map(len, strata)) == len(per_scene), "Bootstrap requires paired T1/T2 scenes")
    draws = np.concatenate([rng.choice(indices, (BOOTSTRAPS, len(indices)), replace=True) for indices in strata], axis=1)
    gold = np.array([row["gold_count"] for row in per_scene])
    hits_delta = np.array([row["methods"][CONTROL]["hits"] - row["methods"][FREE]["hits"] for row in per_scene])
    ndcg_delta = np.array([row["methods"][CONTROL]["ndcg_at_10"] - row["methods"][FREE]["ndcg_at_10"] for row in per_scene])
    recall_draws = hits_delta[draws].sum(axis=1) / gold[draws].sum(axis=1)
    return {"direction": "four_dimensions_minus_free", "replicates": BOOTSTRAPS, "seed": SEED, "stratified_by": "T1/T2",
            "micro_recall_at_10": {"difference": float(hits_delta.sum() / gold.sum()),
                                   "ci95": np.quantile(recall_draws, [0.025, 0.975]).tolist()},
            "mean_ndcg_at_10": {"difference": float(ndcg_delta.mean()),
                                "ci95": np.quantile(ndcg_delta[draws].mean(axis=1), [0.025, 0.975]).tolist()}}


def evaluate(dataset, arm_rows):
    suite.check_rows(dataset, arm_rows, (CONTROL, FREE))
    gold_by_query = {gold["query_id"]: gold for gold in dataset.gold}
    qrels = {qid: dict.fromkeys(gold["conflict_old_memory_ids"], 1) for qid, gold in gold_by_query.items()}
    by_method, maximum = {}, 0.0
    for arm, records in arm_rows.items():
        ranks = {row["query_id"]: [item["memory_id"] for item in row["ranked_candidates"]] for row in records}
        strict = {qid: {mid: -rank for rank, mid in enumerate(order, 1)} for qid, order in ranks.items()}
        trec = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "recall_10"}).evaluate(strict)
        require(trec.keys() == qrels.keys(), "pytrec_eval query coverage differs")
        by_method[arm] = {}
        for qid, order in ranks.items():
            top = set(order[:10])
            gold = gold_by_query[qid]
            details = gold["target_details"]
            require(set(details) == qrels[qid].keys() and Counter(item["source"] for item in details.values())["stale_native"] == 1
                    and all(item["source"] in {"stale_native", "synthetic_review"} for item in details.values()), "Unexpected gold sources")
            own = ndcg_at_10([gold], {qid: order})
            maximum = max(maximum, abs(own - trec[qid]["ndcg_cut_10"]))
            hits = len(top & qrels[qid].keys())
            require(hits == round(trec[qid]["recall_10"] * len(qrels[qid])), "Recall verification differs")
            by_method[arm][qid] = {"hits": hits, "ndcg_at_10": own,
                                  "native_hits": sum(mid in top and info["source"] == "stale_native" for mid, info in details.items()),
                                  "synthetic_hits": sum(mid in top and info["source"] == "synthetic_review" for mid, info in details.items())}
    require(maximum < 1e-12, "NDCG@10 verification differs")
    rows = [{"query_id": query["query_id"], "scenario_id": query["scenario_id"], "type": query["source_ref"]["type"],
             "gold_count": len(qrels[query["query_id"]]),
             "methods": {arm: by_method[arm][query["query_id"]] for arm in arm_rows}} for query in dataset.queries]
    targets = sum(row["gold_count"] for row in rows)
    native_targets = len(rows)
    metrics = {}
    for arm in arm_rows:
        values = [row["methods"][arm] for row in rows]
        hits, synthetic = sum(row["hits"] for row in values), sum(row["synthetic_hits"] for row in values)
        metrics[arm] = {"hits_at_10": hits, "gold_targets": targets, "micro_recall_at_10": hits / targets,
                        "mean_ndcg_at_10": mean(row["ndcg_at_10"] for row in values),
                        "native_hits_at_10": sum(row["native_hits"] for row in values), "native_targets": native_targets,
                        "synthetic_hits_at_10": synthetic, "synthetic_targets": targets - native_targets,
                        "synthetic_recall_at_10": synthetic / (targets - native_targets)}
    return {"metrics": metrics, "paired_bootstrap": paired_bootstrap(rows), "per_scene": rows,
            "verification": {"rankings": len(rows) * len(arm_rows), "max_ndcg_error": maximum, "scene_isolation": True}}


def report(comparison):
    lines = ["# STALE v2 四角度与自由四探针对照", "",
             "两组共享旧库、冻结 BGE 和最大余弦排序。自由组提示词仅删除四角度分配说明。",
             "每场景一次 query-only 逻辑请求，全部原始响应保留。", "",
             "| 方法 | Micro Recall@10 | 平均 NDCG@10 | 官方 M_old@10 | 合成金标 Recall@10 |",
             "|---|---:|---:|---:|---:|"]
    for arm, label in ((CONTROL, "指定四角度（历史对照）"), (FREE, "自由四探针")):
        row = comparison["metrics"][arm]
        lines.append(f"| {label} | {row['hits_at_10']}/{row['gold_targets']} ({row['micro_recall_at_10']:.2%}) | "
                     f"{row['mean_ndcg_at_10']:.6f} | {row['native_hits_at_10']}/{row['native_targets']} | "
                     f"{row['synthetic_hits_at_10']}/{row['synthetic_targets']} ({row['synthetic_recall_at_10']:.2%}) |")
    lines += ["", "差值方向统一为四角度减自由生成，95% CI 由 20,000 次场景配对 Bootstrap 得到，总体按 T1/T2 分层。", ""]
    for name in ("micro_recall_at_10", "mean_ndcg_at_10"):
        row = comparison["paired_bootstrap"][name]
        lines.append(f"- {name} 差值 {row['difference']:+.6f}，95% CI [{row['ci95'][0]:+.6f}, {row['ci95'][1]:+.6f}]。")
    lines += ["", f"新提示词 SHA256 为 {FREE_PROMPT_SHA256}。",
              "完整配置及来源见 `protocol.json`，原始请求响应见 `requests/`，完整排名见 `arms/`，逐场景指标见 `comparison.json`。", ""]
    return "\n".join(lines)


def run(locked, settings, output):
    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=locked.workers) as pool:
            list(pool.map(lambda query: generate_one(query, settings, output), locked.dataset.queries))
    finally:
        timing_path = output / "generation_timing.json"
        attempts = read(timing_path) if timing_path.exists() else []
        attempts.append({"wall_seconds": time.perf_counter() - started})
        atomic_json(timing_path, attempts)
    context = suite.Suite(locked.dataset, settings, {"main": SimpleNamespace(models={"bge": locked.model})}, {}, output)
    records, rows = [], []
    for query in locked.dataset.queries:
        scene = suite.scene_dataset(locked.dataset, query["query_id"])
        directory = output / "scenes" / query["scenario_id"]
        record_path = output / "requests" / f"{query['query_id']}.json"
        record = read(record_path)
        require(validate_record(record, query, settings), "Missing probes")
        records.append(record)
        checkpoint = directory / "complete.json"
        if checkpoint.exists():
            done = read(checkpoint)
            require(done["query_sha256"] == fingerprint(query) and done["request_sha256"] == sha256_file(record_path)
                    and done["memory_ids"] == [doc.memory_id for doc in scene.memories], "Scene checkpoint differs")
            suite.verify_files(directory, done["sha256"])
            row = read(directory / "ranking.json")
            suite.check_rows(scene, {FREE: [row]}, (FREE,))
        else:
            probe_vectors = suite.encoded_group(context, directory, "bge", "free_violation_probes", record["texts"])
            bank = suite.unit_vectors(locked.banks[query["scenario_id"]], (len(scene.memories), suite.DIMENSIONS))
            scoring_started = time.perf_counter()
            scores = np.stack([bank @ probe for probe in probe_vectors], axis=1).max(axis=1)
            score_seconds = time.perf_counter() - scoring_started
            sorting_started = time.perf_counter()
            row = ranked_row(query, scene.memories, FREE, scores)
            sort_seconds = time.perf_counter() - sorting_started
            atomic_json(directory / "ranking.json", row)
            names = ("ranking.json", "vectors/bge/free_violation_probes.npy", "vectors/bge/free_violation_probes.json")
            atomic_json(checkpoint, {"query_sha256": fingerprint(query), "memory_ids": [doc.memory_id for doc in scene.memories],
                                    "request_sha256": sha256_file(record_path), "sha256": suite.hash_files(directory, names),
                                    "score_seconds": score_seconds, "sort_seconds": sort_seconds})
        rows.append(row)
    arm_rows = {CONTROL: locked.control, FREE: rows}
    comparison = evaluate(locked.dataset, arm_rows)
    comparison["usage"] = usage_summary([event for record in records for event in record["events"]])
    comparison["generation_wall_seconds"] = sum(attempt["wall_seconds"] for attempt in read(output / "generation_timing.json"))
    comparison["source"] = locked.provenance
    for arm, rankings in arm_rows.items():
        write_jsonl(output / "arms" / f"{arm}.jsonl", rankings)
    atomic_json(output / "probes.json", [{"query_id": record["query_id"], "violation_probes": record["texts"]} for record in records])
    atomic_json(output / "comparison.json", comparison)
    text = report(comparison)
    (output / "report.zh.md").write_text(text, encoding="utf-8")
    atomic_json(output / "status.json", {"status": "complete", "scenes": len(rows)})
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only preflight; no requests or model loading")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    require(output.parent == (ROOT / "runs/experiments").resolve() and not output.is_relative_to(SOURCE.resolve())
            and output != SOURCE.resolve(), "Output must be an independent directory under runs/experiments")
    require(not args.output.is_symlink(), "Symlinked output is forbidden")
    if output.exists():
        require(args.resume or args.check, "Output already exists; use --resume")
        require(output.is_dir() and not any(path.is_symlink() for path in output.rglob("*")), "Invalid output directory")
    else:
        require(not args.resume, "--resume requires an existing experiment")
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    settings = replace(file_settings(), cache_path=output / "response_cache.sqlite3")
    locked = load_control(SOURCE, settings)
    protocol = {"source": locked.provenance, "counts": EXPECTED_COUNTS, "control": CONTROL, "new_method": FREE,
                "original_prompt_sha256": ORIGINAL_PROMPT_SHA256, "free_prompt_sha256": FREE_PROMPT_SHA256,
                "free_prompt": FREE_PROMPT, "llm": locked.llm, "transport": locked.transport, "workers": locked.workers,
                "encoder": locked.model, "bootstrap_replicates": BOOTSTRAPS, "seed": SEED,
                "script_sha256": sha256_file(Path(__file__)), "suite_sha256": sha256_file(Path(suite.__file__))}
    if output.exists():
        require(read(output / "protocol.json") == protocol, "Saved protocol differs from current configuration or sources")
    if args.check:
        print(json.dumps({"check": "passed", "scenes": len(locked.dataset.queries), "control_hits_at_10": EXPECTED_CONTROL_HITS,
                          "free_prompt_sha256": FREE_PROMPT_SHA256, "new_api_calls": 0, "encoder_loads": 0}, indent=2))
        print(prompt_diff())
        return
    import fcntl
    if not output.exists():
        output.mkdir()
        atomic_json(output / "protocol.json", protocol)
        (output / "four_dim_prompt.txt").write_text(ANCHORED_FOUR_DIM_PROMPT, encoding="utf-8")
        (output / "free_prompt.txt").write_text(FREE_PROMPT, encoding="utf-8")
        (output / "prompt.diff").write_text(prompt_diff(), encoding="utf-8")
    with (output / "execution.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (output / "status.json").exists() or read(output / "status.json")["status"] != "complete", "Experiment is already complete")
        atomic_json(output / "status.json", {"status": "running"})
        try:
            run(locked, settings, output)
        except BaseException as error:
            atomic_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__})
            raise


if __name__ == "__main__":
    main()

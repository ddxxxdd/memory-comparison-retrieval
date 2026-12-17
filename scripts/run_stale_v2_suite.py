"""Run and resume the STALE v2 suite; reuse the locked 60-scene supplements."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field, replace
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
from statistics import mean, median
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

from memory_retrieval.api import APIClient, APIError, usage_summary
from memory_retrieval.baselines import BM25, reciprocal_rank_fusion
from memory_retrieval.bipolar_graph import (ANCHORED_FOUR_DIM_PROMPT, ANCHORED_PROMPT_SHA256,
    build_knn_transition, compute_bipolar_diffusion_scores, extract_anchored_probes,
    validate_anchored_probe_structure)
from memory_retrieval.config import Settings, endpoint
from memory_retrieval.data import canonical_json, fingerprint, read_jsonl, sha256_file, write_jsonl
from memory_retrieval.dataset import Dataset, load_dataset
from memory_retrieval.encoders import FrozenEncoder, MODEL_LOCK, MODEL_ROOT, verify_assets
from memory_retrieval.evaluation import grouped_ranking_metrics, target_ids
from memory_retrieval.experiment import ranked_row, score_original_text, sparsecl_pools
from memory_retrieval.sparsecl import fused_order, ndcg_at_10, score_candidates
from scripts import run_stale_unseen_60scene as main_script
from scripts import run_stale_v2_60scene_llm_rewrite_baseline as rewrite_script
from scripts import run_stale_v2_60scene_qwen_embedding as qwen_script
from scripts.historical_v2_compat import HistoricalImplementation, select_implementation


DATA = ROOT / "data/stale_scenarios_v2/augmented"
EXPERIMENTS = ROOT / "runs/experiments"
DEFAULT_OUTPUT = EXPERIMENTS / "stale-v2-400scene-suite"
REPORTS = ROOT / "reports"
HISTORY = {
    "main": EXPERIMENTS / "stale-v2-60scene-bipolar-seed20261122",
    "rewrite": EXPERIMENTS / "stale-v2-60scene-llm-rewrite-baseline-retry1",
    "qwen": EXPERIMENTS / "stale-v2-60scene-qwen-emb-seed20261122",
    "sensitivity": EXPERIMENTS / "stale-v2-60scene-hyperparam-sensitivity",
}
GRAPH = {"k": 5, "top_seeds": 5, "alpha": 0.2, "beta": 0.3}
SEED, WORKERS, DIMENSIONS = 20261122, 16, 768
EXPECTED_COUNTS = {"queries": 400, "memories": 107708, "targets": 2218, "T1": 200, "T2": 200}
HISTORY_TYPES = {"T1": 30, "T2": 30}
MAIN_ARMS = tuple(main_script.BASELINES + main_script.OUR)
REWRITE_ARMS = tuple(rewrite_script.NEW_ARMS)
ALL_ARMS = MAIN_ARMS + REWRITE_ARMS
FULL = "anchored_bipolar_diffusion"
ANCHOR = "anchored_four_dimension"
STAGES = ("main", "rewrite", "qwen", "sensitivity", "report")
INPUT_NAMES = ("queries.jsonl", "memories.jsonl", "gold.jsonl")
NAMES = {**main_script.NAMES, rewrite_script.HYDE: "通用 HyDE",
         rewrite_script.GENERIC_ONLY: "通用四改写", rewrite_script.GENERIC_BIPOLAR: "通用四改写＋双极扩散"}
ACTIVE_HISTORICAL_IMPLEMENTATION = None
EXTERNAL_MODEL_ROOT = MODEL_ROOT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def activate_historical_implementation(implementation):
    """Bind historical scoring helpers only after the protocol selects a snapshot."""
    global ACTIVE_HISTORICAL_IMPLEMENTATION
    global ANCHORED_FOUR_DIM_PROMPT, ANCHORED_PROMPT_SHA256
    global build_knn_transition, compute_bipolar_diffusion_scores
    global extract_anchored_probes, validate_anchored_probe_structure
    global ranked_row, score_original_text, sparsecl_pools
    global APIClient, APIError, usage_summary, BM25, reciprocal_rank_fusion
    global Settings, endpoint, canonical_json, fingerprint, read_jsonl, sha256_file, write_jsonl
    global Dataset, load_dataset, FrozenEncoder, MODEL_LOCK, MODEL_ROOT, verify_assets
    global grouped_ranking_metrics, target_ids, fused_order, ndcg_at_10, score_candidates
    ACTIVE_HISTORICAL_IMPLEMENTATION = implementation
    if implementation.source == "snapshot":
        graph = implementation.graph
        experiment = implementation.experiment
        modules = implementation.modules
    else:
        modules = {name: importlib.import_module(f"memory_retrieval.{name}")
                   for name in ("api", "baselines", "config", "data", "dataset", "encoders",
                                "evaluation", "sparsecl")}
        graph = importlib.import_module("memory_retrieval.bipolar_graph")
        experiment = importlib.import_module("memory_retrieval.experiment")
    ANCHORED_FOUR_DIM_PROMPT = graph.ANCHORED_FOUR_DIM_PROMPT
    ANCHORED_PROMPT_SHA256 = graph.ANCHORED_PROMPT_SHA256
    build_knn_transition = graph.build_knn_transition
    compute_bipolar_diffusion_scores = graph.compute_bipolar_diffusion_scores
    extract_anchored_probes = graph.extract_anchored_probes
    validate_anchored_probe_structure = graph.validate_anchored_probe_structure
    ranked_row = experiment.ranked_row
    score_original_text = experiment.score_original_text
    sparsecl_pools = experiment.sparsecl_pools
    APIClient, APIError, usage_summary = modules["api"].APIClient, modules["api"].APIError, modules["api"].usage_summary
    BM25, reciprocal_rank_fusion = modules["baselines"].BM25, modules["baselines"].reciprocal_rank_fusion
    Settings, endpoint = modules["config"].Settings, modules["config"].endpoint
    for name in ("canonical_json", "fingerprint", "read_jsonl", "sha256_file", "write_jsonl"):
        globals()[name] = getattr(modules["data"], name)
    Dataset, load_dataset = modules["dataset"].Dataset, modules["dataset"].load_dataset
    FrozenEncoder, MODEL_LOCK = modules["encoders"].FrozenEncoder, modules["encoders"].MODEL_LOCK
    MODEL_ROOT, verify_assets = EXTERNAL_MODEL_ROOT, modules["encoders"].verify_assets
    grouped_ranking_metrics, target_ids = modules["evaluation"].grouped_ranking_metrics, modules["evaluation"].target_ids
    fused_order, ndcg_at_10 = modules["sparsecl"].fused_order, modules["sparsecl"].ndcg_at_10
    score_candidates = modules["sparsecl"].score_candidates


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    main_script.atomic_json(path, value)


def array_file(path, shape):
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    require(value.shape == shape and value.dtype == np.float32 and np.isfinite(value).all(),
            f"Incompatible vector or graph: {path}")
    return value


def unit_vectors(path, shape):
    value = array_file(path, shape)
    require(np.max(np.abs(np.linalg.norm(value, axis=1) - 1)) < 1e-6, f"Non-unit vectors: {path}")
    return value


def hash_files(directory, names, published=None):
    result = {}
    for name in dict.fromkeys(names):
        path = directory / name
        require(path.is_file() and not path.is_symlink(), f"Missing dependency or symlinked artifact: {path}")
        result[name] = sha256_file(path)
        if published is not None:
            require(published.get(name) == result[name], f"Published artifact SHA256 mismatch: {path}")
    return result


def verify_files(directory, hashes):
    require(hash_files(directory, hashes) == hashes, f"Artifacts changed: {directory}")


def identity_without_audit(identity):
    return {name: value for name, value in identity.items() if name != "token_audit"}


def verify_model_identity(identity, name, file_hashes):
    spec = MODEL_LOCK[name]
    expected = {"model": spec["repo"], "revision": spec["revision"], "model_files_sha256": file_hashes,
                "pooling": "CLS" if name == "bge" else "avg", "normalize": "L2",
                "max_length": spec["max_seq_length"], "batch_size": 4, "cpu_threads": 4,
                "seed": 0, "device": "cpu", "precision": "float32"}
    require(identity_without_audit(identity) == expected, f"Encoder identity differs from frozen {name}")


def scene_dataset(dataset, query_id):
    query = next(query for query in dataset.queries if query["query_id"] == query_id)
    memory_indices, _ = dataset.groups()[query["scenario_id"]]
    gold = next(row for row in dataset.gold if row["query_id"] == query_id)
    return Dataset(dataset.paths, [dataset.memories[index] for index in memory_indices], [query], [gold])


def check_rows(dataset, rows, methods):
    expected = {query["query_id"]: query for query in dataset.queries}
    banks = {scene: {dataset.memories[index].memory_id for index in indices}
             for scene, (indices, _) in dataset.groups().items()}
    require(set(rows) == set(methods), "Missing or unexpected experiment arms")
    for method, records in rows.items():
        require(len(records) == len(expected) and {row["query_id"] for row in records} == set(expected),
                f"Missing or duplicate queries: {method}")
        for row in records:
            query = expected[row["query_id"]]
            bank = banks[query["scenario_id"]]
            candidates = row["ranked_candidates"]
            ids = [candidate["memory_id"] for candidate in candidates]
            require(row["method"] == method and row["scenario_id"] == query["scenario_id"]
                    and row["library_size"] == len(bank) and len(ids) == len(bank) and set(ids) == bank
                    and all(math.isfinite(candidate["score"]) for candidate in candidates),
                    f"Ranking is incomplete or crosses scene boundaries: {method}/{query['query_id']}")


def aligned_subset(full, old):
    wanted = {query["query_id"] for query in old.queries}
    require(len(wanted) == sum(HISTORY_TYPES.values())
            and Counter(query["source_ref"]["type"] for query in old.queries) == HISTORY_TYPES,
            "History does not contain the locked 60 scenarios")
    query_map = {query["query_id"]: query for query in full.queries}
    gold_map = {row["query_id"]: row for row in full.gold}
    memories = {memory.memory_id: memory for memory in full.memories}
    require(all(query_map.get(query["query_id"]) == query for query in old.queries), "Historical queries differ from v2")
    require(all(gold_map.get(row["query_id"]) == row for row in old.gold), "Historical gold labels differ from v2")
    require(all(memories.get(memory.memory_id) == memory for memory in old.memories), "Historical memory content or ID differs")
    old_banks = {scene: {old.memories[index].memory_id for index in indices}
                 for scene, (indices, _) in old.groups().items()}
    new_banks = {scene: {full.memories[index].memory_id for index in full.groups()[scene][0]} for scene in old_banks}
    require(old_banks == new_banks, "Historical scene banks differ from v2")
    return wanted


def llm_request(query, variant, model):
    if variant != ANCHOR:
        return rewrite_script.request_payload(model, variant, query["content"])
    return {"model": model, "temperature": 0.0, "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": ANCHORED_FOUR_DIM_PROMPT},
                         {"role": "user", "content": canonical_json({"query": query["content"]})}]}


def decode_texts(response, variant, model):
    if variant != ANCHOR:
        return rewrite_script.response_texts(variant, response)
    choice = response["choices"][0]
    require(choice.get("finish_reason") != "length", "Truncated anchored response")
    value = validate_anchored_probe_structure(json.loads(choice["message"]["content"]))
    return value["violation_probes"]


def sqlite_records(path):
    require(path.is_file() and not path.is_symlink(), f"Missing response cache: {path}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT key, request, response FROM responses").fetchall()
    result = {}
    for key, request, response in rows:
        request = json.loads(request)
        require(key == fingerprint(request), f"Response cache fingerprint mismatch: {path}")
        result[key] = (request, json.loads(response))
    return result


@dataclass
class HistoryRun:
    path: Path
    hashes: dict
    comparison: dict
    dataset: Dataset | None = None
    rows: dict = field(default_factory=dict)
    vectors: dict = field(default_factory=dict)
    graphs: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    requests: dict = field(default_factory=dict)


def load_main_history(full, input_hashes, settings):
    path = HISTORY["main"]
    completion = read(path / "completion.json")
    require(completion["status"] == "complete", "Historical main experiment is incomplete")
    published = completion["artifacts_sha256"]
    dataset = load_dataset(path / "inputs")
    aligned_subset(full, dataset)
    names = ["protocol.json", "comparison.json", "selection.json", "anchored_probes.json",
             *(f"inputs/{name}" for name in INPUT_NAMES), *(f"arms/{arm}.jsonl" for arm in MAIN_ARMS)]
    for name in ("bge", "arguana", "msmarco", "hotpotqa"):
        names.extend(f"encoders/{name}/{part}" for part in ("identity.json", "memories.npy", "queries.npy"))
    names.append("encoders/bge/anchored_violation_probes.npy")
    names.extend(f"graphs/{scene}.npy" for scene in dataset.groups())
    hashes = hash_files(path, names, published)
    hashes.update(hash_files(path, ["completion.json", "probe_cache.sqlite3"]))
    protocol, comparison = read(path / "protocol.json"), read(path / "comparison.json")
    implementation = select_implementation(
        {**protocol["code_sha256"], "model_lock.json": protocol["model_lock_sha256"]},
        ROOT / "memory_retrieval",
    )
    implementation.verify()
    activate_historical_implementation(implementation)
    require(protocol == comparison["protocol"] and protocol["dataset_version"] == "v2"
            and protocol["graph"] == GRAPH and protocol["prompt_sha256"] == ANCHORED_PROMPT_SHA256
            and protocol["probe_workers"] == WORKERS and tuple(protocol["methods"]) == MAIN_ARMS
            and protocol["source_inputs_sha256"] == input_hashes,
            "Historical main data, prompt, model, or parameters differ")
    require({key: value for key, value in protocol["llm"].items() if key not in {"url", "model"}}
            == {key: value for key, value in settings.llm_identity().items() if key not in {"url", "model"}},
            "LLM generation parameters differ from history")
    require(settings.llm_temperature == 0.0
            and settings.llm_json_mode and settings.llm_reasoning_effort == "none", "Expected the locked LLM configuration")
    selection = read(path / "selection.json")
    observed = {(query["scenario_id"], query["query_id"], query["source_ref"]["type"]) for query in dataset.queries}
    require(selection["seed"] == SEED and len(selection["scenarios"]) == len(observed)
            and {(row["scenario_id"], row["query_id"], row["type"]) for row in selection["scenarios"]} == observed,
            "Historical selection differs from its inputs")
    history = HistoryRun(path, hashes, comparison, dataset)
    for name in ("bge", "arguana", "msmarco", "hotpotqa"):
        info = read(path / "encoders" / name / "identity.json")
        files = verify_assets(MODEL_ROOT, [(MODEL_LOCK[name]["directory"], MODEL_LOCK[name])])
        verify_model_identity(info["model"], name, files)
        history.models[name] = identity_without_audit(info["model"])
        for group, count in (("memories", len(dataset.memories)), ("queries", len(dataset.queries))):
            relative = f"encoders/{name}/{group}.npy"
            require(info["vector_sha256"][group] == hashes[relative], f"Conflicting vector manifest: {relative}")
            history.vectors[name, group] = unit_vectors(path / relative, (count, DIMENSIONS))
    history.vectors["bge", "anchored_violation_probes"] = unit_vectors(
        path / "encoders/bge/anchored_violation_probes.npy", (4 * len(dataset.queries), DIMENSIONS))
    for scene, (indices, _) in dataset.groups().items():
        history.graphs[scene] = array_file(path / "graphs" / f"{scene}.npy", (len(indices), len(indices)))
    cache = sqlite_records(path / "probe_cache.sqlite3")
    probes = read(path / "anchored_probes.json")
    require(len(probes) == len(dataset.queries), "Historical probe coverage mismatch")
    for query, probe in zip(dataset.queries, probes, strict=True):
        historical_model = protocol["llm"]["model"]
        request = {"url": protocol["llm"]["url"], "body": llm_request(query, ANCHOR, historical_model)}
        key = fingerprint(request)
        require(key in cache and cache[key][0] == request, f"Historical probe request missing: {query['query_id']}")
        response = cache[key][1]
        require(probe["query_id"] == query["query_id"] and probe["query_content"] == query["content"]
                and probe["violation_probes"] == decode_texts(response, ANCHOR, historical_model), "Historical probe mismatch")
        history.requests[ANCHOR, query["query_id"]] = {"request": request["body"], "response": response,
            "texts": probe["violation_probes"], "query_id": query["query_id"], "variant": ANCHOR, "error": None}
    history.rows = {arm: read_jsonl(path / "arms" / f"{arm}.jsonl") for arm in MAIN_ARMS}
    check_rows(dataset, history.rows, MAIN_ARMS)
    return history


def load_rewrite_history(main, settings):
    path = HISTORY["rewrite"]
    require(read(path / "status.json")["status"] == "complete", "Historical rewrite experiment is incomplete")
    comparison, protocol = read(path / "comparison.json"), read(path / "protocol.json")
    require(comparison["protocol"] == protocol and protocol["graph"] == GRAPH
            and protocol["llm"] == main.comparison["protocol"]["llm"]
            and protocol["workers"] == WORKERS and protocol["prompts"] == rewrite_script.PROMPTS
            and protocol["prompt_sha256"] == {name: fingerprint_text(prompt) for name, prompt in rewrite_script.PROMPTS.items()}
            and protocol["new_arms"] == rewrite_script.NEW_ARMS, "Historical rewrite prompt or configuration differs")
    verify_files(main.path, protocol["source_artifact_sha256"])
    require(identity_without_audit(comparison["encoder"]) == main.models["bge"], "Historical rewrite encoder differs")
    generation = read(path / "generation.json")
    verify_files(path, generation["sha256"])
    names = ["protocol.json", "comparison.json", "generation.json", "status.json", "rewrite_cache.sqlite3",
             *generation["sha256"], *(f"{variant}.npy" for variant in rewrite_script.PROMPTS),
             *(f"arms/{arm}.jsonl" for arm in REWRITE_ARMS)]
    history = HistoryRun(path, hash_files(path, names), comparison, main.dataset)
    for variant, count in rewrite_script.TEXT_COUNTS.items():
        history.vectors[variant] = unit_vectors(path / f"{variant}.npy", (count * len(main.dataset.queries), DIMENSIONS))
        for query in main.dataset.queries:
            record = read(path / "llm_records" / variant / f"{query['query_id']}.json")
            require(record["query_id"] == query["query_id"] and record["variant"] == variant and record["error"] is None
                    and record["request"] == llm_request(query, variant, protocol["llm"]["model"])
                    and record["texts"] == decode_texts(record["response"], variant, protocol["llm"]["model"]), "Historical rewrite response differs")
            history.requests[variant, query["query_id"]] = record
    history.rows = {arm: read_jsonl(path / "arms" / f"{arm}.jsonl") for arm in REWRITE_ARMS}
    check_rows(main.dataset, history.rows, REWRITE_ARMS)
    return history


def fingerprint_text(text):
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_supplement(stage, main, settings):
    path = HISTORY[stage]
    filename = "comparison.json" if stage == "qwen" else "summary.json"
    result = read(path / filename)
    names = [filename, "report.zh.md"]
    if stage == "qwen":
        protocol = read(path / "protocol.json")
        require(read(path / "status.json")["status"] == "complete" and result["protocol"] == protocol
                and protocol["graph"] == GRAPH and protocol["prompt_sha256"] == ANCHORED_PROMPT_SHA256
                and result["llm_calls"] == 0 and protocol["embedding"]["model"] == qwen_script.MODEL
                and settings.embedding_identity() == {key: protocol["embedding"][key] for key in ("url", "model")}
                and protocol["embedding"]["workers"] == 4 and result["embedding"]["actual_dimensions"] > 0
                and protocol["embedding"]["requested_dimensions"] == qwen_script.configured_dimensions()
                and protocol["embedding"]["batch_size"] == settings.embedding_batch_size
                and protocol["embedding"]["dtype"] == "float32" and protocol["embedding"]["normalization"] == "L2"
                and protocol["embedding"]["instruction_prefix"] is None
                and all(model in qwen_script.RESPONSE_MODELS for model in result["embedding"]["response_models"]),
                "Historical Qwen experiment is incompatible")
        verify_files(main.path, protocol["source_artifact_sha256"])
        names += ["protocol.json", "status.json", "anchored_probes.json", "selection.json", "exclusions.json",
                  *(f"inputs/{name}" for name in INPUT_NAMES), *(f"arms/{arm}.jsonl" for arm in qwen_script.METHODS)]
        require(sha256_file(path / "anchored_probes.json") == main.hashes["anchored_probes.json"], "Qwen probes differ")
        dimension = result["embedding"]["actual_dimensions"]
        for group, count in (("memories", len(main.dataset.memories)), ("queries", len(main.dataset.queries)),
                             ("violation_probes", 4 * len(main.dataset.queries))):
            relative = f"vectors/{group}.npy"
            require(sha256_file(path / relative) == result["embedding"]["vectors"][group]["sha256"], "Qwen vector digest differs")
            unit_vectors(path / relative, (count, dimension))
            names.append(relative)
        rows = {arm: read_jsonl(path / "arms" / f"{arm}.jsonl") for arm in qwen_script.METHODS}
        check_rows(main.dataset, rows, qwen_script.METHODS)
        require(rows["bm25"] == main.rows["bm25"], "Historical Qwen BM25 differs from main")
        verified_groups, _, _, _ = evaluate_rankings(main.dataset, rows)
        require(result["groups"].keys() == verified_groups.keys(), "Qwen group coverage differs")
        for name, group in verified_groups.items():
            saved = result["groups"][name]
            require(saved["queries"] == group["queries"] and saved["gold_pairs"] == group["gold_pairs"]
                    and set(saved["methods"]) == set(qwen_script.METHODS), "Qwen supplemental scope differs")
            for arm, measured in group["methods"].items():
                original = saved["methods"][arm]
                require(all(abs(original[key] - measured[key]) < 1e-12 for key in ("ndcg_at_10", "macro_r_precision", "map"))
                        and all(original["at_k"][str(cutoff)]["hits"] == measured["at_k"][str(cutoff)]["hits"] for cutoff in (3, 5, 10))
                        and original["at_k"]["10"]["recall_by_source"]["stale_native"]["hits"]
                        == measured["at_k"]["10"]["recall_by_source"]["stale_native"]["hits"], "Qwen saved metrics differ from rankings")
        for name in INPUT_NAMES:
            require(sha256_file(path / "inputs" / name) == main.hashes[f"inputs/{name}"], "Qwen inputs differ")
        for scene, (indices, _) in main.dataset.groups().items():
            array_file(path / "graphs" / f"{scene}.npy", (len(indices), len(indices)))
        for request, response in sqlite_records(path / "embedding_cache.sqlite3").values():
            require(request["url"] == settings.embedding_identity()["url"] and request["body"]["model"] == qwen_script.MODEL
                    and response.get("model") in qwen_script.RESPONSE_MODELS, "Qwen cached response model differs")
            qwen_script.decode_embeddings(response, len(request["body"]["input"]), dimension)
        names += [file.relative_to(path).as_posix() for file in path.rglob("*") if file.is_file()]
    else:
        require(result["defaults"] == GRAPH and result["prompt_sha256"] == ANCHORED_PROMPT_SHA256
                and result["seed"] == SEED and result["offline"]["llm_calls"] == 0
                and result["offline"]["encoder_inferences"] == 0 and result["verification"]["max_ndcg_error"] < 1e-12
                and result["verification"]["identical_default_full_rankings"] == len(main.dataset.queries),
                "Historical sensitivity experiment is incompatible")
        verify_files(main.path, result["source_sha256"])
        require(result["encoder"] == {key: main.models["bge"][key] for key in ("model", "revision", "precision", "normalize")}
                and result["source_sha256"]["encoders/bge/identity.json"] == main.hashes["encoders/bge/identity.json"]
                and result["scoring_package_sha256"] == main.comparison["protocol"]["code_sha256"], "Sensitivity encoder or scoring code differs")
        for name, original in (("Overall", "all"), ("T1", "T1"), ("T2", "T2")):
            default = result["default"]["groups"][name]
            historical = main.comparison["groups"][original]["methods"][FULL]
            require(default["hits"]["10"] == historical["at_k"]["10"]["hits"]
                    and default["ndcg_at_10"] == historical["ndcg_at_10"], "Sensitivity default does not match main")
    return HistoryRun(path, hash_files(path, names), result, main.dataset)


@dataclass
class Suite:
    dataset: Dataset
    settings: Settings
    history: dict
    protocol: dict
    output: Path
    implementation: HistoricalImplementation | None = None
    encoders: dict = field(default_factory=dict)

    @property
    def reuse_generated_history(self):
        return self.settings.llm_identity() == self.history["main"].comparison["protocol"]["llm"]

    def encoder(self, name):
        if name not in self.encoders:
            self.encoders[name] = FrozenEncoder(name, MODEL_ROOT)
            require(identity_without_audit(self.encoders[name].identity) == self.history["main"].models[name],
                    f"Loaded encoder identity differs: {name}")
        return self.encoders[name]


def preflight(stage, output):
    output = Path(output).absolute()
    forbidden = [ROOT / "memory_retrieval", ROOT / "data", DATA, *HISTORY.values()]
    require(not output.is_symlink() and output.resolve() == output, "Output path resolves through a symlink")
    require(all(not (output == path.resolve() or output.is_relative_to(path.resolve())
                     or path.resolve().is_relative_to(output)) for path in forbidden), "Output overlaps protected data or history")
    dataset = load_dataset(DATA)
    manifest = read(DATA / "manifest.json")
    require(manifest["extraction_version"] == "v2" and manifest["history_policy"] == "rule_only_background", "Expected STALE v2")
    counts = {"queries": len(dataset.queries), "memories": len(dataset.memories),
              "targets": sum(len(target_ids(row)) for row in dataset.gold),
              **Counter(query["source_ref"]["type"] for query in dataset.queries)}
    require(counts == EXPECTED_COUNTS and len(dataset.groups()) == len(dataset.queries)
            and all(len(indices) == 1 for _, indices in dataset.groups().values()), "STALE v2 cardinality or scene isolation differs")
    require(all(target_ids(row) and sum(detail["source"] == "stale_native" for detail in row["target_details"].values()) == 1
                for row in dataset.gold), "Each scene must have gold targets and one native M_old")
    for query in dataset.queries:
        for key in ("query_id", "scenario_id"):
            require(Path(query[key]).name == query[key] and query[key] not in {".", ".."}, "IDs must be safe filenames")
    input_hashes = hash_files(DATA, INPUT_NAMES)
    settings = Settings.from_env()
    settings.require(llm=True)
    history = {"main": load_main_history(dataset, input_hashes, settings)}
    required = {"rewrite": ("rewrite",), "qwen": ("qwen",), "sensitivity": ("sensitivity",),
                "report": ("rewrite", "qwen", "sensitivity"), "all": ("rewrite", "qwen", "sensitivity")}.get(stage, ())
    for name in required:
        history[name] = (load_rewrite_history(history["main"], settings) if name == "rewrite"
                         else load_supplement(name, history["main"], settings))
    implementation = ACTIVE_HISTORICAL_IMPLEMENTATION
    require(implementation is not None, "Historical implementation was not selected")
    package = {**history["main"].comparison["protocol"]["code_sha256"],
               "model_lock.json": history["main"].comparison["protocol"]["model_lock_sha256"]}
    helpers = hash_files(ROOT / "scripts", ("run_stale_unseen_60scene.py", "run_stale_v2_60scene_llm_rewrite_baseline.py",
                                           "run_stale_v2_60scene_qwen_embedding.py", "run_stale_qwen_embedding.py"))
    same_llm_config = settings.llm_identity() == history["main"].comparison["protocol"]["llm"]
    reused_count = len(history["main"].dataset.queries)
    protocol = {"version": 3, "source_dataset": str(DATA), "dataset_counts": counts,
                "input_sha256": input_hashes, "manifest_sha256": sha256_file(DATA / "manifest.json"),
                "package_sha256": package, "helper_sha256": helpers, "runner_sha256": sha256_file(Path(__file__)),
                "main_source_sha256": history["main"].hashes, "main_source": str(history["main"].path),
                "graph": GRAPH, "seed": SEED, "probe_workers": WORKERS, "methods": ALL_ARMS,
                "prompt_sha256": {ANCHOR: ANCHORED_PROMPT_SHA256,
                    **{name: fingerprint_text(prompt) for name, prompt in rewrite_script.PROMPTS.items()}},
                "llm": settings.llm_identity(), "qwen_embedding": settings.embedding_identity(),
                "reuse": {"historical_llm": history["main"].comparison["protocol"]["llm"],
                          "llm_generated_history": same_llm_config, "baseline_reused_scenes": reused_count,
                          "new_generation_scenes": len(dataset.queries) - (reused_count if same_llm_config else 0),
                          "supplements_origin": "historical"},
                "transport": {"max_retries": settings.max_retries, "timeout": settings.timeout,
                              "rate_limit_backoff": settings.rate_limit_backoff},
                "statistics": {"bootstrap_replicates": 20000, "seed": SEED, "overall_stratified": True},
                "recall_depth": "smallest full-ranking depth containing ceil(0.8 * gold_count) targets"}
    protocol = json.loads(canonical_json(protocol))
    if output.exists():
        require(output.is_dir() and not any(path.is_symlink() for path in output.rglob("*")), "Symlinked suite artifacts")
        require(read(output / "protocol.json") == protocol, "Saved suite protocol differs from current data/configuration")
        verify_files(output / "inputs", input_hashes)
    return Suite(dataset, settings, history, protocol, output, implementation)


def request_path(folder, variant, query_id):
    return folder / "requests" / variant / f"{query_id}.json"


def validate_request(record, query, variant, settings):
    require(record["query_id"] == query["query_id"] and record["variant"] == variant
            and record["request"] == llm_request(query, variant, settings.llm_model), "Saved logical request differs")
    if record.get("origin") == "new":
        require(record["request_fingerprint"] == fingerprint({"url": settings.llm_identity()["url"],
                "body": record["request"]}), "Saved response gateway differs")
    if record["response"] is not None:
        require(record["error"] is None, f"Invalid generated response retained; regeneration is disabled: {query['query_id']}")
        require(record["texts"] == decode_texts(record["response"], variant, settings.llm_model), "Saved generated texts differ")
        return True
    require(record["error"] is not None, "Unfinished request has no error record")
    return False


def collect_requests(suite, folder, queries, variants):
    settings = replace(suite.settings, cache_path=folder / "response_cache.sqlite3")
    settings.require(llm=True)

    def one(query, variant):
        path = request_path(folder, variant, query["query_id"])
        events = []
        previous_seconds = 0.0
        if path.exists():
            saved = read(path)
            if validate_request(saved, query, variant, settings):
                return
            events = saved["events"]
            previous_seconds = saved["seconds"]
        client = APIClient(settings)
        payload = llm_request(query, variant, settings.llm_model)
        request = {"url": settings.llm_identity()["url"], "body": payload}
        record = {"query_id": query["query_id"], "variant": variant, "request": payload,
                  "request_fingerprint": fingerprint(request), "response": None, "error": None,
                  "origin": "new", "events": events}
        started = time.perf_counter()
        try:
            if variant == ANCHOR:
                extract_anchored_probes(client, [query], max_workers=1)
                record["response"] = sqlite_records(settings.cache_path)[fingerprint(request)][1]
            else:
                record["response"] = client._post(request["url"], settings.llm_api_key, payload, variant)
            record["texts"] = decode_texts(record["response"], variant, settings.llm_model)
        except (APIError, ValueError, KeyError, IndexError, TypeError) as error:
            cached = sqlite_records(settings.cache_path).get(fingerprint(request))
            if cached is not None:
                record["response"] = cached[1]
            record["error"] = {"type": type(error).__name__, "message": str(error)}
        finally:
            record["events"] = events + client.events
            record["seconds"] = previous_seconds + time.perf_counter() - started
            atomic_json(path, record)
        require(record["error"] is None, f"Request failed; response retained: {variant}/{query['query_id']}")

    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            jobs = [(query, variant) for query in queries for variant in variants]
            list(pool.map(lambda job: one(*job), jobs))
    finally:
        path = folder / "generation_timing.json"
        attempts = read(path) if path.exists() else []
        attempts.append({"wall_seconds": time.perf_counter() - started, "workers": WORKERS,
                         "query_count": len(queries), "variants": list(variants)})
        atomic_json(path, attempts)


def scene_path(folder, query):
    return folder / "scenes" / query["scenario_id"]


def write_array(path, vectors):
    qwen_script.atomic_npy(path, np.asarray(vectors, dtype=np.float32))


def encoded_group(suite, directory, name, group, texts):
    path = directory / "vectors" / name / f"{group}.npy"
    metadata = path.with_suffix(".json")
    identity = suite.history["main"].models[name]
    signature = {"text_sha256": fingerprint(texts), "model": identity, "group": group}
    if metadata.exists():
        record = read(metadata)
        require(all(record[key] == value for key, value in signature.items()) and sha256_file(path) == record["sha256"],
                f"Encoded checkpoint differs: {path}")
        return unit_vectors(path, (len(texts), DIMENSIONS))
    started = time.perf_counter()
    values, model, seconds = suite.encoder(name).encode_groups({group: texts})
    require(identity_without_audit(model) == identity, "Encoder identity changed during encoding")
    value = values[group]
    require(value.shape == (len(texts), DIMENSIONS) and value.dtype == np.float32 and np.isfinite(value).all()
            and np.max(np.abs(np.linalg.norm(value, axis=1) - 1)) < 1e-6, "Unexpected encoded vector dimension or values")
    write_array(path, value)
    atomic_json(metadata, {**signature, "sha256": sha256_file(path), "encoding_seconds": seconds[group],
                           "wall_seconds": time.perf_counter() - started, "origin": "new"})
    return value


def cached_group(suite, directory, name, group, texts, vectors, source):
    path = directory / "vectors" / name / f"{group}.npy"
    write_array(path, vectors)
    atomic_json(path.with_suffix(".json"), {"text_sha256": fingerprint(texts), "model": suite.history["main"].models[name],
        "group": group, "sha256": sha256_file(path), "encoding_seconds": 0.0, "origin": "historical", "source": source})


def historical_scene(main, scene):
    indices, query_indices = main.dataset.groups()[scene]
    query_index, = query_indices
    docs = [main.dataset.memories[index] for index in indices]
    vectors = {(name, group): array[indices if group == "memories" else [query_index]]
               for (name, group), array in main.vectors.items() if group != "anchored_violation_probes"}
    vectors["bge", "anchored_violation_probes"] = main.vectors["bge", "anchored_violation_probes"][4 * query_index:4 * query_index + 4]
    return docs, query_index, vectors, main.graphs[scene]


def score_main_scene(dataset, vectors, transition, *, timings=None):
    bge = {group: value for (name, group), value in vectors.items() if name == "bge"}
    query = dataset.queries[0]
    if timings is None:
        rows, _ = score_original_text(dataset, list(main_script.BASELINES[:3]), bge, [], 0.65)
    else:
        started = time.perf_counter()
        lexical = BM25([doc.content.strip() for doc in dataset.memories])
        scores = {"bm25": lexical.score(query["content"].strip())}
        scored = time.perf_counter()
        row = ranked_row(query, dataset.memories, "bm25", scores["bm25"])
        timings["bm25"] = {"score_seconds": scored - started, "sort_seconds": time.perf_counter() - scored}
        rows = {"bm25": {query["query_id"]: row}}
        for arm in ("dense", "hybrid"):
            started = time.perf_counter()
            scores[arm] = (bge["memories"] @ bge["queries"][0] if arm == "dense" else
                           reciprocal_rank_fusion(scores["bm25"], scores["dense"], dataset.memories))
            scored = time.perf_counter()
            rows[arm] = {query["query_id"]: ranked_row(query, dataset.memories, arm, scores[arm])}
            timings[arm] = {"score_seconds": scored - started, "sort_seconds": time.perf_counter() - scored}
    pools = sparsecl_pools(dataset, bge)
    size, indices = pools[0]
    for name in ("arguana", "msmarco", "hotpotqa"):
        started = time.perf_counter()
        cosine, hoyer = score_candidates(bge["queries"][0], bge["memories"][indices],
            vectors[name, "queries"][0], vectors[name, "memories"][indices])
        alpha = MODEL_LOCK[name]["alpha"]
        scored = time.perf_counter()
        order, scores = fused_order(cosine, hoyer, alpha)
        arm = f"sparsecl_{name}"
        rows[arm] = {query["query_id"]: {"query_id": query["query_id"], "scenario_id": query["scenario_id"],
            "method": arm, "library_size": size, "alpha": alpha, "coarse_k": len(indices),
            "ranked_candidates": [{"memory_id": dataset.memories[indices[index]].memory_id,
                "score": float(scores[index]), "cosine": float(cosine[index]), "hoyer": float(hoyer[index])} for index in order]}}
        if timings is not None:
            timings[arm] = {"score_seconds": scored - started, "sort_seconds": time.perf_counter() - scored}
    anchored = score_anchored_scene(dataset, vectors, transition, timings=timings)
    return {**{arm: list(records.values()) for arm, records in rows.items()}, **anchored}


def score_anchored_scene(dataset, vectors, transition, *, timings=None):
    bge = {group: value for (name, group), value in vectors.items() if name == "bge"}
    query = dataset.queries[0]
    rows = {}
    started = time.perf_counter()
    scores = compute_bipolar_diffusion_scores(bge["queries"][0], bge["anchored_violation_probes"],
        bge["memories"], transition, dataset.memories, top_seeds=GRAPH["top_seeds"], alpha=GRAPH["alpha"], beta=GRAPH["beta"])
    score_seconds = time.perf_counter() - started
    for arm in main_script.OUR:
        started = time.perf_counter()
        rows[arm] = {query["query_id"]: ranked_row(query, dataset.memories, arm, scores[arm])}
        if timings is not None:
            timings[arm] = {"score_seconds": score_seconds, "sort_seconds": time.perf_counter() - started,
                            "shared_score_group": "anchored_shared"}
    return {arm: list(records.values()) for arm, records in rows.items()}


def check_historical_scores(suite, rewrite=False):
    main = suite.history["main"]
    verified, max_difference = 0, 0.0

    def equivalent(measured, saved, label):
        nonlocal verified, max_difference
        require(len(measured) == 1, f"Historical ranking coverage differs: {label}")
        measured = measured[0]
        require({key: value for key, value in measured.items() if key != "ranked_candidates"}
                == {key: value for key, value in saved.items() if key != "ranked_candidates"}, f"Historical ranking metadata differs: {label}")
        require(len(measured["ranked_candidates"]) == len(saved["ranked_candidates"]), f"Historical ranking length differs: {label}")
        for current, old in zip(measured["ranked_candidates"], saved["ranked_candidates"], strict=True):
            require(current.keys() == old.keys() and current["memory_id"] == old["memory_id"], f"Historical rank order differs: {label}")
            for field in current.keys() - {"memory_id"}:
                difference = abs(current[field] - old[field])
                require(difference < 1e-12, f"Historical score/vector mismatch: {label}")
                max_difference = max(max_difference, difference)
        verified += 1

    for query in main.dataset.queries:
        dataset = scene_dataset(main.dataset, query["query_id"])
        _, index, vectors, transition = historical_scene(main, query["scenario_id"])
        require(np.array_equal(build_knn_transition(vectors["bge", "memories"], dataset.memories, k=GRAPH["k"]), transition),
                f"Historical graph differs from the locked algorithm: {query['scenario_id']}")
        rows = score_main_scene(dataset, vectors, transition)
        for arm, measured in rows.items():
            saved = next(row for row in main.rows[arm] if row["query_id"] == query["query_id"])
            equivalent(measured, saved, f"{arm}/{query['query_id']}")
        if rewrite:
            previous = suite.history["rewrite"]
            generated = {variant: array[count * index:count * index + count]
                         for variant, count in rewrite_script.TEXT_COUNTS.items() for array in [previous.vectors[variant]]}
            rewrites, _ = rewrite_script.score_new_arms(dataset,
                {"memories": vectors["bge", "memories"], "queries": vectors["bge", "queries"]},
                {query["scenario_id"]: transition}, generated)
            for arm, measured in rewrites.items():
                saved = next(row for row in previous.rows[arm] if row["query_id"] == query["query_id"])
                equivalent(measured, saved, f"{arm}/{query['query_id']}")
    return {"verified_historical_rankings": verified, "full_orders_identical": True,
            "max_recomputed_score_difference": max_difference, "reused_scores_preserved": True}


def validate_scene_timing(record, methods, origin):
    require(origin in {"new", "historical", "mixed"} and record["origin"] == origin
            and set(record["methods"]) == set(methods), "Scene timing coverage differs")
    require(origin != "mixed" or set(methods) == set(MAIN_ARMS), "Mixed timing requires main arms")
    for arm, values in record["methods"].items():
        for field in ("score_seconds", "sort_seconds"):
            value = values[field]
            historical = origin == "historical" or origin == "mixed" and arm in main_script.BASELINES
            require(value is None if historical else
                    isinstance(value, (int, float)) and math.isfinite(value) and value >= 0, "Invalid scene timing")
    if set(methods) == set(REWRITE_ARMS):
        values = record["methods"]
        expected = (values[rewrite_script.GENERIC_BIPOLAR]["score_seconds"] - values[rewrite_script.GENERIC_ONLY]["score_seconds"]
                    if origin == "new" else None)
        require(record["extra_bipolar_score_seconds"] == expected, "Rewrite extra scoring time differs")


def save_scene_timing(directory, methods, origin, timings=None):
    values = timings if timings is not None else {arm: {"score_seconds": None, "sort_seconds": None} for arm in methods}
    record = {"origin": origin, "methods": values}
    if set(methods) == set(REWRITE_ARMS):
        record["extra_bipolar_score_seconds"] = (values[rewrite_script.GENERIC_BIPOLAR]["score_seconds"]
            - values[rewrite_script.GENERIC_ONLY]["score_seconds"] if origin == "new" else None)
    validate_scene_timing(record, methods, origin)
    atomic_json(directory / "timing.json", record)


def complete_scene(directory, dataset, rows, provenance):
    check_rows(dataset, rows, tuple(rows))
    validate_scene_timing(read(directory / "timing.json"), tuple(rows), provenance["origin"])
    atomic_json(directory / "rankings.json", rows)
    atomic_json(directory / "provenance.json", provenance)
    hashes = hash_files(directory, [path.relative_to(directory).as_posix() for path in directory.rglob("*")
                                    if path.is_file() and path.name not in {"complete.json"} and path.suffix != ".tmp"])
    stage_folder = directory.parents[1]
    variants = (ANCHOR,) if FULL in rows else tuple(rewrite_script.PROMPTS)
    request_hashes = {request_path(stage_folder, variant, dataset.queries[0]["query_id"]).relative_to(stage_folder).as_posix():
                      sha256_file(request_path(stage_folder, variant, dataset.queries[0]["query_id"])) for variant in variants}
    atomic_json(directory / "complete.json", {"query_id": dataset.queries[0]["query_id"],
        "memory_ids": [doc.memory_id for doc in dataset.memories], "query_sha256": fingerprint(dataset.queries[0]),
        "gold_sha256": fingerprint(dataset.gold[0]), "sha256": hashes, "request_sha256": request_hashes})


def read_scene(directory, dataset, methods):
    complete = read(directory / "complete.json")
    require("timing.json" in complete["sha256"], "Scene timing is not bound to its checkpoint")
    require(complete["query_id"] == dataset.queries[0]["query_id"]
            and complete["memory_ids"] == [doc.memory_id for doc in dataset.memories]
            and complete["query_sha256"] == fingerprint(dataset.queries[0]) and complete["gold_sha256"] == fingerprint(dataset.gold[0]),
            f"Scene checkpoint input differs: {directory}")
    verify_files(directory, complete["sha256"])
    verify_files(directory.parents[1], complete["request_sha256"])
    rows = read(directory / "rankings.json")
    check_rows(dataset, rows, methods)
    validate_scene_timing(read(directory / "timing.json"), methods, read(directory / "provenance.json")["origin"])
    return rows


def run_main(suite, folder):
    historical_ids = {query["query_id"] for query in suite.history["main"].dataset.queries}
    reused_llm_ids = historical_ids if suite.reuse_generated_history else set()
    pending = [query for query in suite.dataset.queries if query["query_id"] not in reused_llm_ids
               and not (scene_path(folder, query) / "complete.json").exists()]
    if pending:
        collect_requests(suite, folder, pending, (ANCHOR,))
    for query in suite.dataset.queries:
        dataset = scene_dataset(suite.dataset, query["query_id"])
        directory = scene_path(folder, query)
        if (directory / "complete.json").exists():
            read_scene(directory, dataset, MAIN_ARMS)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        if query["query_id"] in historical_ids:
            main = suite.history["main"]
            docs, _, vectors, transition = historical_scene(main, query["scenario_id"])
            old_ids = [doc.memory_id for doc in docs]
            positions = [old_ids.index(doc.memory_id) for doc in dataset.memories]
            for (name, group), value in vectors.items():
                if group == "anchored_violation_probes" and not suite.reuse_generated_history:
                    continue
                texts = ([doc.content.strip() for doc in dataset.memories] if group == "memories" else
                         [query["content"].strip()] if group == "queries" else main.requests[ANCHOR, query["query_id"]]["texts"])
                cached_group(suite, directory, name, group, texts, value[positions] if group == "memories" else value,
                             {"path": str(main.path), "sha256": main.hashes[f"encoders/{name}/{group}.npy"]})
            write_array(directory / "transition.npy", transition[np.ix_(positions, positions)])
            reused_arms = MAIN_ARMS if suite.reuse_generated_history else tuple(main_script.BASELINES)
            rows = {arm: [next(row for row in main.rows[arm] if row["query_id"] == query["query_id"])] for arm in reused_arms}
            provenance = {"origin": "historical" if suite.reuse_generated_history else "mixed",
                          "source": str(main.path), "query_id": query["query_id"],
                          "source_arms_sha256": {arm: main.hashes[f"arms/{arm}.jsonl"] for arm in reused_arms}}
            if suite.reuse_generated_history:
                saved_request = {**main.requests[ANCHOR, query["query_id"]], "origin": "historical",
                                 "source": str(main.path / "probe_cache.sqlite3"), "events": []}
                atomic_json(request_path(folder, ANCHOR, query["query_id"]), saved_request)
                save_scene_timing(directory, MAIN_ARMS, "historical")
            else:
                record = read(request_path(folder, ANCHOR, query["query_id"]))
                require(validate_request(record, query, ANCHOR, suite.settings), "Anchored request is incomplete")
                vectors["bge", "memories"] = vectors["bge", "memories"][positions]
                vectors["bge", "anchored_violation_probes"] = encoded_group(
                    suite, directory, "bge", "anchored_violation_probes", record["texts"])
                timings = {arm: {"score_seconds": None, "sort_seconds": None} for arm in reused_arms}
                rows.update(score_anchored_scene(dataset, vectors, transition[np.ix_(positions, positions)], timings=timings))
                save_scene_timing(directory, MAIN_ARMS, "mixed", timings)
                provenance["request_sha256"] = sha256_file(request_path(folder, ANCHOR, query["query_id"]))
                provenance["llm"] = suite.settings.llm_identity()
        else:
            record = read(request_path(folder, ANCHOR, query["query_id"]))
            require(validate_request(record, query, ANCHOR, suite.settings), "Anchored request is incomplete")
            texts = {"memories": [doc.content.strip() for doc in dataset.memories], "queries": [query["content"].strip()]}
            vectors = {(name, group): encoded_group(suite, directory, name, group, contents)
                       for name in ("bge", "arguana", "msmarco", "hotpotqa") for group, contents in texts.items()}
            vectors["bge", "anchored_violation_probes"] = encoded_group(suite, directory, "bge", "anchored_violation_probes", record["texts"])
            transition_path = directory / "transition.npy"
            transition = build_knn_transition(vectors["bge", "memories"], dataset.memories, k=GRAPH["k"])
            if transition_path.exists():
                require(np.array_equal(np.load(transition_path, allow_pickle=False), transition), "Checkpoint graph differs")
            else:
                write_array(transition_path, transition)
            timings = {}
            rows = score_main_scene(dataset, vectors, transition, timings=timings)
            save_scene_timing(directory, MAIN_ARMS, "new", timings)
            provenance = {"origin": "new", "query_id": query["query_id"], "request_sha256": sha256_file(
                request_path(folder, ANCHOR, query["query_id"]))}
        complete_scene(directory, dataset, rows, provenance)
    publish_rankings(suite, folder, MAIN_ARMS)


def run_rewrite(suite, folder):
    previous = suite.history["rewrite"]
    historical_ids = {query["query_id"] for query in previous.dataset.queries} if suite.reuse_generated_history else set()
    pending = [query for query in suite.dataset.queries if query["query_id"] not in historical_ids
               and not (scene_path(folder, query) / "complete.json").exists()]
    if pending:
        collect_requests(suite, folder, pending, tuple(rewrite_script.PROMPTS))
    for query in suite.dataset.queries:
        dataset = scene_dataset(suite.dataset, query["query_id"])
        directory = scene_path(folder, query)
        if (directory / "complete.json").exists():
            read_scene(directory, dataset, REWRITE_ARMS)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        main_directory = scene_path(suite.output / "main", query)
        read_scene(main_directory, dataset, MAIN_ARMS)
        vectors = {group: unit_vectors(main_directory / "vectors/bge" / f"{group}.npy",
                                      (len(dataset.memories) if group == "memories" else 1, DIMENSIONS))
                   for group in ("memories", "queries")}
        transition = array_file(main_directory / "transition.npy", (len(dataset.memories), len(dataset.memories)))
        if query["query_id"] in historical_ids:
            index = next(index for index, old in enumerate(previous.dataset.queries) if old["query_id"] == query["query_id"])
            for variant, count in rewrite_script.TEXT_COUNTS.items():
                record = {**previous.requests[variant, query["query_id"]], "origin": "historical", "events": []}
                atomic_json(request_path(folder, variant, query["query_id"]), record)
                cached_group(suite, directory, "bge", variant, record["texts"], previous.vectors[variant][count * index:count * index + count],
                             {"path": str(previous.path / f"{variant}.npy"), "sha256": previous.hashes[f"{variant}.npy"]})
            rows = {arm: [next(row for row in previous.rows[arm] if row["query_id"] == query["query_id"])] for arm in REWRITE_ARMS}
            provenance = {"origin": "historical", "source": str(previous.path), "query_id": query["query_id"],
                          "source_arms_sha256": {arm: previous.hashes[f"arms/{arm}.jsonl"] for arm in REWRITE_ARMS}}
            save_scene_timing(directory, REWRITE_ARMS, "historical")
        else:
            generated = {}
            for variant in rewrite_script.PROMPTS:
                record = read(request_path(folder, variant, query["query_id"]))
                require(validate_request(record, query, variant, suite.settings), "Rewrite request is incomplete")
                generated[variant] = encoded_group(suite, directory, "bge", variant, record["texts"])
            rows, timings = rewrite_script.score_new_arms(dataset, vectors, {query["scenario_id"]: transition}, generated)
            save_scene_timing(directory, REWRITE_ARMS, "new", timings)
            provenance = {"origin": "new", "query_id": query["query_id"], "request_sha256": {
                variant: sha256_file(request_path(folder, variant, query["query_id"])) for variant in rewrite_script.PROMPTS}}
        provenance["main_scene_sha256"] = sha256_file(main_directory / "complete.json")
        complete_scene(directory, dataset, rows, provenance)
    publish_rankings(suite, folder, REWRITE_ARMS)


def publish_rankings(suite, folder, methods):
    rows = {arm: [] for arm in methods}
    for query in suite.dataset.queries:
        dataset = scene_dataset(suite.dataset, query["query_id"])
        saved = read_scene(scene_path(folder, query), dataset, methods)
        for arm in methods:
            rows[arm].extend(saved[arm])
    check_rows(suite.dataset, rows, methods)
    for arm, records in rows.items():
        temporary = folder / "arms" / f"{arm}.tmp"
        write_jsonl(temporary, records)
        temporary.replace(temporary.with_suffix(".jsonl"))


def run_supplement(suite, folder, stage):
    history = suite.history[stage]
    names = ["comparison.json" if stage == "qwen" else "summary.json", "report.zh.md"]
    if stage == "qwen":
        names.extend(f"arms/{arm}.jsonl" for arm in qwen_script.METHODS)
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(history.path / name, path)
    atomic_json(folder / "reuse.json", {"stage": stage, "scope_scenes": len(history.dataset.queries),
        "origin": "historical_supplement", "source_llm": suite.history["main"].comparison["protocol"]["llm"],
        "new_api_calls": 0, "new_encoder_inferences": 0, "source": str(history.path), "source_sha256": history.hashes,
        "query_ids": [query["query_id"] for query in history.dataset.queries]})


def recall_depth_80(order, targets):
    require(bool(targets) and len(order) == len(set(order)) and set(targets).issubset(order), "Invalid recall-depth inputs")
    needed = (4 * len(targets) + 4) // 5
    positions = {memory_id: index for index, memory_id in enumerate(order, 1)}
    return {"gold_count": len(targets), "required_hits": needed,
            "depth": sorted(positions[target] for target in targets)[needed - 1]}


def evaluate_rankings(dataset, rows):
    check_rows(dataset, rows, tuple(rows))
    rankings = {arm: {row["query_id"]: [item["memory_id"] for item in row["ranked_candidates"]] for row in records}
                for arm, records in rows.items()}
    calculated = grouped_ranking_metrics(rankings, dataset.queries, dataset.gold)
    groups = {"Overall": calculated["all"], "T1": calculated["T1"], "T2": calculated["T2"]}
    qrels = {row["query_id"]: dict.fromkeys(target_ids(row), 1) for row in dataset.gold}
    native = {row["query_id"]: {memory_id: 1 for memory_id, detail in row["target_details"].items()
                              if detail["source"] == "stale_native"} for row in dataset.gold}
    query_ids = rewrite_script.group_query_ids(dataset.queries)
    per_query, depths, max_error = {}, {}, 0.0
    for arm, orders in rankings.items():
        strict = {query_id: {memory_id: float(len(order) - index) for index, memory_id in enumerate(order)}
                  for query_id, order in orders.items()}
        trec = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "Rprec", "map", "recall_3", "recall_5", "recall_10"}).evaluate(strict)
        native_trec = pytrec_eval.RelevanceEvaluator(native, {"recall_10"}).evaluate(strict)
        require(trec.keys() == native_trec.keys() == qrels.keys(), "pytrec_eval query coverage differs")
        per_query[arm] = {query_id: score["ndcg_cut_10"] for query_id, score in trec.items()}
        depths[arm] = {query_id: recall_depth_80(order, qrels[query_id]) for query_id, order in orders.items()}
        for gold in dataset.gold:
            query_id = gold["query_id"]
            max_error = max(max_error, abs(ndcg_at_10([gold], {query_id: orders[query_id]}) - per_query[arm][query_id]))
        for group, ids in query_ids.items():
            measured = groups[group]["methods"][arm]
            max_error = max(max_error, abs(measured["ndcg_at_10"] - mean(trec[query_id]["ndcg_cut_10"] for query_id in ids)))
            for cutoff in (3, 5, 10):
                hits = sum(len(set(orders[query_id][:cutoff]).intersection(qrels[query_id])) for query_id in ids)
                require(hits == sum(round(trec[query_id][f"recall_{cutoff}"] * len(qrels[query_id])) for query_id in ids)
                        == measured["at_k"][str(cutoff)]["hits"], "Micro recall verification failed")
            require(sum(round(native_trec[query_id]["recall_10"]) for query_id in ids)
                    == measured["at_k"]["10"]["recall_by_source"]["stale_native"]["hits"], "Native recall verification failed")
            measured["macro_r_precision"] = mean(trec[query_id]["Rprec"] for query_id in ids)
            measured["map"] = mean(trec[query_id]["map"] for query_id in ids)
            for query_id in ids:
                order, targets = orders[query_id], qrels[query_id]
                own_rprec = len(set(order[:len(targets)]).intersection(targets)) / len(targets)
                found, numerator = 0, 0.0
                for index, memory_id in enumerate(order, 1):
                    if memory_id in targets:
                        found += 1
                        numerator += found / index
                require(abs(own_rprec - trec[query_id]["Rprec"]) < 1e-12
                        and abs(numerator / len(targets) - trec[query_id]["map"]) < 1e-12, "R-Precision or MAP verification failed")
            values = [depths[arm][query_id]["depth"] for query_id in ids]
            measured["recall_depth_80"] = {"mean": mean(values), "median": median(values)}
    require(max_error < 1e-12, f"NDCG verification failed: {max_error}")
    return groups, per_query, depths, {"max_ndcg_error": max_error, "verified_query_rankings": len(qrels) * len(rows),
        "scene_isolation": True, "micro_recall_native_map_rprec_verified": True}


def new_costs(folder):
    by_variant = {}
    for path in sorted((folder / "requests").rglob("*.json")):
        record = read(path)
        if record["origin"] != "new":
            continue
        variant = record["variant"]
        by_variant.setdefault(variant, []).append(record)
    result = {}
    for variant, records in by_variant.items():
        events = [event for record in records for event in record["events"]]
        usage = usage_summary(events)
        known = [record["response"].get("usage") for record in records if record["response"] is not None]
        usages = [value for value in known if isinstance(value, dict)]
        usage.update(logical_requests=len(records), known_prompt_tokens=sum(value.get("prompt_tokens") or 0 for value in usages),
                     known_completion_tokens=sum(value.get("completion_tokens") or 0 for value in usages),
                     known_total_tokens=sum(value.get("total_tokens") or 0 for value in usages),
                     responses_without_usage=len(records) - len(usages))
        result[variant] = {**usage, "shared_by": list(main_script.OUR) if variant == ANCHOR else
            [arm for arm, generator in rewrite_script.NEW_ARMS.items() if generator == variant],
            "request_seconds_sum": sum(record["seconds"] for record in records)}
    encodings = Counter()
    for path in (folder / "scenes").glob("*/vectors/*/*.json"):
        record = read(path)
        if record["origin"] == "new":
            encodings[path.parent.name] += record["encoding_seconds"]
    generation_path = folder / "generation_timing.json"
    return {"llm": result, "encoding_seconds_by_model": dict(encodings),
            "generation_wall_seconds": sum(row["wall_seconds"] for row in read(generation_path)) if generation_path.exists() else 0.0,
            "cost_accounting": "Each physical generation/encoding counted once; shared_by is attribution, not another charge"}


def suite_costs(suite):
    historical = {"main": {"scope_scenes": len(suite.history["main"].dataset.queries),
                           "usage": suite.history["main"].comparison["usage"], "timing": suite.history["main"].comparison["timing"]},
                  "rewrite": {"scope_scenes": len(suite.history["rewrite"].dataset.queries),
                              "usage": suite.history["rewrite"].comparison["new_api_usage"],
                              "timing": suite.history["rewrite"].comparison["timing"]},
                  "qwen": {"scope_scenes": len(suite.history["qwen"].dataset.queries),
                           "usage": suite.history["qwen"].comparison["usage"], "timing": suite.history["qwen"].comparison["timing"]},
                  "sensitivity": {"scope_scenes": len(suite.history["sensitivity"].dataset.queries), "api_calls": 0,
                                  "elapsed_seconds": suite.history["sensitivity"].comparison["elapsed_seconds"]}}
    for stage in ("main", "rewrite"):
        historical[stage]["llm_outputs_reused"] = suite.reuse_generated_history
        historical[stage]["source_llm"] = suite.history[stage].comparison["protocol"]["llm"]
    new = {stage: new_costs(suite.output / stage) for stage in ("main", "rewrite")}
    owners = [usage for stage in new.values() for usage in stage["llm"].values()]
    totals = {key: sum(usage[key] for usage in owners) for key in
              ("logical_requests", "api_attempts", "known_prompt_tokens", "known_completion_tokens", "known_total_tokens")}
    return {"historical": historical, "new": new, "incremental_llm_totals": totals,
            "new_qwen_api_calls": 0, "new_sensitivity_api_calls": 0,
            "timing_note": "Concurrent request seconds and encoder seconds are not summed as elapsed wall time"}


def scoring_timing(suite):
    result = {"new": {}, "historical": {}, "stages": {}}
    for stage, methods in (("main", MAIN_ARMS), ("rewrite", REWRITE_ARMS)):
        aggregate = {arm: {"score_seconds": 0.0, "sort_seconds": 0.0, "new_scenes": 0} for arm in methods}
        per_scene, unique_score_seconds, historical_scenes = {}, 0.0, 0
        for query in suite.dataset.queries:
            record = read(scene_path(suite.output / stage, query) / "timing.json")
            validate_scene_timing(record, methods, record["origin"])
            per_scene[query["query_id"]] = record
            if record["origin"] == "historical":
                historical_scenes += 1
                continue
            shared = {}
            for arm, values in record["methods"].items():
                if values["score_seconds"] is None:
                    continue
                aggregate[arm]["score_seconds"] += values["score_seconds"]
                aggregate[arm]["sort_seconds"] += values["sort_seconds"]
                aggregate[arm]["new_scenes"] += 1
                group = values.get("shared_score_group")
                if group is None:
                    unique_score_seconds += values["score_seconds"]
                else:
                    require(group not in shared or shared[group] == values["score_seconds"], "Shared scoring time differs")
                    shared[group] = values["score_seconds"]
                    aggregate[arm]["shared_score_group"] = group
            unique_score_seconds += sum(shared.values())
        result["new"][stage] = {"methods": aggregate, "per_scene": per_scene,
            "unique_score_seconds": unique_score_seconds, "sort_seconds": sum(row["sort_seconds"] for row in aggregate.values()),
            "historical_scenes_excluded": historical_scenes}
        if stage == "rewrite":
            result["new"][stage]["extra_bipolar_score_seconds"] = (
                aggregate[rewrite_script.GENERIC_BIPOLAR]["score_seconds"] - aggregate[rewrite_script.GENERIC_ONLY]["score_seconds"])
        result["historical"][stage] = suite.history[stage].comparison["timing"]
    for stage in STAGES[:-1]:
        complete = read(suite.output / stage / "completion.json")
        result["stages"][stage] = {key: complete[key] for key in ("wall_seconds", "last_attempt_seconds", "attempt_count")}
    result["report_timing_path"] = "report/completion.json"
    return result


def scoring_table(timing):
    lines = ["| 方法（新增场景） | 场景数 | 打分秒 | 排序秒 | 共享打分组 |", "|---|---:|---:|---:|---|"]
    for stage in ("main", "rewrite"):
        for arm, row in timing["new"][stage]["methods"].items():
            lines.append(f"| {NAMES[arm]} | {row['new_scenes']} | {row['score_seconds']:.6f} | {row['sort_seconds']:.6f} | "
                         f"{row.get('shared_score_group', '—')} |")
    return "\n".join(lines)


def metric_table(group, arms):
    lines = ["| 方法 | R@3 | R@5 | R@10 | NDCG@10 | R-Precision | MAP | 原生 M_old@10 | 80% 深度均值 / 中位数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        row = group["methods"][arm]
        cells = [f"{row['at_k'][str(cutoff)]['hits']}/{group['gold_pairs']} ({row['at_k'][str(cutoff)]['micro_recall']:.2%})" for cutoff in (3, 5, 10)]
        native = row["at_k"]["10"]["recall_by_source"]["stale_native"]
        depth = row["recall_depth_80"]
        lines.append(f"| {NAMES[arm]} | {' | '.join(cells)} | {row['ndcg_at_10']:.4f} | {row['macro_r_precision']:.4f} | "
                     f"{row['map']:.4f} | {native['hits']}/{native['gold_pairs']} | {depth['mean']:.2f} / {depth['median']:.2f} |")
    return "\n".join(lines)


def report_text(comparison):
    reuse = comparison["protocol"]["reuse"]
    reuse_description = ("main/rewrite 共 12 个配置，逐查询复用原 60 场景排名，其余 340 场景沿用相同提示词、模型和参数补跑。"
        if reuse["llm_generated_history"] else
        "main/rewrite 共 12 个配置。全部 400 场景的四维探针、HyDE 和四改写均按当前网关及请求模型生成；"
        "原 60 场景仅复用六个普通基线、旧库/原句向量和图，旧配置生成文本及其向量和方法排名不并入本轮主表。")
    lines = ["# STALE v2 统一实验报告", "",
             "主数据覆盖全部 400 场景（T1/T2 各 200）、107,708 条旧记忆、2,218 个已标注目标。每条查询只检索本场景旧库。",
             reuse_description,
             f"当前 LLM 网关：{comparison['protocol']['llm']['url']}；历史补充探针网关：{reuse['historical_llm']['url']}。",
             f"当前请求模型：{comparison['protocol']['llm']['model']}。",
             "这是全数据集评测；其中含此前已用场景，不作为全新未见测试集描述。Qwen 与敏感性保持原 60 场景补充范围。",
             "图参数 k=5、Top-5 种子、α=0.2、β=0.3。三个主方法共享一次四维探针、BGE 向量与图；通用四改写的两个配置共享一次请求和编码。",
             f"从完整排名重新计算全部指标，pytrec_eval NDCG 最大误差 {comparison['verification']['max_ndcg_error']:.3g}。",
             "80% 深度为首次找回 ceil(0.8×该查询金标数) 条目标的全库排名深度；逐查询值见 recall_depth_80.json。", ""]
    primary = tuple(main_script.BASELINES) + (FULL,) + REWRITE_ARMS
    ablations = tuple(main_script.OUR) + (rewrite_script.GENERIC_ONLY, rewrite_script.GENERIC_BIPOLAR)
    for name, group in comparison["groups"].items():
        lines.extend([f"## {name}：{group['queries']} 场景主表", "", metric_table(group, primary), "",
                      f"### {name}：同 400 场景消融表", "", metric_table(group, ablations), ""])
    lines.extend(["## 配对显著性", "", "沿用既有比较：完整方法对 Dense / SparseCL MS MARCO，以及原四组通用改写比较。",
                  "双侧 Wilcoxon Pratt、20,000 次场景配对 Bootstrap，种子 20261122，总体按 T1/T2 分层；p 值未做多重校正。", "",
                  rewrite_script.significance_table(comparison["significance"]), "", "## 60 场景补充实验", "",
                  "Qwen 底座结果和单参数敏感性结果从已完成实验核验复用，本次没有新增请求或扫描，不能并入 400 场景主表。",
                  "原报告与完整结果分别见 qwen/ 和 sensitivity/；引用路径及文件哈希见各阶段 reuse.json。", "",
                  "## 成本", "", "历史成本与本轮新增成本分开记录。shared_by 列出共享配置，不能把该成本按配置重复相加。",
                  "新增 LLM 实际总计：`" + json.dumps(comparison["costs"]["incremental_llm_totals"], ensure_ascii=False) + "`。",
                  "原始响应、缓存、场景向量/图与排名分别保存在 main/、rewrite/；来源和哈希见 protocol.json 与逐场景 provenance.json。", ""])
    qwen = comparison["supplementary"]["qwen"]["result"]
    for name, group in qwen["groups"].items():
        lines.extend([f"### Qwen 补充：{name}（仅原 60 场景范围）", "", qwen_script.metric_table(group), ""])
    default = comparison["supplementary"]["sensitivity"]["result"]["default"]["groups"]["Overall"]
    lines.extend(["### 敏感性补充：仅原 60 场景范围", "",
                  f"复用默认点 Top-10 命中 {default['hits']['10']}，NDCG@10 {default['ndcg_at_10']:.4f}；"
                  "全部单参数扫描、邻域极差和原报告保持原样，见 sensitivity/summary.json 与 sensitivity/report.zh.md。", "",
                  "### 成本来源", "", "| 来源 | API 类型 | 已知总 Token |", "|---|---|---:|"])
    for stage in ("main", "rewrite", "qwen"):
        usage = comparison["costs"]["historical"][stage]["usage"]
        lines.append(f"| 历史 60 场景 {stage} | {'Embedding' if stage == 'qwen' else 'LLM'} | {usage['known_total_tokens']} |")
    for stage, costs in comparison["costs"]["new"].items():
        for variant, usage in costs["llm"].items():
            lines.append(f"| 本轮 {usage['logical_requests']} 场景 {stage}/{variant}（共享配置仅计一次） | LLM | {usage['known_total_tokens']} |")
    lines.append("")
    timing = comparison["timing"]
    lines.extend(["## 打分、排序与阶段耗时", "", scoring_table(timing), "",
                  f"四改写＋双极扩散相对四改写的新增额外打分耗时：{timing['new']['rewrite']['extra_bipolar_score_seconds']:+.6f} 秒。",
                  "该值为同一批新增场景两种打分过程耗时之差，不含最终排序。历史回放核验不计入新增时间。",
                  "历史逐场景计时未保存的项记为 null；原历史汇总计时在 comparison.json 的 timing.historical 中保留。",
                  "三个锚定配置共用一次打分调用；表中共享组为同一调用耗时，各场景只计一次。生成和编码成本也按原共享规则计一次。",
                  "BM25 打分计时含词法索引创建；SparseCL 排序计时含 fused_order 的融合和候选输出构造。图构建和粗召回计入阶段耗时。", "",
                  "| 阶段 | 累计运行秒 | 最后一次尝试秒 | 尝试数 |", "|---|---:|---:|---:|"])
    for stage, row in timing["stages"].items():
        lines.append(f"| {stage} | {row['wall_seconds']:.6f} | {row['last_attempt_seconds']:.6f} | {row['attempt_count']} |")
    lines.extend(["", "阶段累计时间仅相加各次尝试的运行时间，不含中断后的等待。报告阶段自身计时见 report/completion.json。", ""])
    return "\n".join(lines)


def run_report(suite, folder):
    rows = {}
    for stage, arms in (("main", MAIN_ARMS), ("rewrite", REWRITE_ARMS)):
        for arm in arms:
            rows[arm] = read_jsonl(suite.output / stage / "arms" / f"{arm}.jsonl")
    check_rows(suite.dataset, rows, ALL_ARMS)
    groups, per_query, depths, verification = evaluate_rankings(suite.dataset, rows)
    main_stats = main_script.paired_statistics(suite.dataset.queries, per_query)
    rewrite_stats = rewrite_script.paired_statistics(suite.dataset.queries, per_query)
    significance = {}
    for name, original in (("Overall", "all"), ("T1", "T1"), ("T2", "T2")):
        significance[name] = [{"reference": FULL, "baseline": baseline, **result}
                             for baseline, result in main_stats[original].items()] + rewrite_stats[name]
    comparison = {"protocol": suite.protocol, "scope_scenes": len(suite.dataset.queries), "groups": groups,
        "per_query_ndcg_at_10": per_query, "significance": significance, "verification": verification,
        "supplementary": {stage: {"scope_scenes": len(history.dataset.queries), "source": str(history.path),
                                   "source_sha256": history.hashes, "result": history.comparison}
                          for stage, history in suite.history.items() if stage in {"qwen", "sensitivity"}},
        "costs": suite_costs(suite), "timing": scoring_timing(suite)}
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "comparison.json", comparison)
    atomic_json(folder / "recall_depth_80.json", depths)
    atomic_json(suite.output / "comparison.json", comparison)
    atomic_json(suite.output / "recall_depth_80.json", depths)
    text = report_text(comparison)
    (suite.output / "report.zh.md").write_text(text, encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{suite.output.name}_summary.md").write_text(text, encoding="utf-8")
    print(metric_table(groups["Overall"], ALL_ARMS), flush=True)


def stage_protocol(suite, stage):
    if stage == "report":
        sources = {name: sha256_file(suite.output / name / "completion.json") for name in STAGES[:-1]}
    else:
        sources = {"source": str(suite.history[stage].path), "sha256": suite.history[stage].hashes}
        if stage == "rewrite":
            sources["main_completion_sha256"] = sha256_file(suite.output / "main/completion.json")
    return {"stage": stage, "suite_protocol_sha256": fingerprint(suite.protocol), "sources": sources}


def verify_stage(suite, stage):
    folder = suite.output / stage
    require((folder / "completion.json").is_file(), f"Missing completed dependency: --stage {stage}")
    require(read(folder / "protocol.json") == stage_protocol(suite, stage), f"Stage protocol differs: {stage}")
    complete = read(folder / "completion.json")
    require(complete["status"] == "complete", f"Incomplete stage: {stage}")
    verify_files(folder, complete["sha256"])
    totals = attempt_totals(load_stage_attempts(folder))
    require(all(complete[key] == value for key, value in totals.items()), "Completed stage timing differs from attempts")
    if stage in {"main", "rewrite"}:
        methods = MAIN_ARMS if stage == "main" else REWRITE_ARMS
        check_rows(suite.dataset, {arm: read_jsonl(folder / "arms" / f"{arm}.jsonl") for arm in methods}, methods)


def dependencies(suite, stage):
    names = ("main",) if stage == "rewrite" else STAGES[:-1] if stage == "report" else ()
    for name in names:
        verify_stage(suite, name)


def check_partial_stage(suite, stage):
    folder = suite.output / stage
    if not folder.exists():
        return
    require(read(folder / "protocol.json") == stage_protocol(suite, stage), f"Stage protocol differs: {stage}")
    load_stage_attempts(folder)
    if stage not in {"main", "rewrite"}:
        return
    methods = MAIN_ARMS if stage == "main" else REWRITE_ARMS
    variants = (ANCHOR,) if stage == "main" else tuple(rewrite_script.PROMPTS)
    query_map = {query["query_id"]: query for query in suite.dataset.queries}
    for path in (folder / "requests").rglob("*.json"):
        record = read(path)
        require(record["query_id"] in query_map and record["variant"] in variants, "Unknown saved request")
        validate_request(record, query_map[record["query_id"]], record["variant"], suite.settings)
    for query in suite.dataset.queries:
        directory = scene_path(folder, query)
        if (directory / "complete.json").exists():
            read_scene(directory, scene_dataset(suite.dataset, query["query_id"]), methods)
        else:
            for path in directory.glob("vectors/*/*.json"):
                record = read(path)
                require(record["model"] == suite.history["main"].models[path.parent.name]
                        and sha256_file(path.with_suffix(".npy")) == record["sha256"], "Partial vector checkpoint differs")


def load_stage_attempts(folder):
    path = folder / "attempts.json"
    attempts = read(path) if path.exists() else []
    require(isinstance(attempts, list) and all(row["status"] in {"complete", "failed", "interrupted"}
            and isinstance(row["elapsed_seconds"], (int, float)) and math.isfinite(row["elapsed_seconds"])
            and row["elapsed_seconds"] >= 0 for row in attempts), "Invalid stage attempt timings")
    return attempts


def attempt_totals(attempts):
    return {"wall_seconds": sum(row["elapsed_seconds"] for row in attempts),
            "last_attempt_seconds": attempts[-1]["elapsed_seconds"] if attempts else 0.0, "attempt_count": len(attempts)}


def save_stage_attempt(folder, stage, started, index, error=None):
    attempts = load_stage_attempts(folder)
    require(len(attempts) in {index, index + 1}, "Stage attempt count changed")
    elapsed = time.perf_counter() - started
    require(math.isfinite(elapsed) and elapsed >= 0, "Invalid attempt elapsed time")
    status = "complete" if error is None else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
    record = {"status": status, "elapsed_seconds": elapsed, "error_type": type(error).__name__ if error is not None else None}
    if len(attempts) == index:
        attempts.append(record)
    else:
        attempts[index] = record
    atomic_json(folder / "attempts.json", attempts)
    totals = attempt_totals(attempts)
    atomic_json(folder / "status.json", {"status": status, "stage": stage, **totals, "error_type": record["error_type"]})
    return totals


def execute_stage(suite, stage, resume, *, rebuild_report=False):
    dependencies(suite, stage)
    folder = suite.output / stage
    protocol = stage_protocol(suite, stage)
    if folder.exists():
        require(resume or stage == "report" and rebuild_report, f"Stage directory exists; use --resume: {folder}")
        require(read(folder / "protocol.json") == protocol, f"Resume stage protocol differs: {stage}")
        if (folder / "completion.json").exists():
            verify_stage(suite, stage)
            if not rebuild_report:
                print(f"Reused complete stage: {stage}", flush=True)
                return
    else:
        folder.mkdir(parents=True, exist_ok=stage == "report")
        atomic_json(folder / "protocol.json", protocol)
    attempts = load_stage_attempts(folder)
    index = len(attempts)
    started = time.perf_counter()
    try:
        atomic_json(folder / "status.json", {"status": "running", "stage": stage, **attempt_totals(attempts)})
        if stage == "main":
            run_main(suite, folder)
        elif stage == "rewrite":
            run_rewrite(suite, folder)
        elif stage in {"qwen", "sensitivity"}:
            run_supplement(suite, folder, stage)
        else:
            run_report(suite, folder)
        for history in suite.history.values():
            verify_files(history.path, history.hashes)
        verify_files(DATA, suite.protocol["input_sha256"])
        suite.implementation.verify()
        names = [path.relative_to(folder).as_posix() for path in folder.rglob("*")
                 if path.is_file() and path.name not in {"completion.json", "status.json", "attempts.json"} and path.suffix != ".tmp"]
        hashes = hash_files(folder, names)
        totals = save_stage_attempt(folder, stage, started, index)
        hashes.update(hash_files(folder, ("status.json", "attempts.json")))
        atomic_json(folder / "completion.json", {"status": "complete", "stage": stage,
            "scope_scenes": len(suite.dataset.queries) if stage in {"main", "rewrite", "report"} else len(suite.history[stage].dataset.queries),
            **totals, "sha256": hashes})
    except (Exception, KeyboardInterrupt) as error:
        save_stage_attempt(folder, stage, started, index, error)
        (folder / "completion.json").unlink(missing_ok=True)
        raise
    print(f"Completed {stage}: {folder}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--check", action="store_true", help="Read-only input/configuration/reuse checks; no API or inference")
    parser.add_argument("--resume", action="store_true", help="Verify protocol and continue only incomplete checkpoints")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    suite = preflight(args.stage, args.output)
    replay = check_historical_scores(suite, rewrite="rewrite" in suite.history)
    stages = STAGES if args.stage == "all" else (args.stage,)
    if args.stage != "all":
        dependencies(suite, args.stage)
    if args.check:
        if suite.output.exists():
            for stage in stages:
                if (suite.output / stage / "completion.json").exists():
                    verify_stage(suite, stage)
                else:
                    check_partial_stage(suite, stage)
        reused = len(suite.history["main"].dataset.queries) if suite.reuse_generated_history else 0
        print(json.dumps({"check": "passed", "new_api_calls": 0, "encoder_inferences": 0,
            "dataset_counts": suite.protocol["dataset_counts"], "main_rewrite_reused_scenes": reused,
            "main_rewrite_pending_scenes": len(suite.dataset.queries) - reused, "stages": stages,
            "reuse": suite.protocol["reuse"], "effective_llm": suite.settings.llm_identity(),
            "historical_replay": replay,
            "supplement_scenes": {name: len(history.dataset.queries) for name, history in suite.history.items()
                                  if name in {"qwen", "sensitivity"}}, "output": str(suite.output)}, ensure_ascii=False, indent=2))
        return
    require(not args.resume or suite.output.is_dir(), "--resume requires an existing suite output")
    if not suite.output.exists():
        suite.output.mkdir(parents=True)
        for name in INPUT_NAMES:
            path = suite.output / "inputs" / name
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(DATA / name, path)
        atomic_json(suite.output / "protocol.json", suite.protocol)
    import fcntl
    with (suite.output / "execution.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in stages:
            execute_stage(suite, stage, args.resume, rebuild_report=args.stage == "report")


if __name__ == "__main__":
    main()

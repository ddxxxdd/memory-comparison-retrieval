"""Fresh current-environment run of the complete state-contrast method and its module ablations on locked Dev 30."""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np

from memory_retrieval.api import APIClient, usage_summary
from memory_retrieval.baselines import rank
from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import (ANCHORED_FOUR_DIM_PROMPT, ANCHORED_PROMPT_SHA256,
    STATE_CONTRAST_BETA,
    STATE_CONTRAST_EDGE_SIGMA, STATE_CONTRAST_LAMBDA, STATE_CONTRAST_K, audit_anchored_probes,
    build_state_contrast_graph, compute_state_contrast_scores, extract_anchored_probes)
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, fingerprint, sha256_file, write_json, write_jsonl
from memory_retrieval.encoders import BATCH_SIZE, FrozenEncoder, MODEL_ROOT
from memory_retrieval.evaluation import ranking_metrics
from memory_retrieval.experiment import ranked_row
EXPERIMENTS = ROOT / "runs/experiments"
SOURCE = EXPERIMENTS / "stale-v2-400scene-suite-current-env-20261125"
SELECTION = EXPERIMENTS / "stale-v2-dev-pos-diffusion-ablation/summary.json"
DATA = ROOT / "data/stale_scenarios_v2/augmented"
BASE = ROOT / "data/stale_scenarios_v2/base"
OUTPUT = EXPERIMENTS / "stale-v2-dev30-state-contrast-fresh-20261215"
REPORT = ROOT / "reports/stale_v2_dev30_state_contrast_fresh.md"
EXPECTED_TARGETS = 173
FULL, NO_PROBES, NO_CONTRAST, NO_GRAPH = (
    "state_contrast_graph", "without_old_state_probes", "without_state_contrast", "without_graph")
ARMS = (FULL, NO_PROBES, NO_CONTRAST, NO_GRAPH)
CORPORA = ("augmented", "native")
CUTOFFS = (3, 5, 10)
ENV_DEFAULTS = {
    "LLM_BASE_URL": "", "LLM_API_KEY": "", "LLM_MODEL": "",
    "EMBEDDING_BASE_URL": "", "EMBEDDING_API_KEY": "", "EMBEDDING_MODEL": "",
    "LLM_JSON_MODE": "true", "LLM_TEMPERATURE": None, "LLM_REASONING_EFFORT": None,
    "API_TIMEOUT_SECONDS": "120", "API_MAX_RETRIES": "4", "API_RATE_LIMIT_BACKOFF": "8",
    "EMBEDDING_BATCH_SIZE": "32", "CACHE_PATH": "artifacts/ocsp_qr_cache.sqlite3",
}
ENV_INTEGER_KEYS = {"API_MAX_RETRIES", "EMBEDDING_BATCH_SIZE"}
ENV_FLOAT_KEYS = {"LLM_TEMPERATURE", "API_TIMEOUT_SECONDS", "API_RATE_LIMIT_BACKOFF"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def normalize_env_value(name, value):
    value = ENV_DEFAULTS[name] if value is None or not str(value).strip() else str(value).strip()
    if name in ENV_INTEGER_KEYS:
        return int(value)
    if name in ENV_FLOAT_KEYS:
        return None if value is None else float(value)
    if name == "LLM_JSON_MODE":
        return str(value).lower() == "true"
    if name == "LLM_REASONING_EFFORT":
        return None if value is None else str(value).lower() or None
    if name in {"LLM_BASE_URL", "EMBEDDING_BASE_URL"}:
        return str(value).rstrip("/")
    if name == "CACHE_PATH":
        path = Path(value)
        return str((path if path.is_absolute() else ROOT / path).resolve())
    return str(value)


def process_env_override_differences(env_path, environ=None):
    env_path = Path(env_path)
    if not env_path.is_file():
        raise ValueError("The experiment requires the configured .env file")
    file_values = dotenv_values(env_path, encoding="utf-8-sig")
    process_values = os.environ if environ is None else environ
    return tuple(sorted(name for name in ENV_DEFAULTS if name in process_values
                        and normalize_env_value(name, process_values[name])
                        != normalize_env_value(name, file_values.get(name))))


def require_env_matches_file(env_path, environ=None):
    differences = process_env_override_differences(env_path, environ)
    if differences:
        raise ValueError("Process environment overrides .env settings: " + ", ".join(differences))
    return {"env_file": str(Path(env_path).resolve()), "process_override_conflicts": [],
            "matched_process_setting_names": sorted(name for name in ENV_DEFAULTS
                                                     if (os.environ if environ is None else environ).get(name) is not None)}


def validate_prompt_hash(current_hash, locked_hash):
    if current_hash != locked_hash:
        raise ValueError("Current four-dimensional probe prompt does not match the locked Dev prompt hash")
    return {"current_sha256": current_hash, "locked_sha256": locked_hash, "match": True}


def validate_new_paths(output, report, protected=()):
    output, report = Path(output).absolute(), Path(report).absolute()
    require(report != output and not report.is_relative_to(output),
            "Report path must be outside the experiment output directory")
    for path in protected:
        protected_path = Path(path).resolve()
        require(not (output.resolve() == protected_path or output.resolve().is_relative_to(protected_path)
                     or protected_path.is_relative_to(output.resolve())
                     or report.resolve() == protected_path or report.resolve().is_relative_to(protected_path)),
                "Output path overlaps protected inputs or code")
    require_new_output(output)
    require_new_output(report)
    return output, report


def require_new_output(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")


def current_package_sha256():
    package = ROOT / "memory_retrieval"
    files = sorted(path for path in package.iterdir()
                   if path.is_file() and (path.suffix == ".py" or path.name == "model_lock.json"))
    return {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in files}


def transport_record(settings, probe_workers):
    return {"timeout_seconds": settings.timeout, "max_retries": settings.max_retries,
            "rate_limit_backoff_seconds": settings.rate_limit_backoff,
            "embedding_batch_size": settings.embedding_batch_size,
            "probe_workers": probe_workers}


def method_timing_attribution(arm, graph_seconds, state_seconds, system_setup_seconds,
                              solve_seconds, ranking_seconds):
    graph = 0.0 if arm == NO_GRAPH else graph_seconds
    backend_total = (graph + state_seconds + system_setup_seconds + solve_seconds
                     + ranking_seconds)
    return {"graph": graph, "state_components": state_seconds,
            "system_setup": system_setup_seconds, "solve": solve_seconds,
            "ranking": ranking_seconds, "backend_total": backend_total}


def checked_selected_jsonl(path, key, next_key, wanted, expected_sha256):
    from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen

    values = frozen.selected_jsonl(path, key, next_key, wanted, expected_sha256)
    return values


def load_locked_dev30():
    from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
    from scripts import run_stale_v2_frozen_bank_centrality_eval as corpus_checks
    from scripts.historical_v2_compat import select_implementation

    prompt_lock = validate_prompt_hash(ANCHORED_PROMPT_SHA256, frozen.PROMPT_SHA256)
    selected = frozen.load_selection(SELECTION)
    require(len(selected) == 30 and Counter(query["source_ref"]["type"] for query, _ in selected.values())
            == {"T1": 15, "T2": 15}, "Expected the locked 30-scene Dev selection")
    source_protocol = read(SOURCE / "protocol.json")
    require(sha256_file(DATA / "manifest.json") == source_protocol["manifest_sha256"],
            "STALE V2 data manifest differs from the locked source suite")
    source_stage = SOURCE / "main"
    completion = read(source_stage / "completion.json")
    decision = json.loads(frozen.checked_bytes(corpus_checks.DEV_SUMMARY, corpus_checks.DEV_SUMMARY_SHA256))
    require(completion["status"] == "complete" and completion["stage"] == "main",
            "The source main stage must be complete")
    source_hashes = {"protocol.json": sha256_file(SOURCE / "protocol.json"),
                     "main/completion.json": sha256_file(source_stage / "completion.json")}
    require(source_hashes == {"protocol.json": decision["source_protocol_sha256"],
                              "main/completion.json": decision["source_main_completion_sha256"]},
            "Source suite protocol or main completion differs from the locked Dev decision")
    stage_hashes = completion["sha256"]
    stage_protocol = json.loads(frozen.checked_bytes(source_stage / "protocol.json", stage_hashes["protocol.json"]))
    require(stage_protocol["suite_protocol_sha256"] == fingerprint(source_protocol)
            and source_protocol["prompt_sha256"][frozen.VARIANT] == frozen.PROMPT_SHA256,
            "Source suite or anchored probe prompt differs from the locked run")

    package = select_implementation(source_protocol["package_sha256"], ROOT / "memory_retrieval")
    package.verify()

    queries = checked_selected_jsonl(SOURCE / "inputs/queries.jsonl", "scenario_id", "source_ref",
                                     selected.keys(), source_protocol["input_sha256"]["queries.jsonl"])
    memories = checked_selected_jsonl(SOURCE / "inputs/memories.jsonl", "scenario_id", "source_ref",
                                      selected.keys(), source_protocol["input_sha256"]["memories.jsonl"])
    query_ids = {query["query_id"] for query, _ in selected.values()}
    golds = checked_selected_jsonl(SOURCE / "inputs/gold.jsonl", "query_id", "review_status",
                                   query_ids, source_protocol["input_sha256"]["gold.jsonl"])

    manifest = read(DATA / "manifest.json")
    base_hashes = manifest["base_files_sha256"]
    base_queries = checked_selected_jsonl(BASE / "queries.jsonl", "scenario_id", "source_ref",
                                          selected.keys(), base_hashes["queries.jsonl"])
    base_memories = checked_selected_jsonl(BASE / "memories.jsonl", "scenario_id", "source_ref",
                                           selected.keys(), base_hashes["memories.jsonl"])
    base_golds = checked_selected_jsonl(BASE / "gold.jsonl", "query_id", "target_details",
                                        query_ids, base_hashes["gold.jsonl"])
    require(sum(len(golds[query["query_id"]][0]["conflict_old_memory_ids"]) for query, _ in selected.values())
            == frozen.EXPECTED_TARGETS, "Locked Dev gold target count differs")

    scene_checkpoints = {}
    for scene_id, (query, native_id) in selected.items():
        query_rows = queries[scene_id]
        require(len(query_rows) == 1 and query_rows[0] == query and base_queries[scene_id] == [query],
                f"Locked query differs: {scene_id}")
        gold, = golds[query["query_id"]]
        native_gold, = base_golds[query["query_id"]]
        require(gold["query_id"] == native_gold["query_id"] == query["query_id"]
                and native_gold["conflict_old_memory_ids"] == [native_id]
                and native_id in gold["conflict_old_memory_ids"],
                f"Native target differs from locked Dev selection: {scene_id}")
        checkpoint = f"scenes/{scene_id}/complete.json"
        require(checkpoint in stage_hashes and sha256_file(source_stage / checkpoint) == stage_hashes[checkpoint],
                f"Source scene checkpoint differs: {scene_id}")
        scene_checkpoints[scene_id] = stage_hashes[checkpoint]
    return (selected, queries, memories, golds, base_memories, base_golds, source_protocol,
            source_hashes, scene_checkpoints, base_hashes, package, prompt_lock)


def unit_rows(values):
    values = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    require(values.ndim == 2 and np.isfinite(values).all() and np.all(norms > 0),
            "BGE returned invalid vectors")
    normalized = values / norms
    require(np.allclose(np.linalg.norm(normalized, axis=1), 1.0, atol=1e-10, rtol=0),
            "BGE vectors are not unit-normalized")
    return normalized


def state_components(bank, query, probes, *, need_old=True, need_new=True):
    bank = unit_rows(bank)
    query = unit_rows(np.asarray(query, dtype=np.float64).reshape(1, -1))[0]
    if need_old:
        probes = unit_rows(probes)
        require(probes.shape == (4, bank.shape[1]),
                "Expected four probe vectors matching the bank dimensions")
    require(query.shape == (bank.shape[1],), "Query vector does not match bank dimensions")
    mean = bank.mean(axis=0)
    centered = bank - mean
    result = {}
    if need_old:
        probe_mean = probes.mean(axis=0)
        old_score = centered @ (probe_mean - mean)
        result["old_score"] = old_score
        result["old_initial"] = old_score - old_score.min()
    if need_new:
        new_score = centered @ (query - mean)
        result["new_score"] = new_score
        result["query_initial"] = new_score - new_score.min()
    if need_old and need_new:
        result["penalty"] = np.maximum(0.0, result["new_score"] - result["old_score"])
    return result


def solve_state(initial, penalty, weights, *, beta=STATE_CONTRAST_BETA, lam=STATE_CONTRAST_LAMBDA):
    setup_started = time.perf_counter()
    degree = weights.sum(axis=1)
    laplacian = np.diag(degree) - weights
    system = np.eye(len(initial)) + lam * laplacian + beta * np.diag(penalty)
    system_setup_seconds = time.perf_counter() - setup_started
    started = time.perf_counter()
    scores = np.linalg.solve(system, initial)
    solve_seconds = time.perf_counter() - started
    require(np.isfinite(scores).all(), "Linear solve returned non-finite scores")
    residual = float(np.max(np.abs(system @ scores - initial)))
    return scores, {"system_setup_seconds": system_setup_seconds,
                    "solve_seconds": solve_seconds, "residual": residual}


def score_ablation_arms(query, probes, bank, weights, docs):
    zero_penalty = np.zeros(len(docs), dtype=np.float64)
    zero_graph = np.zeros_like(weights)
    components, state_seconds = {}, {}
    # Measure only the state components each arm actually needs. The two full
    # state arms intentionally have separate measurements because they are
    # separate ablation executions, even though their values are identical.
    for arm, need_old, need_new in (
            (FULL, True, True), (NO_PROBES, False, True),
            (NO_CONTRAST, True, False), (NO_GRAPH, True, True)):
        started = time.perf_counter()
        components[arm] = state_components(bank, query, probes,
                                            need_old=need_old, need_new=need_new)
        state_seconds[arm] = time.perf_counter() - started

    inputs = {
        FULL: (components[FULL]["old_initial"], components[FULL]["penalty"]),
        NO_PROBES: (components[NO_PROBES]["query_initial"], zero_penalty),
        NO_CONTRAST: (components[NO_CONTRAST]["old_initial"], zero_penalty),
        NO_GRAPH: (components[NO_GRAPH]["old_initial"], components[NO_GRAPH]["penalty"]),
    }
    graphs = {FULL: weights, NO_PROBES: weights,
              NO_CONTRAST: weights, NO_GRAPH: zero_graph}

    scores, setup, solves, residuals = {}, {}, {}, {}
    for arm in ARMS:
        scores[arm], solve_audit = solve_state(inputs[arm][0], inputs[arm][1], graphs[arm])
        setup[arm] = solve_audit["system_setup_seconds"]
        solves[arm] = solve_audit["solve_seconds"]
        residuals[arm] = solve_audit["residual"]
    recompute_started = time.perf_counter()
    reference = compute_state_contrast_scores(query, probes, bank, weights)
    core_recompute_seconds = time.perf_counter() - recompute_started
    score_error = float(np.max(np.abs(scores[FULL] - reference)))
    order_equal = rank(scores[FULL], docs) == rank(reference, docs)
    require(score_error <= 1e-12 and order_equal,
            "The decomposed full method differs from compute_state_contrast_scores")
    return scores, {"state_components_seconds": state_seconds,
                    "system_setup_seconds": setup, "solve_seconds": solves,
                    "equation_residual_inf": residuals,
                    "core_recompute_seconds": core_recompute_seconds,
                    "full_reference_max_abs_error": score_error,
                    "full_reference_rank_order_identical": order_equal}


def evaluate_groups(queries, golds, rows):
    query_ids = [query["query_id"] for query in queries]
    outputs = {arm: {row["query_id"]: [candidate["memory_id"] for candidate in row["ranked_candidates"]]
                     for row in rows[arm]} for arm in ARMS}
    result = {}
    for group in ("Overall", "T1", "T2"):
        ids = query_ids if group == "Overall" else [query["query_id"] for query in queries
                                                       if query["source_ref"]["type"] == group]
        scoped_gold = [gold for gold in golds if gold["query_id"] in set(ids)]
        result[group] = {arm: ranking_metrics({query_id: outputs[arm][query_id] for query_id in ids},
                                               scoped_gold, CUTOFFS) for arm in ARMS}
    return result


def build_report(summary):
    timing_seconds = summary["timing_seconds"]
    recompute_mean = timing_seconds["core_recompute_mean_seconds"]
    lines = ["# STALE V2 Dev30：完整状态对照方法与模块消融", "",
             "本次执行入口使用服务器运行时当前 `.env`，以新建的 SQLite 响应缓存生成 Dev30 的四条探针，并重新加载冻结 BGE，对 Dev30 旧记忆、查询和探针全部重新编码。结果中的消融共享同一批新生成探针和向量。排名与指标只针对锁定 Dev30；其他留出场景不参与评测。", "",
             "完整方法使用双中心化四探针均值初分、状态对照惩罚和强关联图精确联立解；固定 β=2、λ=2.5、非自身 Top-5 图，阈值为非对角余弦均值加 2 个总体标准差。消融分别为：无旧状态探针（以新记忆相似度作检索信号，同时不计算依赖探针的状态惩罚）、无新旧状态惩罚、无图正则。", "",
             f"场景 {summary['scenario_count']}（T1=15、T2=15），每场景一次逻辑 LLM 请求；物理 API 尝试 {summary['llm_usage']['api_attempts']}，复用缓存 {summary['llm_usage']['cache_hits']}，输入/输出/总 Token {summary['llm_usage']['known_prompt_tokens']}/{summary['llm_usage']['known_completion_tokens']}/{summary['llm_usage']['known_total_tokens']}。", "",
             f"流水线墙钟 {timing_seconds['run_wall']:.2f}s，从输入读取前计至两库评估和排名文件写出后，覆盖模型加载、探针生成、编码、构图、评分及排序。"
             f"BGE 模型加载与校验 {timing_seconds['bge_load_verify']:.2f}s，旧库编码 {timing_seconds['bge_encode']['memories']:.2f}s，"
             f"查询编码 {timing_seconds['bge_encode']['queries']:.2f}s，探针生成 {timing_seconds['llm_generation_wall']:.2f}s，"
             f"探针编码 {timing_seconds['bge_encode']['anchored_violation_probes']:.2f}s。", ""]
    for corpus in CORPORA:
        title = "扩增旧库" if corpus == "augmented" else "纯原生旧库"
        lines.extend([f"## {title}", "", "| 范围 | 方法 | R@3 | R@5 | R@10 | NDCG@10 | 命中/金标 |", "|---|---|---:|---:|---:|---:|---:|"])
        for group in ("Overall", "T1", "T2"):
            for arm in ARMS:
                metric = summary["corpora"][corpus]["metrics"][group][arm]
                hits = metric["at_k"]["10"]["hits"]
                total = metric["at_k"]["10"]["gold_pairs"]
                lines.append(f"| {group} | {arm} | {metric['at_k']['3']['micro_recall']:.2%} | {metric['at_k']['5']['micro_recall']:.2%} | {metric['at_k']['10']['micro_recall']:.2%} | {metric['ndcg_at_10']:.4f} | {hits}/{total} |")
        lines.extend(["", "### 后端计时（毫秒/场景均值）", "", "| 方法 | 建图 | 状态分量 | 系统组装 | np.linalg.solve | 排序 | 后端合计 |", "|---|---:|---:|---:|---:|---:|---:|"])
        for arm in ARMS:
            timing = summary["corpora"][corpus]["timing_mean_seconds"][arm]
            lines.append(f"| {arm} | {timing['graph'] * 1000:.3f} | {timing['state_components'] * 1000:.3f} | {timing['system_setup'] * 1000:.3f} | {timing['solve'] * 1000:.3f} | {timing['ranking'] * 1000:.3f} | {timing['backend_total'] * 1000:.3f} |")
        lines.append("状态分量按每个消融臂实际需要的公式分别计时；图构建是批次共享阶段，但只归属使用图的臂，`without_graph` 不归属构图耗时。系统矩阵组装和 `np.linalg.solve` 分开计时。")
        lines.append("")
    lines.extend(["## 核验", "",
                  f"完成标记：{summary['scope']}，排名数 {summary['ranking_count']}；API 调用 {summary['llm_usage']['api_attempts']}（逻辑请求 {summary['llm_usage']['logical_requests']}），缓存命中 {summary['llm_usage']['cache_hits']}；编码器加载 {summary['encoder_loads']}，编码组前向推理计数 {summary['encoder_inferences']}。",
                  f"完整方法在两库所有场景中的线性方程最大残差 {summary['max_exact_equation_residual']:.3g}。"
                  f"主包复算完整方法评分的平均耗时为扩增库 {recompute_mean['augmented'] * 1000:.3f}ms/场景、"
                  f"纯原生库 {recompute_mean['native'] * 1000:.3f}ms/场景。", "",
                  "加载输入时核验金标与场景的一致性。探针生成、构图、评分和排序均独立于金标。两库排名计算完成后，使用金标评估。"
                  "报告的 R@k 为 Micro Recall，NDCG@10 按项目实现逐查询平均。", "",
                  "输入、提示词、编码器、场景检查点与输出文件哈希见同目录 `protocol.json`、`run_config.json`、`completion.json`。"])
    return "\n".join(lines) + "\n"


def run(output, report_path, args, settings, environment_check):
    from scripts.run_stale_v2_dev_30scene_error_taxonomy import DEV_SELECTION_SHA256

    started_wall = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    input_started = time.perf_counter()
    (selected, queries_by_scene, memories_by_scene, golds_by_query, base_memories_by_scene,
     base_golds_by_query, source_protocol, source_hashes, scene_checkpoints, base_hashes,
     package, prompt_lock) = load_locked_dev30()
    queries = [queries_by_scene[scene_id][0] for scene_id in selected]
    golds = [golds_by_query[query["query_id"]][0] for query in queries]
    augmented_memories = [Memory.from_dict(row) for scene_id in selected for row in memories_by_scene[scene_id]]
    base_gold = [base_golds_by_query[query["query_id"]][0] for query in queries]
    require(len(queries) == len(golds) == 30 and Counter(query["source_ref"]["type"] for query in queries)
            == {"T1": 15, "T2": 15}, "Selected inputs differ from locked Dev30")
    input_load_seconds = time.perf_counter() - input_started

    settings.require(llm=True)
    fresh_cache = output / "fresh_probe_cache.sqlite3"
    require(not fresh_cache.exists(), "Fresh probe cache already exists")
    client = APIClient(replace(settings, cache_path=fresh_cache))
    current_code_hashes = current_package_sha256()
    current_model_lock_hash = current_code_hashes["memory_retrieval/model_lock.json"]
    current_runner_hash = sha256_file(Path(__file__))
    transport = transport_record(settings, args.probe_workers)
    run_config = {"status": "running", "started_at_utc": started_utc,
                  "scope": "locked_dev30_only", "dataset": str(SOURCE),
                  "llm": settings.llm_identity(), "embedding": "frozen BGE from local MODEL_ROOT",
                  "environment_source_check": environment_check,
                  "probe_cache": str(fresh_cache), "cache_reuse_allowed": False,
                  "methods": ARMS, "parameters": {"beta": STATE_CONTRAST_BETA,
                      "lambda": STATE_CONTRAST_LAMBDA, "graph_k": STATE_CONTRAST_K,
                      "edge_sigma": STATE_CONTRAST_EDGE_SIGMA},
                  "source_protocol_sha256": source_hashes["protocol.json"],
                  "source_main_completion_sha256": source_hashes["main/completion.json"],
                  "prompt_lock": prompt_lock,
                  "current_memory_retrieval_sha256": current_code_hashes,
                  "current_model_lock_sha256": current_model_lock_hash,
                  "current_runner_sha256": current_runner_hash,
                  "transport": transport,
                  "historical_package_source": package.source,
                  "dev_selection_sha256": DEV_SELECTION_SHA256}
    write_json(output / "run_config.json", run_config)
    try:
        load_started = time.perf_counter()
        encoder = FrozenEncoder("bge", args.model_root)
        bge_load_verify_seconds = time.perf_counter() - load_started
        text_groups = {"memories": [memory.content.strip() for memory in augmented_memories],
                       "queries": [query["content"].strip() for query in queries]}
        encoded, bge_identity, bge_encode_seconds = encoder.encode_groups(text_groups)

        llm_started = time.perf_counter()
        probe_records, probe_audit = extract_anchored_probes(client, queries, args.probe_workers)
        llm_generation_wall = time.perf_counter() - llm_started
        require(len(probe_records) == 30 and all(len(record["violation_probes"]) == 4 for record in probe_records),
                "Expected four probes for every locked Dev query")
        probe_texts = [text for record in probe_records for text in record["violation_probes"]]
        probe_encoded, _, probe_encode_seconds = encoder.encode_groups({"anchored_violation_probes": probe_texts})
        bge_encode_seconds.update(probe_encode_seconds)
        probe_vectors = np.split(probe_encoded["anchored_violation_probes"], len(queries))
        probe_audit.update(audit_anchored_probes(queries, probe_records, encoded["queries"], probe_vectors))
        probe_audit["token_audit"] = bge_identity["token_audit"]["anchored_violation_probes"]

        memory_index = {memory.memory_id: position for position, memory in enumerate(augmented_memories)}
        augmented_vectors = encoded["memories"]
        query_vectors = encoded["queries"]
        native_positions_by_scene = {}
        offset_by_scene = {}
        cursor = 0
        for scene_id in selected:
            augmented_docs = [Memory.from_dict(row) for row in memories_by_scene[scene_id]]
            native_docs = [Memory.from_dict(row) for row in base_memories_by_scene[scene_id]]
            global_positions = [memory_index[memory.memory_id] for memory in native_docs]
            non_synthetic_ids = {memory.memory_id for memory in augmented_docs
                                 if memory.source_ref["record_type"] != "synthetic"}
            require({memory.memory_id for memory in native_docs} == non_synthetic_ids
                    and all(augmented_memories[position] == memory
                            for position, memory in zip(global_positions, native_docs, strict=True)),
                    f"Base bank differs from Dev augmented bank: {scene_id}")
            native_positions_by_scene[scene_id] = [position - cursor for position in global_positions]
            offset_by_scene[scene_id] = cursor
            cursor += len(augmented_docs)

        rankings = {corpus: {arm: [] for arm in ARMS} for corpus in CORPORA}
        audits, residuals = [], []
        graph_wall = {corpus: [] for corpus in CORPORA}
        state_wall = {corpus: {arm: [] for arm in ARMS} for corpus in CORPORA}
        core_recompute_wall = {corpus: [] for corpus in CORPORA}
        system_setup_wall = {corpus: {arm: [] for arm in ARMS} for corpus in CORPORA}
        solve_wall = {corpus: {arm: [] for arm in ARMS} for corpus in CORPORA}
        ranking_wall = {corpus: {arm: [] for arm in ARMS} for corpus in CORPORA}

        query_position = {query["query_id"]: index for index, query in enumerate(queries)}
        for scene_id, (locked_query, native_id) in selected.items():
            query, = queries_by_scene[scene_id]
            gold, = golds_by_query[query["query_id"]]
            native_gold, = base_golds_by_query[query["query_id"]]
            require(query == locked_query and query["query_id"] == gold["query_id"]
                    and native_gold["conflict_old_memory_ids"] == [native_id],
                    f"Locked query/gold changed: {scene_id}")
            query_vector = query_vectors[query_position[query["query_id"]]]
            probes = probe_vectors[query_position[query["query_id"]]]
            scene_docs = [Memory.from_dict(row) for row in memories_by_scene[scene_id]]
            bank_start = offset_by_scene[scene_id]
            bank_end = bank_start + len(scene_docs)
            bank = augmented_vectors[bank_start:bank_end]
            native_docs = [Memory.from_dict(row) for row in base_memories_by_scene[scene_id]]
            native_bank = bank[native_positions_by_scene[scene_id]]

            for corpus, docs, current_bank in (("augmented", scene_docs, bank), ("native", native_docs, native_bank)):
                graph_started = time.perf_counter()
                weights = build_state_contrast_graph(current_bank, docs)
                graph_seconds = time.perf_counter() - graph_started
                graph_wall[corpus].append(graph_seconds)
                scores, arm_audit = score_ablation_arms(query_vector, probes, current_bank, weights, docs)
                core_recompute_seconds = arm_audit["core_recompute_seconds"]
                core_recompute_wall[corpus].append(core_recompute_seconds)
                scene_residuals = {"scenario_id": scene_id, "corpus": corpus,
                                   **arm_audit["equation_residual_inf"]}
                for arm in ARMS:
                    state_wall[corpus][arm].append(arm_audit["state_components_seconds"][arm])
                    system_setup_wall[corpus][arm].append(arm_audit["system_setup_seconds"][arm])
                    solve_wall[corpus][arm].append(arm_audit["solve_seconds"][arm])
                    rank_started = time.perf_counter()
                    row = ranked_row(query, docs, arm, scores[arm])
                    ranking_wall[corpus][arm].append(time.perf_counter() - rank_started)
                    rankings[corpus][arm].append(row)
                residuals.append(scene_residuals)
                audits.append({"scenario_id": scene_id, "query_id": query["query_id"],
                               "corpus": corpus, "library_size": len(docs),
                               "graph_seconds": graph_seconds,
                               "state_components_seconds": arm_audit["state_components_seconds"],
                               "system_setup_seconds": arm_audit["system_setup_seconds"],
                               "solve_seconds": arm_audit["solve_seconds"],
                               "equation_residual_inf": arm_audit["equation_residual_inf"],
                               "core_recompute_seconds": core_recompute_seconds,
                               "full_reference_max_abs_error": arm_audit["full_reference_max_abs_error"],
                               "full_reference_rank_order_identical": arm_audit["full_reference_rank_order_identical"],
                               "ranking_seconds": {arm: ranking_wall[corpus][arm][-1] for arm in ARMS},
                               "graph_edges": int(np.count_nonzero(np.triu(weights, 1)))})

        corpora = {}
        for corpus in CORPORA:
            corpus_queries = queries
            corpus_gold = golds if corpus == "augmented" else base_gold
            metrics = evaluate_groups(corpus_queries, corpus_gold, rankings[corpus])
            timing = {}
            for arm in ARMS:
                graph_mean = float(np.mean(graph_wall[corpus]))
                state_mean = float(np.mean(state_wall[corpus][arm]))
                system_setup_mean = float(np.mean(system_setup_wall[corpus][arm]))
                solve_mean = float(np.mean(solve_wall[corpus][arm]))
                ranking_mean = float(np.mean(ranking_wall[corpus][arm]))
                timing[arm] = method_timing_attribution(
                    arm, graph_mean, state_mean, system_setup_mean,
                    solve_mean, ranking_mean)
            corpora[corpus] = {"metrics": metrics, "timing_mean_seconds": timing}
            for arm in ARMS:
                write_jsonl(output / corpus / "arms" / f"{arm}.jsonl", rankings[corpus][arm])

        usage = usage_summary(client.events)
        require(usage["cache_hits"] == 0, "Fresh run unexpectedly reused an API cache entry")
        run_wall = time.perf_counter() - started_wall
        encoder_forward_batches = sum(math.ceil(len(texts) / BATCH_SIZE)
                                      for texts in (*text_groups.values(), probe_texts))
        config_identity = {"llm": settings.llm_identity(), "embedding": bge_identity,
                           "probe_prompt_sha256": ANCHORED_PROMPT_SHA256,
                           "logical_requests": len(queries), "probe_workers": args.probe_workers,
                           "response_cache": str(fresh_cache), "response_cache_reuse": False}
        protocol_record = {"scope": "locked_dev30_only", "scenario_ids": list(selected),
                           "scenario_types": {"T1": 15, "T2": 15}, "methods": ARMS,
                           "ablation_definitions": {
                               FULL: "locked state-contrast method",
                               NO_PROBES: "replace old-state probes with new-query similarity; contrast penalty set to zero",
                               NO_CONTRAST: "retain probe initial score and graph; set state-contrast penalty to zero",
                               NO_GRAPH: "retain probe initial score and state-contrast penalty; set graph weights to zero"},
                           "parameters": {"beta": STATE_CONTRAST_BETA, "lambda": STATE_CONTRAST_LAMBDA,
                                          "graph_k": STATE_CONTRAST_K, "edge_sigma": STATE_CONTRAST_EDGE_SIGMA},
                           "source": SOURCE.name, "source_protocol_sha256": source_hashes["protocol.json"],
                           "source_main_completion_sha256": source_hashes["main/completion.json"],
                           "source_input_sha256": source_protocol["input_sha256"],
                           "base_input_sha256": base_hashes,
                           "scene_checkpoint_sha256": scene_checkpoints,
                           "dev_selection_sha256": DEV_SELECTION_SHA256,
                           "source_package_sha256": source_protocol["package_sha256"],
                           "historical_package_source": package.source,
                           "historical_package_root": str(package.package_root),
                           "prompt_sha256": ANCHORED_PROMPT_SHA256,
                           "prompt_lock": prompt_lock,
                           "current_memory_retrieval_sha256": current_code_hashes,
                           "current_model_lock_sha256": current_model_lock_hash,
                           "current_runner_sha256": current_runner_hash,
                           "transport": transport,
                           "environment_source_check": environment_check,
                           "bge_identity": bge_identity, "runtime": config_identity,
                           "api_cache_hits": usage["cache_hits"], "encoder_reuse": False,
                           "no_parameter_search": True}
        summary = {"scope": "locked_dev30_only", "scenario_count": len(queries),
                   "scenario_types": {"T1": 15, "T2": 15}, "ranking_count": len(queries) * len(CORPORA) * len(ARMS),
                   "corpora": corpora, "timing_seconds": {"input_validation": input_load_seconds,
                       "bge_load_verify": bge_load_verify_seconds, "bge_encode": bge_encode_seconds,
                       "llm_generation_wall": probe_audit["generation"]["wall_seconds"], "run_wall": run_wall,
                       "core_recompute_mean_seconds": {corpus: float(np.mean(values))
                                                       for corpus, values in core_recompute_wall.items()}},
                   "llm_usage": {**usage, "logical_requests": len(queries)},
                   "encoder_loads": 1, "encoder_inferences": encoder_forward_batches,
                   "encoded_texts": sum(map(len, text_groups.values())) + len(probe_texts),
                   "max_exact_equation_residual": max(value[FULL] for value in residuals),
                   "stage_audit": audits, "scene_residuals": residuals,
                   "source_protocol_sha256": source_hashes["protocol.json"],
                   "source_main_completion_sha256": source_hashes["main/completion.json"]}
        write_json(output / "anchored_probes.json", probe_records)
        write_json(output / "anchored_probe_audit.json", probe_audit)
        write_json(output / "llm_usage.json", {"usage": usage, "logical_requests": len(queries),
                                                  "events": client.events})
        np.save(output / "vectors_memories_bge.npy", np.asarray(encoded["memories"], dtype=np.float32), allow_pickle=False)
        np.save(output / "vectors_queries_bge.npy", np.asarray(encoded["queries"], dtype=np.float32), allow_pickle=False)
        np.save(output / "vectors_probes_bge.npy", np.asarray(probe_encoded["anchored_violation_probes"], dtype=np.float32), allow_pickle=False)
        write_json(output / "protocol.json", protocol_record)
        write_json(output / "summary.json", summary)
        report = build_report(summary)
        (output / "report.zh.md").write_text(report, encoding="utf-8")
        require_new_output(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        manifest_paths = {output / "run_config.json", output / "completion.json"}
        artifact_hashes = {path.relative_to(output).as_posix(): sha256_file(path)
                           for path in sorted(output.rglob("*")) if path.is_file() and path not in manifest_paths}
        run_config.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                          source_hashes={"protocol": source_hashes["protocol.json"],
                                         "main_completion": source_hashes["main/completion.json"]},
                          artifacts_sha256=artifact_hashes)
        write_json(output / "run_config.json", run_config)
        completion_hashes = {**artifact_hashes, "run_config.json": sha256_file(output / "run_config.json")}
        write_json(output / "completion.json", {"status": "complete", "scope": summary["scope"],
                   "scenario_count": len(queries), "ranking_count": summary["ranking_count"],
                   "api_calls": usage["api_attempts"], "encoder_loads": summary["encoder_loads"],
                   "encoder_inferences": summary["encoder_inferences"], "sha256": completion_hashes})
        return output
    except Exception as error:
        run_config.update(status="failed", failed_at_utc=datetime.now(timezone.utc).isoformat(),
                          error_type=type(error).__name__, error_message=str(error),
                          generation_events=client.events)
        write_json(output / "run_config.json", run_config)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--env", type=Path, help="Optional explicit .env path; defaults to the project .env plus runtime environment")
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--probe-workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.probe_workers < 1:
        parser.error("--probe-workers must be positive")
    env_path = args.env.resolve() if args.env else ROOT / ".env"
    environment_check = require_env_matches_file(env_path)
    settings = Settings.from_env(env_path)
    settings.require(llm=True)
    output, report = validate_new_paths(args.output, args.report,
                                        (ROOT / "memory_retrieval", ROOT / "data", SOURCE))
    output.mkdir(parents=True, exist_ok=False)
    print(f"Fresh STALE V2 Dev30 run output: {run(output, report, args, settings, environment_check)}", flush=True)


if __name__ == "__main__":
    main()

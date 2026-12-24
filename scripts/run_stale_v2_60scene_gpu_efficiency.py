"""STALE V2 locked 60-scene end-to-end efficiency benchmark on a single GPU (cuda:0).

Strictly reads raw text inputs only (no historical vectors, graphs, rankings, or LLM caches).
Compares 7 methods matching the main table:
  bm25, dense, hybrid, sparsecl_arguana, sparsecl_msmarco, sparsecl_hotpotqa, nli_absorbing_graph.
Measures timing only (no accuracy metrics).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import time
from urllib.request import ProxyHandler, build_opener, install_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_key] = "4"
    for _key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[_key] = "1"

import faiss
import numpy as np
import torch

from memory_retrieval.api import APIClient, usage_summary
from memory_retrieval.baselines import BM25, rank, reciprocal_rank_fusion
from memory_retrieval.bipolar_graph import (
    ANCHORED_PROMPT_SHA256,
    NLI_ABSORBING_BETA,
    NLI_ABSORBING_D_TAIL,
    NLI_ABSORBING_GRAPH_METHOD,
    NLI_ABSORBING_LAMBDA,
    NLI_ABSORBING_TOP_M,
    STATE_CONTRAST_EDGE_SIGMA,
    STATE_CONTRAST_K,
    build_state_contrast_graph,
    compute_nli_absorbing_graph_scores,
)
from memory_retrieval.config import Settings
from memory_retrieval.data import fingerprint, sha256_file
from memory_retrieval.encoders import FrozenEncoder, MODEL_LOCK, MODEL_ROOT, verify_assets
from memory_retrieval.nli import DEFAULT_NLI_MODEL, LocalNLIScorer
from memory_retrieval.sparsecl import INITIAL_RETRIEVAL_DEPTH, fused_order, score_candidates
from scripts import run_stale_v2_efficiency as legacy
from scripts import run_stale_v2_suite as suite

SOURCE = ROOT / "runs/experiments/stale-v2-60scene-bipolar-seed20261122"
OUTPUT = ROOT / "runs/experiments/stale-v2-60scene-gpu-efficiency-20261223"
REPORT = ROOT / "reports/stale_v2_60scene_gpu_efficiency.md"
DEVICE = "cuda:0"
NLI_BACKEND = "pytorch_cuda_fp32"
NLI_BATCH_SIZE = 32

METHODS = (
    "bm25",
    "dense",
    "hybrid",
    "sparsecl_arguana",
    "sparsecl_msmarco",
    "sparsecl_hotpotqa",
    NLI_ABSORBING_GRAPH_METHOD,
)

BUILD_STEPS = (
    "bank_encode_seconds",
    "sparse_bank_encode_seconds",
    "lexical_index_seconds",
    "index_build_seconds",
    "graph_build_seconds",
)
ONLINE_NO_LLM_STEPS = (
    "query_encode_seconds",
    "sparse_query_encode_seconds",
    "generated_encode_seconds",
    "coarse_search_seconds",
    "nli_seconds",
    "score_seconds",
    "sort_seconds",
)
LLM_STEPS = ("llm_seconds",)
ONLINE_STEPS = (*ONLINE_NO_LLM_STEPS, *LLM_STEPS)
STEPS = (*BUILD_STEPS, *ONLINE_STEPS)

METHOD_LABELS = {
    "bm25": "BM25",
    "dense": "BGE Dense",
    "hybrid": "Hybrid (BM25 + Dense RRF)",
    "sparsecl_arguana": "SparseCL (ArguAna)",
    "sparsecl_msmarco": "SparseCL (MS MARCO)",
    "sparsecl_hotpotqa": "SparseCL (HotpotQA)",
    NLI_ABSORBING_GRAPH_METHOD: "**nli_absorbing_graph**",
}

read, write, require = legacy.read, legacy.atomic_json, legacy.require


def cuda_sync(device: str):
    torch.cuda.synchronize(torch.device(device))


def encode_gpu(encoder: FrozenEncoder, texts: list[str], device: str) -> np.ndarray:
    cuda_sync(device)
    vectors, _, _ = encoder.encode_groups({"texts": texts})
    cuda_sync(device)
    values = vectors["texts"]
    require(
        values.dtype == np.float32
        and values.ndim == 2
        and len(values) == len(texts)
        and np.isfinite(values).all()
        and np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-6, rtol=0),
        "Encoder did not return finite FP32 unit vectors",
    )
    return values


def make_llm_body(query: dict, settings: Settings) -> dict:
    body = suite.llm_request(query, suite.ANCHOR, settings.llm_model)
    if settings.llm_reasoning_effort:
        body["reasoning_effort"] = settings.llm_reasoning_effort
    else:
        body.pop("reasoning_effort", None)
    if settings.llm_temperature is not None:
        body["temperature"] = settings.llm_temperature
    else:
        body.pop("temperature", None)
    if settings.llm_json_mode:
        body["response_format"] = {"type": "json_object"}
    else:
        body.pop("response_format", None)
    return body


def generate_probes_fresh(query: dict, settings: Settings, directory: Path):
    """Send one brand-new serial LLM request per scene with an isolated SQLite cache."""
    path = directory / "request.json"
    cache_path = directory / "response_cache.sqlite3"
    require(not path.exists() and not cache_path.exists(), f"Refusing to reuse existing request artifact: {directory}")
    body = make_llm_body(query, settings)
    identity = settings.llm_identity()
    signature = {"url": identity["url"], "body": body}
    client = APIClient(replace(settings, cache_path=cache_path))
    record = {
        "query_id": query["query_id"],
        "scenario_id": query["scenario_id"],
        "request": signature,
        "request_fingerprint": fingerprint(signature),
        "response": None,
        "error": None,
        "events": [],
        "seconds": 0.0,
    }
    started = time.perf_counter()
    try:
        response = client._post(signature["url"], settings.llm_api_key, body, "anchored_four_dimension")
        record["response"] = response
        require(all(event["cached"] is False for event in client.events), "Unexpected LLM cache hit")
        texts = suite.decode_texts(response, suite.ANCHOR, settings.llm_model)
        record["processed"] = {"texts": texts}
    except BaseException as exc:
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        record["seconds"] = time.perf_counter() - started
        record["events"] = list(client.events)
        write(path, record)
    return texts, record["seconds"], record["events"]


def method_models(method: str) -> tuple[str, ...]:
    if method == "bm25":
        return ()
    if method.startswith("sparsecl_"):
        return ("bge", method.removeprefix("sparsecl_"))
    return ("bge",)


def stats_ms(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64) * 1000.0
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "sum_s": float(np.sum(values)),
    }


def load_method_models(method: str):
    encoders = {}
    nli_scorer = None
    identities = {}
    t0 = time.perf_counter()
    for name in method_models(method):
        enc = FrozenEncoder(name, MODEL_ROOT, device=DEVICE)
        encoders[name] = enc
        identities[name] = dict(enc.identity)
        identities[name].pop("token_audit", None)
    if method == NLI_ABSORBING_GRAPH_METHOD:
        nli_scorer = LocalNLIScorer(backend=NLI_BACKEND, device=DEVICE, batch_size=NLI_BATCH_SIZE)
        nli_scorer.load()
        identities["nli"] = nli_scorer.identity()
        require(identities["nli"]["actual_backend"] == NLI_BACKEND, f"Unexpected NLI backend: {identities['nli']}")
        require(identities["nli"]["contradiction_index"] == 2, f"Unexpected contradiction_index: {identities['nli']}")
    if encoders or nli_scorer is not None:
        cuda_sync(DEVICE)
    load_seconds = time.perf_counter() - t0

    # One untimed dummy warmup per method after load so CUDA init does not bias scene #1.
    for enc in encoders.values():
        _ = encode_gpu(enc, ["warmup query text"], DEVICE)
    if nli_scorer is not None:
        _ = nli_scorer.score([("warmup premise sentence", "warmup hypothesis sentence")] * 4)
        cuda_sync(DEVICE)
    return encoders, nli_scorer, identities, load_seconds


def run_sample(method: str, scene, encoders: dict, nli_scorer, settings: Settings, directory: Path):
    docs, query = scene.memories, scene.queries[0]
    contents = [doc.content.strip() for doc in docs]
    query_text = query["content"].strip()
    times = dict.fromkeys(STEPS, 0.0)
    llm_events = []

    lexical = bank = sparse_bank = index = weights = None
    if method in ("bm25", "hybrid"):
        t0 = time.perf_counter()
        lexical = BM25(contents)
        times["lexical_index_seconds"] += time.perf_counter() - t0

    if method != "bm25":
        t0 = time.perf_counter()
        bank = encode_gpu(encoders["bge"], contents, DEVICE)
        times["bank_encode_seconds"] += time.perf_counter() - t0

    is_sparsecl = method.startswith("sparsecl_")
    if is_sparsecl:
        sname = method.removeprefix("sparsecl_")
        t0 = time.perf_counter()
        sparse_bank = encode_gpu(encoders[sname], contents, DEVICE)
        times["sparse_bank_encode_seconds"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        index = legacy.build_coarse_index(bank)
        times["index_build_seconds"] += time.perf_counter() - t0

    if method == NLI_ABSORBING_GRAPH_METHOD:
        t0 = time.perf_counter()
        weights = build_state_contrast_graph(bank, docs)
        times["graph_build_seconds"] += time.perf_counter() - t0

        probe_texts, llm_sec, llm_events = generate_probes_fresh(query, settings, directory)
        times["llm_seconds"] += llm_sec

        t0 = time.perf_counter()
        probes = encode_gpu(encoders["bge"], probe_texts, DEVICE)
        times["generated_encode_seconds"] += time.perf_counter() - t0

        def timed_nli(pairs):
            cuda_sync(DEVICE)
            tn0 = time.perf_counter()
            probs = nli_scorer(pairs)
            cuda_sync(DEVICE)
            times["nli_seconds"] += time.perf_counter() - tn0
            return probs

        t0 = time.perf_counter()
        scores = compute_nli_absorbing_graph_scores(
            query_text,
            probes,
            bank,
            docs,
            weights,
            timed_nli,
            top_m=NLI_ABSORBING_TOP_M,
            d_tail=NLI_ABSORBING_D_TAIL,
            beta=NLI_ABSORBING_BETA,
            lam=NLI_ABSORBING_LAMBDA,
        )
        total_score_block = time.perf_counter() - t0
        times["score_seconds"] += max(0.0, total_score_block - times["nli_seconds"])

        t0 = time.perf_counter()
        top10 = [{"memory_id": docs[i].memory_id, "score": float(scores[i])} for i in rank(scores, docs)[:10]]
        times["sort_seconds"] += time.perf_counter() - t0
    else:
        if method != "bm25":
            t0 = time.perf_counter()
            q = encode_gpu(encoders["bge"], [query_text], DEVICE)[0]
            times["query_encode_seconds"] += time.perf_counter() - t0
            if is_sparsecl:
                sname = method.removeprefix("sparsecl_")
                t0 = time.perf_counter()
                sq = encode_gpu(encoders[sname], [query_text], DEVICE)[0]
                times["sparse_query_encode_seconds"] += time.perf_counter() - t0

        if is_sparsecl:
            sname = method.removeprefix("sparsecl_")
            t0 = time.perf_counter()
            ids = legacy.coarse_search(index, q, len(docs))
            times["coarse_search_seconds"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            cosine, hoyer = score_candidates(q, bank[ids], sq, sparse_bank[ids])
            times["score_seconds"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            order, scores = fused_order(cosine, hoyer, MODEL_LOCK[sname]["alpha"])
            top10 = [{"memory_id": docs[ids[i]].memory_id, "score": float(scores[i])} for i in order[:10]]
            times["sort_seconds"] += time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            if method == "bm25":
                scores = lexical.score(query_text)
            elif method == "dense":
                scores = bank @ q
            elif method == "hybrid":
                scores = reciprocal_rank_fusion(lexical.score(query_text), bank @ q, docs)
            else:
                raise ValueError(f"Unsupported method: {method}")
            times["score_seconds"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            top10 = [{"memory_id": docs[i].memory_id, "score": float(scores[i])} for i in rank(scores, docs)[:10]]
            times["sort_seconds"] += time.perf_counter() - t0

    require(
        len(top10) == min(10, len(docs))
        and len({r["memory_id"] for r in top10}) == len(top10)
        and all(math.isfinite(r["score"]) for r in top10),
        f"Invalid Top-10 output for {method}/{query['query_id']}",
    )
    build_s = sum(times[k] for k in BUILD_STEPS)
    online_no_llm_s = sum(times[k] for k in ONLINE_NO_LLM_STEPS)
    llm_s = times["llm_seconds"]
    online_s = online_no_llm_s + llm_s
    row = {
        "method": method,
        "scenario_id": query["scenario_id"],
        "query_id": query["query_id"],
        "type": query["source_ref"]["type"],
        "memories": len(docs),
        "steps": times,
        "build_seconds": build_s,
        "online_no_llm_seconds": online_no_llm_s,
        "llm_seconds": llm_s,
        "online_total_seconds": online_s,
        "total_seconds": build_s + online_s,
        "top10_ids": [r["memory_id"] for r in top10],
    }
    write(directory / "timing.json", row)
    return row, llm_events


def build_report(summary: dict) -> str:
    proto = summary["protocol"]
    llm = proto["llm"]
    lu = summary["llm_usage"]
    lines = [
        "# STALE V2 锁定 60 场景：同 GPU 端到端效率对比报告",
        "",
        f"- 硬件与环境：`{proto['gpu_name']}`（`{proto['device']}`，单卡串行逐方法、逐场景），`torch {proto['torch_version']}`（CUDA `{proto['cuda_version']}`），`faiss {proto['faiss_version']}`，`OMP_NUM_THREADS=4`。编码器统一 FP32 `FrozenEncoder(..., device='cuda:0')`，NLI 为 `LocalNLIScorer(backend='{NLI_BACKEND}', batch_size={NLI_BATCH_SIZE})`。",
        f"- 数据范围：`stale-v2-60scene-bipolar-seed20261122` 锁定 60 场景（30 T1 + 30 T2，16,188 条旧记忆，平均 `{16188/60:.1f}` 条/场景）。**仅读取原始文本，未复用任何历史向量、图、排名或 LLM 缓存；仅报告耗时，不计算效果指标。**",
        f"- 主方法配置：`nli_absorbing_graph` 直接调用正式 `build_state_contrast_graph` 与 `compute_nli_absorbing_graph_scores`（`M={NLI_ABSORBING_TOP_M}, d_tail={NLI_ABSORBING_D_TAIL}, β={NLI_ABSORBING_BETA}, λ={NLI_ABSORBING_LAMBDA}, k={STATE_CONTRAST_K}, σ={STATE_CONTRAST_EDGE_SIGMA}`）。",
        f"- LLM 实测口径：`LLM_MODEL={llm['model']}`、`LLM_REASONING_EFFORT={llm['reasoning_effort']}`、`LLM_TEMPERATURE={llm['temperature']}`、`LLM_JSON_MODE={llm['json_mode']}`；端点 `{llm['url']}`（无密钥记录）；逻辑请求 **{lu['logical_requests']}** 次，物理尝试 **{lu['api_attempts']}** 次，缓存命中 **{lu['cache_hits']}** 次，无效输出 **{lu['invalid_outputs']}** 次。",
        "- 预热与同步：每个方法加载模型后执行 1 次不计时的 dummy warmup（排除首次 CUDA kernel 初始化偏差）；所有 GPU 阶段前后均调用 `torch.cuda.synchronize()`。",
        "",
        "## 表 1：每场景核心耗时汇总（mean / p50 / p95，ms）",
        "",
        "| 方法 | 模型加载 (s，单列) | 离线建库合计 | 在线不含 LLM | 在线 LLM 生成 | 在线端到端合计 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        ms = summary["methods"][m]
        b = ms["build"]
        on = ms["online_no_llm"]
        lm = ms["llm"]
        tot = ms["online_total"]
        llm_cell = f"{lm['mean_ms']:.2f} / {lm['p50_ms']:.2f} / {lm['p95_ms']:.2f}" if m == NLI_ABSORBING_GRAPH_METHOD else "—"
        lines.append(
            f"| {METHOD_LABELS[m]} | {ms['model_load_seconds']:.3f} | "
            f"{b['mean_ms']:.2f} / {b['p50_ms']:.2f} / {b['p95_ms']:.2f} | "
            f"{on['mean_ms']:.2f} / {on['p50_ms']:.2f} / {on['p95_ms']:.2f} | "
            f"{llm_cell} | "
            f"{tot['mean_ms']:.2f} / {tot['p50_ms']:.2f} / {tot['p95_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## 表 2：分阶段均值耗时拆解（ms / 场景）",
        "",
        "| 方法 | BGE 建库 | SparseCL 建库 | 词法索引 | HNSW 索引 | 有向图构建 | 查询/探针编码 | 粗召回 | Top-30 NLI | 打分/图求解 | 排序 | LLM 生成 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in METHODS:
        st = summary["methods"][m]["steps"]
        q_enc = st["query_encode_seconds"]["mean_ms"] + st["sparse_query_encode_seconds"]["mean_ms"] + st["generated_encode_seconds"]["mean_ms"]
        lines.append(
            f"| {METHOD_LABELS[m]} | "
            f"{st['bank_encode_seconds']['mean_ms']:.2f} | "
            f"{st['sparse_bank_encode_seconds']['mean_ms']:.2f} | "
            f"{st['lexical_index_seconds']['mean_ms']:.2f} | "
            f"{st['index_build_seconds']['mean_ms']:.2f} | "
            f"{st['graph_build_seconds']['mean_ms']:.2f} | "
            f"{q_enc:.2f} | "
            f"{st['coarse_search_seconds']['mean_ms']:.2f} | "
            f"{st['nli_seconds']['mean_ms']:.2f} | "
            f"{st['score_seconds']['mean_ms']:.2f} | "
            f"{st['sort_seconds']['mean_ms']:.2f} | "
            f"{st['llm_seconds']['mean_ms']:.2f} |"
        )

    nli_m = summary["methods"][NLI_ABSORBING_GRAPH_METHOD]
    lines.extend([
        "",
        "## 关键统计与口径说明",
        "",
        f"- `nli_absorbing_graph` 60 场景总墙钟（含各方法）：**{summary['elapsed_seconds']:.2f} s**；其中主方法 60 场景 LLM 请求累计 **{nli_m['llm']['sum_s']:.2f} s**，token：`prompt={lu['known_prompt_tokens']}` / `completion={lu['known_completion_tokens']}` / `total={lu['known_total_tokens']}`。",
        f"- `nli_absorbing_graph` Top-30 NLI 单场景均值 **`{nli_m['steps']['nli_seconds']['mean_ms']:.2f} ms`**（p50 `{nli_m['steps']['nli_seconds']['p50_ms']:.2f}` / p95 `{nli_m['steps']['nli_seconds']['p95_ms']:.2f}` ms），占在线不含 LLM 耗时（`{nli_m['online_no_llm']['mean_ms']:.2f} ms`）的 **`{nli_m['steps']['nli_seconds']['mean_ms'] / max(nli_m['online_no_llm']['mean_ms'], 1e-9) * 100:.1f}%`**，占在线端到端总耗时（`{nli_m['online_total']['mean_ms']:.2f} ms`）的 **`{nli_m['steps']['nli_seconds']['mean_ms'] / max(nli_m['online_total']['mean_ms'], 1e-9) * 100:.1f}%`**。",
        "- `bm25`、`dense`、`hybrid` 及三组 `sparsecl_*` 不调用 LLM；`sparsecl_*` 粗召回沿用仓库 `IndexHNSWFlat(768, 64)`、`efSearch=1000`；`dense`、`hybrid` 在单场景约 270 条规模上做精确点积。",
        "- `nli_absorbing_graph` 的 `score_seconds` 包含初排与终排两次稠密图求解及 Top-30 筛选（不包含 `nli_seconds`）。",
        "- 仅包含 7 个主表口径方法，不含通用改写与旧两步法。",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()

    output: Path = args.output
    report_path: Path = args.report
    require(not (output / "completion.json").exists(), f"Output already completed: {output}")
    output.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Bypass any ambient HTTP proxy for direct internal LLM requests.
    install_opener(build_opener(ProxyHandler({})))

    t_start = time.perf_counter()
    scenes, provenance = legacy.load_inputs(SOURCE)
    settings = Settings.from_env(ROOT / ".env")
    settings.require(llm=True)
    llm_ident = settings.llm_identity()
    require(torch.cuda.is_available(), "CUDA is required for this benchmark")

    all_model_names = tuple(dict.fromkeys(n for m in METHODS for n in method_models(m)))
    assets = verify_assets(MODEL_ROOT, [(MODEL_LOCK[n]["directory"], MODEL_LOCK[n]) for n in all_model_names])
    protocol = {
        "source": provenance,
        "methods": list(METHODS),
        "device": DEVICE,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "faiss_version": faiss.__version__,
        "nli_model": DEFAULT_NLI_MODEL,
        "nli_backend": NLI_BACKEND,
        "nli_batch_size": NLI_BATCH_SIZE,
        "nli_graph_params": {
            "top_m": NLI_ABSORBING_TOP_M,
            "d_tail": NLI_ABSORBING_D_TAIL,
            "beta": NLI_ABSORBING_BETA,
            "lambda": NLI_ABSORBING_LAMBDA,
            "k": STATE_CONTRAST_K,
            "sigma_edge": STATE_CONTRAST_EDGE_SIGMA,
        },
        "llm": llm_ident,  # Never includes API key
        "prompt_sha256": ANCHORED_PROMPT_SHA256,
        "model_assets_sha256": assets,
        "script_sha256": sha256_file(Path(__file__)),
        "warmup": "1 untimed dummy forward per method after load, excluded from load and scene timings",
        "concurrency": {"methods": 1, "queries": 1},
    }
    write(output / "protocol.json", protocol)

    methods_summary = {}
    all_llm_events = []
    model_identities = {}

    for method in METHODS:
        print(f"=== Method: {method} ===", flush=True)
        mdir = output / method
        mdir.mkdir(parents=True, exist_ok=True)
        encoders, nli_scorer, idents, load_s = load_method_models(method)
        model_identities[method] = idents
        write(mdir / "model_loading.json", {"method": method, "seconds": load_s, "models": idents})

        rows = []
        for idx, scene in enumerate(scenes, 1):
            qid = scene.queries[0]["query_id"]
            sdir = mdir / qid
            sdir.mkdir(parents=True, exist_ok=True)
            row, events = run_sample(method, scene, encoders, nli_scorer, settings, sdir)
            rows.append(row)
            all_llm_events.extend(events)
            if idx % 20 == 0 or idx == len(scenes):
                print(f"  {method}: {idx}/{len(scenes)} done", flush=True)

        step_stats = {k: stats_ms([r["steps"][k] for r in rows]) for k in STEPS}
        methods_summary[method] = {
            "scenes": len(rows),
            "model_load_seconds": load_s,
            "build": stats_ms([r["build_seconds"] for r in rows]),
            "online_no_llm": stats_ms([r["online_no_llm_seconds"] for r in rows]),
            "llm": stats_ms([r["llm_seconds"] for r in rows]),
            "online_total": stats_ms([r["online_total_seconds"] for r in rows]),
            "total": stats_ms([r["total_seconds"] for r in rows]),
            "steps": step_stats,
        }
        # Free VRAM before next method
        del encoders, nli_scorer
        torch.cuda.empty_cache()

    lu = usage_summary(all_llm_events)
    lu["logical_requests"] = len(scenes)
    require(lu["cache_hits"] == 0, f"Expected 0 LLM cache hits, got {lu['cache_hits']}")
    require(lu["invalid_outputs"] == 0, f"Unexpected invalid LLM outputs: {lu['invalid_outputs']}")

    elapsed = time.perf_counter() - t_start
    summary = {
        "protocol": protocol,
        "model_identities": model_identities,
        "llm_usage": lu,
        "methods": methods_summary,
        "elapsed_seconds": elapsed,
    }
    write(output / "summary.json", summary)
    md = build_report(summary)
    report_path.write_text(md, encoding="utf-8")
    (output / "report.zh.md").write_text(md, encoding="utf-8")
    write(
        output / "completion.json",
        {
            "status": "complete",
            "methods": len(METHODS),
            "scenes_per_method": len(scenes),
            "llm_logical_requests": lu["logical_requests"],
            "llm_api_attempts": lu["api_attempts"],
            "llm_cache_hits": lu["cache_hits"],
            "elapsed_seconds": elapsed,
            "sha256": {
                "protocol.json": sha256_file(output / "protocol.json"),
                "summary.json": sha256_file(output / "summary.json"),
                "report.zh.md": sha256_file(output / "report.zh.md"),
            },
        },
    )
    print(f"Done in {elapsed:.2f}s. Report: {report_path}", flush=True)
    for m in METHODS:
        ms = methods_summary[m]
        print(
            f"{m:22s} | load={ms['model_load_seconds']:5.2f}s | build={ms['build']['mean_ms']:6.2f}ms | "
            f"online_no_llm={ms['online_no_llm']['mean_ms']:6.2f}ms | llm={ms['llm']['mean_ms']:7.2f}ms | "
            f"online_tot={ms['online_total']['mean_ms']:7.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()

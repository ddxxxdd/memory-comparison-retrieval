"""One-factor hyperparameter sensitivity sweep of nli_absorbing_graph on STALE V2 400 scenes (GPU FP32).

Zero LLM API calls, zero modifications to memory_retrieval/*.py or historical reports.
Freshly scores all unique (query_text, doc_text) pairs using LocalNLIScorer(backend='pytorch_cuda_fp32',
batch_size=32) and saves an independent cache inside this run's output directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_key] = "4"
    for _key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[_key] = "1"

import numpy as np
import pytrec_eval
import torch

from memory_retrieval import bipolar_graph as graph
from memory_retrieval.baselines import rank
from memory_retrieval.data import sha256_file, write_json
from memory_retrieval.experiment import ranked_row
from memory_retrieval.nli import DEFAULT_NLI_MODEL, LocalNLIScorer
from scripts import run_stale_v2_400scene_nli_absorbing_eval as base_eval
from scripts import run_stale_v2_400scene_state_contrast_eval as sc_full
from scripts import run_stale_v2_frozen_bank_centrality_eval as checks
from scripts.summarize_stale_v2_paper_evidence import aggregate, per_scene_metrics

cache, require = sc_full.cache, sc_full.require

OUTPUT = cache.EXPERIMENTS / "stale-v2-400scene-nli-sensitivity-20261223"
REPORT = ROOT / "reports/stale_v2_400scene_nli_sensitivity.md"
REF_400_SUMMARY = cache.EXPERIMENTS / "stale-v2-400scene-nli-absorbing-20261222/summary.json"
DEVICE = "cuda:0"
NLI_BACKEND = "pytorch_cuda_fp32"
NLI_BATCH_SIZE = 32

DEFAULT_M = 30
DEFAULT_BETA = 0.5
DEFAULT_LAM = 2.5
D_TAIL = 1.0

SWEEP_M = (10, 15, 20, 30, 50)
SWEEP_BETA = (0.0, 0.2, 0.5, 1.0, 2.0)
SWEEP_LAM = (0.0, 0.5, 1.0, 2.5, 5.0)


def cfg_key(m: int, beta: float, lam: float) -> str:
    return f"M{m}_b{beta:g}_l{lam:g}"


def all_configs() -> list[tuple[int, float, float]]:
    seen = set()
    items = []
    for m in SWEEP_M:
        c = (m, DEFAULT_BETA, DEFAULT_LAM)
        if c not in seen:
            seen.add(c)
            items.append(c)
    for b in SWEEP_BETA:
        c = (DEFAULT_M, b, DEFAULT_LAM)
        if c not in seen:
            seen.add(c)
            items.append(c)
    for l in SWEEP_LAM:
        c = (DEFAULT_M, DEFAULT_BETA, l)
        if c not in seen:
            seen.add(c)
            items.append(c)
    return items


def stats_ms(values_s: list[float]) -> dict[str, float]:
    arr = np.asarray(values_s, dtype=np.float64) * 1000.0
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def build_report(summary: dict) -> str:
    def_key = cfg_key(DEFAULT_M, DEFAULT_BETA, DEFAULT_LAM)
    def_aug = summary["configs"][def_key]["augmented"]["Overall"]
    def_nat = summary["configs"][def_key]["native"]["Overall"]
    ref_cmp = summary["default_vs_formal_400"]

    lines = [
        "# STALE V2 全量 400 场景：NLI 吸收图超参数敏感性分析报告",
        "",
        f"- 硬件与后端：`{summary['gpu_name']}`（`{DEVICE}`），NLI `{summary['nli']['model']}`（后端 `{summary['nli']['actual_backend']}`，`batch_size={NLI_BATCH_SIZE}`，`precision={summary['nli']['precision']}`，`contradiction_index={summary['nli']['contradiction_index']}`）。",
        f"- 数据与口径：STALE V2 全量 400 场景（扩增库 2,218 金标 / 107,708 记忆，纯原生库 400 金标 / 103,613 记忆），复用与正式 400 场景评测一致的冻结探针和旧库向量。**0 次 LLM API 调用**；本轮全部 **{summary['nli']['unique_pairs']}** 个唯一句对均在 GPU FP32 下 fresh 现算（不混用旧 CPU ONNX 缓存）。",
        f"- 默认点：`(M={DEFAULT_M}, β={DEFAULT_BETA}, λ={DEFAULT_LAM}, k=5, σ=2.0, d_tail={D_TAIL})`；`pytrec_eval` NDCG@10 最大绝对误差：`aug={summary['verification']['pytrec_max_err']['augmented']:.3e}`、`nat={summary['verification']['pytrec_max_err']['native']:.3e}`。",
        f"- 默认点与正式 400 场景报告（CPU ONNX FP32）复核：",
        f"  - 扩增库：`R@3={def_aug['recall3']*100:.2f}% / R@5={def_aug['recall5']*100:.2f}% / R@10={def_aug['recall10']*100:.2f}% / NDCG@10={def_aug['ndcg10']:.4f}`（Δ vs 正式：`dR3={ref_cmp['augmented']['dR3']*100:+.4f} pp, dR5={ref_cmp['augmented']['dR5']*100:+.4f} pp, dR10={ref_cmp['augmented']['dR10']*100:+.4f} pp, dNDCG={ref_cmp['augmented']['dNDCG']:+.6f}`）",
        f"  - 纯原生库：`R@3={def_nat['recall3']*100:.2f}% / R@5={def_nat['recall5']*100:.2f}% / R@10={def_nat['recall10']*100:.2f}% / NDCG@10={def_nat['ndcg10']:.4f}`（Δ vs 正式：`dR3={ref_cmp['native']['dR3']*100:+.4f} pp, dR5={ref_cmp['native']['dR5']*100:+.4f} pp, dR10={ref_cmp['native']['dR10']*100:+.4f} pp, dNDCG={ref_cmp['native']['dNDCG']:+.6f}`）",
        "",
        "---",
        "",
        "## 主表：扩增库 400 场景（2,218 金标）单因素敏感性",
        "",
    ]

    def append_sweep(title: str, param_name: str, values, make_cfg, corpus: str, ref_m: dict, include_latency: bool = False):
        lines.append(f"### {title}")
        lines.append("")
        if include_latency:
            lines.append(f"| {param_name} | R@3 | R@5 | R@10 | NDCG@10 | ΔR@10 | ΔNDCG@10 | NLI 耗时 mean / p50 / p95 (ms/场景) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            lines.append(f"| {param_name} | R@3 | R@5 | R@10 | NDCG@10 | ΔR@10 | ΔNDCG@10 |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for val in values:
            m, b, l = make_cfg(val)
            ck = cfg_key(m, b, l)
            cm = summary["configs"][ck][corpus]["Overall"]
            is_def = (m == DEFAULT_M and b == DEFAULT_BETA and l == DEFAULT_LAM)
            tag = f"**{val}（默认）**" if is_def else f"{val}"
            dr10 = (cm["recall10"] - ref_m["recall10"]) * 100.0
            dndcg = cm["ndcg10"] - ref_m["ndcg10"]
            if include_latency:
                lt = summary["m_nli_latency_aug400"][str(val)]
                lines.append(
                    f"| {tag} | {cm['recall3']*100:.2f}% | {cm['recall5']*100:.2f}% | {cm['recall10']*100:.2f}% | "
                    f"{cm['ndcg10']:.4f} | {dr10:+.2f} pp | {dndcg:+.4f} | "
                    f"{lt['mean_ms']:.2f} / {lt['p50_ms']:.2f} / {lt['p95_ms']:.2f} |"
                )
            else:
                lines.append(
                    f"| {tag} | {cm['recall3']*100:.2f}% | {cm['recall5']*100:.2f}% | {cm['recall10']*100:.2f}% | "
                    f"{cm['ndcg10']:.4f} | {dr10:+.2f} pp | {dndcg:+.4f} |"
                )
        lines.append("")

    append_sweep("1. 局部 NLI 截断窗口 `M`（固定 `β=0.5, λ=2.5`）", "M", SWEEP_M, lambda v: (v, DEFAULT_BETA, DEFAULT_LAM), "augmented", def_aug, include_latency=True)
    append_sweep("2. 吸收权重 `β`（固定 `M=30, λ=2.5`）", "β", SWEEP_BETA, lambda v: (DEFAULT_M, v, DEFAULT_LAM), "augmented", def_aug)
    append_sweep("3. 有向强关联图权重 `λ`（固定 `M=30, β=0.5`）", "λ", SWEEP_LAM, lambda v: (DEFAULT_M, DEFAULT_BETA, v), "augmented", def_aug)

    lines.extend([
        "---",
        "",
        "## 附表：纯原生库 400 场景（400 金标）单因素敏感性",
        "",
    ])
    append_sweep("1. 局部 NLI 截断窗口 `M`（固定 `β=0.5, λ=2.5`）", "M", SWEEP_M, lambda v: (v, DEFAULT_BETA, DEFAULT_LAM), "native", def_nat)
    append_sweep("2. 吸收权重 `β`（固定 `M=30, λ=2.5`）", "β", SWEEP_BETA, lambda v: (DEFAULT_M, v, DEFAULT_LAM), "native", def_nat)
    append_sweep("3. 有向强关联图权重 `λ`（固定 `M=30, β=0.5`）", "λ", SWEEP_LAM, lambda v: (DEFAULT_M, DEFAULT_BETA, v), "native", def_nat)

    lines.extend([
        "## 备注",
        "",
        "- `M` 的单场景 GPU NLI 耗时是在扩增库全部 400 场景上独立实测（1 次 dummy warmup 后禁用跨场景缓存，每次调用前后 `torch.cuda.synchronize()`）。",
        "- 评估边界：全量 400 场景包含曾用于确定 `β=0.5` 的 Dev 30。",
        f"- 本轮 fresh GPU FP32 推理 `{summary['nli']['unique_pairs']}` 个唯一句对耗时 **{summary['nli']['dedup_infer_s']:.2f} s**；脚本总耗时 **{summary['elapsed_seconds']:.2f} s**。",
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
    output.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    datasets, hashes, llm, provenance = sc_full.load_inputs()
    ds_aug, ds_nat = datasets["augmented"], datasets["native"]
    _, encoder, _ = base_eval.load_verified_state_contrast(datasets, provenance)
    all_scene_ids = [q["scenario_id"] for q in ds_aug.queries]
    all_qids = [q["query_id"] for q in ds_aug.queries]
    golds_aug = checks.unique_index(ds_aug.gold, "query_id")
    aug_groups = ds_aug.groups()
    nat_groups = ds_nat.groups()
    q_by_sid = checks.unique_index(ds_aug.queries, "scenario_id")

    configs = all_configs()
    print(f"[Stage 1] loading 400 scenes & collecting unique pairs for {len(configs)} configs", flush=True)
    scenes = {}
    unique_pairs = {}
    m_pairs_aug = {m: [] for m in SWEEP_M}

    for sid in all_scene_ids:
        q = q_by_sid[sid]
        qid = q["query_id"]
        aug_docs = [ds_aug.memories[i] for i in aug_groups[sid][0]]
        nat_docs = [ds_nat.memories[i] for i in nat_groups[sid][0]]
        pos = checks.base_positions(aug_docs, nat_docs)
        _, vectors, _, _ = cache.load_scene(
            sc_full.SOURCE / "main", hashes, q, [d.to_dict() for d in aug_docs], golds_aug[qid], llm, encoder
        )
        p_raw = vectors["anchored_violation_probes"]
        scenes[sid] = {"query": q, "corpora": {}}

        for corpus, docs, bank_raw in (("augmented", aug_docs, vectors["memories"]),
                                       ("native", nat_docs, vectors["memories"][pos])):
            weights = graph.build_state_contrast_graph(bank_raw, docs)
            scenes[sid]["corpora"][corpus] = {"docs": docs, "bank_raw": bank_raw, "p_raw": p_raw, "weights": weights}

            def collect(pairs):
                for p, h in pairs:
                    pk = f"{p}\t<<<NLI>>>\t{h}"
                    if pk not in unique_pairs:
                        unique_pairs[pk] = (p, h)
                return [0.0] * len(pairs)

            # Collect M=50 at lambda=2.5 (covers M=10,15,20,30,50 and all beta values at lambda=2.5)
            for lam in SWEEP_LAM:
                max_m = max(SWEEP_M) if lam == DEFAULT_LAM else DEFAULT_M
                cap = []
                def _cap_collect(pairs):
                    cap.extend(pairs)
                    return collect(pairs)
                graph.compute_nli_absorbing_graph_scores(
                    q["content"], p_raw, bank_raw, docs, weights, _cap_collect,
                    top_m=max_m, d_tail=D_TAIL, beta=DEFAULT_BETA, lam=lam,
                )
                if corpus == "augmented" and lam == DEFAULT_LAM:
                    for m_val in SWEEP_M:
                        m_pairs_aug[m_val].append(cap[:m_val])

    pair_keys = list(unique_pairs.keys())
    pair_list = [unique_pairs[k] for k in pair_keys]
    print(f"[Stage 2] fresh GPU FP32 NLI scoring on {len(pair_list)} unique pairs", flush=True)

    scorer = LocalNLIScorer(backend=NLI_BACKEND, device=DEVICE, batch_size=NLI_BATCH_SIZE)
    t_load = time.perf_counter()
    scorer.load()
    nli_load_s = time.perf_counter() - t_load
    nli_ident = scorer.identity()
    require(
        nli_ident["actual_backend"] == NLI_BACKEND and nli_ident["contradiction_index"] == 2
        and nli_ident["quantization"] is None and nli_ident["fallback_reason"] is None,
        f"Unexpected NLI identity: {nli_ident}",
    )

    torch.cuda.synchronize(torch.device(DEVICE))
    t_inf = time.perf_counter()
    probs = scorer.score(pair_list)
    torch.cuda.synchronize(torch.device(DEVICE))
    dedup_infer_s = time.perf_counter() - t_inf
    nli_scores = {k: float(v) for k, v in zip(pair_keys, probs)}
    print(f"  Scored {len(nli_scores)} unique pairs in {dedup_infer_s:.2f}s ({dedup_infer_s*1000/len(nli_scores):.2f} ms/pair)", flush=True)

    write_json(
        output / "nli_cache_cuda_fp32.json",
        {
            "model": nli_ident["model"],
            "actual_backend": nli_ident["actual_backend"],
            "device": nli_ident["device"],
            "gpu_name": nli_ident["gpu_name"],
            "precision": nli_ident["precision"],
            "batch_size": nli_ident["batch_size"],
            "unique_pairs": len(nli_scores),
            "scores": nli_scores,
        },
    )

    # Real uncached per-scene GPU NLI latency for each M in SWEEP_M on all 400 augmented scenes
    print("[Stage 3] measuring uncached per-scene GPU NLI latency for each M on 400 augmented scenes", flush=True)
    _ = scorer.score([("warmup premise", "warmup hypothesis")] * 8)
    torch.cuda.synchronize(torch.device(DEVICE))
    m_latency = {}
    for m_val in SWEEP_M:
        lat_s = []
        for pairs in m_pairs_aug[m_val]:
            torch.cuda.synchronize(torch.device(DEVICE))
            t0 = time.perf_counter()
            _ = scorer.score(pairs)
            torch.cuda.synchronize(torch.device(DEVICE))
            lat_s.append(time.perf_counter() - t0)
        m_latency[str(m_val)] = stats_ms(lat_s)
        print(f"  M={m_val:2d}: mean={m_latency[str(m_val)]['mean_ms']:.2f} ms, p50={m_latency[str(m_val)]['p50_ms']:.2f} ms, p95={m_latency[str(m_val)]['p95_ms']:.2f} ms", flush=True)

    # Stage 4: Score all configs using formal compute_nli_absorbing_graph_scores
    print(f"[Stage 4] evaluating {len(configs)} configs on both corpora", flush=True)
    rows = {c: {cfg_key(*cfg): [] for cfg in configs} for c in ("augmented", "native")}

    def lookup(pairs):
        return [nli_scores[f"{p}\t<<<NLI>>>\t{h}"] for p, h in pairs]

    for sid in all_scene_ids:
        q = scenes[sid]["query"]
        for corpus in ("augmented", "native"):
            cd = scenes[sid]["corpora"][corpus]
            docs, bank_raw, p_raw, weights = cd["docs"], cd["bank_raw"], cd["p_raw"], cd["weights"]
            for m_val, b_val, l_val in configs:
                ck = cfg_key(m_val, b_val, l_val)
                scores = graph.compute_nli_absorbing_graph_scores(
                    q["content"], p_raw, bank_raw, docs, weights, lookup,
                    top_m=m_val, d_tail=D_TAIL, beta=b_val, lam=l_val,
                )
                rows[corpus][ck].append(ranked_row(q, docs, ck, scores))

    # Stage 5: Verification via pytrec_eval (both synthetic tie-broken and raw scores)
    print("[Stage 5] pytrec_eval verification & formal 400-scene default check", flush=True)
    pytrec_err_aug, pytrec_arms_aug = base_eval.verify_pytrec_exact(ds_aug, rows["augmented"])
    pytrec_err_nat, pytrec_arms_nat = base_eval.verify_pytrec_exact(ds_nat, rows["native"])
    require(pytrec_err_aug < 1e-12 and pytrec_err_nat < 1e-12, f"pytrec_eval error: aug={pytrec_err_aug}, nat={pytrec_err_nat}")

    per_aug = per_scene_metrics(ds_aug, rows["augmented"])
    per_nat = per_scene_metrics(ds_nat, rows["native"])
    agg_aug = aggregate(per_aug, all_qids)
    agg_nat = aggregate(per_nat, all_qids)

    config_metrics = {}
    for cfg in configs:
        ck = cfg_key(*cfg)
        config_metrics[ck] = {
            "params": {"M": cfg[0], "beta": cfg[1], "lambda": cfg[2], "d_tail": D_TAIL, "k": 5, "sigma_edge": 2.0},
            "augmented": {"Overall": agg_aug[ck]},
            "native": {"Overall": agg_nat[ck]},
        }

    ref_400 = json.loads(REF_400_SUMMARY.read_text(encoding="utf-8"))
    def_key = cfg_key(DEFAULT_M, DEFAULT_BETA, DEFAULT_LAM)
    default_vs_formal = {}
    for corpus in ("augmented", "native"):
        cur = config_metrics[def_key][corpus]["Overall"]
        ref = ref_400["main_table"][corpus]["Overall"]["nli_absorbing_graph"]
        default_vs_formal[corpus] = {
            "dR3": cur["recall3"] - ref["recall3"],
            "dR5": cur["recall5"] - ref["recall5"],
            "dR10": cur["recall10"] - ref["recall10"],
            "dNDCG": cur["ndcg10"] - ref["ndcg10"],
        }

    elapsed = time.perf_counter() - t_start
    summary = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "defaults": {"M": DEFAULT_M, "beta": DEFAULT_BETA, "lambda": DEFAULT_LAM, "d_tail": D_TAIL, "k": 5, "sigma_edge": 2.0},
        "sweeps": {"M": list(SWEEP_M), "beta": list(SWEEP_BETA), "lambda": list(SWEEP_LAM)},
        "nli": {**nli_ident, "unique_pairs": len(nli_scores), "load_s": nli_load_s, "dedup_infer_s": dedup_infer_s},
        "m_nli_latency_aug400": m_latency,
        "configs": config_metrics,
        "default_vs_formal_400": default_vs_formal,
        "verification": {
            "pytrec_max_err": {"augmented": pytrec_err_aug, "native": pytrec_err_nat},
            "pytrec_per_arm": {"augmented": pytrec_arms_aug, "native": pytrec_arms_nat},
        },
        "elapsed_seconds": elapsed,
    }
    write_json(
        output / "protocol.json",
        {
            "source_provenance": provenance,
            "ref_400_summary_sha256": sha256_file(REF_400_SUMMARY),
            "script_sha256": sha256_file(Path(__file__)),
            "device": DEVICE,
            "nli_backend": NLI_BACKEND,
            "nli_batch_size": NLI_BATCH_SIZE,
            "llm_api_calls": 0,
            "configs": [cfg_key(*c) for c in configs],
        },
    )
    write_json(output / "summary.json", summary)
    md = build_report(summary)
    report_path.write_text(md, encoding="utf-8")
    (output / "report.zh.md").write_text(md, encoding="utf-8")
    write_json(
        output / "completion.json",
        {
            "status": "complete",
            "configs": len(configs),
            "unique_pairs": len(nli_scores),
            "llm_api_calls": 0,
            "elapsed_seconds": elapsed,
            "sha256": {
                "protocol.json": sha256_file(output / "protocol.json"),
                "summary.json": sha256_file(output / "summary.json"),
                "report.zh.md": sha256_file(output / "report.zh.md"),
            },
        },
    )
    print(f"Done in {elapsed:.2f}s. Report: {report_path}", flush=True)
    print("Default vs formal 400:", json.dumps(default_vs_formal), flush=True)


if __name__ == "__main__":
    main()

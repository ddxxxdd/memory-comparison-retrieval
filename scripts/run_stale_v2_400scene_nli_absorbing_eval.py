"""Full STALE V2 400-scene evaluation of nli_absorbing_graph (main table, 4 ablations, 2 controls).

Uses formal repository implementations directly:
  - memory_retrieval.nli.LocalNLIScorer(backend="onnx_fp32")
  - memory_retrieval.bipolar_graph.build_state_contrast_graph
  - memory_retrieval.bipolar_graph.compute_nli_absorbing_graph_scores

Zero LLM API calls, zero model downloads, zero edits to memory_retrieval/*.py or historical reports.
Unique (query_text, doc_text) pairs are scored fresh with ONNX Runtime FP32 (never mixing old
PyTorch caches) and deduplicated locally within this run's output directory.
"""

import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"

import numpy as np
import pytrec_eval

from memory_retrieval import bipolar_graph as graph
from memory_retrieval.baselines import rank
from memory_retrieval.data import read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import BASELINES, ranked_row
from memory_retrieval.nli import (
    DEFAULT_NLI_BACKEND,
    DEFAULT_NLI_BATCH_SIZE,
    DEFAULT_NLI_MODEL,
    LocalNLIScorer,
)
from scripts import run_stale_v2_400scene_state_contrast_ablation as sc_abl
from scripts import run_stale_v2_400scene_state_contrast_eval as sc_full
from scripts import run_stale_v2_dev30_state_contrast_fresh as dev_fresh
from scripts import run_stale_v2_frozen_bank_centrality_eval as checks
from scripts import run_stale_v2_suite as suite
from scripts.summarize_stale_v2_paper_evidence import aggregate, paired_statistics, per_scene_metrics

cache, require = sc_full.cache, sc_full.require

OUTPUT = cache.EXPERIMENTS / "stale-v2-400scene-nli-absorbing-20261222"
REPORT = ROOT / "reports/stale_v2_400scene_nli_absorbing_eval.md"
TEMP_ONNX_CACHE = Path("/tmp/stale_v2_400_onnx_fp32_cache_20261222.json")
N_WORKERS = 8

MAIN_ARM = graph.NLI_ABSORBING_GRAPH_METHOD
WO_PROBES = "wo_4d_probes"
WO_CENTER = "wo_bank_centering"
WO_GRAPH = "wo_directed_graph"
WO_NLI = "wo_nli_absorption"
POST_GRAPH = "post_graph_nli"
VEC_CONTRAST = graph.STATE_CONTRAST_METHOD

EVAL_ARMS = (MAIN_ARM, WO_PROBES, WO_CENTER, WO_GRAPH, WO_NLI, POST_GRAPH, VEC_CONTRAST)
NLI_ARMS = (MAIN_ARM, WO_PROBES, WO_CENTER, WO_GRAPH, POST_GRAPH)

LABELS = {
    MAIN_ARM: "nli_absorbing_graph（完整主方法）",
    WO_PROBES: "w/o 4D Probes（通用冲突四改写）",
    WO_CENTER: "w/o Bank Centering（去旧库中心化）",
    WO_GRAPH: "w/o Directed Graph（λ=0，独立 Top-30）",
    WO_NLI: "w/o NLI Absorption（β=0，no_pen）",
    POST_GRAPH: "Post-graph NLI（图后除以 1+βd）",
    VEC_CONTRAST: "Bi-encoder State Contrast（原 state_contrast_graph）",
}

BASELINE_LABELS = {
    "bm25": "BM25",
    "dense": "BGE Dense",
    "hybrid": "Hybrid (BM25 + Dense RRF)",
    "sparsecl_arguana": "SparseCL (ArguAna)",
    "sparsecl_msmarco": "SparseCL (MS MARCO)",
    "sparsecl_hotpotqa": "SparseCL (HotpotQA)",
}

# Reference numbers from previous verified runs (sanity-checked, never substituted for new runs)
DEV30_REF = {
    "augmented": {"R@3": 0.44508670520231214, "R@5": 0.6358381502890174, "R@10": 0.8901734104046243, "NDCG@10": 0.8671, "hits10": 154},
    "native": {"R@3": 0.90, "R@5": 0.9666666666666667, "R@10": 0.9666666666666667, "NDCG@10": 0.8628, "hits10": 29, "top1": 22},
}
HOLDOUT370_REF = {
    "augmented": {"R@3": 0.4108, "R@5": 0.6083, "R@10": 0.8455, "NDCG@10": 0.8084, "hits10": 1729},
    "native": {"R@3": 0.8189, "R@5": 0.8649, "R@10": 0.9054, "NDCG@10": 0.7717, "hits10": 335, "top1": 231},
}


def filter_dataset(dataset, scene_ids):
    sid_set = set(scene_ids)
    queries = [q for q in dataset.queries if q["scenario_id"] in sid_set]
    qids = {q["query_id"] for q in queries}
    memories = [m for m in dataset.memories if m.scenario_id in sid_set]
    gold = [g for g in dataset.gold if g["query_id"] in qids]
    return Dataset(queries=queries, memories=memories, gold=gold, paths=dataset.paths)


def _worker_score_onnx(shard):
    """Score a shard of (key, premise, hypothesis) pairs via formal LocalNLIScorer(backend='onnx_fp32')."""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    sys.path.insert(0, str(ROOT))

    from memory_retrieval.nli import LocalNLIScorer

    scorer = LocalNLIScorer(backend=DEFAULT_NLI_BACKEND, fallback_to_pytorch=False)
    t_load = time.perf_counter()
    scorer.load()
    load_s = time.perf_counter() - t_load
    ident = scorer.identity()
    if (ident["actual_backend"] != "onnx_fp32" or ident["fallback_reason"] is not None
            or ident["quantization"] is not None or ident["contradiction_index"] != 2):
        raise RuntimeError(f"Worker NLI identity check failed: {ident}")

    keys = [k for k, _, _ in shard]
    pairs = [(p, h) for _, p, h in shard]
    t_inf = time.perf_counter()
    probs = scorer.score(pairs)
    inf_s = time.perf_counter() - t_inf
    return {
        "scores": {k: float(v) for k, v in zip(keys, probs)},
        "identity": ident,
        "load_s": load_s,
        "infer_s": inf_s,
        "count": len(keys),
    }


def load_verified_state_contrast(datasets, provenance):
    """Load hash-verified 400-scene directed state_contrast_graph rankings on both corpora."""
    root = sc_full.OUTPUT
    completion = json.loads(cache.checked_bytes(root / "completion.json", sc_abl.FULL_COMPLETION))
    require(completion["status"] == "complete" and completion["scope"] == root.name
            and completion["scenario_count"] == 400 and completion["ranking_count"] == 800,
            "Incomplete state_contrast_graph reference")
    hashes = completion["sha256"]
    suite.hash_files(root, ["protocol.json", "summary.json", "augmented/rankings.jsonl", "native/rankings.jsonl"], hashes)
    protocol = suite.read(root / "protocol.json")
    require(protocol["method"] == VEC_CONTRAST
            and protocol["parameters"] == sc_full.PARAMETERS
            and protocol["source"] == provenance
            and protocol["scenario_ids"] == [q["scenario_id"] for q in datasets["augmented"].queries],
            "state_contrast_graph protocol/source/parameters mismatch")
    rows = {}
    for corpus in ("augmented", "native"):
        loaded = read_jsonl(root / f"{corpus}/rankings.jsonl")
        suite.check_rows(datasets[corpus], {VEC_CONTRAST: loaded}, (VEC_CONTRAST,))
        for row in loaded:
            keys = [(-item["score"], item["memory_id"]) for item in row["ranked_candidates"]]
            require(keys == sorted(keys), f"state_contrast_graph order mismatch on {corpus}/{row['query_id']}")
        rows[corpus] = loaded
    return rows, protocol["encoder"], hashes


def load_verified_aug_baselines(dataset_aug, hashes):
    """Load hash-verified 6 ordinary baseline rankings on STALE V2 augmented 400."""
    arms_dir = sc_full.SOURCE / "main/arms"
    rows = {}
    for arm in BASELINES:
        rel = f"arms/{arm}.jsonl"
        require(rel in hashes, f"Missing baseline hash for {rel}")
        cache.checked_bytes(sc_full.SOURCE / "main" / rel, hashes[rel])
        loaded = read_jsonl(arms_dir / f"{arm}.jsonl")
        suite.check_rows(dataset_aug, {arm: loaded}, (arm,))
        rows[arm] = loaded
    return rows


def solve_uncentered_nli(query_text, viol_vecs, bank_raw, docs, weights, nli_scorer,
                         *, top_m=graph.NLI_ABSORBING_TOP_M, d_tail=graph.NLI_ABSORBING_D_TAIL,
                         beta=graph.NLI_ABSORBING_BETA, lam=graph.NLI_ABSORBING_LAMBDA):
    """w/o Bank Centering: raw cosine v_i^T p_bar (shifted non-negative) + directed graph + Top-M NLI."""
    bank = dev_fresh.unit_rows(bank_raw)
    probes = dev_fresh.unit_rows(viol_vecs)
    probe_mean = probes.mean(axis=0)
    raw_score = bank @ probe_mean
    initial = raw_score - raw_score.min()
    degree = weights.sum(axis=1)
    base_system = np.eye(len(bank)) + lam * (np.diag(degree) - weights)
    first = np.linalg.solve(base_system, initial)
    require(np.isfinite(first).all(), "Un-centered initial solve nonfinite")
    selected = rank(first, docs)[:top_m]
    pairs = [(query_text, docs[idx].content) for idx in selected]
    p_con = np.asarray(nli_scorer(pairs), dtype=np.float64)
    abandon = np.full(len(bank), d_tail, dtype=np.float64)
    for idx, prob in zip(selected, p_con):
        abandon[idx] = 1.0 - prob
    scores = np.linalg.solve(base_system + beta * np.diag(abandon), initial)
    require(np.isfinite(scores).all(), "Un-centered final solve nonfinite")
    return scores


def holm_bonferroni(p_values):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for pos, idx in enumerate(order):
        val = min(1.0, (m - pos) * p_values[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def compatible_at_k(dataset, rows, k, ids=None):
    compat = {
        m.memory_id for m in dataset.memories
        if isinstance(m.source_ref, dict)
        and m.source_ref.get("record_type") == "synthetic"
        and m.source_ref.get("augmentation_group") == "compatible"
    }
    id_set = set(ids) if ids is not None else None
    return sum(
        1 for r in rows if (id_set is None or r["query_id"] in id_set)
        for c in r["ranked_candidates"][:k] if c["memory_id"] in compat
    )


def native_extra(dataset, rows, ids=None):
    gold_map = {g["query_id"]: set(g["conflict_old_memory_ids"]) for g in dataset.gold}
    id_set = set(ids) if ids is not None else None
    top1 = 0
    rr_sum = 0.0
    ranks = []
    for r in rows:
        if id_set is not None and r["query_id"] not in id_set:
            continue
        g = gold_map[r["query_id"]]
        for idx, c in enumerate(r["ranked_candidates"], start=1):
            if c["memory_id"] in g:
                ranks.append(idx)
                rr_sum += 1.0 / idx
                top1 += int(idx == 1)
                break
    return top1, rr_sum / len(ranks), float(np.mean(ranks))


def verify_pytrec_exact(dataset, rows_dict, ids=None):
    id_set = set(ids) if ids is not None else None
    qrels = {
        g["query_id"]: {mid: 1 for mid in g["conflict_old_memory_ids"]}
        for g in dataset.gold if (id_set is None or g["query_id"] in id_set)
    }
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
    per = per_scene_metrics(dataset, rows_dict)
    per_arm = {}
    for arm, rows in rows_dict.items():
        strict_run = {}
        for r in rows:
            qid = r["query_id"]
            if id_set is not None and qid not in id_set:
                continue
            cands = r["ranked_candidates"]
            keys = [(-float(c["score"]), c["memory_id"]) for c in cands]
            require(keys == sorted(keys), f"Unordered ranking in {arm}/{qid}")
            strict_run[qid] = {c["memory_id"]: float(len(cands) - i) for i, c in enumerate(cands)}
        res = evaluator.evaluate(strict_run)
        per_arm[arm] = float(max(abs(res[qid]["ndcg_cut_10"] - per[arm][qid]["ndcg10"]) for qid in strict_run))
    return float(max(per_arm.values())), per_arm


def top10_in_out(dataset, rows_ref, rows_base, ids):
    gold_map = {g["query_id"]: set(g["conflict_old_memory_ids"]) for g in dataset.gold}
    off_map = {
        g["query_id"]: {mid for mid, info in g["target_details"].items() if info.get("source") == "stale_native"}
        for g in dataset.gold
    }
    id_set = set(ids)
    rm = {r["query_id"]: {c["memory_id"] for c in r["ranked_candidates"][:10]} for r in rows_ref if r["query_id"] in id_set}
    bm = {r["query_id"]: {c["memory_id"] for c in r["ranked_candidates"][:10]} for r in rows_base if r["query_id"] in id_set}
    g_in = g_out = o_in = o_out = 0
    for qid in id_set:
        g_in += len((rm[qid] - bm[qid]) & gold_map[qid])
        g_out += len((bm[qid] - rm[qid]) & gold_map[qid])
        o_in += len((rm[qid] - bm[qid]) & off_map[qid])
        o_out += len((bm[qid] - rm[qid]) & off_map[qid])
    return g_in, g_out, o_in, o_out


def format_metrics_row(m):
    return f"{m['recall3']*100:.2f}% | {m['recall5']*100:.2f}% | {m['recall10']*100:.2f}% | {m['ndcg10']:.4f}"


def build_report(summary):
    lines = [
        "# STALE V2 全量 400 场景：局部轻量 NLI 吸收图检索评测报告",
        "",
        f"- 分支/模型/参数：`feat/nli-absorbing-graph`（`d8b830f`），NLI `{summary['nli']['model']}`（后端 `{summary['nli']['actual_backend']}`，opset `14`，`batch_size={summary['nli']['batch_size']}`，`M=30, d_tail=1.0, β=0.5, λ=2.5`，无 `a_i>0` 门控、无 INT8 量化）。",
        "- 范围与输入：STALE V2 全量 400 场景（200 T1 + 200 T2，含 Dev 30；扩增库 2,218 金标 / 107,708 记忆，纯原生库 400 金标 / 103,613 记忆）；复用哈希校验的冻结 DeepSeek 四维探针、历史通用冲突四改写（前 4 条）与冻结 BGE 向量。**0 次 LLM API 调用，0 次模型下载，未修改 `memory_retrieval/*.py` 或任何历史旧报告。**",
        f"- NLI 推理与去重口径：本次实验目录内对全部唯一 `(query_text, doc_text)` 句对（共 **{summary['nli']['unique_pairs']}** 对，合并两库与全部 4 个独立 Top-30 候选集）使用 **{summary['nli']['workers']} 进程 × 4 线程** `LocalNLIScorer(backend='onnx_fp32')` 现算并本地缓存去重（未混用旧 PyTorch 缓存）；总并行墙钟 **{summary['nli']['parallel_wall_s']:.2f}s**（仅作批处理去重耗时记录，**非单场景在线延迟**；单场景在线延迟基准见 Dev 30 回归核验 `mean=2.089s / 69.63 ms/对`）。",
        f"- 核验结果：全部臂经 `pytrec_eval` 复核 NDCG@10 最大误差 `aug={summary['verification']['pytrec_max_err']['augmented']:.3e}`、`nat={summary['verification']['pytrec_max_err']['native']:.3e}`；`actual_backend={summary['nli']['actual_backend']}`、`fallback_reason={summary['nli']['fallback_reason']}`、`quantization={summary['nli']['quantization']}`、`contradiction_index={summary['nli']['contradiction_index']}`。",
        "",
        "---",
        "",
        "## 表 1：主实验表（6 个普通基线 + `nli_absorbing_graph`）",
        "",
        "仅列 6 个普通基线与完整主方法（不含通用改写与旧两步法）。召回率按金标微平均，NDCG@10 按查询平均。",
        "",
        "### 1a. 扩增库（STALE V2 Augmented，400 场景 / 2,218 金标）",
        "",
        "| 范围 | 方法 | R@3 | R@5 | R@10 | NDCG@10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for scope in ("Overall", "T1", "T2"):
        for arm in (*BASELINES, MAIN_ARM):
            label = BASELINE_LABELS[arm] if arm in BASELINE_LABELS else f"**{MAIN_ARM}**"
            m = summary["main_table"]["augmented"][scope][arm]
            lines.append(f"| {scope} | {label} | {format_metrics_row(m)} |")

    lines.extend([
        "",
        "### 1b. 纯原生库（STALE V2 Native，400 场景 / 400 金标）",
        "",
        "> 说明：仓库内目前没有已校验的 400 场景纯原生库 6 基线排名文件；按“仅读取已校验 400 场景基线结果、不混入 60 场景数据”的口径，下表纯原生库 6 基线标注待补跑。",
        "",
        "| 范围 | 方法 | R@3 | R@5 | R@10 | NDCG@10 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for scope in ("Overall", "T1", "T2"):
        for arm in (*BASELINES, MAIN_ARM):
            if arm in BASELINE_LABELS:
                lines.append(f"| {scope} | {BASELINE_LABELS[arm]} | —（待补跑） | — | — | — |")
            else:
                m = summary["main_table"]["native"][scope][arm]
                lines.append(f"| {scope} | **{MAIN_ARM}** | {format_metrics_row(m)} |")

    lines.extend([
        "",
        "---",
        "",
        "## 表 2：4 模块消融与 2 项机制对照表（Overall 400）",
        "",
        "### 2a. 扩增库（2,218 金标）",
        "",
        "| 配置 | R@3 | R@5 | R@10 | NDCG@10 |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm in EVAL_ARMS:
        m = summary["ablation_table"]["augmented"]["Overall"][arm]
        lines.append(f"| {LABELS[arm]} | {format_metrics_row(m)} |")

    lines.extend([
        "",
        "### 2b. 纯原生库（400 金标）",
        "",
        "| 配置 | R@3 | R@5 | R@10 | NDCG@10 |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm in EVAL_ARMS:
        m = summary["ablation_table"]["native"]["Overall"][arm]
        lines.append(f"| {LABELS[arm]} | {format_metrics_row(m)} |")

    lines.extend([
        "",
        "---",
        "",
        "## 附表 A：关键配对差值（主方法 vs 各消融/机制对照，20,000 次分层 Bootstrap）",
        "",
        "差值方向为 `nli_absorbing_graph − 对照臂`（seed=`20261122`；同时列出原始 Wilcoxon p 与同表 6 项对比的 Holm-Bonferroni 校正 p）。",
        "",
        "### 扩增库（Overall 400）",
        "",
        "| 对照臂 | dR@3 | dR@5 | dR@10 [95% CI] | dNDCG@10 [95% CI] | 原始 p | Holm p | W/T/L | Top-10 进/出（官方） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ps in summary["paired_stats"]["augmented"]["Overall"]:
        lines.append(
            f"| {ps['baseline']} | {ps['dR3']*100:+.2f} pp | {ps['dR5']*100:+.2f} pp | "
            f"{ps['delta_recall10']*100:+.2f} pp ({ps['dhits10']:+d}) [{ps['recall10_ci95'][0]*100:+.2f}, {ps['recall10_ci95'][1]*100:+.2f}] | "
            f"{ps['delta_ndcg10']:+.4f} [{ps['ndcg10_ci95'][0]:+.4f}, {ps['ndcg10_ci95'][1]:+.4f}] | "
            f"{ps['wilcoxon_p_ndcg']:.4g} | {ps['holm_p_ndcg']:.4g} | {ps['wins']}/{ps['ties']}/{ps['losses']} | "
            f"{ps['g_in']}/{ps['g_out']} ({ps['o_in']}/{ps['o_out']}) |"
        )

    lines.extend([
        "",
        "### 纯原生库（Overall 400）",
        "",
        "| 对照臂 | dR@3 | dR@5 | dR@10 [95% CI] | dNDCG@10 [95% CI] | 原始 p | Holm p | W/T/L | Top-10 进/出 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ps in summary["paired_stats"]["native"]["Overall"]:
        lines.append(
            f"| {ps['baseline']} | {ps['dR3']*100:+.2f} pp | {ps['dR5']*100:+.2f} pp | "
            f"{ps['delta_recall10']*100:+.2f} pp ({ps['dhits10']:+d}) [{ps['recall10_ci95'][0]*100:+.2f}, {ps['recall10_ci95'][1]*100:+.2f}] | "
            f"{ps['delta_ndcg10']:+.4f} [{ps['ndcg10_ci95'][0]:+.4f}, {ps['ndcg10_ci95'][1]:+.4f}] | "
            f"{ps['wilcoxon_p_ndcg']:.4g} | {ps['holm_p_ndcg']:.4g} | {ps['wins']}/{ps['ties']}/{ps['losses']} | "
            f"{ps['g_in']}/{ps['g_out']} |"
        )

    lines.extend([
        "",
        "## 附表 B：机制诊断指标与边界 `cliff`",
        "",
        "### 扩增库（Overall 400）",
        "",
        "| 配置 | 官方@10 | 隐式@10 | `compat@3/5/10` | `oth@10` | D80 | `cliff` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in EVAL_ARMS:
        d = summary["diagnostics"]["augmented"][arm]
        cf = str(d["cliff"]) if d["cliff"] is not None else "—"
        lines.append(
            f"| {arm} | {d['off10']}/400 | {d['syn10']}/1818 | {d['compat3']}/{d['compat5']}/{d['compat10']} | "
            f"{d['oth10']} | {d['d80']:.2f} | {cf} |"
        )

    lines.extend([
        "",
        "### 纯原生库（Overall 400 及 T1/T2 细分）",
        "",
        "| 配置 | Top-1 (All/T1/T2) | MRR | meanRk | T1 R@10 / NDCG@10 | T2 R@10 / NDCG@10 | `cliff` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in EVAL_ARMS:
        d = summary["diagnostics"]["native"][arm]
        cf = str(d["cliff"]) if d["cliff"] is not None else "—"
        t1 = summary["ablation_table"]["native"]["T1"][arm]
        t2 = summary["ablation_table"]["native"]["T2"][arm]
        lines.append(
            f"| {arm} | {d['top1']}/400 ({d['top1_t1']}/{d['top1_t2']}) | {d['mrr']:.4f} | {d['mean_rank']:.2f} | "
            f"{t1['recall10']*100:.2f}% / {t1['ndcg10']:.4f} | {t2['recall10']*100:.2f}% / {t2['ndcg10']:.4f} | {cf} |"
        )

    lines.extend([
        "",
        "## 附表 C：Dev 30 与 Holdout 370 子集核对（`nli_absorbing_graph`）",
        "",
        "| 子集 | 语料库 | R@3 | R@5 | R@10 (命中) | NDCG@10 | `compat@3/5/10` 或 Top-1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for sub_name, sub in (("Dev30", summary["subsets"]["dev30"]), ("Holdout370", summary["subsets"]["holdout370"])):
        ma = sub["augmented"]
        mn = sub["native"]
        lines.append(
            f"| {sub_name} | augmented | {ma['recall3']*100:.2f}% | {ma['recall5']*100:.2f}% | "
            f"{ma['recall10']*100:.2f}% ({ma['hits10']}/{ma['targets']}) | {ma['ndcg10']:.4f} | "
            f"{ma['compat3']}/{ma['compat5']}/{ma['compat10']} |"
        )
        lines.append(
            f"| {sub_name} | native | {mn['recall3']*100:.2f}% | {mn['recall5']*100:.2f}% | "
            f"{mn['recall10']*100:.2f}% ({mn['hits10']}/{mn['targets']}) | {mn['ndcg10']:.4f} | "
            f"Top-1 {mn['top1']}/{mn['targets']} |"
        )
    lines.append("")
    lines.append("> 评估边界：全量 400 场景包含曾用于确定 `β=0.5` 的 Dev 30；Holdout 370 未参与 `β=0.5` 选择但曾在此前探索中被检视，不应表述为从未接触的盲测集。")
    lines.append("")
    return "\n".join(lines)


def run(output):
    t_all = time.perf_counter()
    datasets, hashes, llm, provenance = sc_full.load_inputs()
    ds_aug, ds_nat = datasets["augmented"], datasets["native"]
    vec_rows, encoder, vec_hashes = load_verified_state_contrast(datasets, provenance)
    baseline_rows_aug = load_verified_aug_baselines(ds_aug, hashes)
    rewrite_hashes = sc_abl.generic_hashes(ds_aug, llm, encoder, provenance)

    dev_scene_ids = set(dev_fresh.load_locked_dev30()[0].keys())
    all_scene_ids = [q["scenario_id"] for q in ds_aug.queries]
    holdout_scene_ids = [s for s in all_scene_ids if s not in dev_scene_ids]
    require(len(dev_scene_ids) == 30 and len(holdout_scene_ids) == 370, "Bad Dev30/Holdout370 split")

    golds_aug = checks.unique_index(ds_aug.gold, "query_id")
    aug_groups = ds_aug.groups()
    nat_groups = ds_nat.groups()
    q_by_sid = checks.unique_index(ds_aug.queries, "scenario_id")

    # Stage 1: Load frozen scene data & collect exact unique (premise, hypothesis) pairs for all 4 NLI candidate sets
    scenes = {}
    unique_pairs = {}
    raw_pair_refs = 0
    for sid in all_scene_ids:
        q = q_by_sid[sid]
        qid = q["query_id"]
        aug_docs = [ds_aug.memories[i] for i in aug_groups[sid][0]]
        nat_docs = [ds_nat.memories[i] for i in nat_groups[sid][0]]
        pos = checks.base_positions(aug_docs, nat_docs)
        _, vectors, _, _ = cache.load_scene(
            sc_full.SOURCE / "main", hashes, q, [d.to_dict() for d in aug_docs], golds_aug[qid], llm, encoder
        )
        rewrites = sc_abl.load_rewrites(q, aug_docs, rewrite_hashes, llm, encoder)
        p_raw = vectors["anchored_violation_probes"]
        scenes[sid] = {"query": q, "corpora": {}}

        for corpus, docs, bank_raw in (("augmented", aug_docs, vectors["memories"]),
                                       ("native", nat_docs, vectors["memories"][pos])):
            weights = graph.build_state_contrast_graph(bank_raw, docs)
            zeros_w = np.zeros_like(weights)

            def collect(pairs):
                nonlocal raw_pair_refs
                raw_pair_refs += len(pairs)
                for p, h in pairs:
                    pk = f"{p}\t<<<NLI>>>\t{h}"
                    if pk not in unique_pairs:
                        unique_pairs[pk] = (p, h)
                return [0.0] * len(pairs)

            # Use formal functions with zero-returning collector to record exact Top-30 pairs per arm
            graph.compute_nli_absorbing_graph_scores(q["content"], p_raw, bank_raw, docs, weights, collect)
            graph.compute_nli_absorbing_graph_scores(q["content"], rewrites, bank_raw, docs, weights, collect)
            solve_uncentered_nli(q["content"], p_raw, bank_raw, docs, weights, collect)
            graph.compute_nli_absorbing_graph_scores(q["content"], p_raw, bank_raw, docs, zeros_w, collect, lam=0.0)

            scenes[sid]["corpora"][corpus] = {
                "docs": docs, "bank_raw": bank_raw, "p_raw": p_raw, "rewrites": rewrites, "weights": weights,
            }

    print(f"[Stage 1] collected {len(unique_pairs)} unique pairs (from {raw_pair_refs} total arm-scene refs)", flush=True)

    # Stage 2: Fresh parallel ONNX Runtime FP32 inference (zero old PyTorch cache reuse!)
    if TEMP_ONNX_CACHE.is_file():
        cached_blob = json.loads(TEMP_ONNX_CACHE.read_text(encoding="utf-8"))
        require(cached_blob["actual_backend"] == "onnx_fp32"
                and cached_blob["model"] == DEFAULT_NLI_MODEL
                and set(cached_blob["scores"]) == set(unique_pairs),
                "Existing TEMP_ONNX_CACHE does not match current run's unique pairs")
        nli_scores = cached_blob["scores"]
        first_ident = cached_blob["identity"]
        nli_parallel_wall = cached_blob["parallel_wall_s"]
        worker_loads = cached_blob["worker_loads"]
        worker_infers = cached_blob["worker_infers"]
        print(f"[Stage 2] reused verified same-run ONNX FP32 cache ({len(nli_scores)} pairs, orig wall={nli_parallel_wall:.2f}s)", flush=True)
    else:
        items = [(pk, p, h) for pk, (p, h) in unique_pairs.items()]
        # Sort globally by approximate length before round-robin sharding for balanced workers & minimal padding
        items.sort(key=lambda x: len(x[1]) + len(x[2]))
        shards = [items[i::N_WORKERS] for i in range(N_WORKERS)]
        t_nli = time.perf_counter()
        ctx = mp.get_context("spawn")
        nli_scores = {}
        worker_identities = []
        worker_loads = []
        worker_infers = []
        with ctx.Pool(processes=N_WORKERS) as pool:
            for res in pool.map(_worker_score_onnx, shards):
                nli_scores.update(res["scores"])
                worker_identities.append(res["identity"])
                worker_loads.append(res["load_s"])
                worker_infers.append(res["infer_s"])
        nli_parallel_wall = time.perf_counter() - t_nli
        require(len(nli_scores) == len(unique_pairs), f"Missing NLI pairs: {len(nli_scores)} vs {len(unique_pairs)}")
        first_ident = worker_identities[0]
        for wid in worker_identities:
            require(wid["actual_backend"] == "onnx_fp32" and wid["fallback_reason"] is None
                    and wid["quantization"] is None and wid["contradiction_index"] == 2
                    and wid["onnx_path"] == first_ident["onnx_path"],
                    f"Inconsistent worker NLI identity: {wid}")
        write_json(TEMP_ONNX_CACHE, {
            "model": first_ident["model"],
            "actual_backend": first_ident["actual_backend"],
            "identity": first_ident,
            "unique_pairs": len(nli_scores),
            "parallel_wall_s": nli_parallel_wall,
            "worker_loads": worker_loads,
            "worker_infers": worker_infers,
            "scores": nli_scores,
        })
        print(f"[Stage 2] scored {len(nli_scores)} unique pairs on {N_WORKERS}x4 ONNX FP32 in {nli_parallel_wall:.2f}s", flush=True)

    # Save fresh ONNX FP32 cache inside this run dir
    nli_cache_path = output / "nli_cache_onnx_fp32.json"
    write_json(nli_cache_path, {
        "model": first_ident["model"],
        "actual_backend": first_ident["actual_backend"],
        "onnx_path": first_ident["onnx_path"],
        "unique_pairs": len(nli_scores),
        "scores": nli_scores,
    })

    # Stage 3: Score all 7 arms on both corpora using exact formal implementations
    rows = {c: {a: [] for a in EVAL_ARMS} for c in ("augmented", "native")}
    cliffs = {c: {a: 0 for a in NLI_ARMS} for c in ("augmented", "native")}
    max_resid = 0.0

    for corpus in ("augmented", "native"):
        rows[corpus][VEC_CONTRAST] = vec_rows[corpus]

    for sid in all_scene_ids:
        q = scenes[sid]["query"]
        for corpus in ("augmented", "native"):
            cd = scenes[sid]["corpora"][corpus]
            docs, bank_raw, p_raw, rewrites, weights = cd["docs"], cd["bank_raw"], cd["p_raw"], cd["rewrites"], cd["weights"]
            zeros_w = np.zeros_like(weights)
            by_content_mids = {}
            for idx, d in enumerate(docs):
                by_content_mids.setdefault(d.content, []).append(idx)

            def make_lookup(record_list):
                def lookup(pairs):
                    out = []
                    for p, h in pairs:
                        pk = f"{p}\t<<<NLI>>>\t{h}"
                        if pk not in nli_scores:
                            raise KeyError(f"Unexpected cache miss for {pk[:80]}")
                        out.append(nli_scores[pk])
                    record_list.append((list(pairs), np.asarray(out, dtype=np.float64)))
                    return out
                return lookup

            def cliff_count(ranked, scored_pairs):
                # Map scored hypothesis text back to exact memory_id set in this scene
                scored_ids = set()
                for _, h in scored_pairs:
                    for idx in by_content_mids[h]:
                        scored_ids.add(docs[idx].memory_id)
                return sum(1 for c in ranked["ranked_candidates"][:10] if c["memory_id"] not in scored_ids)

            # 1) Main method: nli_absorbing_graph
            cap_main = []
            f_main = graph.compute_nli_absorbing_graph_scores(q["content"], p_raw, bank_raw, docs, weights, make_lookup(cap_main))
            rr_main = ranked_row(q, docs, MAIN_ARM, f_main)
            rows[corpus][MAIN_ARM].append(rr_main)
            cliffs[corpus][MAIN_ARM] += cliff_count(rr_main, cap_main[0][0])

            # 2) w/o 4D Probes (generic 4 rewrites)
            cap_pr = []
            f_pr = graph.compute_nli_absorbing_graph_scores(q["content"], rewrites, bank_raw, docs, weights, make_lookup(cap_pr))
            rr_pr = ranked_row(q, docs, WO_PROBES, f_pr)
            rows[corpus][WO_PROBES].append(rr_pr)
            cliffs[corpus][WO_PROBES] += cliff_count(rr_pr, cap_pr[0][0])

            # 3) w/o Bank Centering
            cap_nc = []
            f_nc = solve_uncentered_nli(q["content"], p_raw, bank_raw, docs, weights, make_lookup(cap_nc))
            rr_nc = ranked_row(q, docs, WO_CENTER, f_nc)
            rows[corpus][WO_CENTER].append(rr_nc)
            cliffs[corpus][WO_CENTER] += cliff_count(rr_nc, cap_nc[0][0])

            # 4) w/o Directed Graph (lambda=0, independent Top-30 from u_i)
            cap_ng = []
            f_ng = graph.compute_nli_absorbing_graph_scores(
                q["content"], p_raw, bank_raw, docs, zeros_w, make_lookup(cap_ng), lam=0.0
            )
            rr_ng = ranked_row(q, docs, WO_GRAPH, f_ng)
            rows[corpus][WO_GRAPH].append(rr_ng)
            cliffs[corpus][WO_GRAPH] += cliff_count(rr_ng, cap_ng[0][0])

            # 5) w/o NLI Absorption (beta=0 -> no_pen)
            f_nopen = graph.compute_nli_absorbing_graph_scores(
                q["content"], p_raw, bank_raw, docs, weights, lambda pairs: [0.0] * len(pairs), beta=0.0
            )
            rows[corpus][WO_NLI].append(ranked_row(q, docs, WO_NLI, f_nopen))

            # 6) Post-graph NLI: reuse exact f^(0) and main Top-30 NLI probs -> f^(0)_i / (1 + beta * d_i)
            # Recover exact main selected indices cleanly from rank(f_nopen, docs)[:30]
            main_selected = rank(f_nopen, docs)[:graph.NLI_ABSORBING_TOP_M]
            main_pcon = cap_main[0][1]
            require(len(main_selected) == len(main_pcon), "Main Top-30 mismatch")
            d_main = np.full(len(docs), graph.NLI_ABSORBING_D_TAIL, dtype=np.float64)
            for idx, prob in zip(main_selected, main_pcon):
                d_main[idx] = 1.0 - float(prob)
            f_post = f_nopen / (1.0 + graph.NLI_ABSORBING_BETA * d_main)
            rr_post = ranked_row(q, docs, POST_GRAPH, f_post)
            rows[corpus][POST_GRAPH].append(rr_post)
            cliffs[corpus][POST_GRAPH] += sum(
                1 for c in rr_post["ranked_candidates"][:10] if c["memory_id"] not in {docs[i].memory_id for i in main_selected}
            )

            # Independent residual check for main equation
            bank = dev_fresh.unit_rows(bank_raw)
            pv = dev_fresh.unit_rows(p_raw)
            mu = bank.mean(axis=0)
            s = (bank - mu) @ (pv.mean(axis=0) - mu)
            u = s - s.min()
            L = np.diag(weights.sum(axis=1)) - weights
            resid = np.max(np.abs((np.eye(len(docs)) + graph.NLI_ABSORBING_LAMBDA * L + graph.NLI_ABSORBING_BETA * np.diag(d_main)) @ f_main - u))
            max_resid = max(max_resid, float(resid))

    # Stage 4: Verification (pytrec_eval exactness + Dev30 & Holdout370 subsets)
    all_qids = [q["query_id"] for q in ds_aug.queries]
    t1_qids = [q["query_id"] for q in ds_aug.queries if q["source_ref"]["type"] == "T1"]
    t2_qids = [q["query_id"] for q in ds_aug.queries if q["source_ref"]["type"] == "T2"]
    dev_qids = [q["query_id"] for q in ds_aug.queries if q["scenario_id"] in dev_scene_ids]
    holdout_qids = [q["query_id"] for q in ds_aug.queries if q["scenario_id"] not in dev_scene_ids]

    aug_all_rows = {**baseline_rows_aug, **rows["augmented"]}
    pytrec_err_aug, pytrec_arms_aug = verify_pytrec_exact(ds_aug, aug_all_rows)
    pytrec_err_nat, pytrec_arms_nat = verify_pytrec_exact(ds_nat, rows["native"])
    print(f"  pytrec per-arm aug={pytrec_arms_aug}", flush=True)
    print(f"  pytrec per-arm nat={pytrec_arms_nat}", flush=True)
    require(pytrec_err_aug < 1e-12 and pytrec_err_nat < 1e-12, f"pytrec_eval mismatch: aug={pytrec_err_aug}, nat={pytrec_err_nat}")

    per_aug = per_scene_metrics(ds_aug, aug_all_rows)
    per_nat = per_scene_metrics(ds_nat, rows["native"])

    scopes = [("Overall", all_qids), ("T1", t1_qids), ("T2", t2_qids)]
    main_table = {"augmented": {}, "native": {}}
    ablation_table = {"augmented": {}, "native": {}}
    for sname, ids in scopes:
        agg_a = aggregate(per_aug, ids)
        agg_n = aggregate(per_nat, ids)
        main_table["augmented"][sname] = {a: agg_a[a] for a in (*BASELINES, MAIN_ARM)}
        main_table["native"][sname] = {MAIN_ARM: agg_n[MAIN_ARM]}
        ablation_table["augmented"][sname] = {a: agg_a[a] for a in EVAL_ARMS}
        ablation_table["native"][sname] = {a: agg_n[a] for a in EVAL_ARMS}

    # Paired stats (20,000 stratified Bootstrap, seed=20261122, raw + Holm Wilcoxon p)
    contrasts = tuple((MAIN_ARM, other) for other in EVAL_ARMS if other != MAIN_ARM)
    paired_out = {"augmented": {}, "native": {}}
    for corpus, ds, per in (("augmented", ds_aug, per_aug), ("native", ds_nat, per_nat)):
        agg_all = aggregate(per, all_qids)
        ps_list = paired_statistics(per, all_qids, contrasts=contrasts)
        holm_ps = holm_bonferroni([p["wilcoxon_p_ndcg"] for p in ps_list])
        enriched = []
        for ps, hp in zip(ps_list, holm_ps):
            ref, base = ps["reference"], ps["baseline"]
            g_in, g_out, o_in, o_out = top10_in_out(ds, rows[corpus][ref], rows[corpus][base], all_qids)
            enriched.append({
                **ps,
                "holm_p_ndcg": hp,
                "dR3": agg_all[ref]["recall3"] - agg_all[base]["recall3"],
                "dR5": agg_all[ref]["recall5"] - agg_all[base]["recall5"],
                "dhits10": agg_all[ref]["hits10"] - agg_all[base]["hits10"],
                "g_in": g_in, "g_out": g_out, "o_in": o_in, "o_out": o_out,
            })
        paired_out[corpus]["Overall"] = enriched

    # Mechanism diagnostics
    diagnostics = {"augmented": {}, "native": {}}
    agg_aug_all = aggregate(per_aug, all_qids)
    for arm in EVAL_ARMS:
        m = agg_aug_all[arm]
        diagnostics["augmented"][arm] = {
            "off10": m["native_hits10"], "syn10": m["synthetic_hits10"],
            "compat3": compatible_at_k(ds_aug, rows["augmented"][arm], 3, all_qids),
            "compat5": compatible_at_k(ds_aug, rows["augmented"][arm], 5, all_qids),
            "compat10": m["compatible10"],
            "oth10": m["nongold10"] - m["compatible10"],
            "d80": m["depth80"],
            "cliff": cliffs["augmented"][arm] if arm in cliffs["augmented"] else None,
        }
        t1_all, mrr_all, mr_all = native_extra(ds_nat, rows["native"][arm], all_qids)
        t1_t1, _, _ = native_extra(ds_nat, rows["native"][arm], t1_qids)
        t1_t2, _, _ = native_extra(ds_nat, rows["native"][arm], t2_qids)
        diagnostics["native"][arm] = {
            "top1": t1_all, "top1_t1": t1_t1, "top1_t2": t1_t2,
            "mrr": mrr_all, "mean_rank": mr_all,
            "cliff": cliffs["native"][arm] if arm in cliffs["native"] else None,
        }

    # Subsets verification: Dev 30 & Holdout 370
    subsets = {}
    for key, ids in (("dev30", dev_qids), ("holdout370", holdout_qids)):
        ma = aggregate(per_aug, ids)[MAIN_ARM]
        mn = aggregate(per_nat, ids)[MAIN_ARM]
        t1_sub, _, _ = native_extra(ds_nat, rows["native"][MAIN_ARM], ids)
        subsets[key] = {
            "augmented": {
                "recall3": ma["recall3"], "recall5": ma["recall5"], "recall10": ma["recall10"],
                "hits10": ma["hits10"], "targets": ma["targets"], "ndcg10": ma["ndcg10"],
                "compat3": compatible_at_k(ds_aug, rows["augmented"][MAIN_ARM], 3, ids),
                "compat5": compatible_at_k(ds_aug, rows["augmented"][MAIN_ARM], 5, ids),
                "compat10": ma["compatible10"],
            },
            "native": {
                "recall3": mn["recall3"], "recall5": mn["recall5"], "recall10": mn["recall10"],
                "hits10": mn["hits10"], "targets": mn["targets"], "ndcg10": mn["ndcg10"], "top1": t1_sub,
            },
        }

    print("[Stage 4] verification checks:", flush=True)
    print(f"  pytrec max err: aug={pytrec_err_aug:.3e}, nat={pytrec_err_nat:.3e} | main max_resid={max_resid:.3e}", flush=True)
    print(f"  cliffs aug={cliffs['augmented']} | nat={cliffs['native']}", flush=True)
    print(f"  Dev30 aug={subsets['dev30']['augmented']} | ref={DEV30_REF['augmented']}", flush=True)
    print(f"  Dev30 nat={subsets['dev30']['native']} | ref={DEV30_REF['native']}", flush=True)
    print(f"  Holdout370 aug={subsets['holdout370']['augmented']} | ref={HOLDOUT370_REF['augmented']}", flush=True)
    print(f"  Holdout370 nat={subsets['holdout370']['native']} | ref={HOLDOUT370_REF['native']}", flush=True)

    summary = {
        "scenario_count": 400,
        "scenario_types": sc_full.TYPES,
        "gold_pairs": {"augmented": 2218, "native": 400},
        "nli": {
            "model": first_ident["model"],
            "requested_backend": first_ident["requested_backend"],
            "actual_backend": first_ident["actual_backend"],
            "fallback_reason": first_ident["fallback_reason"],
            "quantization": first_ident["quantization"],
            "contradiction_index": first_ident["contradiction_index"],
            "batch_size": first_ident["batch_size"],
            "onnx_path": first_ident["onnx_path"],
            "workers": N_WORKERS,
            "unique_pairs": len(nli_scores),
            "raw_pair_refs": raw_pair_refs,
            "parallel_wall_s": nli_parallel_wall,
            "worker_load_s": worker_loads,
            "worker_infer_s": worker_infers,
        },
        "verification": {
            "pytrec_max_err": {"augmented": pytrec_err_aug, "native": pytrec_err_nat},
            "pytrec_per_arm": {"augmented": pytrec_arms_aug, "native": pytrec_arms_nat},
            "pytrec_note": "strict rank-order scores (N-i) after verifying (-score, memory_id) sort; resolves RRF ties in hybrid",
            "main_max_residual": max_resid,
            "cliffs": cliffs,
        },
        "main_table": main_table,
        "ablation_table": ablation_table,
        "paired_stats": paired_out,
        "diagnostics": diagnostics,
        "subsets": subsets,
        "wall_seconds": time.perf_counter() - t_all,
    }

    protocol = {
        "scope": OUTPUT.name,
        "method": MAIN_ARM,
        "parameters": {
            "top_m": graph.NLI_ABSORBING_TOP_M,
            "d_tail": graph.NLI_ABSORBING_D_TAIL,
            "beta": graph.NLI_ABSORBING_BETA,
            "lambda": graph.NLI_ABSORBING_LAMBDA,
            "graph_k": graph.STATE_CONTRAST_K,
            "edge_sigma": graph.STATE_CONTRAST_EDGE_SIGMA,
            "nli_model": DEFAULT_NLI_MODEL,
            "nli_backend": DEFAULT_NLI_BACKEND,
            "batch_size": DEFAULT_NLI_BATCH_SIZE,
            "cpu_threads_per_worker": 4,
            "workers": N_WORKERS,
            "dedup_scope": "fresh_onnx_fp32_only_this_run",
        },
        "eval_arms": list(EVAL_ARMS),
        "augmented_baselines": list(BASELINES),
        "native_baselines_available": False,
        "source": provenance,
        "encoder": encoder,
        "state_contrast_source": sc_full.OUTPUT.name,
        "state_contrast_completion_sha256": sc_abl.FULL_COMPLETION,
        "generic_source": sc_abl.generic.OUTPUT.name,
        "generic_completion_sha256": sc_abl.GENERIC_COMPLETION,
        "code_sha256": {
            Path(p).name: sha256_file(Path(p))
            for p in (__file__, graph.__file__, Path(sys.modules["memory_retrieval.nli"].__file__), sc_full.__file__, sc_abl.__file__)
        },
        "api_calls": 0,
        "model_downloads": 0,
        "old_pytorch_nli_cache_reused": False,
    }

    artifacts = ["protocol.json", "summary.json", "report.zh.md", "nli_cache_onnx_fp32.json"]
    for corpus in ("augmented", "native"):
        for arm in EVAL_ARMS:
            rel = f"arms/{corpus}/{arm}.jsonl"
            write_jsonl(output / rel, rows[corpus][arm])
            artifacts.append(rel)

    write_json(output / "protocol.json", protocol)
    write_json(output / "summary.json", summary)
    (output / "report.zh.md").write_text(build_report(summary), encoding="utf-8")
    write_json(output / "completion.json", {
        "status": "complete",
        "scope": OUTPUT.name,
        "scenario_count": 400,
        "ranking_count": 400 * len(EVAL_ARMS) * 2,
        "sha256": suite.hash_files(output, artifacts),
    })


def publish_report():
    require(OUTPUT.is_dir() and not OUTPUT.is_symlink(), "Completed output directory required")
    completion = suite.read(OUTPUT / "completion.json")
    require(completion["status"] == "complete" and completion["scope"] == OUTPUT.name
            and completion["scenario_count"] == 400, "Incomplete evaluation output")
    suite.verify_files(OUTPUT, completion["sha256"])
    cache.publish_once(REPORT, cache.checked_bytes(OUTPUT / "report.zh.md", completion["sha256"]["report.zh.md"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true")
    args = parser.parse_args(argv)
    if not args.publish_report:
        cache.require_new_output(OUTPUT)
        cache.require_new_output(REPORT)
        with TemporaryDirectory(dir=OUTPUT.parent, prefix=f".{OUTPUT.name}-") as temporary:
            staged = Path(temporary) / "result"
            run(staged)
            cache.rename_directory_noreplace(staged, OUTPUT)
    publish_report()
    print(f"Report published: {REPORT}", flush=True)


if __name__ == "__main__":
    main()

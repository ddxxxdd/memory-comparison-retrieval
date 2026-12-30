"""Official reproducible STALE V2 full 400-scene evaluation & archive for SI-PA-OUP-Tri.

Unified AGENTS.md evaluation scope:
  - STALE V2 full 400 scenes ONLY (107,708 memories / 2,218 gold conflicts).
  - Never splits native vs augmented corpora or T1 vs T2 subsets.
  - Main table compares 6 standard baselines (SHA256-verified from the frozen suite)
    against si_pa_oup_tri_graph using fixed metrics R@3 / R@5 / R@10 / NDCG@10.
  - Dev 30 / Holdout 370 metrics are recorded strictly as a 1-line anti-overfitting
    and non-blind boundary check.

Self-contained solvers (does not require Phase-3 functions inside memory_retrieval):
  - Exact O(M^2) descending greedy OUP solver (Theorem 4(i.2)).
  - Asserts solver residual < 1e-12 and f* >= b - 1e-12 on every scene.
  - Fixed hyperparameters: alpha=1.0, beta=0.5, top_m=30, d_tail=1.0, eps=1e-6.
  - 3-class NLI probability order strictly verified as (entailment, neutral, contradiction)
    against the local HuggingFace id2label config.

Read-only reuse of frozen caches (any missing pair is scored with frozen DeBERTa FP32
on cuda:0 and written ONLY inside the new run directory, never mutating /tmp or existing runs).
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pytrec_eval

# Fixed Phase-3 hyperparameters
ALPHA = 1.0
BETA = 0.5
TOP_M = 30
D_TAIL = 1.0
EPS = 1e-6
UNSCALED_LAMBDA = 2.5

DEFAULT_REPO_ROOT = Path("/home/dzp/paper/memory-comparison-retrieval")
DEFAULT_RUN_NAME = "stale-v2-400scene-si-pa-oup-20261229"

FROZEN_NLI3_CACHES = [
    Path("/tmp/stale_v2_400_paud_ablation_nli3_fp32.json"),
    Path("/tmp/stale_v2_400_paud_nli3_fp32.json"),
    Path("/tmp/phase2_stale_extra_nli3.json"),
    Path("/tmp/phase2_stale_cent_extra_nli3.json"),
]
CENTERING_RESULTS_PATH = Path("/tmp/phase2_stale_cent_results.json")
EXPECTED_CENTERING_SHA256 = "47a3ad9044326938d7c716e96884cd3763b641344011f26ede826714a69e5bcd"

MAIN_ARM = "si_pa_oup_tri_graph"
BASE_ARMS = (
    "si_pa_oup_tri_graph",
    "si_pa_oup_con_graph",
    "si_pa_ud_graph",
    "si_pa_ud_tri_graph",
    "si_post_a1.0",
    "nli_absorbing_graph",
)
FROM_U_ARMS = ("ud_from_u", "oup_con_from_u", "oup_tri_from_u")
ABL_ARMS = (
    "oup_tri_wo_4d_probes",
    "oup_tri_wo_bank_centering",
    "oup_tri_wo_directed_graph",
    "oup_con_wo_4d_probes",
    "oup_con_wo_bank_centering",
    "oup_con_wo_directed_graph",
    "wo_nli_absorption",
)
NORM_MODES = ("mean", "median", "max", "spectral", "row_norm", "unscaled_lam25")
NON_MEAN_NORM_MODES = tuple(nm for nm in NORM_MODES if nm != "mean")
NORM_FAMILIES = ("ud", "oup_con", "oup_tri")

# Reference rounded metrics from #14 and #25 for independent cross-check
REF_METRICS_14 = {
    "si_pa_oup_tri_graph": {"r3": 0.4243, "r5": 0.6217, "r10": 0.8607, "ndcg10": 0.8279, "compat3": 187},
    "si_pa_oup_con_graph": {"r3": 0.4234, "r5": 0.6213, "r10": 0.8602, "ndcg10": 0.8277, "compat3": 189},
    "si_pa_ud_graph": {"r3": 0.4202, "r5": 0.6199, "r10": 0.8602, "ndcg10": 0.8265, "compat3": 194},
    "si_post_a1.0": {"r3": 0.4179, "r5": 0.6064, "r10": 0.8458, "ndcg10": 0.8154, "compat3": 200},
    "nli_absorbing_graph": {"r3": 0.4134, "r5": 0.6105, "r10": 0.8490, "ndcg10": 0.8128, "compat3": 212},
}

BASELINE_LABELS = {
    "bm25": "BM25",
    "dense": "BGE Dense",
    "hybrid": "Hybrid (BM25 + Dense RRF)",
    "sparsecl_arguana": "SparseCL (ArguAna)",
    "sparsecl_msmarco": "SparseCL (MS MARCO)",
    "sparsecl_hotpotqa": "SparseCL (HotpotQA)",
}


def pair_key(premise, hypothesis):
    return f"{premise}\t<<<NLI>>>\t{hypothesis}"


def resolve_repo_root(cli_root):
    if cli_root is not None:
        return Path(cli_root).resolve()
    local_root = Path(__file__).resolve().parents[1]
    if (local_root / "memory_retrieval").is_dir():
        return local_root
    return DEFAULT_REPO_ROOT


def compute_initial_u(bank_raw, probes_raw, unit_rows_fn, centered=True):
    bank = unit_rows_fn(bank_raw)
    probes = unit_rows_fn(probes_raw)
    p_mean = probes.mean(axis=0)
    if centered:
        mu = bank.mean(axis=0)
        s = (bank - mu) @ (p_mean - mu)
    else:
        s = bank @ p_mean
    return s - s.min()


def scale_graph(E, mode):
    """Apply scale normalisation to directed excess-similarity graph E."""
    E = np.asarray(E, dtype=np.float64)
    if mode == "zero":
        return np.zeros_like(E), 0.0
    if mode == "unscaled_lam25":
        return E.copy(), UNSCALED_LAMBDA
    deg = E.sum(axis=1)
    active = deg > 0
    if mode == "mean":
        if not np.any(active):
            return E.copy(), ALPHA
        s = float(deg[active].mean())
        return (E / s, ALPHA) if s > EPS else (E.copy(), ALPHA)
    if mode == "median":
        if not np.any(active):
            return E.copy(), ALPHA
        s = float(np.median(deg[active]))
        return (E / s, ALPHA) if s > EPS else (E.copy(), ALPHA)
    if mode == "max":
        s = float(deg.max()) if len(deg) else 0.0
        return (E / s, ALPHA) if s > EPS else (E.copy(), ALPHA)
    if mode == "spectral":
        if not np.any(active):
            return E.copy(), ALPHA
        s = float(np.linalg.svd(E, compute_uv=False)[0])
        return (E / s, ALPHA) if s > EPS else (E.copy(), ALPHA)
    if mode == "row_norm":
        out = np.zeros_like(E)
        out[active] = E[active] / deg[active, None]
        return out, ALPHA
    raise ValueError(f"Unknown scale mode: {mode}")


def solve_stage1(u, E_scaled, alpha, require_fn):
    n = len(u)
    if alpha == 0.0 or not np.any(E_scaled):
        return u.copy()
    lap = np.diag(E_scaled.sum(axis=1)) - E_scaled
    f0 = np.linalg.solve(np.eye(n) + alpha * lap, u)
    require_fn(np.isfinite(f0).all(), "Stage-1 linear solve produced non-finite values")
    return f0


def solve_oup_exact(b, W, alpha):
    """Exact O(M^2) descending greedy OUP fixed-point solver (Theorem 4(i.2)).

    Solves: f_i - alpha * sum_j W_{ij} * max(0, f_j - f_i) = b_i  for i in C_M.
    """
    m = len(b)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    if alpha == 0.0 or not np.any(W):
        return np.asarray(b, dtype=np.float64).copy()
    b = np.asarray(b, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    f = np.zeros(m, dtype=np.float64)
    used = np.zeros(m, dtype=bool)
    num = b.copy()
    den = np.ones(m, dtype=np.float64)
    for _ in range(m):
        est = np.where(used, -np.inf, num / den)
        idx = int(np.argmax(est))
        val = float(est[idx])
        f[idx] = val
        used[idx] = True
        aw = alpha * W[:, idx]
        num += aw * val
        den += aw
    return f


def oup_residual(f, b, W, alpha):
    diff = np.maximum(0.0, f[None, :] - f[:, None])
    lhs = f - alpha * np.sum(W * diff, axis=1)
    return float(np.max(np.abs(lhs - b)))


def solve_ud(b, E_sub, d_sub, alpha):
    m = len(b)
    if alpha == 0.0 or not np.any(E_sub):
        return np.asarray(b, dtype=np.float64).copy()
    up_w = np.maximum(0.0, d_sub[:, None] - d_sub[None, :]) * E_sub
    np.fill_diagonal(up_w, 0.0)
    lap = np.diag(up_w.sum(axis=1)) - up_w
    return np.linalg.solve(np.eye(m) + alpha * lap, b)


def ud_residual(f, b, E_sub, d_sub, alpha):
    m = len(b)
    up_w = np.maximum(0.0, d_sub[:, None] - d_sub[None, :]) * E_sub
    np.fill_diagonal(up_w, 0.0)
    lap = np.diag(up_w.sum(axis=1)) - up_w
    return float(np.max(np.abs((np.eye(m) + alpha * lap) @ f - b)))


def solve_ud_tri(b, E_sub, d_sub, pe_sub, alpha):
    m = len(b)
    if alpha == 0.0 or not np.any(E_sub):
        return np.asarray(b, dtype=np.float64).copy()
    up_w = (1.0 - pe_sub)[:, None] * np.maximum(0.0, d_sub[:, None] - d_sub[None, :]) * E_sub
    np.fill_diagonal(up_w, 0.0)
    lap = np.diag(up_w.sum(axis=1)) - up_w
    return np.linalg.solve(np.eye(m) + alpha * lap, b)


def ud_tri_residual(f, b, E_sub, d_sub, pe_sub, alpha):
    m = len(b)
    up_w = (1.0 - pe_sub)[:, None] * np.maximum(0.0, d_sub[:, None] - d_sub[None, :]) * E_sub
    np.fill_diagonal(up_w, 0.0)
    lap = np.diag(up_w.sum(axis=1)) - up_w
    return float(np.max(np.abs((np.eye(m) + alpha * lap) @ f - b)))


def solve_ud_from_u(u_sub, E_sub, d_sub, alpha, beta):
    m = len(u_sub)
    up_w = np.maximum(0.0, d_sub[:, None] - d_sub[None, :]) * E_sub
    np.fill_diagonal(up_w, 0.0)
    lap = np.diag(up_w.sum(axis=1)) - up_w
    return np.linalg.solve(np.eye(m) + alpha * lap + beta * np.diag(d_sub), u_sub)


def ud_from_u_residual(f, u_sub, E_sub, d_sub, alpha, beta):
    m = len(u_sub)
    up_w = np.maximum(0.0, d_sub[:, None] - d_sub[None, :]) * E_sub
    np.fill_diagonal(up_w, 0.0)
    lap = np.diag(up_w.sum(axis=1)) - up_w
    return float(np.max(np.abs((np.eye(m) + alpha * lap + beta * np.diag(d_sub)) @ f - u_sub)))


def solve_coupled_parw(u, E_raw, d_all, lam=UNSCALED_LAMBDA, beta=BETA):
    n = len(u)
    lap = np.diag(E_raw.sum(axis=1)) - E_raw
    return np.linalg.solve(np.eye(n) + lam * lap + beta * np.diag(d_all), u)


def coupled_residual(f, u, E_raw, d_all, lam=UNSCALED_LAMBDA, beta=BETA):
    n = len(u)
    lap = np.diag(E_raw.sum(axis=1)) - E_raw
    return float(np.max(np.abs((np.eye(n) + lam * lap + beta * np.diag(d_all)) @ f - u)))


def verify_id2label(model_name, require_fn):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
    id2label = {int(k): str(v).strip().lower() for k, v in cfg.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    require_fn(
        set(label2id.keys()) == {"entailment", "neutral", "contradiction"},
        f"Unexpected id2label: {id2label}",
    )
    return id2label, label2id


def load_frozen_nli3_caches(sha256_fn, require_fn):
    merged = {}
    cache_meta = []
    overlap = 0
    max_overlap_diff = 0.0
    for path in FROZEN_NLI3_CACHES:
        require_fn(path.is_file(), f"Missing frozen cache: {path}")
        raw_bytes = path.read_bytes()
        data = json.loads(raw_bytes.decode("utf-8"))
        cache_meta.append({
            "path": str(path),
            "sha256": sha256_fn(path),
            "entries": len(data),
        })
        for k, v in data.items():
            arr = [float(v[0]), float(v[1]), float(v[2])]
            if k in merged:
                overlap += 1
                diff = max(abs(arr[i] - merged[k][i]) for i in range(3))
                if diff > max_overlap_diff:
                    max_overlap_diff = diff
            else:
                merged[k] = arr
    require_fn(max_overlap_diff < 1e-5, f"Frozen cache overlap mismatch: {max_overlap_diff:.3e}")
    return merged, cache_meta, overlap, max_overlap_diff


def validate_simplex_triple(t3, pk, require_fn):
    require_fn(len(t3) == 3, f"Non-3-class entry for {pk[:80]}")
    s = sum(t3)
    for val in t3:
        require_fn(-1e-6 <= val <= 1.0 + 1e-6, f"Probability out of [0,1] for {pk[:80]}: {t3}")
    require_fn(abs(s - 1.0) <= 1e-4, f"Simplex sum != 1 for {pk[:80]}: sum={s}")


def score_missing_nli3_cuda(missing_dict, model_name, id2label, label2id, batch_size=32, max_length=512):
    if not missing_dict:
        return {}, 0.0
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    e_idx = label2id["entailment"]
    n_idx = label2id["neutral"]
    c_idx = label2id["contradiction"]
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
        .to(device="cuda:0", dtype=torch.float32)
        .eval()
    )
    items = sorted(missing_dict.items(), key=lambda kv: len(kv[1][0]) + len(kv[1][1]))
    out = {}
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            premises = [kv[1][0] for kv in chunk]
            hyps = [kv[1][1] for kv in chunk]
            enc = tokenizer(
                premises, hyps, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            enc = {k: v.to("cuda:0") for k, v in enc.items()}
            probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
            for r, (pk, _) in enumerate(chunk):
                p = probs[r]
                out[pk] = [float(p[e_idx]), float(p[n_idx]), float(p[c_idx])]
    return out, time.perf_counter() - t0


def build_archive_report_zh(summary):
    """Minimal self-contained Chinese report saved inside the remote archive dir."""
    def fmt(m):
        return f"{m['r3']*100:.2f}% | {m['r5']*100:.2f}% | {m['r10']*100:.2f}% | {m['ndcg10']:.4f}"

    lines = [
        "# STALE V2 全量 400 场景：SI-PA-OUP-Tri 正式归档评测摘要",
        "",
        f"- 数据口径：统一 STALE V2 全量 400 场景（107,708 条记忆 / 2,218 条金标冲突），不拆分原生/扩增或 T1/T2。",
        f"- 超参数：`alpha={ALPHA}, beta={BETA}, M={TOP_M}, d_tail={D_TAIL}, mean(D_+) eps={EPS}`；NLI `{summary['nli']['model']}`（FP32，三类顺序 `(entailment, neutral, contradiction)`，`id2label={summary['nli']['id2label']}`）。",
        f"- 核验：`pytrec_eval` 全臂最大误差 `{summary['verification']['pytrec_max_err']:.3e}`；OUP 全部臂最大残差 `{summary['verification']['oup_max_residual']:.3e}`；OUP `min(f*-b)={summary['verification']['oup_min_lift']:.3e}`。",
        "",
        "## 主实验表（6 标准基线 + `si_pa_oup_tri_graph`）",
        "",
        "| 方法 | R@3 | R@5 | R@10 | NDCG@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for b in summary["main_table"]["baselines_order"]:
        lines.append(f"| {BASELINE_LABELS[b]} | {fmt(summary['main_table']['rows'][b])} |")
    lines.append(f"| **si_pa_oup_tri_graph** | {fmt(summary['main_table']['rows'][MAIN_ARM])} |")
    dh = summary["dev_hold"][MAIN_ARM]
    lines.append("")
    lines.append(
        f"> 防过拟合与非盲边界：`Dev 30` R@10 `{dh['dev30_r10']*100:.2f}%` / NDCG@10 `{dh['dev30_ndcg10']:.4f}`；"
        f"`Holdout 370` R@10 `{dh['hold370_r10']*100:.2f}%` / NDCG@10 `{dh['hold370_ndcg10']:.4f}`（曾于前期探索中被检视，非盲测集）。"
    )
    lines.append("")
    lines.append("## 机制对比（同一 `SI_a1.0` Stage-1）")
    lines.append("")
    lines.append("| 方法 | R@3 | R@5 | R@10 | NDCG@10 | `compat@3` | `cliff` | `tail@10` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in BASE_ARMS + FROM_U_ARMS:
        m = summary["arms"][a]
        lines.append(
            f"| {a} | {fmt(m)} | {m['compat3']} | {m['cliff_strict_scenes']} | {m['tail_at_10']} |"
        )
    return "\n".join(lines) + "\n"


def run_eval(args):
    t_all = time.perf_counter()
    repo_root = resolve_repo_root(args.repo_root)
    sys.path.insert(0, str(repo_root))
    sys.dont_write_bytecode = True

    from memory_retrieval import bipolar_graph as graph
    from memory_retrieval.baselines import rank
    from memory_retrieval.data import sha256_file, write_json, write_jsonl
    from memory_retrieval.experiment import BASELINES, ranked_row
    from memory_retrieval.nli import DEFAULT_NLI_MODEL
    from scripts import run_stale_v2_400scene_nli_absorbing_eval as nli_eval
    from scripts import run_stale_v2_400scene_state_contrast_ablation as sc_abl
    from scripts import run_stale_v2_400scene_state_contrast_eval as sc_full
    from scripts import run_stale_v2_dev30_state_contrast_fresh as dev_fresh
    from scripts import run_stale_v2_frozen_bank_centrality_eval as checks
    from scripts import run_stale_v2_suite as suite
    from scripts.summarize_stale_v2_paper_evidence import aggregate, holm_adjust, paired_statistics, per_scene_metrics

    cache, require = sc_full.cache, sc_full.require
    output_dir = Path(args.output_dir) if args.output_dir else (cache.EXPERIMENTS / DEFAULT_RUN_NAME)
    cache.require_new_output(output_dir)

    print("[1/6] Loading frozen STALE V2 400-scene inputs, 6 baselines & NLI3 caches...", flush=True)
    datasets, hashes, llm, provenance = sc_full.load_inputs()
    ds_aug = datasets["augmented"]
    require(len(ds_aug.queries) == 400, f"Expected 400 queries, got {len(ds_aug.queries)}")
    require(len(ds_aug.memories) == 107708, f"Expected 107708 memories, got {len(ds_aug.memories)}")
    require(sum(len(g["conflict_old_memory_ids"]) for g in ds_aug.gold) == 2218, "Expected 2218 gold pairs")

    _, encoder, _ = nli_eval.load_verified_state_contrast(datasets, provenance)
    baseline_rows = nli_eval.load_verified_aug_baselines(ds_aug, hashes)
    rewrite_hashes = sc_abl.generic_hashes(ds_aug, llm, encoder, provenance)

    dev_scene_ids = set(dev_fresh.load_locked_dev30()[0].keys())
    all_scene_ids = [q["scenario_id"] for q in ds_aug.queries]
    all_qids = [q["query_id"] for q in ds_aug.queries]
    dev_qids = [q["query_id"] for q in ds_aug.queries if q["scenario_id"] in dev_scene_ids]
    holdout_qids = [q["query_id"] for q in ds_aug.queries if q["scenario_id"] not in dev_scene_ids]
    require(len(dev_scene_ids) == 30 and len(holdout_qids) == 370, "Bad Dev30/Holdout370 split")

    golds_aug = checks.unique_index(ds_aug.gold, "query_id")
    aug_groups = ds_aug.groups()
    q_by_sid = checks.unique_index(ds_aug.queries, "scenario_id")
    compat_ids = {
        m.memory_id for m in ds_aug.memories
        if isinstance(m.source_ref, dict)
        and m.source_ref.get("record_type") == "synthetic"
        and m.source_ref.get("augmentation_group") == "compatible"
    }

    id2label, label2id = verify_id2label(DEFAULT_NLI_MODEL, require)
    print(f"  Verified id2label={id2label}", flush=True)
    nli3, source_cache_meta, cache_overlap, cache_max_ov_diff = load_frozen_nli3_caches(sha256_file, require)
    print(
        f"  Loaded {len(nli3)} frozen NLI3 pairs from {len(source_cache_meta)} caches "
        f"(overlap={cache_overlap}, max_diff={cache_max_ov_diff:.3e})",
        flush=True,
    )

    # Stage 2: Load scene vectors, build graphs & collect exact needed NLI3 pairs
    print("[2/6] Building Stage-1 candidates & checking NLI3 cache coverage...", flush=True)
    scene_data = {}
    missing_pairs = {}
    used_pair_keys = set()

    for sid in all_scene_ids:
        q = q_by_sid[sid]
        qid = q["query_id"]
        docs = [ds_aug.memories[i] for i in aug_groups[sid][0]]
        _, vectors, _, _ = cache.load_scene(
            sc_full.SOURCE / "main", hashes, q, [d.to_dict() for d in docs], golds_aug[qid], llm, encoder
        )
        rewrites = sc_abl.load_rewrites(q, docs, rewrite_hashes, llm, encoder)
        p_raw = vectors["anchored_violation_probes"]
        bank_raw = vectors["memories"]
        E_raw = graph.build_state_contrast_graph(bank_raw, docs)
        u_cent = compute_initial_u(bank_raw, p_raw, dev_fresh.unit_rows, centered=True)
        u_nocent = compute_initial_u(bank_raw, p_raw, dev_fresh.unit_rows, centered=False)
        u_rw = compute_initial_u(bank_raw, rewrites, dev_fresh.unit_rows, centered=True)

        s1_cache = {}
        for nm in NORM_MODES:
            Es, alpha_s = scale_graph(E_raw, nm)
            f0 = solve_stage1(u_cent, Es, alpha_s, require)
            sel = rank(f0, docs)[:TOP_M]
            s1_cache[f"norm_{nm}"] = (Es, alpha_s, f0, sel)
        Es_mean, a_mean = s1_cache["norm_mean"][0], s1_cache["norm_mean"][1]
        for key, u_vec, Es_use, a_use in (
            ("wo_4d", u_rw, Es_mean, a_mean),
            ("wo_center", u_nocent, Es_mean, a_mean),
            ("wo_graph", u_cent, np.zeros_like(E_raw), 0.0),
        ):
            f0 = solve_stage1(u_vec, Es_use, a_use, require)
            sel = rank(f0, docs)[:TOP_M]
            s1_cache[key] = (Es_use, a_use, f0, sel)

        for _, (_, _, _, sel) in s1_cache.items():
            for idx in sel:
                pk = pair_key(q["content"], docs[idx].content)
                used_pair_keys.add(pk)
                if pk not in nli3 and pk not in missing_pairs:
                    missing_pairs[pk] = (q["content"], docs[idx].content)

        scene_data[sid] = {
            "query": q,
            "docs": docs,
            "E_raw": E_raw,
            "u_cent": u_cent,
            "u_nocent": u_nocent,
            "u_rw": u_rw,
            "s1": s1_cache,
        }

    new_probs, nli_wall = score_missing_nli3_cuda(missing_pairs, DEFAULT_NLI_MODEL, id2label, label2id)
    if new_probs:
        nli3.update(new_probs)
    print(
        f"  Used unique NLI3 pairs={len(used_pair_keys)}; newly scored={len(new_probs)} in {nli_wall:.2f}s",
        flush=True,
    )

    # Validate simplex on every single used pair
    used_nli3_scores = {}
    for pk in sorted(used_pair_keys):
        t3 = nli3[pk]
        validate_simplex_triple(t3, pk, require)
        used_nli3_scores[pk] = t3

    def get_probs_for_sel(q_text, docs, sel):
        pe = np.empty(len(sel), dtype=np.float64)
        pn = np.empty(len(sel), dtype=np.float64)
        pc = np.empty(len(sel), dtype=np.float64)
        for pos, idx in enumerate(sel):
            t3 = used_nli3_scores[pair_key(q_text, docs[idx].content)]
            pe[pos], pn[pos], pc[pos] = t3[0], t3[1], t3[2]
        return pe, pn, pc

    # Stage 3: Solve all arms, track per-arm residuals, strict cliff & tail@10, and node-level theorem diagnostics
    print("[3/6] Solving all arms & computing node-level Theorem 1-5 diagnostics...", flush=True)
    rows = defaultdict(list)
    tail_at_10 = defaultdict(int)
    cliff_strict_scenes = defaultdict(int)
    cliff_strict_1e12_scenes = defaultdict(int)
    per_arm_max_resid = defaultdict(float)
    per_arm_min_lift = defaultdict(lambda: float("inf"))
    stage2_times_ms = defaultdict(list)

    role_probs = defaultdict(list)
    pullback_gold_hit = defaultdict(lambda: {"n": 0, "lt999": 0, "min": float("inf"), "sum": 0.0})
    pullback_all = defaultdict(lambda: {"n": 0, "lt999": 0, "min": float("inf"), "sum": 0.0})
    paradox_stats = {
        a: {"n": 0, "neg_1e12": 0, "neg_1e4": 0, "min_delta": float("inf"), "max_delta": -float("inf")}
        for a in ("si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph", "si_pa_oup_tri_prop")
    }
    dom_stats = {"n": 0, "min_diff": float("inf"), "sum_diff": 0.0, "gt_1e6": 0, "lt_m1e12": 0}
    uphill_lift = {
        a: {
            r: {"n": 0, "sum_ratio": 0.0, "gt1001": 0, "top3_in": 0, "top3_out": 0}
            for r in ("gold_missed", "gold_hit", "compatible", "other")
        }
        for a in ("si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph")
    }
    scene_sep_records = []
    bcut_upper = []
    bcut_upper_tri = []
    raw_active_means = []

    def record_arm(name, q, docs, scores, sel_arr, sel_set, tail_mask, resid=None, min_lift=None):
        rr = ranked_row(q, docs, name, scores)
        rows[name].append(rr)
        tail_at_10[name] += sum(1 for c in rr["ranked_candidates"][:10] if c["memory_id"] not in sel_set)
        if np.any(tail_mask) and len(sel_arr) > 0:
            max_tail = float(scores[tail_mask].max())
            min_head = float(scores[sel_arr].min())
            if max_tail > min_head:
                cliff_strict_scenes[name] += 1
            if max_tail > min_head + 1e-12:
                cliff_strict_1e12_scenes[name] += 1
        if resid is not None:
            per_arm_max_resid[name] = max(per_arm_max_resid[name], float(resid))
        if min_lift is not None:
            per_arm_min_lift[name] = min(per_arm_min_lift[name], float(min_lift))
        return rr

    for sid in all_scene_ids:
        sd = scene_data[sid]
        q = sd["query"]
        qid = q["query_id"]
        docs = sd["docs"]
        n_docs = len(docs)
        E_raw = sd["E_raw"]
        u_cent = sd["u_cent"]
        raw_deg = E_raw.sum(axis=1)
        raw_act_mean = float(raw_deg[raw_deg > 0].mean()) if np.any(raw_deg > 0) else 0.0
        raw_active_means.append(raw_act_mean)

        gold_info = golds_aug[qid]["target_details"]
        gold_ids = set(golds_aug[qid]["conflict_old_memory_ids"])
        off_ids = {mid for mid, info in gold_info.items() if info.get("source") == "stale_native"}

        # Standard SI (mean) Stage 1
        Es, alpha_s, f0, sel = sd["s1"]["norm_mean"]
        sel_arr = np.asarray(sel, dtype=np.intp)
        sel_set = {docs[i].memory_id for i in sel}
        tail_mask = np.ones(n_docs, dtype=bool)
        tail_mask[sel_arr] = False
        pe_m, pn_m, pc_m = get_probs_for_sel(q["content"], docs, sel)
        d_m = 1.0 - pc_m
        d_all = np.full(n_docs, D_TAIL, dtype=np.float64)
        d_all[sel_arr] = d_m
        f_post_all = f0 / (1.0 + BETA * d_all)
        b_m = f_post_all[sel_arr]
        sub_E = Es[np.ix_(sel_arr, sel_arr)]
        W_con = pc_m[None, :] * sub_E
        W_tri = (1.0 - pe_m)[:, None] * pc_m[None, :] * sub_E

        if np.any(tail_mask):
            cut_row = Es[np.ix_(sel_arr, np.flatnonzero(tail_mask))].sum(axis=1)
            bcut_upper.append(float(cut_row.max()))
            bcut_upper_tri.append(float(((1.0 - pe_m) * cut_row).max()))
        else:
            bcut_upper.append(0.0)
            bcut_upper_tri.append(0.0)

        # 1) SI_post_a1.0
        rr_post = record_arm("si_post_a1.0", q, docs, f_post_all, sel_arr, sel_set, tail_mask)
        post_top3 = {c["memory_id"] for c in rr_post["ranked_candidates"][:3]}

        # 2) SI-PA-UD
        t0 = time.perf_counter()
        f_ud_m = solve_ud(b_m, sub_E, d_m, ALPHA)
        stage2_times_ms["si_pa_ud_graph"].append((time.perf_counter() - t0) * 1000.0)
        res_ud = ud_residual(f_ud_m, b_m, sub_E, d_m, ALPHA)
        f_ud_all = f_post_all.copy(); f_ud_all[sel_arr] = f_ud_m
        rr_ud = record_arm("si_pa_ud_graph", q, docs, f_ud_all, sel_arr, sel_set, tail_mask, resid=res_ud)

        # 3) SI-PA-UD-Tri
        t0 = time.perf_counter()
        f_udt_m = solve_ud_tri(b_m, sub_E, d_m, pe_m, ALPHA)
        stage2_times_ms["si_pa_ud_tri_graph"].append((time.perf_counter() - t0) * 1000.0)
        res_udt = ud_tri_residual(f_udt_m, b_m, sub_E, d_m, pe_m, ALPHA)
        f_udt_all = f_post_all.copy(); f_udt_all[sel_arr] = f_udt_m
        rr_udt = record_arm("si_pa_ud_tri_graph", q, docs, f_udt_all, sel_arr, sel_set, tail_mask, resid=res_udt)

        # 4) SI-PA-OUP-Con
        t0 = time.perf_counter()
        f_oc_m = solve_oup_exact(b_m, W_con, ALPHA)
        stage2_times_ms["si_pa_oup_con_graph"].append((time.perf_counter() - t0) * 1000.0)
        res_oc = oup_residual(f_oc_m, b_m, W_con, ALPHA)
        lift_oc = float((f_oc_m - b_m).min())
        require(res_oc < 1e-12, f"OUP-Con residual {res_oc} on {sid}")
        require(lift_oc >= -1e-12, f"OUP-Con lift {lift_oc} on {sid}")
        f_oc_all = f_post_all.copy(); f_oc_all[sel_arr] = f_oc_m
        rr_oc = record_arm("si_pa_oup_con_graph", q, docs, f_oc_all, sel_arr, sel_set, tail_mask, resid=res_oc, min_lift=lift_oc)

        # 5) SI-PA-OUP-Tri (MAIN)
        t0 = time.perf_counter()
        f_ot_m = solve_oup_exact(b_m, W_tri, ALPHA)
        stage2_times_ms["si_pa_oup_tri_graph"].append((time.perf_counter() - t0) * 1000.0)
        res_ot = oup_residual(f_ot_m, b_m, W_tri, ALPHA)
        lift_ot = float((f_ot_m - b_m).min())
        require(res_ot < 1e-12, f"OUP-Tri residual {res_ot} on {sid}")
        require(lift_ot >= -1e-12, f"OUP-Tri lift {lift_ot} on {sid}")
        f_ot_all = f_post_all.copy(); f_ot_all[sel_arr] = f_ot_m
        rr_ot = record_arm("si_pa_oup_tri_graph", q, docs, f_ot_all, sel_arr, sel_set, tail_mask, resid=res_ot, min_lift=lift_ot)

        # 6) nli_absorbing_graph (coupled unscaled PARW, lam=2.5)
        _, _, f0_un, sel_un = sd["s1"]["norm_unscaled_lam25"]
        sel_un_arr = np.asarray(sel_un, dtype=np.intp)
        sel_un_set = {docs[i].memory_id for i in sel_un}
        tail_un_mask = np.ones(n_docs, dtype=bool)
        tail_un_mask[sel_un_arr] = False
        _, _, pc_un = get_probs_for_sel(q["content"], docs, sel_un)
        d_un = np.full(n_docs, D_TAIL, dtype=np.float64)
        d_un[sel_un_arr] = 1.0 - pc_un
        f_nli_abs = solve_coupled_parw(u_cent, E_raw, d_un, lam=UNSCALED_LAMBDA, beta=BETA)
        res_abs = coupled_residual(f_nli_abs, u_cent, E_raw, d_un, lam=UNSCALED_LAMBDA, beta=BETA)
        f_post_un = f0_un / (1.0 + BETA * d_un)
        record_arm("nli_absorbing_graph", q, docs, f_nli_abs, sel_un_arr, sel_un_set, tail_un_mask, resid=res_abs)

        # 4-module ablations for OUP-Tri & OUP-Con
        for abl_key, abl_suffix in (("wo_4d", "wo_4d_probes"), ("wo_center", "wo_bank_centering"), ("wo_graph", "wo_directed_graph")):
            Es_a, alpha_a, f0_a, sel_a = sd["s1"][abl_key]
            sa = np.asarray(sel_a, dtype=np.intp)
            sa_set = {docs[i].memory_id for i in sel_a}
            ta_mask = np.ones(n_docs, dtype=bool)
            ta_mask[sa] = False
            pe_a, _, pc_a = get_probs_for_sel(q["content"], docs, sel_a)
            d_a = np.full(n_docs, D_TAIL, dtype=np.float64)
            d_a[sa] = 1.0 - pc_a
            fp_a = f0_a / (1.0 + BETA * d_a)
            sub_Ea = Es_a[np.ix_(sa, sa)]
            W_con_a = pc_a[None, :] * sub_Ea
            W_tri_a = (1.0 - pe_a)[:, None] * pc_a[None, :] * sub_Ea
            f_oc_a = solve_oup_exact(fp_a[sa], W_con_a, alpha_a)
            f_ot_a = solve_oup_exact(fp_a[sa], W_tri_a, alpha_a)
            res_oca = oup_residual(f_oc_a, fp_a[sa], W_con_a, alpha_a)
            res_ota = oup_residual(f_ot_a, fp_a[sa], W_tri_a, alpha_a)
            lift_oca = float((f_oc_a - fp_a[sa]).min())
            lift_ota = float((f_ot_a - fp_a[sa]).min())
            require(res_oca < 1e-12 and res_ota < 1e-12, f"Ablation OUP residual fail on {sid}/{abl_key}")
            require(lift_oca >= -1e-12 and lift_ota >= -1e-12, f"Ablation OUP lift fail on {sid}/{abl_key}")
            foc_full = fp_a.copy(); foc_full[sa] = f_oc_a
            fot_full = fp_a.copy(); fot_full[sa] = f_ot_a
            record_arm(f"oup_con_{abl_suffix}", q, docs, foc_full, sa, sa_set, ta_mask, resid=res_oca, min_lift=lift_oca)
            record_arm(f"oup_tri_{abl_suffix}", q, docs, fot_full, sa, sa_set, ta_mask, resid=res_ota, min_lift=lift_ota)
        record_arm("wo_nli_absorption", q, docs, f0, sel_arr, sel_set, tail_mask)

        # Reset-to-u ablations (Theorem 2(b.2)), tail frozen at f_post_all
        u_sub = u_cent[sel_arr]
        b_from_u = u_sub / (1.0 + BETA * d_m)
        f_uu = solve_ud_from_u(u_sub, sub_E, d_m, ALPHA, BETA)
        f_uoc = solve_oup_exact(b_from_u, W_con, ALPHA)
        f_uot = solve_oup_exact(b_from_u, W_tri, ALPHA)
        res_uu = ud_from_u_residual(f_uu, u_sub, sub_E, d_m, ALPHA, BETA)
        res_uoc = oup_residual(f_uoc, b_from_u, W_con, ALPHA)
        res_uot = oup_residual(f_uot, b_from_u, W_tri, ALPHA)
        lift_uoc = float((f_uoc - b_from_u).min())
        lift_uot = float((f_uot - b_from_u).min())
        require(res_uoc < 1e-12 and res_uot < 1e-12, f"from-u OUP residual fail on {sid}")
        require(lift_uoc >= -1e-12 and lift_uot >= -1e-12, f"from-u OUP lift fail on {sid}")
        fu_ud = f_post_all.copy(); fu_ud[sel_arr] = f_uu
        fu_oc = f_post_all.copy(); fu_oc[sel_arr] = f_uoc
        fu_ot = f_post_all.copy(); fu_ot[sel_arr] = f_uot
        record_arm("ud_from_u", q, docs, fu_ud, sel_arr, sel_set, tail_mask, resid=res_uu)
        record_arm("oup_con_from_u", q, docs, fu_oc, sel_arr, sel_set, tail_mask, resid=res_uoc, min_lift=lift_uoc)
        record_arm("oup_tri_from_u", q, docs, fu_ot, sel_arr, sel_set, tail_mask, resid=res_uot, min_lift=lift_uot)

        # Scale normalisations (non-mean; mean reuses the exact BASE_ARMS arrays)
        for nm in NON_MEAN_NORM_MODES:
            Es_n, alpha_n, f0_n, sel_n = sd["s1"][f"norm_{nm}"]
            sn = np.asarray(sel_n, dtype=np.intp)
            sn_set = {docs[i].memory_id for i in sel_n}
            tn_mask = np.ones(n_docs, dtype=bool)
            tn_mask[sn] = False
            pe_n, _, pc_n = get_probs_for_sel(q["content"], docs, sel_n)
            d_n = 1.0 - pc_n
            d_all_n = np.full(n_docs, D_TAIL, dtype=np.float64)
            d_all_n[sn] = d_n
            fp_n = f0_n / (1.0 + BETA * d_all_n)
            sub_En = Es_n[np.ix_(sn, sn)]
            Wn_con = pc_n[None, :] * sub_En
            Wn_tri = (1.0 - pe_n)[:, None] * pc_n[None, :] * sub_En
            f_ud_nm = solve_ud(fp_n[sn], sub_En, d_n, alpha_n)
            f_oc_nm = solve_oup_exact(fp_n[sn], Wn_con, alpha_n)
            f_ot_nm = solve_oup_exact(fp_n[sn], Wn_tri, alpha_n)
            res_udn = ud_residual(f_ud_nm, fp_n[sn], sub_En, d_n, alpha_n)
            res_ocn = oup_residual(f_oc_nm, fp_n[sn], Wn_con, alpha_n)
            res_otn = oup_residual(f_ot_nm, fp_n[sn], Wn_tri, alpha_n)
            lift_ocn = float((f_oc_nm - fp_n[sn]).min())
            lift_otn = float((f_ot_nm - fp_n[sn]).min())
            require(res_ocn < 1e-12 and res_otn < 1e-12, f"Norm {nm} OUP residual fail on {sid}")
            require(lift_ocn >= -1e-12 and lift_otn >= -1e-12, f"Norm {nm} OUP lift fail on {sid}")
            f_ud_n = fp_n.copy(); f_ud_n[sn] = f_ud_nm
            f_oc_n = fp_n.copy(); f_oc_n[sn] = f_oc_nm
            f_ot_n = fp_n.copy(); f_ot_n[sn] = f_ot_nm
            record_arm(f"norm_{nm}_ud", q, docs, f_ud_n, sn, sn_set, tn_mask, resid=res_udn)
            record_arm(f"norm_{nm}_oup_con", q, docs, f_oc_n, sn, sn_set, tn_mask, resid=res_ocn, min_lift=lift_ocn)
            record_arm(f"norm_{nm}_oup_tri", q, docs, f_ot_n, sn, sn_set, tn_mask, resid=res_otn, min_lift=lift_otn)

        # Node-level Theorem 1-5 diagnostics (12,000 Top-30 candidates on standard SI_a1.0)
        top3_maps = {
            "si_pa_ud_graph": {c["memory_id"] for c in rr_ud["ranked_candidates"][:3]},
            "si_pa_ud_tri_graph": {c["memory_id"] for c in rr_udt["ranked_candidates"][:3]},
            "si_pa_oup_con_graph": {c["memory_id"] for c in rr_oc["ranked_candidates"][:3]},
            "si_pa_oup_tri_graph": {c["memory_id"] for c in rr_ot["ranked_candidates"][:3]},
        }
        arm_m_scores = {
            "si_pa_ud_graph": f_ud_m,
            "si_pa_ud_tri_graph": f_udt_m,
            "si_pa_oup_con_graph": f_oc_m,
            "si_pa_oup_tri_graph": f_ot_m,
        }
        gold_vals = {k: [] for k in ("nli_absorbing_graph", "si_post_a1.0", "si_pa_ud_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph")}
        compat_vals = {k: [] for k in gold_vals}

        # Pullback on nli_absorbing_graph's own Top-30
        for idx in sel_un:
            mid = docs[idx].memory_id
            fp_v = f_post_un[idx]
            if fp_v > 0:
                ratio = float(f_nli_abs[idx] / fp_v)
                pb_a = pullback_all["nli_absorbing_graph"]
                pb_a["n"] += 1
                pb_a["lt999"] += int(ratio < 0.999)
                pb_a["min"] = min(pb_a["min"], ratio)
                pb_a["sum"] += ratio
                if mid in gold_ids and d_un[idx] < 0.5:
                    pb_g = pullback_gold_hit["nli_absorbing_graph"]
                    pb_g["n"] += 1
                    pb_g["lt999"] += int(ratio < 0.999)
                    pb_g["min"] = min(pb_g["min"], ratio)
                    pb_g["sum"] += ratio

        for pos, idx in enumerate(sel):
            mid = docs[idx].memory_id
            p3 = [float(pe_m[pos]), float(pn_m[pos]), float(pc_m[pos])]
            is_gold = mid in gold_ids
            is_compat = (not is_gold) and (mid in compat_ids)
            if is_gold:
                sub_role = "gold_hit" if d_m[pos] < 0.5 else "gold_missed"
                role_probs[sub_role].append(p3)
                role_probs["gold_official" if mid in off_ids else "gold_synthetic"].append(p3)
                gold_vals["nli_absorbing_graph"].append(float(f_nli_abs[idx]))
                gold_vals["si_post_a1.0"].append(float(b_m[pos]))
                gold_vals["si_pa_ud_graph"].append(float(f_ud_m[pos]))
                gold_vals["si_pa_oup_con_graph"].append(float(f_oc_m[pos]))
                gold_vals["si_pa_oup_tri_graph"].append(float(f_ot_m[pos]))
            elif is_compat:
                sub_role = "compatible"
                role_probs["compatible"].append(p3)
                compat_vals["nli_absorbing_graph"].append(float(f_nli_abs[idx]))
                compat_vals["si_post_a1.0"].append(float(b_m[pos]))
                compat_vals["si_pa_ud_graph"].append(float(f_ud_m[pos]))
                compat_vals["si_pa_oup_con_graph"].append(float(f_oc_m[pos]))
                compat_vals["si_pa_oup_tri_graph"].append(float(f_ot_m[pos]))
            else:
                sub_role = "other"
                role_probs["other"].append(p3)

            # Corollary 2: pointwise dominance f^{OUP-Con} >= f^{UD}
            diff_dom = float(f_oc_m[pos] - f_ud_m[pos])
            dom_stats["n"] += 1
            dom_stats["min_diff"] = min(dom_stats["min_diff"], diff_dom)
            dom_stats["sum_diff"] += diff_dom
            dom_stats["gt_1e6"] += int(diff_dom > 1e-6)
            dom_stats["lt_m1e12"] += int(diff_dom < -1e-12)

            for aname, scores_m in arm_m_scores.items():
                if b_m[pos] > 0:
                    ratio = float(scores_m[pos] / b_m[pos])
                    pb_a = pullback_all[aname]
                    pb_a["n"] += 1
                    pb_a["lt999"] += int(ratio < 0.999)
                    pb_a["min"] = min(pb_a["min"], ratio)
                    pb_a["sum"] += ratio
                    if is_gold and d_m[pos] < 0.5:
                        pb_g = pullback_gold_hit[aname]
                        pb_g["n"] += 1
                        pb_g["lt999"] += int(ratio < 0.999)
                        pb_g["min"] = min(pb_g["min"], ratio)
                        pb_g["sum"] += ratio
                    ul = uphill_lift[aname][sub_role]
                    ul["n"] += 1
                    ul["sum_ratio"] += ratio
                    ul["gt1001"] += int(ratio > 1.001)
                ul = uphill_lift[aname][sub_role]
                if (mid in top3_maps[aname]) and (mid not in post_top3):
                    ul["top3_in"] += 1
                if (mid not in top3_maps[aname]) and (mid in post_top3):
                    ul["top3_out"] += 1

            # Theorem 3(b): single-node perturbation P_con -> min(1, P_con + 0.05)
            if pc_m[pos] < 1.0 - 1e-12:
                new_pc = min(1.0, pc_m[pos] + 0.05)
                pc_p = pc_m.copy(); pc_p[pos] = new_pc
                d_p = 1.0 - pc_p
                b_p = f0[sel_arr] / (1.0 + BETA * d_p)
                pe_fix = pe_m.copy()
                pe_prop = pe_m.copy()
                rem = 1.0 - pc_m[pos]
                pe_prop[pos] = max(0.0, pe_m[pos] * (1.0 - new_pc) / rem) if rem > 1e-12 else 0.0
                deltas = {
                    "si_pa_ud_graph": float(solve_ud(b_p, sub_E, d_p, ALPHA)[pos] - f_ud_m[pos]),
                    "si_pa_ud_tri_graph": float(solve_ud_tri(b_p, sub_E, d_p, pe_fix, ALPHA)[pos] - f_udt_m[pos]),
                    "si_pa_oup_con_graph": float(solve_oup_exact(b_p, pc_p[None, :] * sub_E, ALPHA)[pos] - f_oc_m[pos]),
                    "si_pa_oup_tri_graph": float(solve_oup_exact(b_p, (1.0 - pe_fix)[:, None] * pc_p[None, :] * sub_E, ALPHA)[pos] - f_ot_m[pos]),
                    "si_pa_oup_tri_prop": float(solve_oup_exact(b_p, (1.0 - pe_prop)[:, None] * pc_p[None, :] * sub_E, ALPHA)[pos] - f_ot_m[pos]),
                }
                for ak, dv in deltas.items():
                    ps_d = paradox_stats[ak]
                    ps_d["n"] += 1
                    ps_d["neg_1e12"] += int(dv < -1e-12)
                    ps_d["neg_1e4"] += int(dv < -1e-4)
                    ps_d["min_delta"] = min(ps_d["min_delta"], dv)
                    ps_d["max_delta"] = max(ps_d["max_delta"], dv)

        if gold_vals["si_pa_ud_graph"] and compat_vals["si_pa_ud_graph"]:
            gaps = {k: float(np.mean(gold_vals[k]) - np.mean(compat_vals[k])) for k in gold_vals}
            scene_sep_records.append((raw_act_mean, gaps))

    require(dom_stats["lt_m1e12"] == 0, f"Corollary 2 violated: {dom_stats['lt_m1e12']} times")

    # Stage 4: pytrec_eval verification across ALL baselines + eval arms
    print("[4/6] Running pytrec_eval exactness check across all baselines & eval arms...", flush=True)
    all_eval_rows = {**baseline_rows, **dict(rows)}
    pytrec_err, pytrec_per_arm = nli_eval.verify_pytrec_exact(ds_aug, all_eval_rows)
    require(pytrec_err < 1e-12, f"pytrec_eval mismatch: {pytrec_err:.3e}")
    print(f"  pytrec_eval max abs error across {len(all_eval_rows)} arms = {pytrec_err:.3e}", flush=True)

    per = per_scene_metrics(ds_aug, all_eval_rows)
    agg_all = aggregate(per, all_qids)
    agg_dev = aggregate(per, dev_qids)
    agg_hold = aggregate(per, holdout_qids)

    def summarize_arm(a):
        m = agg_all[a]
        is_no_nli = (a == "wo_nli_absorption")
        return {
            "r3": m["recall3"],
            "r5": m["recall5"],
            "r10": m["recall10"],
            "ndcg10": m["ndcg10"],
            "hits3": m["hits3"],
            "hits5": m["hits5"],
            "hits10": m["hits10"],
            "targets": m["targets"],
            "official10": m["native_hits10"],
            "synthetic10": m["synthetic_hits10"],
            "compat3": nli_eval.compatible_at_k(ds_aug, all_eval_rows[a], 3, all_qids),
            "compat5": nli_eval.compatible_at_k(ds_aug, all_eval_rows[a], 5, all_qids),
            "compat10": m["compatible10"],
            "other10": m["nongold10"] - m["compatible10"],
            "cliff_strict_scenes": None if (is_no_nli or a in BASELINES) else cliff_strict_scenes[a],
            "cliff_strict_1e12_scenes": None if (is_no_nli or a in BASELINES) else cliff_strict_1e12_scenes[a],
            "tail_at_10": None if (is_no_nli or a in BASELINES) else tail_at_10[a],
            "max_residual": per_arm_max_resid[a] if a in per_arm_max_resid else None,
            "min_lift_vs_b": per_arm_min_lift[a] if a in per_arm_min_lift else None,
        }

    def pair_stats(ref, base):
        ps = paired_statistics(per, all_qids, contrasts=((ref, base),))[0]
        return {
            "ref": ref,
            "base": base,
            "dR3_pp": (agg_all[ref]["recall3"] - agg_all[base]["recall3"]) * 100.0,
            "dR5_pp": (agg_all[ref]["recall5"] - agg_all[base]["recall5"]) * 100.0,
            "dR10_pp": ps["delta_recall10"] * 100.0,
            "dR10_ci95_pp": [x * 100.0 for x in ps["recall10_ci95"]],
            "dhits10": agg_all[ref]["hits10"] - agg_all[base]["hits10"],
            "dNDCG10": ps["delta_ndcg10"],
            "dNDCG10_ci95": ps["ndcg10_ci95"],
            "wilcoxon_p": ps["wilcoxon_p_ndcg"],
            "W": ps["wins"],
            "T": ps["ties"],
            "L": ps["losses"],
        }

    def with_holm(stat_list):
        adj = holm_adjust([s["wilcoxon_p"] for s in stat_list])
        for s, hp in zip(stat_list, adj):
            s["holm_p"] = hp
        return stat_list

    # Map norm_mean_* aliases to the exact BASE_ARMS arrays for unified tables
    norm_alias = {
        "ud": lambda nm: "si_pa_ud_graph" if nm == "mean" else f"norm_{nm}_ud",
        "oup_con": lambda nm: "si_pa_oup_con_graph" if nm == "mean" else f"norm_{nm}_oup_con",
        "oup_tri": lambda nm: "si_pa_oup_tri_graph" if nm == "mean" else f"norm_{nm}_oup_tri",
    }

    arms_summary = {a: summarize_arm(a) for a in all_eval_rows}

    # Verify against #14 reference numbers (print honest mismatch if any!)
    mismatches_14 = []
    for arm, ref in REF_METRICS_14.items():
        got = arms_summary[arm]
        for k in ("r3", "r5", "r10", "ndcg10"):
            if abs(round(got[k], 4) - ref[k]) > 1e-4:
                mismatches_14.append(f"{arm}.{k}: got={got[k]:.4f} ref={ref[k]:.4f}")
        if got["compat3"] != ref["compat3"]:
            mismatches_14.append(f"{arm}.compat3: got={got['compat3']} ref={ref['compat3']}")
    print(f"  #14 cross-check mismatches: {mismatches_14 if mismatches_14 else 'NONE (exact match)'}", flush=True)

    # Centering boundary summary from data-auditor's verified JSON (with SHA256 check)
    cent_summary = None
    cent_mismatches = []
    if CENTERING_RESULTS_PATH.is_file():
        cent_sha = sha256_file(CENTERING_RESULTS_PATH)
        require(
            cent_sha == EXPECTED_CENTERING_SHA256,
            f"Centering JSON SHA256 mismatch: {cent_sha} != {EXPECTED_CENTERING_SHA256}",
        )
        cent_raw = json.loads(CENTERING_RESULTS_PATH.read_text(encoding="utf-8"))
        keep_ops = ("raw", "hara_g1", "orth_mu", "ols_cov", "ols_cov_clip", "ols_cov_cap1", "norm_pbar", "whiten_top1", "hara_plus_top1", "local_k", "local_top30")
        cent_summary = {
            "source_path": str(CENTERING_RESULTS_PATH),
            "source_sha256": cent_sha,
            "anatomy_all": cent_raw["anatomy"]["all"],
            "anatomy_win": cent_raw["anatomy"]["hara_win"],
            "anatomy_tie": cent_raw["anatomy"]["hara_tie"],
            "anatomy_loss": cent_raw["anatomy"]["hara_loss"],
            "e2e_oup_tri": {op: cent_raw["e2e_oup_tri"][op] for op in keep_ops},
            "vs_hara_oup_tri": [x for x in cent_raw["vs_hara_oup_tri"] if x["ref"] in keep_ops],
            "vs_raw_oup_tri": [x for x in cent_raw["vs_raw_oup_tri"] if x["ref"] in keep_ops],
            "oracle_s0_mean_ndcg10": cent_raw["oracle_s0_mean_ndcg10"],
            "stage0_screen": {k: cent_raw["stage0_screen"][k] for k in ("raw", "hara_g1", "orth_mu", "ols_cov", "local_k", "local_top30")},
            "stage1_screen": {k: cent_raw["stage1_screen"][k] for k in ("raw", "hara_g1", "orth_mu", "ols_cov", "local_k", "local_top30")},
        }
        # Cross-check hara_g1 and raw against our fresh run
        for op, our_arm in (("hara_g1", "si_pa_oup_tri_graph"), ("raw", "oup_tri_wo_bank_centering")):
            c_m = cent_raw["e2e_oup_tri"][op]
            g_m = arms_summary[our_arm]
            for k in ("r3", "r5", "r10", "ndcg10"):
                if abs(c_m[k] - g_m[k]) > 1e-9:
                    cent_mismatches.append(f"{op}.{k}: cent={c_m[k]} fresh={g_m[k]}")
            if c_m["compat3"] != g_m["compat3"]:
                cent_mismatches.append(f"{op}.compat3: cent={c_m['compat3']} fresh={g_m['compat3']}")
        print(f"  #25 centering JSON SHA256 OK; cross-check mismatches: {cent_mismatches if cent_mismatches else 'NONE'}", flush=True)

    # Paired stats tables
    h2h_vs_post = with_holm([pair_stats(a, "si_post_a1.0") for a in BASE_ARMS if a != "si_post_a1.0"])
    h2h_vs_old = with_holm([pair_stats(a, "nli_absorbing_graph") for a in BASE_ARMS if a != "nli_absorbing_graph"])
    h2h_vs_ud = with_holm([pair_stats(a, "si_pa_ud_graph") for a in ("si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph")])
    from_u_stats = with_holm([
        pair_stats("si_pa_ud_graph", "ud_from_u"),
        pair_stats("si_pa_oup_con_graph", "oup_con_from_u"),
        pair_stats("si_pa_oup_tri_graph", "oup_tri_from_u"),
    ])
    abl_stats = {
        "si_pa_oup_tri_graph": with_holm([
            pair_stats("si_pa_oup_tri_graph", k)
            for k in ("oup_tri_wo_4d_probes", "oup_tri_wo_bank_centering", "oup_tri_wo_directed_graph", "wo_nli_absorption")
        ]),
        "si_pa_oup_con_graph": with_holm([
            pair_stats("si_pa_oup_con_graph", k)
            for k in ("oup_con_wo_4d_probes", "oup_con_wo_bank_centering", "oup_con_wo_directed_graph", "wo_nli_absorption")
        ]),
    }
    norm_table = {}
    norm_stats = {}
    for fam in NORM_FAMILIES:
        norm_table[fam] = {nm: arms_summary[norm_alias[fam](nm)] for nm in NORM_MODES}
        norm_stats[fam] = with_holm([
            pair_stats(norm_alias[fam]("mean"), norm_alias[fam](nm))
            for nm in NON_MEAN_NORM_MODES
        ])

    dev_hold = {
        a: {
            "dev30_r3": agg_dev[a]["recall3"],
            "dev30_r5": agg_dev[a]["recall5"],
            "dev30_r10": agg_dev[a]["recall10"],
            "dev30_hits10": agg_dev[a]["hits10"],
            "dev30_targets": agg_dev[a]["targets"],
            "dev30_ndcg10": agg_dev[a]["ndcg10"],
            "hold370_r3": agg_hold[a]["recall3"],
            "hold370_r5": agg_hold[a]["recall5"],
            "hold370_r10": agg_hold[a]["recall10"],
            "hold370_hits10": agg_hold[a]["hits10"],
            "hold370_targets": agg_hold[a]["targets"],
            "hold370_ndcg10": agg_hold[a]["ndcg10"],
        }
        for a in ("si_pa_oup_tri_graph", "si_pa_oup_con_graph", "si_pa_ud_graph", "si_post_a1.0", "nli_absorbing_graph")
    }

    # Format diagnostics
    role_summary = {}
    for role, vals in role_probs.items():
        arr = np.asarray(vals, dtype=np.float64)
        role_summary[role] = {
            "count": len(arr),
            "ent": {"mean": float(arr[:, 0].mean()), "median": float(np.median(arr[:, 0])), "std": float(arr[:, 0].std())},
            "neu": {"mean": float(arr[:, 1].mean()), "median": float(np.median(arr[:, 1])), "std": float(arr[:, 1].std())},
            "con": {"mean": float(arr[:, 2].mean()), "median": float(np.median(arr[:, 2])), "std": float(arr[:, 2].std())},
        }

    def fmt_pb(d):
        return {
            "n": d["n"],
            "lt999": d["lt999"],
            "pct_lt999": (100.0 * d["lt999"] / d["n"]) if d["n"] else 0.0,
            "min": d["min"] if d["n"] else None,
            "mean": (d["sum"] / d["n"]) if d["n"] else None,
        }

    uphill_summary = {
        aname: {
            r: {
                "n": v["n"],
                "mean_ratio": (v["sum_ratio"] / v["n"]) if v["n"] else None,
                "pct_gt1001": (100.0 * v["gt1001"] / v["n"]) if v["n"] else 0.0,
                "top3_in": v["top3_in"],
                "top3_out": v["top3_out"],
            }
            for r, v in roles_d.items()
        }
        for aname, roles_d in uphill_lift.items()
    }

    d_vals = np.array([r[0] for r in scene_sep_records])
    qs = np.quantile(d_vals, [0.0, 0.25, 0.5, 0.75, 1.0])
    dout_bins = []
    for bi in range(4):
        lo, hi = qs[bi], qs[bi + 1]
        bucket = [r[1] for r in scene_sep_records if (lo <= r[0] < hi if bi < 3 else lo <= r[0] <= hi)]
        if bucket:
            dout_bins.append({
                "quartile": f"Q{bi+1}",
                "range": [float(lo), float(hi)],
                "scenes": len(bucket),
                "mean_gap": {k: float(np.mean([g[k] for g in bucket])) for k in bucket[0]},
            })

    bcut_arr = np.asarray(bcut_upper)
    bcut_tri_arr = np.asarray(bcut_upper_tri)
    raw_act_arr = np.asarray(raw_active_means)

    oup_arms_res = [per_arm_max_resid[a] for a in per_arm_max_resid if "oup" in a]
    oup_arms_lift = [per_arm_min_lift[a] for a in per_arm_min_lift if "oup" in a]

    summary = {
        "dataset": {
            "name": "STALE V2 Augmented (unified full 400 scenes)",
            "scenario_count": 400,
            "memory_count": 107708,
            "gold_pairs": 2218,
            "notes": "Unified AGENTS.md evaluation scope: no native/augmented split, no T1/T2 split.",
        },
        "hyperparameters": {
            "alpha": ALPHA,
            "beta": BETA,
            "top_m": TOP_M,
            "d_tail": D_TAIL,
            "scale_mode": "mean_active_out_degree",
            "scale_eps": EPS,
            "unscaled_lambda_ref": UNSCALED_LAMBDA,
        },
        "nli": {
            "model": DEFAULT_NLI_MODEL,
            "precision": "float32",
            "label_order": ["entailment", "neutral", "contradiction"],
            "id2label": id2label,
            "source_caches": source_cache_meta,
            "cache_overlap": cache_overlap,
            "cache_max_overlap_diff": cache_max_ov_diff,
            "used_unique_pairs": len(used_nli3_scores),
            "newly_scored_pairs": len(new_probs),
            "newly_scored_wall_s": nli_wall,
        },
        "verification": {
            "pytrec_max_err": pytrec_err,
            "pytrec_per_arm": pytrec_per_arm,
            "oup_max_residual": float(max(oup_arms_res)),
            "oup_min_lift": float(min(oup_arms_lift)),
            "per_arm_max_residual": dict(per_arm_max_resid),
            "per_arm_min_lift_vs_b": dict(per_arm_min_lift),
            "mismatches_vs_14": mismatches_14,
            "mismatches_vs_25": cent_mismatches,
        },
        "stage2_mean_ms": {k: float(np.mean(v)) for k, v in stage2_times_ms.items()},
        "main_table": {
            "baselines_order": list(BASELINES),
            "main_arm": MAIN_ARM,
            "rows": {a: arms_summary[a] for a in (*BASELINES, MAIN_ARM)},
        },
        "arms": arms_summary,
        "paired_stats": {
            "h2h_vs_post": h2h_vs_post,
            "h2h_vs_old": h2h_vs_old,
            "h2h_vs_ud": h2h_vs_ud,
            "from_u_stats": from_u_stats,
            "ablations": abl_stats,
            "norm_stats": norm_stats,
        },
        "norm_table": norm_table,
        "dev_hold": dev_hold,
        "centering_boundary": cent_summary,
        "node_diagnostics": {
            "role_probs": role_summary,
            "pullback": {
                "gold_hit": {k: fmt_pb(v) for k, v in pullback_gold_hit.items()},
                "all_top30": {k: fmt_pb(v) for k, v in pullback_all.items()},
            },
            "paradox_stats": paradox_stats,
            "corollary2_dominance": {
                **dom_stats,
                "mean_diff": dom_stats["sum_diff"] / dom_stats["n"],
            },
            "uphill_lift_vs_post": uphill_summary,
            "dout_quartiles": dout_bins,
            "raw_active_mean_dout_stats": {
                "mean": float(raw_act_arr.mean()),
                "p50": float(np.median(raw_act_arr)),
                "p90": float(np.quantile(raw_act_arr, 0.90)),
                "max": float(raw_act_arr.max()),
            },
            "boundary_cut_upper": {
                "standard": {
                    "mean": float(bcut_arr.mean()), "p50": float(np.median(bcut_arr)),
                    "p90": float(np.quantile(bcut_arr, 0.90)), "p95": float(np.quantile(bcut_arr, 0.95)),
                    "max": float(bcut_arr.max()),
                },
                "tri_tightened": {
                    "mean": float(bcut_tri_arr.mean()), "p50": float(np.median(bcut_tri_arr)),
                    "p90": float(np.quantile(bcut_tri_arr, 0.90)), "p95": float(np.quantile(bcut_tri_arr, 0.95)),
                    "max": float(bcut_tri_arr.max()),
                },
            },
        },
        "wall_seconds": time.perf_counter() - t_all,
    }

    # Stage 5: Write staged archive atomically
    print(f"[5/6] Writing archive atomically to {output_dir} ...", flush=True)
    protocol = {
        "scope": output_dir.name,
        "method": MAIN_ARM,
        "dataset": "STALE V2 full 400 scenes (107,708 memories / 2,218 gold)",
        "parameters": summary["hyperparameters"],
        "graph_k": graph.STATE_CONTRAST_K,
        "edge_sigma": graph.STATE_CONTRAST_EDGE_SIGMA,
        "baselines_order": list(BASELINES),
        "archived_arms": sorted(rows.keys()),
        "source": provenance,
        "encoder": encoder,
        "generic_source": sc_abl.generic.OUTPUT.name,
        "generic_completion_sha256": sc_abl.GENERIC_COMPLETION,
        "nli_model": DEFAULT_NLI_MODEL,
        "nli_id2label": id2label,
        "frozen_nli3_caches": source_cache_meta,
        "centering_results_source": {
            "path": str(CENTERING_RESULTS_PATH),
            "sha256": EXPECTED_CENTERING_SHA256,
        },
        "script_sha256": sha256_file(Path(__file__)),
        "api_calls": 0,
        "model_downloads": 0,
    }

    with TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-") as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir(parents=True, exist_ok=True)
        artifacts = ["protocol.json", "summary.json", "report.zh.md", "nli3_cache_fp32.json"]
        write_json(staged / "protocol.json", protocol)
        write_json(staged / "summary.json", summary)
        (staged / "report.zh.md").write_text(build_archive_report_zh(summary), encoding="utf-8")
        write_json(staged / "nli3_cache_fp32.json", {
            "model": DEFAULT_NLI_MODEL,
            "precision": "float32",
            "id2label": id2label,
            "label_order": ["entailment", "neutral", "contradiction"],
            "source_caches": source_cache_meta,
            "newly_scored_pairs": len(new_probs),
            "unique_pairs": len(used_nli3_scores),
            "scores": used_nli3_scores,
        })
        for arm in sorted(rows.keys()):
            rel = f"rankings/{arm}.jsonl"
            write_jsonl(staged / rel, rows[arm])
            artifacts.append(rel)
        sha_map = suite.hash_files(staged, artifacts)
        write_json(staged / "completion.json", {
            "status": "complete",
            "scope": output_dir.name,
            "scenario_count": 400,
            "arm_count": len(rows),
            "ranking_count": 400 * len(rows),
            "sha256": sha_map,
        })
        cache.rename_directory_noreplace(staged, output_dir)

    print(f"[6/6] DONE in {summary['wall_seconds']:.2f}s -> {output_dir}", flush=True)
    print(f"  nli3_cache_fp32.json SHA256: {sha_map['nli3_cache_fp32.json']}", flush=True)
    print(f"  summary.json SHA256:         {sha_map['summary.json']}", flush=True)
    print(f"  OUP max_resid={summary['verification']['oup_max_residual']:.3e} | min_lift={summary['verification']['oup_min_lift']:.3e}", flush=True)
    print(f"  pytrec max_err={pytrec_err:.3e}", flush=True)
    for a in BASE_ARMS:
        m = arms_summary[a]
        print(
            f"  {a:22s}: R@3={m['r3']*100:.2f}% R@5={m['r5']*100:.2f}% R@10={m['r10']*100:.2f}% "
            f"NDCG@10={m['ndcg10']:.4f} compat@3={m['compat3']} cliff={m['cliff_strict_scenes']} tail@10={m['tail_at_10']}",
            flush=True,
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None, help="Path to memory-comparison-retrieval repo root")
    parser.add_argument("--output-dir", default=None, help="New archive directory path")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_eval(parse_args())

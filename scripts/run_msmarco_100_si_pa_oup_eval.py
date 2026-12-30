#!/usr/bin/env python3
"""Official reproducible GPU evaluation & archiving script for SI-PA-OUP-Tri
on SparseCL-modified MS MARCO 100 (110,592 total docs / 110,591 retrievable per query / 300 gold).

Self-contained for the Phase-3 SI-PA-OUP / SI-PA-UD solvers so it runs cleanly on
frozen remote repositories without modifying any tracked file.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "4"
for _key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[_key] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if not (REPO_ROOT / "memory_retrieval").exists():
    REPO_ROOT = Path("/home/dzp/paper/memory-comparison-retrieval")
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy import sparse
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from memory_retrieval.nli import (
    DEFAULT_NLI_MAX_LENGTH,
    DEFAULT_NLI_MODEL,
    _softmax,
    iter_length_sorted_batches,
)
from scripts.run_msmarco_100_nli_absorbing_eval import (
    build_excl_csr_edges,
    doc_category,
    eval_rankings,
    exact_excl_stats,
    load_verified_inputs,
    paired_stats,
    precompute_bank_stats,
    solve_jacobi_gpu,
    topk_stable,
)

# Locked hyperparameters (zero tuning)
ALPHA = 1.0
BETA = 0.5
M = 30
D_TAIL = 1.0
UNSCALED_LAM = 2.5
EPS_SCALE = 1e-6
BOOT_SEED = 20261222
BOOT_N = 20000

DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "experiments" / "msmarco-100-si-pa-oup-20261229"
REF_NLI_ABS_DIR = REPO_ROOT / "runs" / "experiments" / "msmarco-100-nli-absorbing-20261222"

BASELINE_ARMS = (
    "bm25",
    "bge_dense",
    "hybrid_rrf",
    "sparsecl_arguana",
    "sparsecl_msmarco",
    "sparsecl_hotpotqa",
)

CACHE_CANDIDATES = (
    Path("/tmp/msmarco_100_nli3_fp32.json"),
    Path("/tmp/msmarco_100_nli3_fp32_ext.json"),
    Path("/tmp/msmarco_100_nli3_fp32_ext2.json"),
    Path("/tmp/phase2_msmarco_extra_nli3.json"),
    Path("/tmp/phase2_msmarco_cent_extra_nli3.json"),
)


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    rm = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        rm = max(rm, adj)
        out[k] = rm
    return out


def resolve_tri_label_indices(id2label: dict) -> tuple[int, int, int]:
    norm = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    inv = defaultdict(list)
    for idx, lab in norm.items():
        inv[lab].append(idx)
    for req in ("entailment", "neutral", "contradiction"):
        if len(inv[req]) != 1:
            raise ValueError(f"Expected unique label {req!r} in id2label={norm}")
    return inv["entailment"][0], inv["neutral"][0], inv["contradiction"][0]


def load_nli_caches(paths: tuple[Path, ...]) -> tuple[dict[tuple[str, str], tuple[float, float, float]], dict, tuple[int, int, int]]:
    cfg = AutoConfig.from_pretrained(DEFAULT_NLI_MODEL, local_files_only=True)
    id2label = {int(k): str(v).strip().lower() for k, v in cfg.id2label.items()}
    tri_idx = resolve_tri_label_indices(id2label)
    assert tri_idx == (0, 1, 2), f"Unexpected tri indices: {tri_idx}"

    nli_map: dict[tuple[str, str], tuple[float, float, float]] = {}
    meta = {"id2label": id2label, "tri_label_indices": list(tri_idx), "sources": []}
    for path in paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        added = 0
        for row in data:
            pe, pn, pc = float(row["p_ent"]), float(row["p_neu"]), float(row["p_con"])
            assert math.isfinite(pe) and math.isfinite(pn) and math.isfinite(pc)
            assert abs((pe + pn + pc) - 1.0) < 1e-4, f"Bad simplex sum in {path}: {pe+pn+pc}"
            assert -1e-6 <= pe <= 1.0 + 1e-6 and -1e-6 <= pn <= 1.0 + 1e-6 and -1e-6 <= pc <= 1.0 + 1e-6
            key = (row["q"], row["d"])
            if key not in nli_map:
                added += 1
            nli_map[key] = (
                max(0.0, min(1.0, pe)),
                max(0.0, min(1.0, pn)),
                max(0.0, min(1.0, pc)),
            )
        meta["sources"].append({
            "path": str(path),
            "sha256": sha256_file(path),
            "rows": len(data),
            "newly_added": added,
        })
    print(f"Loaded {len(nli_map)} cached 3-class NLI pairs; id2label={id2label}", flush=True)
    return nli_map, meta, tri_idx


def score_missing_nli_fp32(
    missing_pairs: list[tuple[str, str]],
    existing_map: dict[tuple[str, str], tuple[float, float, float]],
    device: torch.device,
) -> tuple[dict[tuple[str, str], tuple[float, float, float]], dict]:
    if not missing_pairs:
        return {}, {"scored_count": 0, "sanity_max_err": 0.0}
    print(f"Scoring {len(missing_pairs)} missing pairs in FP32 on {device}...", flush=True)
    t0 = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_NLI_MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(DEFAULT_NLI_MODEL, local_files_only=True)
    model.eval()
    model.to(device=device, dtype=torch.float32)
    ent_i, neu_i, con_i = resolve_tri_label_indices(model.config.id2label)

    # Verify against 3 high-confidence cached pairs
    probe_items = [max(existing_map.items(), key=lambda kv: kv[1][c]) for c in (0, 1, 2)]
    with torch.no_grad():
        enc = tokenizer(
            [p[0][0] for p in probe_items],
            [p[0][1] for p in probe_items],
            padding=True, truncation=True, max_length=DEFAULT_NLI_MAX_LENGTH, return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        probs = _softmax(model(**enc).logits.cpu().numpy())
    sanity_err = max(
        float(np.max(np.abs(np.array([probs[i, ent_i], probs[i, neu_i], probs[i, con_i]]) - np.array(probe_items[i][1]))))
        for i in range(3)
    )
    assert sanity_err < 1e-3, f"NLI sanity check failed: {sanity_err}"

    out_list = [None] * len(missing_pairs)
    with torch.no_grad():
        for indices, batch_pairs in iter_length_sorted_batches(missing_pairs, batch_size=32):
            enc = tokenizer(
                [p[0] for p in batch_pairs],
                [p[1] for p in batch_pairs],
                padding=True, truncation=True, max_length=DEFAULT_NLI_MAX_LENGTH, return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            probs = _softmax(model(**enc).logits.cpu().numpy())
            for idx, prob in zip(indices, probs):
                out_list[idx] = (float(prob[ent_i]), float(prob[neu_i]), float(prob[con_i]))
    del model
    torch.cuda.empty_cache()
    elapsed = perf_counter() - t0
    return {p: v for p, v in zip(missing_pairs, out_list)}, {
        "scored_count": len(missing_pairs),
        "sanity_max_err": sanity_err,
        "elapsed_sec": elapsed,
    }


def check_token_lengths(pairs: list[tuple[str, str]]) -> dict:
    tok = AutoTokenizer.from_pretrained(DEFAULT_NLI_MODEL, local_files_only=True)
    lens = []
    for start in range(0, len(pairs), 256):
        batch = pairs[start:start + 256]
        enc = tok([p[0] for p in batch], [p[1] for p in batch], truncation=False, add_special_tokens=True)
        lens.extend(len(x) for x in enc["input_ids"])
    arr = np.asarray(lens, dtype=np.int64)
    return {
        "unique_pairs": len(pairs),
        "max_tokens": int(arr.max()) if len(arr) else 0,
        "p95_tokens": float(np.percentile(arr, 95)) if len(arr) else 0.0,
        "mean_tokens": float(arr.mean()) if len(arr) else 0.0,
        "gt_512_truncated": int((arr > DEFAULT_NLI_MAX_LENGTH).sum()),
    }


def compute_spectral_norm_csr(nb5: np.ndarray, w5: np.ndarray, n: int, max_iter: int = 40, tol: float = 1e-6) -> float:
    nz = w5 > 0
    rows = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], nb5.shape)[nz]
    cols = nb5[nz].astype(np.int32, copy=False)
    vals = w5[nz]
    if len(vals) == 0:
        return 0.0
    E = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    ET = E.T.tocsr()
    v = np.random.default_rng(12345).standard_normal(n)
    v /= np.linalg.norm(v)
    sigma_prev = 0.0
    sigma = 0.0
    for _ in range(max_iter):
        u = E @ v
        sigma = float(np.linalg.norm(u))
        if sigma <= 1e-30:
            return 0.0
        v_new = ET @ (u / sigma)
        vn = float(np.linalg.norm(v_new))
        if vn <= 1e-30:
            return sigma
        v = v_new / vn
        if abs(sigma - sigma_prev) / max(sigma, 1e-30) < tol:
            break
        sigma_prev = sigma
    return sigma


def scale_graph(nb5: np.ndarray, w5: np.ndarray, deg: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    active = deg > 0
    if mode == "mean":
        s = float(deg[active].mean()) if active.any() else 0.0
        sc = s if s > EPS_SCALE else 1.0
        return w5 / sc, deg / sc, ALPHA, sc
    if mode == "median":
        s = float(np.median(deg[active])) if active.any() else 0.0
        sc = s if s > EPS_SCALE else 1.0
        return w5 / sc, deg / sc, ALPHA, sc
    if mode == "max":
        s = float(deg.max()) if len(deg) else 0.0
        sc = s if s > EPS_SCALE else 1.0
        return w5 / sc, deg / sc, ALPHA, sc
    if mode == "spectral":
        s = compute_spectral_norm_csr(nb5, w5, len(deg))
        sc = s if s > EPS_SCALE else 1.0
        return w5 / sc, deg / sc, ALPHA, sc
    if mode == "row_norm":
        denom = np.where(active, deg, 1.0)
        return w5 / denom[:, None], np.where(active, 1.0, 0.0), ALPHA, 1.0
    if mode == "unscaled_lam2.5":
        return w5, deg, UNSCALED_LAM, 1.0
    raise ValueError(f"Unknown scale mode: {mode}")


def extract_submatrix(nb5: np.ndarray, w5: np.ndarray, pool: list[int]) -> np.ndarray:
    m = len(pool)
    pos = {idx: r for r, idx in enumerate(pool)}
    sub = np.zeros((m, m), dtype=np.float64)
    for r, g_i in enumerate(pool):
        for k in range(nb5.shape[1]):
            g_j = int(nb5[g_i, k])
            wt = float(w5[g_i, k])
            if wt > 0.0 and g_j in pos and g_j != g_i:
                sub[r, pos[g_j]] += wt
    return sub


def solve_oup_greedy(b: np.ndarray, W: np.ndarray, alpha: float) -> tuple[np.ndarray, float, float]:
    m = len(b)
    if alpha == 0.0:
        return b.copy(), 0.0, 0.0
    assert np.all(np.diag(W) == 0.0)
    assert np.all(W >= 0.0)
    f = np.empty(m, dtype=np.float64)
    placed = np.zeros(m, dtype=bool)
    num_acc = b.copy()
    den_acc = np.ones(m, dtype=np.float64)
    for _ in range(m):
        cand = np.where(~placed, num_acc / den_acc, -np.inf)
        i_star = int(np.argmax(cand))
        val = float(num_acc[i_star] / den_acc[i_star])
        f[i_star] = val
        placed[i_star] = True
        aw = alpha * W[:, i_star]
        num_acc += aw * val
        den_acc += aw
    res = float(np.max(np.abs(f - alpha * np.sum(W * np.maximum(0.0, f[None, :] - f[:, None]), axis=1) - b)))
    mg = float(np.min(f - b))
    assert res < 1e-12, f"OUP residual too large: {res:.3e}"
    assert mg >= -1e-12, f"OUP downward pullback: {mg:.3e}"
    return f, res, mg


def solve_ud_linear(rhs: np.ndarray, E_up: np.ndarray, alpha: float, extra_diag: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    m = len(rhs)
    deg = E_up.sum(axis=1)
    A = np.eye(m, dtype=np.float64) + alpha * (np.diag(deg) - E_up)
    if extra_diag is not None:
        A = A + np.diag(extra_diag)
    f = np.linalg.solve(A, rhs)
    res = float(np.max(np.abs(A @ f - rhs)))
    assert res < 1e-12, f"UD residual too large: {res:.3e}"
    return f, res


def make_weights(sub_E: np.ndarray, p_ent: np.ndarray, p_con: np.ndarray, kind: str) -> np.ndarray:
    d = 1.0 - p_con
    if kind == "UD":
        W = np.maximum(0.0, d[:, None] - d[None, :]) * sub_E
    elif kind == "UD-Tri":
        W = (1.0 - p_ent)[:, None] * np.maximum(0.0, d[:, None] - d[None, :]) * sub_E
    elif kind == "OUP-Con":
        W = p_con[None, :] * sub_E
    elif kind == "OUP-Tri":
        W = (1.0 - p_ent)[:, None] * p_con[None, :] * sub_E
    else:
        raise ValueError(kind)
    np.fill_diagonal(W, 0.0)
    return W


def stage2_embed(f0: np.ndarray, pool: list[int], f_pool: np.ndarray, eids: list[str]) -> tuple[list[str], list[float], dict]:
    f_full = f0 / (1.0 + BETA * D_TAIL)
    tail_mask = np.ones(len(f0), dtype=bool)
    tail_mask[pool] = False
    tail_max = float(f_full[tail_mask].max()) if tail_mask.any() else -np.inf
    pool_min = float(f_pool.min())
    is_cliff = tail_max > pool_min + 1e-12
    tail_ov = int((f_full[tail_mask] > pool_min + 1e-12).sum()) if tail_mask.any() else 0
    f_full[pool] = f_pool
    top30 = topk_stable(f_full, eids, 30)
    pset = set(pool)
    return [eids[j] for j in top30], [float(f_full[j]) for j in top30], {
        "is_cliff": is_cliff,
        "tail_overtake_cnt": tail_ov,
        "tail_in_top3": sum(1 for idx in top30[:3] if idx not in pset),
        "tail_in_top10": sum(1 for idx in top30[:10] if idx not in pset),
    }


def load_single_arm_jsonl(path: Path) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    ranks, scores = {}, {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = row["query_id"]
            ranks[qid] = row["ranked"]
            scores[qid] = [float(x) for x in row["scores"]]
    return ranks, scores


def write_jsonl_rankings(path: Path, qids: list[str], ranks: dict[str, list[str]], scores: dict[str, list[float]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps({"query_id": q, "ranked": ranks[q], "scores": scores[q]}, ensure_ascii=False) + "\n")


def summarize_arm(ranks: dict, scores: dict, qrels: dict, cliffs: list[dict] | None = None, times_ms: list[float] | None = None):
    m, pq_ndcg, pq_r = eval_rankings(ranks, qrels, check_scores=scores)
    cats3 = Counter()
    cats10 = Counter()
    for q, rk in ranks.items():
        gold = set(qrels[q])
        for did in rk[:3]:
            cats3[doc_category(did, q, gold)] += 1
        for did in rk[:10]:
            cats10[doc_category(did, q, gold)] += 1
    out = {
        "R@1": m["R@1"], "R@3": m["R@3"], "R@5": m["R@5"], "R@10": m["R@10"],
        "R@30": m.get("R@30"),
        "NDCG@10": m["NDCG@10"], "MRR@10": m["MRR@10"],
        "hits1": m["hits1"], "hits3": m["hits3"], "hits5": m["hits5"], "hits10": m["hits10"],
        "Top-1": m["top1_queries"],
        "s_par@3": int(cats3["same_source_para"]),
        "s_par@10": int(cats10["same_source_para"]),
        "cat_top3": dict(cats3),
        "cat_top10": dict(cats10),
        "pytrec_syn_err": m["pytrec_syn_err"],
        "pytrec_raw_err": m["pytrec_raw_err"],
    }
    if cliffs is not None:
        out["cliff_queries"] = sum(1 for c in cliffs if c["is_cliff"])
        out["tail_overtake_total"] = sum(c["tail_overtake_cnt"] for c in cliffs)
        out["tail_in_top3"] = sum(c["tail_in_top3"] for c in cliffs)
        out["tail_in_top10"] = sum(c["tail_in_top10"] for c in cliffs)
    if times_ms is not None:
        arr = np.asarray(times_ms, dtype=np.float64)
        out["stage2_ms_mean"] = float(arr.mean())
        out["stage2_ms_median"] = float(np.median(arr))
        out["stage2_ms_p95"] = float(np.percentile(arr, 95))
    return out, pq_ndcg, pq_r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    rankings_dir = out_dir / "rankings"
    rankings_dir.mkdir(parents=True, exist_ok=True)

    t_all = perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== MS MARCO 100 SI-PA-OUP Official Eval === device={device} ({gpu_name})", flush=True)

    nli_map, nli_meta, tri_idx = load_nli_caches(CACHE_CANDIDATES)
    ids, texts, queries, qrels, bank32, probes32, graphs_raw, _ = load_verified_inputs()
    id_to_idx = {mid: i for i, mid in enumerate(ids)}
    n_full = len(ids)
    n_excl = n_full - 1
    qids = [q["query_id"] for q in queries]
    q_indices = [id_to_idx[qid] for qid in qids]
    q_texts = [q["content"] for q in queries]

    bank64 = bank32.astype(np.float64)
    bank64 /= np.linalg.norm(bank64, axis=1, keepdims=True)
    probes64 = probes32.astype(np.float64)
    probes64 /= np.linalg.norm(probes64, axis=2, keepdims=True)

    t_pre = perf_counter()
    vec_sum, gram, edge_sims = precompute_bank_stats(bank64, {"sparse_exact": graphs_raw["sparse_exact"][0]})
    pre_sec = perf_counter() - t_pre
    bank64_t = torch.from_numpy(bank64).to(device)

    # Full-bank covariance top-1 PC for centering-boundary check
    mu_full = vec_sum / n_full
    sigma_full = gram / n_full - np.outer(mu_full, mu_full)
    eigvals, eigvecs = np.linalg.eigh(sigma_full)
    lam1_full = float(eigvals[-1])
    u1_full = eigvecs[:, -1]
    if float(u1_full @ mu_full) < 0:
        u1_full = -u1_full
    tr_full = float(np.trace(sigma_full))
    cos_mu_u1 = float((mu_full / np.linalg.norm(mu_full)) @ u1_full)
    u1_t = torch.from_numpy(u1_full).to(device)

    scale_modes = ["mean", "median", "max", "spectral", "row_norm", "unscaled_lam2.5"]
    cent_ops = ["raw", "hara_g1", "orth_mu", "ols_cov", "ols_cov_cap1", "norm_pbar", "whiten_top1", "hara_plus_top1"]

    print("=== Stage 1 solves (scale modes + centering boundary ops + no-graph) ===", flush=True)
    q_data = {}
    needed_pairs: set[tuple[str, str]] = set()
    scale_stats = {sm: [] for sm in scale_modes}
    geom_records = []
    max_s1_res = 0.0
    s1_mean_ms = []

    for q_i, qid, qidx, qtxt in zip(range(len(queries)), qids, q_indices, q_texts):
        eids = ids[:qidx] + ids[qidx + 1:]
        vq = bank64[qidx]
        pmean = probes64[q_i].mean(axis=0)
        pnorm = float(np.linalg.norm(pmean))
        mu, thr, _, _ = exact_excl_stats(vec_sum, gram, vq, n_full)
        mu_sq = float(mu @ mu)

        g_excl = gram - np.outer(vq, vq)
        sigma_excl = g_excl / n_excl - np.outer(mu, mu)
        sig_mu = sigma_excl @ mu
        var_sbar = float(mu @ sig_mu)
        cov_raw_sbar = float(pmean @ sig_mu)
        var_raw = float(pmean @ (sigma_excl @ pmean))
        var_hara = float((pmean - mu) @ (sigma_excl @ (pmean - mu)))
        g_orth = float((pmean @ mu) / mu_sq)
        g_ols = float(cov_raw_sbar / var_sbar)
        g_ols_cap1 = min(1.0, max(0.0, g_ols))
        corr_raw = cov_raw_sbar / (math.sqrt(max(var_raw, 1e-30)) * math.sqrt(max(var_sbar, 1e-30)))
        corr_hara = (cov_raw_sbar - var_sbar) / (math.sqrt(max(var_hara, 1e-30)) * math.sqrt(max(var_sbar, 1e-30)))
        geom_records.append({
            "qid": qid, "mu_sq": mu_sq, "pbar_norm": pnorm, "pbar_dot_mu": float(pmean @ mu),
            "std_sbar": math.sqrt(max(var_sbar, 0.0)), "g_orth": g_orth, "g_ols": g_ols,
            "corr_raw": corr_raw, "corr_hara": corr_hara,
            "cos_q_pbar": float(vq @ (pmean / pnorm)), "q_dot_mu": float(vq @ mu),
            "g_ols_q": float((vq @ sig_mu) / var_sbar),
        })

        mask = torch.ones(n_full, dtype=torch.bool, device=device)
        mask[qidx] = False
        s_raw_t = (bank64_t @ torch.from_numpy(pmean).to(device))[mask]
        s_bar_t = (bank64_t @ torch.from_numpy(mu).to(device))[mask]
        s_u1_t = (bank64_t @ u1_t)[mask]
        p_dot_u1 = float(pmean @ u1_full)
        pm_dot_u1 = float((pmean - mu) @ u1_full)
        u_map_t = {
            "raw": s_raw_t,
            "hara_g1": s_raw_t - s_bar_t,
            "orth_mu": s_raw_t - g_orth * s_bar_t,
            "ols_cov": s_raw_t - g_ols * s_bar_t,
            "ols_cov_cap1": s_raw_t - g_ols_cap1 * s_bar_t,
            "norm_pbar": (s_raw_t / pnorm) - s_bar_t,
            "whiten_top1": s_raw_t - p_dot_u1 * s_u1_t,
            "hara_plus_top1": (s_raw_t - s_bar_t) - pm_dot_u1 * s_u1_t,
        }
        u_cent_t = u_map_t["hara_g1"] - u_map_t["hara_g1"].min()

        nb_ex, w_ex, deg_ex = build_excl_csr_edges(graphs_raw["sparse_exact"][0], edge_sims["sparse_exact"], qidx, thr)
        nb_t = torch.from_numpy(nb_ex).to(device)

        pools, f0s, sub_Es, alphas = {}, {}, {}, {}
        raw_cut_max = 0.0
        for sm in scale_modes:
            w_hat, deg_hat, a_eff, s_val = scale_graph(nb_ex, w_ex, deg_ex, sm)
            scale_stats[sm].append(s_val)
            w_t = torch.from_numpy(w_hat).to(device)
            d_t = torch.from_numpy(deg_hat).to(device)
            if sm == "mean":
                torch.cuda.synchronize(device)
                ts1 = perf_counter()
            f0_t, _, res = solve_jacobi_gpu(nb_t, w_t, d_t, u_cent_t, a_eff, None, tol=1e-11, max_iter=1200)
            if sm == "mean":
                torch.cuda.synchronize(device)
                s1_mean_ms.append((perf_counter() - ts1) * 1000.0)
            max_s1_res = max(max_s1_res, res)
            f0 = f0_t.cpu().numpy()
            pool = topk_stable(f0, eids, M)
            pools[sm], f0s[sm], alphas[sm] = pool, f0, a_eff
            sub_Es[sm] = extract_submatrix(nb_ex, w_hat, pool)
            if sm == "mean":
                pset = set(pool)
                raw_cut_max = float(max(
                    sum(float(w_hat[k_node, kk]) for kk in range(nb_ex.shape[1])
                        if int(nb_ex[k_node, kk]) not in pset and w_hat[k_node, kk] > 0.0)
                    for k_node in pool
                ))
            for j in pool:
                needed_pairs.add((qtxt, texts[id_to_idx[eids[j]]]))

        # Centering boundary ops (mean-scaled graph)
        w_mean, deg_mean, a_mean, _ = scale_graph(nb_ex, w_ex, deg_ex, "mean")
        w_mean_t = torch.from_numpy(w_mean).to(device)
        d_mean_t = torch.from_numpy(deg_mean).to(device)
        cent_f0, cent_pool, cent_subE = {}, {}, {}
        for op in cent_ops:
            if op == "hara_g1":
                cent_f0[op], cent_pool[op], cent_subE[op] = f0s["mean"], pools["mean"], sub_Es["mean"]
                continue
            ut = u_map_t[op] - u_map_t[op].min()
            ft, _, res_c = solve_jacobi_gpu(nb_t, w_mean_t, d_mean_t, ut, a_mean, None, tol=1e-11, max_iter=1200)
            max_s1_res = max(max_s1_res, res_c)
            fn = ft.cpu().numpy()
            pl = topk_stable(fn, eids, M)
            cent_f0[op], cent_pool[op], cent_subE[op] = fn, pl, extract_submatrix(nb_ex, w_mean, pl)
            for j in pl:
                needed_pairs.add((qtxt, texts[id_to_idx[eids[j]]]))

        u_cent_np = u_cent_t.cpu().numpy()
        pool_ng = topk_stable(u_cent_np, eids, M)
        for j in pool_ng:
            needed_pairs.add((qtxt, texts[id_to_idx[eids[j]]]))

        q_data[qid] = {
            "qidx": qidx, "qtxt": qtxt, "eids": eids,
            "u_cent": u_cent_np, "nb_ex": nb_ex, "w_ex": w_ex, "deg_ex": deg_ex,
            "pools": pools, "f0s": f0s, "sub_Es": sub_Es, "alphas": alphas,
            "cent_f0": cent_f0, "cent_pool": cent_pool, "cent_subE": cent_subE,
            "pool_ng": pool_ng, "raw_cut_max": raw_cut_max,
            "raw_deg_top30": deg_ex[pools["mean"]].copy(),
        }
        if (q_i + 1) % 25 == 0:
            print(f"  Stage 1: {q_i+1}/100, needed_pairs={len(needed_pairs)}, max_res={max_s1_res:.2e}", flush=True)

    needed_list = sorted(needed_pairs)
    missing = [p for p in needed_list if p not in nli_map]
    extra_meta = {"scored_count": 0, "sanity_max_err": 0.0}
    if missing:
        extra, extra_meta = score_missing_nli_fp32(missing, nli_map, device)
        nli_map.update(extra)

    # Archive ONLY the exact 3-class NLI cache pairs used by this run
    cache_out_path = out_dir / "nli3_cache_fp32.json"
    cache_rows = [
        {"q": q, "d": d, "p_ent": nli_map[(q, d)][0], "p_neu": nli_map[(q, d)][1], "p_con": nli_map[(q, d)][2]}
        for (q, d) in needed_list
    ]
    cache_out_path.write_text(json.dumps(cache_rows, ensure_ascii=False), encoding="utf-8")
    archived_cache_sha256 = sha256_file(cache_out_path)
    tok_stats = check_token_lengths(needed_list)
    print(f"Archived nli3_cache_fp32.json ({len(cache_rows)} pairs, sha256={archived_cache_sha256[:12]}..., max_tok={tok_stats['max_tokens']}, >512={tok_stats['gt_512_truncated']})", flush=True)

    def get_p3(qid: str, pool: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        st = q_data[qid]
        qtxt, eids = st["qtxt"], st["eids"]
        pe = np.empty(len(pool), dtype=np.float64)
        pn = np.empty(len(pool), dtype=np.float64)
        pc = np.empty(len(pool), dtype=np.float64)
        for r, j in enumerate(pool):
            pe[r], pn[r], pc[r] = nli_map[(qtxt, texts[id_to_idx[eids[j]]])]
        return pe, pn, pc

    # Load 6 standard baselines from verified archive
    baseline_metrics, baseline_pq = {}, {}
    baseline_sha256 = {}
    for arm in BASELINE_ARMS:
        src = REF_NLI_ABS_DIR / "rankings" / f"{arm}.jsonl"
        baseline_sha256[arm] = sha256_file(src)
        rk, sc = load_single_arm_jsonl(src)
        s, pq, _ = summarize_arm(rk, sc, qrels)
        baseline_metrics[arm] = s
        baseline_pq[arm] = pq
        write_jsonl_rankings(rankings_dir / f"{arm}.jsonl", qids, rk, sc)

    # Solve unscaled single-stage nli_absorbing_graph
    abs_rk, abs_sc, abs_full, abs_cl, abs_ms = {}, {}, {}, [], []
    max_abs_res = 0.0
    for qid in qids:
        st = q_data[qid]
        eids, qtxt = st["eids"], st["qtxt"]
        pool = st["pools"]["unscaled_lam2.5"]
        t0 = perf_counter()
        d = np.full(len(eids), D_TAIL, dtype=np.float64)
        for j in pool:
            d[j] = 1.0 - nli_map[(qtxt, texts[id_to_idx[eids[j]]])][2]
        ft, _, res = solve_jacobi_gpu(
            torch.from_numpy(st["nb_ex"]).to(device),
            torch.from_numpy(st["w_ex"]).to(device),
            torch.from_numpy(st["deg_ex"]).to(device),
            torch.from_numpy(st["u_cent"]).to(device),
            UNSCALED_LAM,
            torch.from_numpy(BETA * d).to(device),
            tol=1e-11, max_iter=1200,
        )
        torch.cuda.synchronize(device)
        abs_ms.append((perf_counter() - t0) * 1000.0)
        max_abs_res = max(max_abs_res, res)
        fn = ft.cpu().numpy()
        abs_full[qid] = fn
        top30 = topk_stable(fn, eids, 30)
        rk = [eids[j] for j in top30]
        sc = [float(fn[j]) for j in top30]
        abs_rk[qid], abs_sc[qid] = rk, sc
        tmask = np.ones(len(fn), dtype=bool)
        tmask[pool] = False
        pset = {eids[j] for j in pool}
        abs_cl.append({
            "is_cliff": bool(fn[tmask].max() > fn[pool].min() + 1e-12),
            "tail_overtake_cnt": int((fn[tmask] > fn[pool].min() + 1e-12).sum()),
            "tail_in_top3": sum(1 for x in rk[:3] if x not in pset),
            "tail_in_top10": sum(1 for x in rk[:10] if x not in pset),
        })

    # Core mechanism arms (mean(D_+), alpha=1.0, beta=0.5, M=30, d_tail=1.0)
    arm_ranks, arm_scores, arm_cliffs, arm_ms = {}, {}, {}, {}
    arm_ranks["nli_absorbing_graph"], arm_scores["nli_absorbing_graph"] = abs_rk, abs_sc
    arm_cliffs["nli_absorbing_graph"], arm_ms["nli_absorbing_graph"] = abs_cl, abs_ms
    f_pool_store = {a: {} for a in ("si_post_a1.0", "si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph")}
    max_ud_res, max_oup_res, min_oup_gain = 0.0, 0.0, 1e9

    for name in ("si_post_a1.0", "si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph"):
        arm_ranks[name], arm_scores[name], arm_cliffs[name], arm_ms[name] = {}, {}, [], []

    for qid in qids:
        st = q_data[qid]
        eids, pool, f0, sub_E = st["eids"], st["pools"]["mean"], st["f0s"]["mean"], st["sub_Es"]["mean"]
        pe, pn, pc = get_p3(qid, pool)
        b = f0[pool] / (1.0 + BETA * (1.0 - pc))

        t0 = perf_counter()
        rk, sc, cl = stage2_embed(f0, pool, b, eids)
        arm_ms["si_post_a1.0"].append((perf_counter() - t0) * 1000.0)
        arm_ranks["si_post_a1.0"][qid], arm_scores["si_post_a1.0"][qid] = rk, sc
        arm_cliffs["si_post_a1.0"].append(cl)
        f_pool_store["si_post_a1.0"][qid] = b

        for arm, wkind, solver in (
            ("si_pa_ud_graph", "UD", "ud"),
            ("si_pa_ud_tri_graph", "UD-Tri", "ud"),
            ("si_pa_oup_con_graph", "OUP-Con", "oup"),
            ("si_pa_oup_tri_graph", "OUP-Tri", "oup"),
        ):
            t0 = perf_counter()
            W = make_weights(sub_E, pe, pc, wkind)
            if solver == "ud":
                fp, res = solve_ud_linear(b, W, ALPHA)
                max_ud_res = max(max_ud_res, res)
            else:
                fp, res, mg = solve_oup_greedy(b, W, ALPHA)
                max_oup_res = max(max_oup_res, res)
                min_oup_gain = min(min_oup_gain, mg)
            rk, sc, cl = stage2_embed(f0, pool, fp, eids)
            arm_ms[arm].append((perf_counter() - t0) * 1000.0)
            arm_ranks[arm][qid], arm_scores[arm][qid] = rk, sc
            arm_cliffs[arm].append(cl)
            f_pool_store[arm][qid] = fp

    # Reset-to-u arms
    for arm, wkind, solver in (("ud_from_u", "UD", "ud"), ("oup_con_from_u", "OUP-Con", "oup"), ("oup_tri_from_u", "OUP-Tri", "oup")):
        arm_ranks[arm], arm_scores[arm], arm_cliffs[arm] = {}, {}, []
        for qid in qids:
            st = q_data[qid]
            eids, pool, f0, sub_E = st["eids"], st["pools"]["mean"], st["f0s"]["mean"], st["sub_Es"]["mean"]
            u_c = st["u_cent"][pool]
            pe, _, pc = get_p3(qid, pool)
            d_c = 1.0 - pc
            W = make_weights(sub_E, pe, pc, wkind)
            if solver == "ud":
                fp, res = solve_ud_linear(u_c, W, ALPHA, extra_diag=BETA * d_c)
                max_ud_res = max(max_ud_res, res)
            else:
                fp, res, mg = solve_oup_greedy(u_c / (1.0 + BETA * d_c), W, ALPHA)
                max_oup_res = max(max_oup_res, res)
                min_oup_gain = min(min_oup_gain, mg)
            rk, sc, cl = stage2_embed(f0, pool, fp, eids)
            arm_ranks[arm][qid], arm_scores[arm][qid] = rk, sc
            arm_cliffs[arm].append(cl)

    # Core ablations: w/o directed graph, w/o NLI, w/o bank centering
    for arm in ("wo_directed_graph", "wo_nli"):
        arm_ranks[arm], arm_scores[arm], arm_cliffs[arm] = {}, {}, []
    for qid in qids:
        st = q_data[qid]
        eids = st["eids"]
        # w/o directed graph
        u = st["u_cent"]
        png = st["pool_ng"]
        _, _, pc_ng = get_p3(qid, png)
        rk, sc, cl = stage2_embed(u, png, u[png] / (1.0 + BETA * (1.0 - pc_ng)), eids)
        arm_ranks["wo_directed_graph"][qid], arm_scores["wo_directed_graph"][qid] = rk, sc
        arm_cliffs["wo_directed_graph"].append(cl)
        # w/o NLI
        f0 = st["f0s"]["mean"]
        pm = st["pools"]["mean"]
        rk, sc, cl = stage2_embed(f0, pm, f0[pm] / (1.0 + BETA), eids)
        arm_ranks["wo_nli"][qid], arm_scores["wo_nli"][qid] = rk, sc
        arm_cliffs["wo_nli"].append(cl)

    # Centering boundary arms (includes w/o bank centering = raw)
    cent_metrics, cent_pq = {}, {}
    for op in cent_ops:
        cent_metrics[op] = {}
        cent_pq[op] = {}
        for mname, wkind, solver in (("OUP-Tri", "OUP-Tri", "oup"), ("OUP-Con", "OUP-Con", "oup"), ("UD", "UD", "ud")):
            rk_d, sc_d, cl_d = {}, {}, []
            for qid in qids:
                st = q_data[qid]
                pool = st["cent_pool"][op]
                f0 = st["cent_f0"][op]
                pe, _, pc = get_p3(qid, pool)
                b = f0[pool] / (1.0 + BETA * (1.0 - pc))
                W = make_weights(st["cent_subE"][op], pe, pc, wkind)
                if solver == "oup":
                    fp, _, _ = solve_oup_greedy(b, W, ALPHA)
                else:
                    fp, _ = solve_ud_linear(b, W, ALPHA)
                rk, sc, cl = stage2_embed(f0, pool, fp, st["eids"])
                rk_d[qid], sc_d[qid] = rk, sc
                cl_d.append(cl)
            s, pq, _ = summarize_arm(rk_d, sc_d, qrels, cl_d)
            cent_metrics[op][mname] = s
            cent_pq[op][mname] = pq
            if op == "raw" and mname == "OUP-Tri":
                arm_ranks["wo_bank_centering_oup_tri"], arm_scores["wo_bank_centering_oup_tri"], arm_cliffs["wo_bank_centering_oup_tri"] = rk_d, sc_d, cl_d
            elif op == "raw" and mname == "OUP-Con":
                arm_ranks["wo_bank_centering_oup_con"], arm_scores["wo_bank_centering_oup_con"], arm_cliffs["wo_bank_centering_oup_con"] = rk_d, sc_d, cl_d
            elif op == "raw" and mname == "UD":
                arm_ranks["wo_bank_centering_ud"], arm_scores["wo_bank_centering_ud"], arm_cliffs["wo_bank_centering_ud"] = rk_d, sc_d, cl_d
            elif op == "orth_mu" and mname == "OUP-Tri":
                write_jsonl_rankings(rankings_dir / "centering_orth_mu_oup_tri.jsonl", qids, rk_d, sc_d)
            elif op == "whiten_top1" and mname == "OUP-Tri":
                write_jsonl_rankings(rankings_dir / "centering_whiten_top1_oup_tri.jsonl", qids, rk_d, sc_d)

    # Scale-normalization arms
    scale_metrics = {}
    for sm in scale_modes:
        ov = [len(set(q_data[q]["pools"][sm]) & set(q_data[q]["pools"]["mean"])) for q in qids]
        scale_metrics[sm] = {
            "scale_min": float(np.min(scale_stats[sm])),
            "scale_mean": float(np.mean(scale_stats[sm])),
            "scale_max": float(np.max(scale_stats[sm])),
            "pool_overlap_mean_vs_Dbar": float(np.mean(ov)),
        }
        for mname, wkind, solver in (("SI_post", "post", "post"), ("UD", "UD", "ud"), ("OUP-Con", "OUP-Con", "oup"), ("OUP-Tri", "OUP-Tri", "oup")):
            rk_d, sc_d, cl_d = {}, {}, []
            for qid in qids:
                st = q_data[qid]
                pool, f0, a_eff = st["pools"][sm], st["f0s"][sm], st["alphas"][sm]
                pe, _, pc = get_p3(qid, pool)
                b = f0[pool] / (1.0 + BETA * (1.0 - pc))
                if solver == "post":
                    fp = b
                elif solver == "ud":
                    fp, _ = solve_ud_linear(b, make_weights(st["sub_Es"][sm], pe, pc, wkind), a_eff)
                else:
                    fp, _, _ = solve_oup_greedy(b, make_weights(st["sub_Es"][sm], pe, pc, wkind), a_eff)
                rk, sc, cl = stage2_embed(f0, pool, fp, st["eids"])
                rk_d[qid], sc_d[qid] = rk, sc
                cl_d.append(cl)
            s, _, _ = summarize_arm(rk_d, sc_d, qrels, cl_d)
            scale_metrics[sm][mname] = s
            if sm != "mean" and mname == "OUP-Tri":
                write_jsonl_rankings(rankings_dir / f"scale_{sm}_oup_tri.jsonl", qids, rk_d, sc_d)
            if sm == "row_norm" and mname == "OUP-Con":
                write_jsonl_rankings(rankings_dir / "scale_row_norm_oup_con.jsonl", qids, rk_d, sc_d)

    # Summarize & write rankings for all named arms
    metrics_all, pq_all = dict(baseline_metrics), dict(baseline_pq)
    for arm in arm_ranks:
        s, pq, _ = summarize_arm(arm_ranks[arm], arm_scores[arm], qrels, arm_cliffs.get(arm), arm_ms.get(arm))
        metrics_all[arm] = s
        pq_all[arm] = pq
        write_jsonl_rankings(rankings_dir / f"{arm}.jsonl", qids, arm_ranks[arm], arm_scores[arm])

    # Paired stats
    def make_paired_block(ref: str, targets: list[str]) -> dict:
        out = {}
        rvec = [pq_all[ref][q] for q in qids]
        raw_ps = {}
        for t in targets:
            tvec = [pq_all[t][q] for q in qids]
            ps = paired_stats(tvec, rvec, seed=BOOT_SEED, n_boot=BOOT_N)
            ps["d_R3"] = metrics_all[t]["R@3"] - metrics_all[ref]["R@3"]
            ps["d_R5"] = metrics_all[t]["R@5"] - metrics_all[ref]["R@5"]
            ps["d_R10"] = metrics_all[t]["R@10"] - metrics_all[ref]["R@10"]
            out[t] = ps
            raw_ps[t] = ps["wilcoxon_p"]
        holms = holm_bonferroni(raw_ps)
        for t, hp in holms.items():
            out[t]["holm_p"] = hp
        return out

    paired = {
        "oup_tri_vs_baselines": {
            b: paired_stats([pq_all["si_pa_oup_tri_graph"][q] for q in qids], [pq_all[b][q] for q in qids], seed=BOOT_SEED, n_boot=BOOT_N)
            for b in BASELINE_ARMS
        },
        "oup_tri_vs_mechanisms": {
            m: paired_stats([pq_all["si_pa_oup_tri_graph"][q] for q in qids], [pq_all[m][q] for q in qids], seed=BOOT_SEED, n_boot=BOOT_N)
            for m in ("nli_absorbing_graph", "si_post_a1.0", "si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "oup_tri_from_u")
        },
        "oup_tri_vs_ablations": {
            a: paired_stats([pq_all["si_pa_oup_tri_graph"][q] for q in qids], [pq_all[a][q] for q in qids], seed=BOOT_SEED, n_boot=BOOT_N)
            for a in ("wo_bank_centering_oup_tri", "wo_directed_graph", "wo_nli")
        },
        "oup_con_vs_mechanisms": {
            m: paired_stats([pq_all["si_pa_oup_con_graph"][q] for q in qids], [pq_all[m][q] for q in qids], seed=BOOT_SEED, n_boot=BOOT_N)
            for m in ("nli_absorbing_graph", "si_post_a1.0", "si_pa_ud_graph", "oup_con_from_u")
        },
        "ud_vs_from_u": paired_stats([pq_all["si_pa_ud_graph"][q] for q in qids], [pq_all["ud_from_u"][q] for q in qids], seed=BOOT_SEED, n_boot=BOOT_N),
        "oup_tri_vs_centering": {
            op: paired_stats([cent_pq[op]["OUP-Tri"][q] for q in qids], [cent_pq["hara_g1"]["OUP-Tri"][q] for q in qids], seed=BOOT_SEED, n_boot=BOOT_N)
            for op in cent_ops if op != "hara_g1"
        },
        "centering_vs_raw_oup_tri": {
            op: paired_stats([cent_pq[op]["OUP-Tri"][q] for q in qids], [cent_pq["raw"]["OUP-Tri"][q] for q in qids], seed=BOOT_SEED, n_boot=BOOT_N)
            for op in cent_ops if op != "raw"
        },
        "from_main_vs_all_mechanisms": make_paired_block("si_post_a1.0", ["nli_absorbing_graph", "si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph"]),
    }
    # Add Holm p to oup_tri_vs_baselines, oup_tri_vs_mechanisms, oup_tri_vs_ablations
    for grp in ("oup_tri_vs_baselines", "oup_tri_vs_mechanisms", "oup_tri_vs_ablations", "oup_tri_vs_centering", "centering_vs_raw_oup_tri"):
        hl = holm_bonferroni({k: v["wilcoxon_p"] for k, v in paired[grp].items()})
        for k, hp in hl.items():
            paired[grp][k]["holm_p"] = hp

    # =========================================================================
    # CRITICAL CHECK (#19 Guardrail #2): Verified single R@5 gold case audit
    # between SI-PA-OUP-Tri (93.00%) and SI-PA-OUP-Con (93.33%)
    # =========================================================================
    r5_audit = []
    for qid in qids:
        gold = set(qrels[qid])
        g_con = set(arm_ranks["si_pa_oup_con_graph"][qid][:5]) & gold
        g_tri = set(arm_ranks["si_pa_oup_tri_graph"][qid][:5]) & gold
        if g_con != g_tri:
            st = q_data[qid]
            eids, pool = st["eids"], st["pools"]["mean"]
            pos = {eids[j]: r for r, j in enumerate(pool)}
            pe, pn, pc = get_p3(qid, pool)
            def doc_info(did: str) -> dict:
                r = pos.get(did)
                g_idx = id_to_idx[did]
                info = {
                    "doc_id": did,
                    "category": doc_category(did, qid, gold),
                    "in_gold": did in gold,
                    "text_snippet": texts[g_idx][:260],
                    "rank_si_post": arm_ranks["si_post_a1.0"][qid].index(did) + 1 if did in arm_ranks["si_post_a1.0"][qid] else None,
                    "rank_ud": arm_ranks["si_pa_ud_graph"][qid].index(did) + 1 if did in arm_ranks["si_pa_ud_graph"][qid] else None,
                    "rank_oup_con": arm_ranks["si_pa_oup_con_graph"][qid].index(did) + 1 if did in arm_ranks["si_pa_oup_con_graph"][qid] else None,
                    "rank_oup_tri": arm_ranks["si_pa_oup_tri_graph"][qid].index(did) + 1 if did in arm_ranks["si_pa_oup_tri_graph"][qid] else None,
                }
                if r is not None:
                    info.update({
                        "p_ent": float(pe[r]), "p_neu": float(pn[r]), "p_con": float(pc[r]),
                        "d": float(1.0 - pc[r]),
                        "f0": float(st["f0s"]["mean"][pool[r]]),
                        "f_post": float(f_pool_store["si_post_a1.0"][qid][r]),
                        "f_ud": float(f_pool_store["si_pa_ud_graph"][qid][r]),
                        "f_con": float(f_pool_store["si_pa_oup_con_graph"][qid][r]),
                        "f_tri": float(f_pool_store["si_pa_oup_tri_graph"][qid][r]),
                        "lift_con": float(f_pool_store["si_pa_oup_con_graph"][qid][r] / f_pool_store["si_post_a1.0"][qid][r]),
                        "lift_tri": float(f_pool_store["si_pa_oup_tri_graph"][qid][r] / f_pool_store["si_post_a1.0"][qid][r]),
                    })
                return info
            top5_con = arm_ranks["si_pa_oup_con_graph"][qid][:5]
            top5_tri = arm_ranks["si_pa_oup_tri_graph"][qid][:5]
            r5_audit.append({
                "query_id": qid,
                "query_text_snippet": st["qtxt"][:260],
                "lost_from_top5": [doc_info(d) for d in sorted(g_con - g_tri)],
                "gained_in_top5": [doc_info(d) for d in sorted(g_tri - g_con)],
                "displacing_docs_entering_top5": [doc_info(d) for d in top5_tri if d not in top5_con],
                "dropped_docs_leaving_top5": [doc_info(d) for d in top5_con if d not in top5_tri],
                "top6_oup_con": [doc_info(d) for d in arm_ranks["si_pa_oup_con_graph"][qid][:6]],
                "top6_oup_tri": [doc_info(d) for d in arm_ranks["si_pa_oup_tri_graph"][qid][:6]],
            })
    print("\n=== VERIFIED R@5 GOLD DIFF AUDIT (OUP-Tri vs OUP-Con) ===", flush=True)
    print(json.dumps(r5_audit, indent=2, ensure_ascii=False), flush=True)

    # =========================================================================
    # Node-level Theorem 1-5 Diagnostics (all 3,000 Top-30 candidates)
    # =========================================================================
    role_probs = defaultdict(lambda: {"ent": [], "neu": [], "con": []})
    for qid in qids:
        st = q_data[qid]
        gold = set(qrels[qid])
        pool = st["pools"]["mean"]
        pe, pn, pc = get_p3(qid, pool)
        for r, j in enumerate(pool):
            cat = doc_category(st["eids"][j], qid, gold)
            role_probs[cat]["ent"].append(float(pe[r]))
            role_probs[cat]["neu"].append(float(pn[r]))
            role_probs[cat]["con"].append(float(pc[r]))
    role_stats = {
        cat: {
            "count": len(d["con"]),
            **{k: {"mean": float(np.mean(d[k])), "median": float(np.median(d[k])), "std": float(np.std(d[k], ddof=0))} for k in ("ent", "neu", "con")},
        }
        for cat, d in sorted(role_probs.items())
    }

    pullback_stats = {}
    for arm in ("nli_absorbing_graph", "si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph"):
        all_n = all_999 = all_lt1 = g_n = g_999 = g_lt1 = 0
        min_all = min_g = 1e9
        for qid in qids:
            st = q_data[qid]
            gold = set(qrels[qid])
            if arm == "nli_absorbing_graph":
                pool = st["pools"]["unscaled_lam2.5"]
                _, _, pc = get_p3(qid, pool)
                f_post = st["f0s"]["unscaled_lam2.5"][pool] / (1.0 + BETA * (1.0 - pc))
                f_val = abs_full[qid][pool]
            else:
                pool = st["pools"]["mean"]
                _, _, pc = get_p3(qid, pool)
                f_post = f_pool_store["si_post_a1.0"][qid]
                f_val = f_pool_store[arm][qid]
            for r, j in enumerate(pool):
                if f_post[r] <= 0:
                    continue
                ratio = float(f_val[r] / f_post[r])
                all_n += 1
                all_999 += int(ratio < 0.999)
                all_lt1 += int(ratio < 1.0 - 1e-12)
                min_all = min(min_all, ratio)
                if st["eids"][j] in gold and (1.0 - float(pc[r])) < 0.5:
                    g_n += 1
                    g_999 += int(ratio < 0.999)
                    g_lt1 += int(ratio < 1.0 - 1e-12)
                    min_g = min(min_g, ratio)
        pullback_stats[arm] = {
            "all_n": all_n, "all_lt_0.999": all_999, "all_lt_1": all_lt1, "min_ratio_all": min_all,
            "gold_d<0.5_n": g_n, "gold_d<0.5_lt_0.999": g_999, "gold_d<0.5_lt_1": g_lt1, "min_ratio_gold": min_g,
        }

    mono_stats = {}
    for arm, wkind, solver in (
        ("si_pa_ud_graph", "UD", "ud"),
        ("si_pa_ud_tri_graph", "UD-Tri", "ud"),
        ("si_pa_oup_con_graph", "OUP-Con", "oup"),
        ("si_pa_oup_tri_graph", "OUP-Tri", "oup"),
    ):
        tested = viol_1e12 = viol_neg = trigger_cnt = 0
        min_df = 1e9
        for qid in qids:
            st = q_data[qid]
            pool = st["pools"]["mean"]
            f0_c = st["f0s"]["mean"][pool]
            sub_E = st["sub_Es"]["mean"]
            pe, _, pc = get_p3(qid, pool)
            f_base = f_pool_store[arm][qid]
            for r in range(len(pool)):
                if pc[r] >= 1.0 - 1e-12:
                    continue
                tested += 1
                pc2, pe2 = pc.copy(), pe.copy()
                pc2[r] = min(1.0, pc[r] + 0.05)
                if pe2[r] + pc2[r] > 1.0:
                    pe2[r] = max(0.0, 1.0 - pc2[r])
                b2 = f0_c / (1.0 + BETA * (1.0 - pc2))
                W2 = make_weights(sub_E, pe2, pc2, wkind)
                f2 = solve_ud_linear(b2, W2, ALPHA)[0] if solver == "ud" else solve_oup_greedy(b2, W2, ALPHA)[0]
                if arm == "si_pa_ud_graph":
                    lhs = float(ALPHA * np.sum(sub_E[r] * ((1.0 - pc[r]) > (1.0 - pc)) * (f_base - f0_c[r])))
                    if lhs > BETA * f0_c[r]:
                        trigger_cnt += 1
                df = float(f2[r] - f_base[r])
                viol_1e12 += int(df < -1e-12)
                viol_neg += int(df < 0.0)
                min_df = min(min_df, df)
        mono_stats[arm] = {"tested": tested, "viol_lt_-1e-12": viol_1e12, "viol_lt_0": viol_neg, "min_df": min_df}
        if arm == "si_pa_ud_graph":
            mono_stats[arm]["paradox_trigger_cnt"] = trigger_cnt

    diffs_dom = np.concatenate([f_pool_store["si_pa_oup_con_graph"][q] - f_pool_store["si_pa_ud_graph"][q] for q in qids])
    dom_stats = {
        "n": int(len(diffs_dom)), "min": float(diffs_dom.min()), "median": float(np.median(diffs_dom)),
        "mean": float(diffs_dom.mean()), "max": float(diffs_dom.max()),
        "gt_1e-12": int((diffs_dom > 1e-12).sum()), "viol_lt_-1e-12": int((diffs_dom < -1e-12).sum()),
    }

    lift_stats = {}
    for arm in ("si_pa_ud_graph", "si_pa_ud_tri_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph"):
        by_cat = defaultdict(list)
        t3, t10 = Counter(), Counter()
        for qid in qids:
            st = q_data[qid]
            gold = set(qrels[qid])
            pool = st["pools"]["mean"]
            fp_base = f_pool_store["si_post_a1.0"][qid]
            fv = f_pool_store[arm][qid]
            for r, j in enumerate(pool):
                if fp_base[r] > 0:
                    by_cat[doc_category(st["eids"][j], qid, gold)].append(float(fv[r] / fp_base[r]))
            for did in arm_ranks[arm][qid][:3]:
                t3[doc_category(did, qid, gold)] += 1
            for did in arm_ranks[arm][qid][:10]:
                t10[doc_category(did, qid, gold)] += 1
        lift_stats[arm] = {
            cat: {
                "ratio_mean": float(np.mean(vals)), "ratio_median": float(np.median(vals)), "ratio_max": float(np.max(vals)),
                "top3": int(t3[cat]), "top10": int(t10[cat]),
            }
            for cat, vals in sorted(by_cat.items())
        }

    cut_arr = np.asarray([q_data[q]["raw_cut_max"] for q in qids], dtype=np.float64)
    dmax_arr = np.asarray([q_data[q]["sub_Es"]["mean"].sum(axis=1).max() for q in qids], dtype=np.float64)
    fm_arr = np.asarray([q_data[q]["f0s"]["mean"][q_data[q]["pools"]["mean"]].max() for q in qids], dtype=np.float64)
    osc_arr = np.asarray([f_pool_store["si_post_a1.0"][q].max() - f_pool_store["si_post_a1.0"][q].min() for q in qids], dtype=np.float64)
    t5_stats = {
        "raw_cut_max_upper": {
            "min": float(cut_arr.min()), "p50": float(np.median(cut_arr)),
            "p90": float(np.percentile(cut_arr, 90)), "p95": float(np.percentile(cut_arr, 95)),
            "max": float(cut_arr.max()), "mean": float(cut_arr.mean()),
        },
        "D_hat_max_M": {"min": float(dmax_arr.min()), "p50": float(np.median(dmax_arr)), "max": float(dmax_arr.max()), "mean": float(dmax_arr.mean())},
        "F_M": {"min": float(fm_arr.min()), "p50": float(np.median(fm_arr)), "max": float(fm_arr.max()), "mean": float(fm_arr.mean())},
        "osc_f_post": {"min": float(osc_arr.min()), "p50": float(np.median(osc_arr)), "max": float(osc_arr.max()), "mean": float(osc_arr.mean())},
    }

    q_douts = np.asarray([float(q_data[q]["raw_deg_top30"].mean()) for q in qids], dtype=np.float64)
    q_edges = np.quantile(q_douts, [0.0, 0.25, 0.5, 0.75, 1.0])
    dout_bins = []
    for bi in range(4):
        lo, hi = q_edges[bi], q_edges[bi + 1]
        sel = [qids[i] for i in range(len(qids)) if (lo <= q_douts[i] < hi if bi < 3 else lo <= q_douts[i] <= hi)]
        row = {"bin": bi + 1, "lo": float(lo), "hi": float(hi), "n_queries": len(sel)}
        for arm in ("nli_absorbing_graph", "si_pa_ud_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph"):
            gaps = []
            for q in sel:
                st = q_data[q]
                gold = set(qrels[q])
                pool = st["pools"]["unscaled_lam2.5"] if arm == "nli_absorbing_graph" else st["pools"]["mean"]
                vals = abs_full[q][pool] if arm == "nli_absorbing_graph" else f_pool_store[arm][q]
                f0_ref = st["f0s"]["unscaled_lam2.5"][pool] if arm == "nli_absorbing_graph" else st["f0s"]["mean"][pool]
                sc_q = max(float(f0_ref.max()), 1e-12)
                gv = [float(vals[r]) / sc_q for r, j in enumerate(pool) if st["eids"][j] in gold]
                spv = [float(vals[r]) / sc_q for r, j in enumerate(pool) if doc_category(st["eids"][j], q, gold) == "same_source_para"]
                if gv and spv:
                    gaps.append(float(np.mean(gv) - np.mean(spv)))
            row[arm] = {"n_with_both": len(gaps), "mean_norm_gap": float(np.mean(gaps)) if gaps else None}
        dout_bins.append(row)

    # Centering geometry summary
    g_ols_arr = np.asarray([g["g_ols"] for g in geom_records])
    corr_raw_arr = np.asarray([g["corr_raw"] for g in geom_records])
    corr_hara_arr = np.asarray([g["corr_hara"] for g in geom_records])
    cent_geom_summary = {
        "full_bank_sigma": {"trace": tr_full, "lam1": lam1_full, "lam1_pct": 100.0 * lam1_full / tr_full, "mu_sq": float(mu_full @ mu_full), "cos_mu_u1": cos_mu_u1},
        "g_orth_mean": float(np.mean([g["g_orth"] for g in geom_records])),
        "g_ols_mean": float(g_ols_arr.mean()),
        "cnt_g_ols_lt_1": int((g_ols_arr < 1.0).sum()),
        "corr_raw_mean": float(corr_raw_arr.mean()),
        "corr_hara_mean": float(corr_hara_arr.mean()),
        "cnt_corr_hara_neg": int((corr_hara_arr < 0.0).sum()),
        "pbar_norm_mean": float(np.mean([g["pbar_norm"] for g in geom_records])),
    }

    max_pytrec_syn = max(v["pytrec_syn_err"] for v in metrics_all.values())
    assert max_pytrec_syn < 1e-12

    summary = {
        "run_name": out_dir.name,
        "dataset": {
            "name": "SparseCL-modified MS MARCO 100",
            "n_corpus_total": n_full,
            "n_corpus_retrievable_per_query": n_excl,
            "n_queries": len(qids),
            "n_gold_targets": sum(len(qrels[q]) for q in qids),
        },
        "environment": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "params": {
            "k": 5, "sigma": 2.0, "scaling": "mean(D_+)", "eps_scale": EPS_SCALE,
            "alpha": ALPHA, "beta": BETA, "M": M, "d_tail": D_TAIL,
            "unscaled_lam": UNSCALED_LAM, "boot_n": BOOT_N, "boot_seed": BOOT_SEED,
        },
        "nli": {
            "model": DEFAULT_NLI_MODEL,
            "backend": "pytorch_cuda_fp32",
            "max_length": DEFAULT_NLI_MAX_LENGTH,
            "cache_meta": nli_meta,
            "extra_scored": extra_meta,
            "archived_cache_file": "nli3_cache_fp32.json",
            "archived_cache_sha256": archived_cache_sha256,
            "archived_cache_pairs": len(cache_rows),
            "token_stats": tok_stats,
        },
        "baseline_sources_sha256": baseline_sha256,
        "solver_checks": {
            "max_s1_res": max_s1_res,
            "max_abs_res": max_abs_res,
            "max_ud_res": max_ud_res,
            "max_oup_res": max_oup_res,
            "min_oup_gain": min_oup_gain,
            "max_pytrec_syn_err": max_pytrec_syn,
        },
        "timings": {
            "precompute_sec": pre_sec,
            "stage1_mean_ms": float(np.mean(s1_mean_ms)),
            "stage1_median_ms": float(np.median(s1_mean_ms)),
            "stage2_total_wall_sec": perf_counter() - t_all,
        },
        "metrics": metrics_all,
        "paired": paired,
        "scale_normalization": scale_metrics,
        "centering_boundary": {
            "geometry": cent_geom_summary,
            "metrics": cent_metrics,
        },
        "r5_oup_tri_vs_con_audit": r5_audit,
        "node_diagnostics": {
            "role_probs": role_stats,
            "pullback": pullback_stats,
            "monotonicity_plus_0.05": mono_stats,
            "corollary2_dominance": dom_stats,
            "uphill_lift": lift_stats,
            "theorem5_constants": t5_stats,
            "dout_bins": dout_bins,
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Manifest SHA256 for every file inside out_dir
    manifest = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest_sha256.json":
            manifest[str(p.relative_to(out_dir)).replace("\\", "/")] = sha256_file(p)
    (out_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    # Concise stdout summary
    print("\n=== ARCHIVE COMPLETE ===", flush=True)
    print(f"Dir: {out_dir}", flush=True)
    print(f"Files hashed in manifest: {len(manifest)}", flush=True)
    print(f"Solver checks: {json.dumps(summary['solver_checks'])}", flush=True)
    for k in (*BASELINE_ARMS, "nli_absorbing_graph", "si_post_a1.0", "si_pa_ud_graph", "si_pa_oup_con_graph", "si_pa_oup_tri_graph"):
        m = metrics_all[k]
        print(f"  {k:22s}: R@3={m['R@3']*100:6.2f}% R@5={m['R@5']*100:6.2f}% R@10={m['R@10']*100:6.2f}% NDCG@10={m['NDCG@10']:.4f} s_par@3={m['s_par@3']:2d} cliff={m.get('cliff_queries', '—')} tail@10={m.get('tail_in_top10', '—')} pytrec_raw={m['pytrec_raw_err']:.1e}", flush=True)
    print(f"Total elapsed: {perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()

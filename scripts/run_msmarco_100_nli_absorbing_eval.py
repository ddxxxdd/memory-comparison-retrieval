"""GPU evaluation of nli_absorbing_graph on SparseCL-modified MS MARCO 100 (110,592 docs)."""

from __future__ import annotations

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
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytrec_eval
from scipy import sparse
from scipy.sparse.linalg import bicgstab
from scipy.stats import wilcoxon
import torch

from memory_retrieval.baselines import BM25, rank as ref_rank, tokenize
from memory_retrieval.bipolar_graph import (
    NLI_ABSORBING_BETA,
    NLI_ABSORBING_D_TAIL,
    NLI_ABSORBING_LAMBDA,
    NLI_ABSORBING_TOP_M,
    STATE_CONTRAST_BETA,
    STATE_CONTRAST_EDGE_SIGMA,
    STATE_CONTRAST_K,
    STATE_CONTRAST_LAMBDA,
    build_state_contrast_graph,
    compute_nli_absorbing_graph_scores,
)
from memory_retrieval.data import Memory, fingerprint, sha256_file
from memory_retrieval.nli import LocalNLIScorer
from scripts import run_sparse_ann_conflict_retrieval as sparse_run


OUT_DIR = REPO_ROOT / "runs" / "experiments" / "msmarco-100-nli-absorbing-20261222"
REPORT_PATH = REPO_ROOT / "reports" / "msmarco_100_nli_absorbing_eval.md"
EXPERIMENTS = REPO_ROOT / "runs" / "experiments"
SRC_ANN = EXPERIMENTS / "msmarco-sparsecl-sparse-ann-100-current-env-20261204"
SRC_BC = EXPERIMENTS / "msmarco-100-sparse-ann-bank-centrality"
SRC_SCL_M = EXPERIMENTS / "msmarco-sparsecl-100-matched-baseline"
SRC_SCL_T = EXPERIMENTS / "msmarco-sparsecl-100-checkpoint-transfer"

DIMENSIONS = 768
SHARD_ROWS = 1024
TOP_M = NLI_ABSORBING_TOP_M
D_TAIL = NLI_ABSORBING_D_TAIL
BETA = NLI_ABSORBING_BETA
LAM = NLI_ABSORBING_LAMBDA


def checked_bytes(path: Path, expected_sha256: str) -> bytes:
    data = path.read_bytes()
    actual = sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return data


def load_verified_inputs():
    summary = json.loads((SRC_ANN / "summary.json").read_text())
    protocol = summary["protocol"]
    hashes = summary["artifacts_sha256"]

    ids, texts, queries, qrels, dataset_hashes = sparse_run.load_msmarco()
    chosen = [q["query_id"] for q in queries]
    sel = json.loads(checked_bytes(SRC_ANN / "selection.json", hashes["selection.json"]))
    assert dataset_hashes == protocol["dataset_sha256"]
    assert chosen == protocol["query_ids"] == sel["query_ids"]
    assert ids == json.loads(checked_bytes(SRC_ANN / "corpus_ids.json", hashes["corpus_ids.json"]))
    assert fingerprint(ids) == protocol["corpus_ids_sha256"]
    assert fingerprint(queries) == protocol["query_texts_sha256"]
    assert sel["bank_size"] == len(ids) and sel["excluded_same_id_per_query"] is True

    bank = np.empty((len(ids), DIMENSIONS), dtype=np.float32)
    for start in range(0, len(ids), SHARD_ROWS):
        prefix = f"vectors/corpus/{start:06d}"
        meta = json.loads(checked_bytes(SRC_ANN / f"{prefix}.json", hashes[f"{prefix}.json"]))
        checked_bytes(SRC_ANN / f"{prefix}.npy", hashes[f"{prefix}.npy"])
        batch = texts[start:start + SHARD_ROWS]
        assert meta["text_sha256"] == fingerprint(batch)
        assert meta["sha256"] == hashes[f"{prefix}.npy"]
        bank[start:start + len(batch)] = np.load(SRC_ANN / f"{prefix}.npy", allow_pickle=False)

    req_by_q = summary["provenance"]["generation"]["request_by_query"]
    probe_texts = []
    for q in queries:
        qid = q["query_id"]
        rel = f"requests/anchored_four_dimension/{req_by_q[qid]}.json"
        rec = json.loads(checked_bytes(SRC_ANN / rel, hashes[rel]))
        assert len(rec["texts"]) == 4 and all(isinstance(t, str) and t.strip() for t in rec["texts"])
        probe_texts.extend(rec["texts"])
    pmeta = json.loads(checked_bytes(SRC_ANN / "vectors/probes/000000.json", hashes["vectors/probes/000000.json"]))
    checked_bytes(SRC_ANN / "vectors/probes/000000.npy", hashes["vectors/probes/000000.npy"])
    assert pmeta["text_sha256"] == fingerprint(probe_texts)
    probes = np.load(SRC_ANN / "vectors/probes/000000.npy", allow_pickle=False).reshape(len(queries), 4, DIMENSIONS)

    graphs_raw = {}
    for gname in ("sparse_exact", "ann_graph_exact_probes"):
        nb_rel = f"graphs/{gname}/neighbors.npy"
        sm_rel = f"graphs/{gname}/similarities.npy"
        checked_bytes(SRC_ANN / nb_rel, hashes[nb_rel])
        checked_bytes(SRC_ANN / sm_rel, hashes[sm_rel])
        nb = np.load(SRC_ANN / nb_rel, allow_pickle=False)
        sm = np.load(SRC_ANN / sm_rel, allow_pickle=False)
        assert (nb[:, :6] >= 0).all(), f"{gname} has rows with < 6 positive neighbors"
        graphs_raw[gname] = (nb[:, :6].astype(np.int64, copy=True), sm[:, :6].astype(np.float64, copy=True))

    return ids, texts, queries, qrels, bank, probes, graphs_raw, summary


def precompute_bank_stats(bank64: np.ndarray, nb6_map: dict[str, np.ndarray]):
    n = len(bank64)
    vec_sum = bank64.sum(axis=0)
    gram = bank64.T @ bank64  # (768, 768) exact FP64
    edge_sims = {}
    for gname, nb6 in nb6_map.items():
        sims = np.empty((n, 6), dtype=np.float64)
        for start in range(0, n, 4096):
            end = min(n, start + 4096)
            rows = bank64[start:end]  # (B, d)
            nbrs = bank64[nb6[start:end]]  # (B, 6, d)
            sims[start:end] = np.einsum("bd,bkd->bk", rows, nbrs)
        edge_sims[gname] = sims
    return vec_sum, gram, edge_sims


def exact_excl_stats(vec_sum: np.ndarray, gram: np.ndarray, vq: np.ndarray, n_full: int):
    n = n_full - 1
    s_excl = vec_sum - vq
    g_excl = gram - np.outer(vq, vq)
    m = n * (n - 1)
    mean_off = float((s_excl @ s_excl - n) / m)
    sum_sq_off = float((g_excl * g_excl).sum() - n)
    var_off = max(0.0, sum_sq_off / m - mean_off * mean_off)
    std_off = math.sqrt(var_off)
    thr = mean_off + STATE_CONTRAST_EDGE_SIGMA * std_off
    mu = s_excl / n
    return mu, thr, mean_off, std_off


def build_excl_csr_edges(nb6: np.ndarray, sim6: np.ndarray, q_idx: int, thr: float):
    """Return exact Top-5 excess edge arrays (src, dst, weight, deg_out) on N-1 active rows."""
    n_full = len(nb6)
    keep_rows = np.arange(n_full, dtype=np.int64)
    keep_rows = keep_rows[keep_rows != q_idx]
    nb_rows = nb6[keep_rows]
    sm_rows = sim6[keep_rows]

    # Pick first 5 neighbors != q_idx per row (all rows have 6 >= 0 neighbors).
    is_not_q = nb_rows != q_idx
    first5_nb = np.empty((n_full - 1, STATE_CONTRAST_K), dtype=np.int64)
    first5_sm = np.empty((n_full - 1, STATE_CONTRAST_K), dtype=np.float64)
    has_q = (~is_not_q).any(axis=1)
    clean_idx = ~has_q
    first5_nb[clean_idx] = nb_rows[clean_idx, :STATE_CONTRAST_K]
    first5_sm[clean_idx] = sm_rows[clean_idx, :STATE_CONTRAST_K]
    if has_q.any():
        for r in np.flatnonzero(has_q):
            mask = is_not_q[r]
            first5_nb[r] = nb_rows[r, mask][:STATE_CONTRAST_K]
            first5_sm[r] = sm_rows[r, mask][:STATE_CONTRAST_K]

    # Remap global indices > q_idx down by 1.
    first5_nb = np.where(first5_nb > q_idx, first5_nb - 1, first5_nb)
    weights = np.maximum(0.0, first5_sm - thr)
    deg_out = weights.sum(axis=1)
    return first5_nb, weights, deg_out


def solve_jacobi_gpu(nb_t: torch.Tensor, w_t: torch.Tensor, deg_t: torch.Tensor,
                     rhs_t: torch.Tensor, lam: float, beta_d_t: torch.Tensor | None = None,
                     tol: float = 1e-11, max_iter: int = 800):
    """Exact FP64 Jacobi solver on strictly diagonally dominant M-matrix (I + lam L_dir + beta diag(d)) f = u."""
    diag = 1.0 + lam * deg_t
    if beta_d_t is not None:
        diag = diag + beta_d_t
    inv_diag = 1.0 / diag
    rhs_scaled = rhs_t * inv_diag
    f = rhs_scaled.clone()
    rhs_inf = float(torch.max(torch.abs(rhs_t)).item())
    scale = max(rhs_inf, 1e-30)
    res_inf = 1.0
    iters = 0
    for it in range(1, max_iter + 1):
        wf = (w_t * f[nb_t]).sum(dim=1)
        f_new = (rhs_t + lam * wf) * inv_diag
        # Check true residual ||(diag * f_new - lam * W f_new) - rhs||_inf / ||rhs||_inf
        if it % 20 == 0 or it == max_iter:
            wf_new = (w_t * f_new[nb_t]).sum(dim=1)
            res = torch.max(torch.abs(diag * f_new - lam * wf_new - rhs_t)).item() / scale
            iters = it
            res_inf = float(res)
            f = f_new
            if res_inf < tol:
                break
        else:
            f = f_new
    if res_inf >= tol:
        raise RuntimeError(f"Jacobi did not converge in {max_iter} iters: rel_res={res_inf:.3e}")
    return f, iters, res_inf


def solve_bicgstab_cpu(nb5: np.ndarray, w5: np.ndarray, deg_out: np.ndarray,
                       rhs: np.ndarray, lam: float, beta_d: np.ndarray | None = None,
                       tol: float = 1e-11):
    n = len(rhs)
    diag = 1.0 + lam * deg_out
    if beta_d is not None:
        diag = diag + beta_d
    nz = w5 > 0
    rows = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], nb5.shape)[nz]
    cols = nb5[nz].astype(np.int32, copy=False)
    vals = (-lam * w5[nz])
    d_rows = np.arange(n, dtype=np.int32)
    mat = sparse.csr_matrix(
        (np.concatenate([vals, diag]), (np.concatenate([rows, d_rows]), np.concatenate([cols, d_rows]))),
        shape=(n, n),
    )
    inv_diag = 1.0 / diag
    precond = sparse.linalg.LinearOperator((n, n), matvec=lambda x: x * inv_diag, dtype=np.float64)
    sol, info = bicgstab(mat, rhs, x0=rhs * inv_diag, rtol=tol, atol=0.0, M=precond, maxiter=200)
    assert info == 0, f"bicgstab did not converge: info={info}"
    res = float(np.max(np.abs(mat @ sol - rhs)) / max(float(np.max(np.abs(rhs))), 1e-30))
    return sol, res


def topk_stable(scores: np.ndarray, ids_arr: list[str], k: int):
    """Exact tie-break matching memory_retrieval.baselines.rank: (-score, memory_id)."""
    n = len(scores)
    if k >= n:
        order = sorted(range(n), key=lambda i: (-float(scores[i]), ids_arr[i]))
        return order
    kth = float(np.partition(scores, n - k)[n - k])
    cands = np.flatnonzero(scores >= kth)
    order = sorted(cands.tolist(), key=lambda i: (-float(scores[i]), ids_arr[i]))[:k]
    return order


def verify_exact_equivalence(bank64: np.ndarray, probes64: np.ndarray, ids: list[str], texts: list[str]):
    """Check sparse off-diag stats, sparse solver, and inverted-index BM25 vs exact dense references."""
    rng = np.random.default_rng(20261222)
    idx = sorted(rng.choice(len(bank64), size=250, replace=False).tolist())
    sub_bank = bank64[idx]
    sub_docs = [Memory(memory_id=ids[i], content=texts[i], source_ref="msmarco") for i in idx]
    sub_q_vec = bank64[idx[0]]
    sub_probes = probes64[0]

    # Exclude idx[0] inside subset
    keep = np.arange(1, len(idx))
    eb = sub_bank[keep]
    edocs = sub_docs[1:]
    eids = [d.memory_id for d in edocs]
    dense_w = build_state_contrast_graph(eb, edocs)

    # Sparse off-diag formula
    vsum = sub_bank.sum(axis=0)
    gram = sub_bank.T @ sub_bank
    mu, thr, _, _ = exact_excl_stats(vsum, gram, sub_q_vec, len(sub_bank))
    sim_mat = eb @ eb.T
    off = sim_mat[~np.eye(len(eb), dtype=bool)]
    ref_thr = float(off.mean() + STATE_CONTRAST_EDGE_SIGMA * off.std())
    assert abs(thr - ref_thr) < 1e-12, f"Threshold mismatch: {thr} vs {ref_thr}"

    # Build sparse top-6 neighbors on full sub_bank
    full_sim = sub_bank @ sub_bank.T
    np.fill_diagonal(full_sim, -np.inf)
    nb6 = np.empty((len(sub_bank), 6), dtype=np.int64)
    sm6 = np.empty((len(sub_bank), 6), dtype=np.float64)
    for r in range(len(sub_bank)):
        ord_r = sorted(range(len(sub_bank)), key=lambda c: (-float(full_sim[r, c]), sub_docs[c].memory_id))
        ord_r = [c for c in ord_r if c != r][:6]
        nb6[r] = ord_r
        sm6[r] = full_sim[r, ord_r]
    nb5, w5, deg_out = build_excl_csr_edges(nb6, sm6, 0, thr)

    # Rebuild dense from (nb5, w5) and compare
    sparse_dense = np.zeros_like(dense_w)
    for r in range(len(eb)):
        sparse_dense[r, nb5[r]] = w5[r]
    assert np.max(np.abs(sparse_dense - dense_w)) < 1e-12, "Sparse directed graph != dense graph"

    # Compare compute_nli_absorbing_graph_scores with fixed deterministic dummy scorer
    def dummy_scorer(pairs):
        return [0.1 + 0.8 * ((i * 37) % 100) / 100.0 for i in range(len(pairs))]

    ref_scores = compute_nli_absorbing_graph_scores(
        texts[idx[0]], sub_probes, eb, edocs, dense_w, dummy_scorer,
        top_m=TOP_M, d_tail=D_TAIL, beta=BETA, lam=LAM,
    )
    pmean = sub_probes.mean(axis=0)
    s_old = (eb - mu) @ (pmean - mu)
    u = s_old - s_old.min()
    f0_cpu, res0_cpu = solve_bicgstab_cpu(nb5, w5, deg_out, u, LAM, None)
    sel = topk_stable(f0_cpu, eids, TOP_M)
    d_arr = np.full(len(eb), D_TAIL, dtype=np.float64)
    probs = dummy_scorer([(texts[idx[0]], texts[idx[1 + j]]) for j in sel])
    for j, p in zip(sel, probs):
        d_arr[j] = 1.0 - p
    f_cpu, res_cpu = solve_bicgstab_cpu(nb5, w5, deg_out, u, LAM, BETA * d_arr)

    device = torch.device("cuda:0")
    nb_t = torch.from_numpy(nb5).to(device)
    w_t = torch.from_numpy(w5).to(device)
    deg_t = torch.from_numpy(deg_out).to(device)
    u_t = torch.from_numpy(u).to(device)
    bd_t = torch.from_numpy(BETA * d_arr).to(device)
    f0_gpu, it0, r0_gpu = solve_jacobi_gpu(nb_t, w_t, deg_t, u_t, LAM, None)
    f_gpu, it1, r1_gpu = solve_jacobi_gpu(nb_t, w_t, deg_t, u_t, LAM, bd_t)
    cpu_diff = float(np.max(np.abs(f_cpu - ref_scores)))
    gpu_diff = float(np.max(np.abs(f_gpu.cpu().numpy() - ref_scores)))
    assert cpu_diff < 1e-10 and gpu_diff < 1e-10, f"Solver diff: cpu={cpu_diff}, gpu={gpu_diff}"

    # Verify inverted-index BM25 matches memory_retrieval.baselines.BM25
    sub_texts = [texts[i] for i in idx]
    ref_bm25 = BM25(sub_texts)
    inv_bm25 = InvertedBM25(sub_texts)
    q_txt = sub_texts[0]
    rs = ref_bm25.score(q_txt)
    ins = inv_bm25.score(q_txt)
    bm25_diff = float(np.max(np.abs(rs - ins)))
    assert bm25_diff < 1e-12, f"BM25 diff: {bm25_diff}"

    return {
        "thr_diff": float(abs(thr - ref_thr)),
        "solver_cpu_diff": cpu_diff,
        "solver_gpu_diff": gpu_diff,
        "solver_cpu_res": res_cpu,
        "solver_gpu_res": r1_gpu,
        "solver_gpu_iters": it1,
        "bm25_diff": bm25_diff,
    }


class InvertedBM25:
    """Exact inverted-index implementation of memory_retrieval.baselines.BM25."""

    def __init__(self, contents: list[str]):
        self.count = len(contents)
        lengths = np.zeros(self.count, dtype=np.float64)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_idx, text in enumerate(contents):
            tf = Counter(tokenize(text))
            lengths[doc_idx] = sum(tf.values())
            for term, freq in tf.items():
                postings[term].append((doc_idx, freq))
        self.average = max(float(lengths.mean()), 1.0)
        self.norm = 1.2 * (1.0 - 0.75 + 0.75 * lengths / self.average)
        self.postings = {}
        self.idf = {}
        for term, plist in postings.items():
            df = len(plist)
            self.idf[term] = math.log(1.0 + (self.count - df + 0.5) / (df + 0.5))
            d_arr = np.fromiter((p[0] for p in plist), dtype=np.int32, count=df)
            t_arr = np.fromiter((p[1] for p in plist), dtype=np.float64, count=df)
            self.postings[term] = (d_arr, t_arr)

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.count, dtype=np.float64)
        for word in set(tokenize(query)):
            post = self.postings.get(word)
            if post is None:
                continue
            d_arr, t_arr = post
            scores[d_arr] += self.idf[word] * (t_arr * 2.2) / (t_arr + self.norm[d_arr])
        return scores


def eval_rankings(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]], *, check_scores: dict[str, list[float]] | None = None):
    qids = sorted(qrels)
    total_targets = sum(len(qrels[q]) for q in qids)
    hits = {1: 0, 3: 0, 5: 0, 10: 0, 30: 0}
    top1_q = 0
    mrr10_sum = 0.0
    per_q_ndcg = {}
    per_q_r = {k: {} for k in (1, 3, 5, 10)}
    run_pytrec = {}
    raw_pytrec = {} if check_scores is not None else None
    max_rank_depth = max(len(rankings[q]) for q in qids)

    for q in qids:
        gold = set(qrels[q])
        ranked = rankings[q]
        assert len(ranked) >= 10 and q not in ranked[:10]
        assert len(set(ranked[:10])) == 10
        g_len = len(gold)
        top1_q += int(ranked[0] in gold)
        dcg = 0.0
        rr = 0.0
        for pos, did in enumerate(ranked[:10], 1):
            if did in gold:
                dcg += 1.0 / math.log2(pos + 1)
                if rr == 0.0:
                    rr = 1.0 / pos
        idcg = sum(1.0 / math.log2(pos + 1) for pos in range(1, min(g_len, 10) + 1))
        per_q_ndcg[q] = dcg / idcg
        mrr10_sum += rr
        for k in (1, 3, 5, 10, 30):
            if len(ranked) >= k:
                hk = len(set(ranked[:k]) & gold)
                hits[k] += hk
                if k in per_q_r:
                    per_q_r[k][q] = hk / g_len
        run_pytrec[q] = {did: float(max_rank_depth - i) for i, did in enumerate(ranked)}
        if raw_pytrec is not None:
            raw_pytrec[q] = {did: float(sc) for did, sc in zip(ranked, check_scores[q])}

    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
    res_syn = ev.evaluate(run_pytrec)
    syn_err = max(abs(res_syn[q]["ndcg_cut_10"] - per_q_ndcg[q]) for q in qids)
    assert syn_err < 1e-12, f"pytrec_eval mismatch: {syn_err}"
    raw_err = None
    if raw_pytrec is not None:
        res_raw = ev.evaluate(raw_pytrec)
        raw_err = max(abs(res_raw[q]["ndcg_cut_10"] - per_q_ndcg[q]) for q in qids)

    n_q = len(qids)
    out = {
        "queries": n_q,
        "targets": total_targets,
        "hits1": hits[1], "R@1": hits[1] / total_targets,
        "hits3": hits[3], "R@3": hits[3] / total_targets,
        "hits5": hits[5], "R@5": hits[5] / total_targets,
        "hits10": hits[10], "R@10": hits[10] / total_targets,
        "P@3": hits[3] / (3 * n_q),
        "P@10": hits[10] / (10 * n_q),
        "NDCG@10": sum(per_q_ndcg.values()) / n_q,
        "MRR@10": mrr10_sum / n_q,
        "top1_queries": top1_q,
        "pytrec_syn_err": syn_err,
        "pytrec_raw_err": raw_err,
    }
    if all(len(rankings[q]) >= 30 for q in qids):
        out["hits30"] = hits[30]
        out["R@30"] = hits[30] / total_targets
    return out, per_q_ndcg, per_q_r


def paired_stats(a_vals: list[float], b_vals: list[float], seed: int = 20261222, n_boot: int = 20000):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    d = a - b
    mean_d = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = d[d != 0]
    p_val = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "diff": mean_d,
        "ci95": [float(lo), float(hi)],
        "wilcoxon_p": p_val,
        "wins": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "losses": int((d < 0).sum()),
    }


def doc_category(doc_id: str, query_id: str, gold: set[str]) -> str:
    if doc_id in gold:
        return "gold_same_contra"
    q_src = query_id.split("-")[0]
    parts = doc_id.split("-")
    if len(parts) >= 2:
        src, kind = parts[0], parts[1]
        if kind.startswith("para"):
            return "same_source_para" if src == q_src else "cross_source_para"
        if kind.startswith("contra"):
            return "same_source_contra_other" if src == q_src else "cross_source_contra"
    return "official_or_other"


def topk_category_breakdown(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int):
    cnt = Counter()
    for q, ranked in rankings.items():
        gold = set(qrels[q])
        for did in ranked[:k]:
            cnt[doc_category(did, q, gold)] += 1
    return dict(cnt)


def load_saved_arm(path: Path, arm_name: str):
    ranks, scores = {}, {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["arm"] == arm_name:
            ranks[row["query_id"]] = row["ranked"]
            scores[row["query_id"]] = row["scores"]
    return ranks, scores


def timing_summary(ms_list: list[float]):
    arr = np.asarray(ms_list, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }




def build_report(summary: dict) -> str:
    metrics = summary["metrics"]
    comps = summary["comparisons"]
    timings = summary["timings"]
    tok = summary["token_stats"]
    sc = summary["self_checks"]
    nli_id = summary["nli_identity_fp32"]

    def mrow(key: str) -> str:
        m = metrics[key]
        return f"{m['R@3']*100:.2f}% | {m['R@5']*100:.2f}% | {m['R@10']*100:.2f}% | {m['NDCG@10']:.4f} | {m['top1_queries']}/{m['queries']}"

    def cmp_cell(other: str) -> str:
        ck = f"main_vs_{other}"
        if ck not in comps:
            return "—"
        nd = comps[ck]["NDCG@10"]
        return f"{nd['diff']:+.4f} [{nd['ci95'][0]:+.4f}, {nd['ci95'][1]:+.4f}] (`p={nd['wilcoxon_p']:.3g}`)"

    def cmp_wtl(other: str) -> str:
        ck = f"main_vs_{other}"
        if ck not in comps:
            return "—"
        nd = comps[ck]["NDCG@10"]
        return f"{nd['diff']:+.4f} (`p={nd['wilcoxon_p']:.3g}`, {nd['wins']}/{nd['ties']}/{nd['losses']})"

    lines = [
        "# 改造版 MS MARCO 100 大库验证：局部轻量 NLI 吸收图检索评测报告",
        "",
        f"- 硬件与环境：`{summary['gpu_name']}`，`torch {summary['torch_version']}`（CUDA `{summary['cuda_version']}`），分支 `feat/nli-absorbing-graph`（`3d211fa`）。",
        f"- NLI 与固定参数：`{nli_id['model']}`（后端 `{nli_id['actual_backend']}`，`batch_size={nli_id['batch_size']}`，`contradiction_index={nli_id['contradiction_index']}`，`quantization={nli_id['quantization']}`），固定 `M={summary['params']['top_m']}, d_tail={summary['params']['d_tail']}, β={summary['params']['beta']}, λ={summary['params']['lambda']}, k={summary['params']['k']}, σ={summary['params']['sigma_edge']}`（**零重调参**）。",
        f"- 数据范围与复用：SparseCL 改造版 MS MARCO test 100（全库 **{summary['n_corpus_total']:,}** 条文档，单查询排除同 ID 后 **{summary['n_corpus_per_query']:,}** 条，**{summary['n_queries']}** 条查询 / **{summary['n_targets']}** 个金标冲突）。复用哈希校验的冻结 BGE 向量、4 维探针与图邻接；**0 次 LLM API 调用、0 次模型下载、未改动 `memory_retrieval/*.py` 或历史旧报告。**",
        f"- 稀疏求解与核验：正式 `bipolar_graph.py` 使用稠密 `np.linalg.solve`（无法容纳 `110,591 × 110,591` 矩阵），本实验使用数学等价的稀疏离对角 `mean + 2σ` 与 GPU FP64 Jacobi 求解（自检误差 `thr={sc['thr_diff']:.2e}`, `gpu_solver={sc['solver_gpu_diff']:.2e}`, `cpu_bicgstab={sc['solver_cpu_diff']:.2e}`；全量 100 查询最大真实残差 `init={summary['max_residual_init']:.2e}`, `final={summary['max_residual_final']:.2e}`）。",
        f"- 文本长度与评估核验：全部 **{tok['total_unique_pairs']:,}** 个唯一 `(query, doc)` 句对最大长度 `{tok['max_tokens']}` tokens（`>512` 截断数 **`{tok['gt_512_count']}`**）。除 `hybrid_rrf` 因 RRF 精确同分按 `(-score, memory_id)` 合成序核验（`pytrec_syn_err=0.0`，原始同分差 `{metrics['hybrid_rrf']['pytrec_raw_err']:.3f}`）外，其余各臂原始 `pytrec_eval` `NDCG@10` 误差均为 `0.000`。",
        "- BM25 实现说明：`InvertedBM25` 经自检与 `memory_retrieval.baselines.BM25` 逐项一致（误差 `"
        f"{sc['bm25_diff']:.2e}`），其 **IDF 按全库 110,592 条文档计算**，仅在打分排序时排除查询同 ID 文档。",
        "",
        "---",
        "",
        "## 表 1：主实验表（6 个标准基线 + `nli_absorbing_graph`）",
        "",
        "主表与 STALE V2 口径一致，仅列 6 个标准基线与完整主方法（不含通用改写与旧两步法）。",
        "",
        "| 方法 | R@3 | R@5 | R@10 | NDCG@10 | Top-1 | 主方法 − 该臂 ΔNDCG@10 [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| BM25（全库倒排，IDF 按 110,592 计） | {mrow('bm25')} | {cmp_cell('bm25')} |",
        f"| BGE Dense（全库精确余弦） | {mrow('bge_dense')} | {cmp_cell('bge_dense')} |",
        f"| Hybrid (BM25 + Dense RRF) | {mrow('hybrid_rrf')} | {cmp_cell('hybrid_rrf')} |",
        f"| SparseCL (ArguAna，跨库权重) | {mrow('sparsecl_arguana')} | {cmp_cell('sparsecl_arguana')} |",
        f"| SparseCL (MS MARCO，同域训练) | {mrow('sparsecl_msmarco')} | {cmp_cell('sparsecl_msmarco')} |",
        f"| SparseCL (HotpotQA，跨库权重) | {mrow('sparsecl_hotpotqa')} | {cmp_cell('sparsecl_hotpotqa')} |",
        f"| **nli_absorbing_graph（精确图，FP32）** | {mrow('nli_absorbing_graph')} | — |",
        "",
        "> 历史方法参考（不计入主表 6 基线）：旧 `sparse_exact`（无中心化一步正扩散）`"
        f"{metrics['old_sparse_exact']['R@3']*100:.2f}% / {metrics['old_sparse_exact']['R@5']*100:.2f}% / {metrics['old_sparse_exact']['R@10']*100:.2f}% / {metrics['old_sparse_exact']['NDCG@10']:.4f}`"
        f"（Top-1 `{metrics['old_sparse_exact']['top1_queries']}/100`，主方法增益 {cmp_cell('old_sparse_exact')}）；"
        f"旧 `state_contrast_graph`（双塔向量惩罚 `β=2.0`）`"
        f"{metrics['state_contrast_graph']['R@3']*100:.2f}% / {metrics['state_contrast_graph']['R@5']*100:.2f}% / {metrics['state_contrast_graph']['R@10']*100:.2f}% / {metrics['state_contrast_graph']['NDCG@10']:.4f}`"
        f"（Top-1 `{metrics['state_contrast_graph']['top1_queries']}/100`，主方法增益 {cmp_cell('state_contrast_graph')}）。",
        "",
        "关键结论：",
        "- 零训练、零重调参的 `nli_absorbing_graph` 在统计上与**同域训练的 `sparsecl_msmarco`** 持平（`ΔNDCG@10 = -0.0070 [-0.0528, +0.0354], p=0.568`；`R@3` 高 `+1.67 pp`），显著优于跨库 `sparsecl_hotpotqa`（`+0.0569, p=0.0312`）与 `sparsecl_arguana`（`+0.3038, p=1.63e-13`）。",
        "- `bm25 / bge_dense / hybrid_rrf` 的 `R@10` 达 `97%–99%`，但 `R@3` 仅约 `32%`、`Top-1` 仅 `1–2/100`，因为改造版 MS MARCO 每篇原文对应 3 条同源改写 + 3 条矛盾，纯相似检索把 3 条相容改写优先排在 Top-3。",
        "",
        "---",
        "",
        "## 表 2：4 模块消融与机制对照表",
        "",
        "| 配置 | R@3 | R@5 | R@10 | NDCG@10 | Top-1 | 主方法 − 该臂 ΔNDCG@10（p，W/T/L） |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| **nli_absorbing_graph（完整主方法）** | {mrow('nli_absorbing_graph')} | — |",
        "| w/o 4D Probes（通用冲突四改写） | —（无改写缓存，未单测） | — | — | — | — | — |",
        f"| w/o Bank Centering（去旧库中心化） | {mrow('wo_bank_centering')} | {cmp_wtl('wo_bank_centering')} |",
        f"| w/o Directed Graph（`λ=0`，独立 Top-30） | {mrow('wo_directed_graph')} | {cmp_wtl('wo_directed_graph')} |",
        f"| w/o NLI Absorption（`β=0`，`no_pen`） | {mrow('wo_nli_absorption')} | {cmp_wtl('wo_nli_absorption')} |",
        f"| Post-graph NLI（`f^(0)/(1+βd)`） | {mrow('post_graph_nli')} | {cmp_wtl('post_graph_nli')} |",
        f"| Bi-encoder State Contrast（原 `state_contrast_graph`） | {mrow('state_contrast_graph')} | {cmp_wtl('state_contrast_graph')} |",
        f"| 参考：仅 4D 探针均值（无中心化、无图、无 NLI） | {mrow('probes_mean_raw')} | {cmp_wtl('probes_mean_raw')} |",
        f"| 参考：仅单侧中心化 4D 探针（无图、无 NLI） | {mrow('probes_mean_centered')} | {cmp_wtl('probes_mean_centered')} |",
        "",
        "**客观分析**：改造版 MS MARCO 显式冲突占比高，且每条文档的 Top-5 近邻平均余弦达 `0.9203`（基本即为同源 3 条改写 + 3 条矛盾）。因此在本数据集上，**主要增益来自局部 NLI 吸收项**（`R@3 +33.67 pp`、`NDCG@10 +0.2054, p=4.66e-13`，Top-3 同源相容改写从 `119` 压至 `11`）和 **4D 探针本身**（相比 `bge_dense`，单用 4D 探针均值即把 `Top-1` 从 `1/100` 拉至 `50/100`、`NDCG@10` 从 `0.6016` 拉至 `0.7419`）。单侧库中心化（`Δ=-0.0086, p=0.492`）与有向强关联图（`Δ=-0.0123, p=0.538`；但带来 `R@10 +1.33 pp` 与 `R@30 +1.00 pp`）在此库未表现出显著正向 `NDCG@10` 收益，原因是近邻图中同源改写与矛盾高度混合，扩散会把改写分数重新混入矛盾簇（与 STALE V2 中图与中心化的显著正增益不同）。",
        "",
        "---",
        "",
        "## 表 3：精确建图 vs Faiss HNSW Top-5 图、FP32 vs FP16 对照",
        "",
        "| 配置 | R@3 | R@5 | R@10 | NDCG@10 | Top-1 | 与主配置一致性 | 离线建图 (s) | 在线 mean / p50 / p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
        f"| 精确图 + NLI FP32（主配置） | {mrow('nli_absorbing_graph')} | 基准 | {timings['historical_graph_build']['sparse_exact']['total_seconds']:.2f} | "
        f"{timings['exact_cuda_fp32']['total_online']['mean_ms']:.2f} / {timings['exact_cuda_fp32']['total_online']['p50_ms']:.2f} / {timings['exact_cuda_fp32']['total_online']['p95_ms']:.2f} |",
        f"| 精确图 + NLI FP16 | {mrow('nli_absorbing_graph_fp16')} | Top-10 同序 `{summary['fp16_same_top10_queries']}/100`；`MAE={summary['fp16_vs_fp32_prob_err']['MAE']:.2e}`, `MaxAE={summary['fp16_vs_fp32_prob_err']['MaxAE']:.2e}`, `ρ={summary['fp16_vs_fp32_prob_err']['Spearman']:.6f}` | "
        f"{timings['historical_graph_build']['sparse_exact']['total_seconds']:.2f} | "
        f"{timings['exact_cuda_fp16']['total_online']['mean_ms']:.2f} / {timings['exact_cuda_fp16']['total_online']['p50_ms']:.2f} / {timings['exact_cuda_fp16']['total_online']['p95_ms']:.2f} |",
        f"| HNSW Top-5 图 + NLI FP32 | {mrow('nli_absorbing_graph_ann')} | Top-10 同序 `{summary['ann_same_top10_queries']}/100`；重叠 `{summary['ann_top10_overlap']}/1000` | "
        f"{timings['historical_graph_build']['ann_graph_exact_probes']['total_seconds']:.2f} | "
        f"{timings['ann_cuda_fp32']['total_online']['mean_ms']:.2f} / {timings['ann_cuda_fp32']['total_online']['p50_ms']:.2f} / {timings['ann_cuda_fp32']['total_online']['p95_ms']:.2f} |",
        "",
        "---",
        "",
        "## 表 4：110,591 规模库 GPU 离线与在线耗时分项",
        "",
        "> 重要口径：**在线 `63.19 ms`（FP32）/ `41.65 ms`（FP16）为语料向量与稀疏图常驻 GPU、不含 LLM 生成耗时的纯检索+求解+NLI 延迟**（无跨查询缓存、1 次 warmup、`torch.cuda.synchronize()` 同步）；单查询 4 条探针的 BGE GPU 编码耗时另列。",
        "",
        "### 4a. 在线分阶段耗时（ms / 查询）",
        "",
        "| 配置 | 全库单侧扫描 | 初排求解 | Top-30 选取 | Top-30 NLI | 终排求解 | Top-10 排序 | 在线合计 mean / p50 / p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("精确图 + NLI FP32", "exact_cuda_fp32"),
        ("精确图 + NLI FP16", "exact_cuda_fp16"),
        ("HNSW 图 + NLI FP32", "ann_cuda_fp32"),
    ):
        t = timings[key]
        lines.append(
            f"| {label} | {t['scan']['mean_ms']:.2f} | {t['init_solve']['mean_ms']:.2f} ({t['init_jacobi_iters_mean']:.0f} 步) | "
            f"{t['topm_select']['mean_ms']:.2f} | {t['nli_top30']['mean_ms']:.2f} | "
            f"{t['final_solve']['mean_ms']:.2f} ({t['final_jacobi_iters_mean']:.0f} 步) | "
            f"{t['rank_top10']['mean_ms']:.2f} | "
            f"{t['total_online']['mean_ms']:.2f} / {t['total_online']['p50_ms']:.2f} / {t['total_online']['p95_ms']:.2f} |"
        )
    p4 = timings["probe_4_bge_gpu_30q"]
    lines.extend([
        "",
        f"- **4 条探针 BGE GPU 编码（另列，前 30 查询实测）**：mean **`{p4['mean_ms']:.2f} ms`**（p50 `{p4['p50_ms']:.2f}` / p95 `{p4['p95_ms']:.2f}` ms）。",
        f"- **参考对照（硬件口径不同，仅作量级参考）**：同机 CPU `bm25` mean `{timings['bm25_query']['mean_ms']:.2f} ms`（建倒排 `{timings['bm25_build_seconds']:.2f} s`）；同机 CPU `BiCGSTAB` 两次图求解 mean `{timings['exact_cuda_fp32']['cpu_bicgstab_both_solves_10q']['mean_ms']:.2f} ms`（10q）；历史 CPU `sparsecl_msmarco` 检索 p50/p95 `{timings['historical_sparsecl_msmarco_timing']['retrieval']['p50_ms']:.2f} / {timings['historical_sparsecl_msmarco_timing']['retrieval']['p95_ms']:.2f} ms`（未含候选重编码）。",
        f"- **一次性离线与历史 LLM 开销**：精确图构建 `{timings['historical_graph_build']['sparse_exact']['total_seconds']:.2f} s` vs HNSW 近似图 `{timings['historical_graph_build']['ann_graph_exact_probes']['total_seconds']:.2f} s`（`index {timings['historical_graph_build']['ann_graph_exact_probes']['index_seconds']:.2f} s + adj {timings['historical_graph_build']['ann_graph_exact_probes']['adjacency_seconds']:.2f} s`）；精确 Gram/边统计预处理 `{timings['precompute_gram_edge_seconds']:.2f} s`；NLI 加载 `{timings['nli_load_fp32_seconds']:.2f} s`（FP32）/ `{timings['nli_load_fp16_seconds']:.2f} s`（FP16）。历史 LLM 生成 100 查询墙钟 `{timings['historical_llm_wall_seconds_100q']:.2f} s` 系旧慢网关（本次未重跑）。",
        "",
        "---",
        "",
        "## 附表：金标不完备性诊断（保留原 qrels，不单方补标）",
        "",
        "改造版 MS MARCO 金标仅标注同源 3 条 `contra`，跨来源真实冲突按 0 计分。",
        "",
        "| 方法（Top-3，共 300 席） | `gold_same_contra` | `same_source_para` | `cross_source_contra` | `cross_source_para` |",
        "|---|---:|---:|---:|---:|",
    ])
    for key in ("nli_absorbing_graph", "wo_nli_absorption", "wo_bank_centering", "sparsecl_msmarco", "bge_dense"):
        c = summary["cat_top3"][key]
        lines.append(
            f"| {key} | {c.get('gold_same_contra', 0)} | {c.get('same_source_para', 0)} | "
            f"{c.get('cross_source_contra', 0)} | {c.get('cross_source_para', 0)} |"
        )
    lines.extend([
        "",
        "| 主方法 Top-30 内文档类别 | 数量 | `P(con)` 均值 | `P(con)` 中位数 | `P(con) > 0.5` 占比 |",
        "|---|---:|---:|---:|---:|",
    ])
    for cat, st in summary["cat_pcon_in_main_top30"].items():
        lines.append(f"| `{cat}` | {st['count']} | {st['mean']:.4f} | {st['median']:.4f} | {st['frac_gt_05']*100:.1f}% |")
    lines.append("")
    return "\n".join(lines)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--from-summary", action="store_true", help="Render report directly from existing summary.json without re-running GPU evaluation.")
    args = parser.parse_args()
    out_dir: Path = args.output
    report_path: Path = args.report
    if args.from_summary:
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        report_path.parent.mkdir(parents=True, exist_ok=True)
        md = build_report(summary)
        report_path.write_text(md, encoding="utf-8")
        print(f"Generated report from {out_dir / 'summary.json'} -> {report_path}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = perf_counter()
    print("=== Loading verified MS MARCO 100 inputs ===", flush=True)
    ids, texts, queries, qrels, bank32, probes32, graphs_raw, ann_summary = load_verified_inputs()
    id_to_idx = {mid: i for i, mid in enumerate(ids)}
    n_full = len(ids)
    qids = [q["query_id"] for q in queries]
    q_indices = [id_to_idx[qid] for qid in qids]
    q_texts = [q["content"] for q in queries]

    bank64 = bank32.astype(np.float64)
    bank64 /= np.linalg.norm(bank64, axis=1, keepdims=True)
    probes64 = probes32.astype(np.float64)
    probes64 /= np.linalg.norm(probes64, axis=2, keepdims=True)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}, torch={torch.__version__}, cuda={torch.version.cuda}", flush=True)

    print("=== Running mathematical self-checks ===", flush=True)
    checks = verify_exact_equivalence(bank64, probes64, ids, texts)
    print("Self-checks passed:", json.dumps(checks), flush=True)

    print("=== Precomputing exact corpus Gram & edge FP64 similarities ===", flush=True)
    t_pre = perf_counter()
    vec_sum, gram, edge_sims = precompute_bank_stats(bank64, {k: v[0] for k, v in graphs_raw.items()})
    pre_sec = perf_counter() - t_pre
    print(f"Precompute done in {pre_sec:.2f}s", flush=True)

    # Check exact BM25 and BGE Dense and Hybrid RRF across all 100 queries
    print("=== Running BM25, BGE Dense, and Hybrid RRF baselines ===", flush=True)
    t_bm25_idx = perf_counter()
    bm25 = InvertedBM25(texts)
    bm25_build_sec = perf_counter() - t_bm25_idx

    bm25_ranks, bm25_scores = {}, {}
    bge_ranks, bge_scores = {}, {}
    hybrid_ranks, hybrid_scores = {}, {}
    bm25_q_ms, bge_q_ms = [], []
    bank32_t = torch.from_numpy(bank32).to(device)
    bank64_t = torch.from_numpy(bank64).to(device)

    for q_i, qid, qidx, qtxt in zip(range(len(queries)), qids, q_indices, q_texts):
        eids = ids[:qidx] + ids[qidx + 1:]
        # BM25
        t0 = perf_counter()
        s_bm = bm25.score(qtxt)
        s_bm_excl = np.delete(s_bm, qidx)
        bm_top = topk_stable(s_bm_excl, eids, 100)
        bm25_q_ms.append((perf_counter() - t0) * 1000.0)
        bm25_ranks[qid] = [eids[j] for j in bm_top[:10]]
        bm25_scores[qid] = [float(s_bm_excl[j]) for j in bm_top[:10]]

        # BGE Dense (GPU exact cosine)
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        vq_t = bank32_t[qidx]
        s_bg = (bank32_t @ vq_t)
        s_bg[qidx] = -1e9
        vals, pos = torch.topk(s_bg, k=120)
        torch.cuda.synchronize(device)
        bg_np = s_bg.cpu().numpy()
        bg_excl = np.delete(bg_np, qidx)
        bg_top = topk_stable(bg_excl, eids, 100)
        bge_q_ms.append((perf_counter() - t0) * 1000.0)
        bge_ranks[qid] = [eids[j] for j in bg_top[:10]]
        bge_scores[qid] = [float(bg_excl[j]) for j in bg_top[:10]]

        # Exact full-bank RRF(BM25, BGE Dense)
        bm_order = topk_stable(s_bm_excl, eids, len(eids))
        bg_order = topk_stable(bg_excl, eids, len(eids))
        rrf = np.zeros(len(eids), dtype=np.float64)
        rrf[bm_order] += 1.0 / (60.0 + np.arange(1, len(eids) + 1))
        rrf[bg_order] += 1.0 / (60.0 + np.arange(1, len(eids) + 1))
        hy_top = topk_stable(rrf, eids, 10)
        hybrid_ranks[qid] = [eids[j] for j in hy_top]
        hybrid_scores[qid] = [float(rrf[j]) for j in hy_top]
    print(f"BM25 build={bm25_build_sec:.2f}s, q_mean={np.mean(bm25_q_ms):.2f}ms; BGE q_mean={np.mean(bge_q_ms):.2f}ms", flush=True)

    # First stage: compute all graph initial solves & Top-30 candidate pools for NLI
    print("=== Stage 1: Exact initial solves & collecting Top-30 candidate pairs ===", flush=True)
    cache_state = {}
    unique_pairs: dict[tuple[str, str], int] = {}
    max_res_init = 0.0
    thr_list = []

    for q_i, qid, qidx, qtxt in zip(range(len(queries)), qids, q_indices, q_texts):
        eids = ids[:qidx] + ids[qidx + 1:]
        vq = bank64[qidx]
        p4 = probes64[q_i]
        pmean = p4.mean(axis=0)
        mu, thr, mean_off, std_off = exact_excl_stats(vec_sum, gram, vq, n_full)
        thr_list.append(thr)

        # Keep GPU view excluding qidx without copying entire bank each time: mask via index/cat
        bank_excl = np.delete(bank64, qidx, axis=0)
        s_old_cent = (bank_excl - mu) @ (pmean - mu)
        u_cent = s_old_cent - s_old_cent.min()
        s_new_cent = (bank_excl - mu) @ (vq - mu)
        d_vec_pen = np.maximum(0.0, s_new_cent - s_old_cent)

        s_old_raw = bank_excl @ pmean
        u_raw = s_old_raw - s_old_raw.min()
        s_max_raw = np.max(bank_excl @ p4.T, axis=1)

        # Exact graph
        nb_ex, w_ex, deg_ex = build_excl_csr_edges(graphs_raw["sparse_exact"][0], edge_sims["sparse_exact"], qidx, thr)
        nb_ex_t = torch.from_numpy(nb_ex).to(device)
        w_ex_t = torch.from_numpy(w_ex).to(device)
        deg_ex_t = torch.from_numpy(deg_ex).to(device)
        u_cent_t = torch.from_numpy(u_cent).to(device)
        u_raw_t = torch.from_numpy(u_raw).to(device)

        f0_ex_t, it0_ex, r0_ex = solve_jacobi_gpu(nb_ex_t, w_ex_t, deg_ex_t, u_cent_t, LAM, None)
        f0_ex = f0_ex_t.cpu().numpy()
        f0_raw_t, _, r0_raw = solve_jacobi_gpu(nb_ex_t, w_ex_t, deg_ex_t, u_raw_t, LAM, None)
        f0_raw = f0_raw_t.cpu().numpy()

        # Bi-encoder state_contrast_graph (old main method, beta=2.0, lam=2.5)
        vec_bd_t = torch.from_numpy(STATE_CONTRAST_BETA * d_vec_pen).to(device)
        f_sc_t, _, r_sc = solve_jacobi_gpu(nb_ex_t, w_ex_t, deg_ex_t, u_cent_t, STATE_CONTRAST_LAMBDA, vec_bd_t)
        f_sc = f_sc_t.cpu().numpy()

        # ANN graph (HNSW Top-5)
        nb_an, w_an, deg_an = build_excl_csr_edges(graphs_raw["ann_graph_exact_probes"][0], edge_sims["ann_graph_exact_probes"], qidx, thr)
        nb_an_t = torch.from_numpy(nb_an).to(device)
        w_an_t = torch.from_numpy(w_an).to(device)
        deg_an_t = torch.from_numpy(deg_an).to(device)
        f0_an_t, _, r0_an = solve_jacobi_gpu(nb_an_t, w_an_t, deg_an_t, u_cent_t, LAM, None)
        f0_an = f0_an_t.cpu().numpy()

        max_res_init = max(max_res_init, r0_ex, r0_raw, r_sc, r0_an)
        assert max_res_init < 1e-10, f"Initial solve residual too high at {qid}: {max_res_init}"

        top30_ex = topk_stable(f0_ex, eids, TOP_M)
        top30_raw = topk_stable(f0_raw, eids, TOP_M)
        top30_nograph = topk_stable(u_cent, eids, TOP_M)
        top30_an = topk_stable(f0_an, eids, TOP_M)

        for pool in (top30_ex, top30_raw, top30_nograph, top30_an):
            for j in pool:
                pair = (qtxt, texts[id_to_idx[eids[j]]])
                if pair not in unique_pairs:
                    unique_pairs[pair] = len(unique_pairs)

        cache_state[qid] = {
            "qidx": qidx, "qtxt": qtxt, "eids": eids, "thr": thr,
            "u_cent": u_cent, "u_raw": u_raw, "s_old_cent": s_old_cent, "s_old_raw": s_old_raw, "s_max_raw": s_max_raw,
            "f0_ex": f0_ex, "f0_raw": f0_raw, "f_sc": f_sc, "f0_an": f0_an,
            "top30_ex": top30_ex, "top30_raw": top30_raw, "top30_nograph": top30_nograph, "top30_an": top30_an,
            "nb_ex": nb_ex, "w_ex": w_ex, "deg_ex": deg_ex,
            "nb_an": nb_an, "w_an": w_an, "deg_an": deg_an,
        }
        if (q_i + 1) % 25 == 0:
            print(f"  Stage 1: {q_i+1}/{len(queries)} done, unique_pairs={len(unique_pairs)}, max_res={max_res_init:.2e}", flush=True)

    pair_list = list(unique_pairs.keys())
    print(f"Total unique NLI pairs across all arms: {len(pair_list)} (thr range [{min(thr_list):.6f}, {max(thr_list):.6f}])", flush=True)

    # Check token lengths with DeBERTa-v3 tokenizer BEFORE scoring
    scorer_fp32 = LocalNLIScorer(backend="pytorch_cuda_fp32", device="cuda", batch_size=32)
    t_load32 = perf_counter()
    scorer_fp32.load()
    load_fp32_s = perf_counter() - t_load32
    id_fp32 = scorer_fp32.identity()
    print(f"Loaded NLI FP32 in {load_fp32_s:.3f}s: {json.dumps(id_fp32)}", flush=True)
    assert id_fp32["actual_backend"] == "pytorch_cuda_fp32"
    assert id_fp32["contradiction_index"] == 2

    tok = scorer_fp32._tokenizer
    enc_lens = []
    for start in range(0, len(pair_list), 256):
        batch = pair_list[start:start + 256]
        enc = tok([p[0] for p in batch], [p[1] for p in batch], truncation=False, add_special_tokens=True)
        enc_lens.extend(len(x) for x in enc["input_ids"])
    enc_arr = np.asarray(enc_lens)
    tok_stats = {
        "total_unique_pairs": len(pair_list),
        "max_tokens": int(enc_arr.max()),
        "p95_tokens": float(np.percentile(enc_arr, 95)),
        "p99_tokens": float(np.percentile(enc_arr, 99)),
        "mean_tokens": float(enc_arr.mean()),
        "gt_512_count": int((enc_arr > 512).sum()),
        "max_length_used": scorer_fp32.max_length,
    }
    print("Token stats:", json.dumps(tok_stats), flush=True)

    # Score all unique pairs in FP32
    t_nli_all = perf_counter()
    probs_fp32_all = np.asarray(scorer_fp32(pair_list), dtype=np.float64)
    torch.cuda.synchronize(device)
    nli_all_fp32_s = perf_counter() - t_nli_all
    p_map_fp32 = {pair: float(p) for pair, p in zip(pair_list, probs_fp32_all)}
    print(f"Scored {len(pair_list)} unique pairs (FP32) in {nli_all_fp32_s:.2f}s ({nli_all_fp32_s*1000/len(pair_list):.2f} ms/pair)", flush=True)

    # Also load FP16 scorer for precision & speed comparison
    scorer_fp16 = LocalNLIScorer(backend="pytorch_cuda_fp16", device="cuda", batch_size=32)
    t_load16 = perf_counter()
    scorer_fp16.load()
    load_fp16_s = perf_counter() - t_load16
    id_fp16 = scorer_fp16.identity()
    t_nli16_all = perf_counter()
    probs_fp16_all = np.asarray(scorer_fp16(pair_list), dtype=np.float64)
    torch.cuda.synchronize(device)
    nli_all_fp16_s = perf_counter() - t_nli16_all
    p_map_fp16 = {pair: float(p) for pair, p in zip(pair_list, probs_fp16_all)}
    diff_fp = np.abs(probs_fp32_all - probs_fp16_all)
    from scipy.stats import spearmanr
    fp16_err = {
        "MAE": float(diff_fp.mean()),
        "MaxAE": float(diff_fp.max()),
        "Spearman": float(spearmanr(probs_fp32_all, probs_fp16_all).statistic),
    }
    print(f"Scored {len(pair_list)} unique pairs (FP16) in {nli_all_fp16_s:.2f}s; vs FP32: {json.dumps(fp16_err)}", flush=True)

    # Save NLI cache
    (out_dir / "nli_cache_cuda_fp32.json").write_text(
        json.dumps([{"q": p[0], "d": p[1], "p_con": float(v)} for p, v in zip(pair_list, probs_fp32_all)], ensure_ascii=False)
    )

    # Stage 2: solve final absorbing systems for all arms
    print("=== Stage 2: Solving final absorbing graph arms ===", flush=True)
    arm_names = [
        "nli_absorbing_graph",
        "nli_absorbing_graph_fp16",
        "nli_absorbing_graph_ann",
        "wo_nli_absorption",
        "wo_bank_centering",
        "wo_directed_graph",
        "post_graph_nli",
        "probes_mean_centered",
        "probes_mean_raw",
        "probes_max_raw",
        "state_contrast_graph",
    ]
    arm_ranks = {a: {} for a in arm_names}
    arm_scores = {a: {} for a in arm_names}
    max_res_final = 0.0
    cat_pcon = defaultdict(list)

    def solve_abs(st, nb_k, w_k, deg_k, u_arr, pool, p_map):
        nonlocal max_res_final
        eids = st["eids"]
        qtxt = st["qtxt"]
        d = np.full(len(eids), D_TAIL, dtype=np.float64)
        for j in pool:
            d[j] = 1.0 - p_map[(qtxt, texts[id_to_idx[eids[j]]])]
        f_t, _, res = solve_jacobi_gpu(
            torch.from_numpy(nb_k).to(device),
            torch.from_numpy(w_k).to(device),
            torch.from_numpy(deg_k).to(device),
            torch.from_numpy(u_arr).to(device),
            LAM,
            torch.from_numpy(BETA * d).to(device),
        )
        max_res_final = max(max_res_final, res)
        assert res < 1e-10
        return f_t.cpu().numpy()

    for qid in qids:
        st = cache_state[qid]
        eids = st["eids"]
        qtxt = st["qtxt"]
        gold = set(qrels[qid])

        # Record P(con) by doc category inside main Top-30 pool
        for j in st["top30_ex"]:
            did = eids[j]
            cat_pcon[doc_category(did, qid, gold)].append(p_map_fp32[(qtxt, texts[id_to_idx[did]])])

        f_main = solve_abs(st, st["nb_ex"], st["w_ex"], st["deg_ex"], st["u_cent"], st["top30_ex"], p_map_fp32)
        f_main16 = solve_abs(st, st["nb_ex"], st["w_ex"], st["deg_ex"], st["u_cent"], st["top30_ex"], p_map_fp16)
        f_ann = solve_abs(st, st["nb_an"], st["w_an"], st["deg_an"], st["u_cent"], st["top30_an"], p_map_fp32)
        f_raw = solve_abs(st, st["nb_ex"], st["w_ex"], st["deg_ex"], st["u_raw"], st["top30_raw"], p_map_fp32)

        # w/o directed graph (lambda=0, independent Top-30)
        d_ng = np.full(len(eids), D_TAIL, dtype=np.float64)
        for j in st["top30_nograph"]:
            d_ng[j] = 1.0 - p_map_fp32[(qtxt, texts[id_to_idx[eids[j]]])]
        f_ng = st["u_cent"] / (1.0 + BETA * d_ng)

        # post-graph NLI
        d_pg = np.full(len(eids), D_TAIL, dtype=np.float64)
        for j in st["top30_ex"]:
            d_pg[j] = 1.0 - p_map_fp32[(qtxt, texts[id_to_idx[eids[j]]])]
        f_pg = st["f0_ex"] / (1.0 + BETA * d_pg)

        outputs = {
            "nli_absorbing_graph": (f_main, 30),
            "nli_absorbing_graph_fp16": (f_main16, 30),
            "nli_absorbing_graph_ann": (f_ann, 30),
            "wo_nli_absorption": (st["f0_ex"], 30),
            "wo_bank_centering": (f_raw, 30),
            "wo_directed_graph": (f_ng, 30),
            "post_graph_nli": (f_pg, 30),
            "probes_mean_centered": (st["s_old_cent"], 30),
            "probes_mean_raw": (st["s_old_raw"], 30),
            "probes_max_raw": (st["s_max_raw"], 30),
            "state_contrast_graph": (st["f_sc"], 30),
        }
        for name, (arr, k) in outputs.items():
            top = topk_stable(arr, eids, k)
            arm_ranks[name][qid] = [eids[j] for j in top]
            arm_scores[name][qid] = [float(arr[j]) for j in top]

    # Add baselines & saved historical arms
    arm_ranks["bm25"], arm_scores["bm25"] = bm25_ranks, bm25_scores
    arm_ranks["bge_dense"], arm_scores["bge_dense"] = bge_ranks, bge_scores
    arm_ranks["hybrid_rrf"], arm_scores["hybrid_rrf"] = hybrid_ranks, hybrid_scores

    saved_specs = {
        "sparsecl_msmarco": (SRC_SCL_M / "rankings.jsonl", "sparsecl_msmarco"),
        "sparsecl_arguana": (SRC_SCL_T / "rankings.jsonl", "sparsecl_arguana"),
        "sparsecl_hotpotqa": (SRC_SCL_T / "rankings.jsonl", "sparsecl_hotpotqa"),
        "old_sparse_exact": (SRC_ANN / "rankings.jsonl", "sparse_exact"),
        "old_ann_graph_ann_probes": (SRC_ANN / "rankings.jsonl", "ann_graph_ann_probes"),
        "old_sparse_exact_bank_cent": (SRC_BC / "rankings.jsonl", "sparse_exact"),
    }
    for key, (path, aname) in saved_specs.items():
        arm_ranks[key], arm_scores[key] = load_saved_arm(path, aname)

    # Evaluate everything with pytrec_eval verification
    metrics = {}
    per_q_ndcg = {}
    per_q_r = {}
    for name, ranks in arm_ranks.items():
        sc = arm_scores.get(name)
        m, nd, rr = eval_rankings(ranks, qrels, check_scores=sc)
        metrics[name] = m
        per_q_ndcg[name] = nd
        per_q_r[name] = rr

    # Verify saved baseline metrics match their summary.json
    s_scl_m = json.loads((SRC_SCL_M / "summary.json").read_text())["metrics"]["sparsecl_msmarco"]
    assert metrics["sparsecl_msmarco"]["hits5"] == s_scl_m["hits5"]
    assert metrics["sparsecl_msmarco"]["hits10"] == s_scl_m["hits10"]
    assert abs(metrics["sparsecl_msmarco"]["NDCG@10"] - s_scl_m["ndcg10"]) < 1e-12
    s_ann_m = json.loads((SRC_ANN / "summary.json").read_text())["metrics"]["static"]["Overall"]["sparse_exact"]
    assert metrics["old_sparse_exact"]["hits10"] == s_ann_m["hits10"]
    assert abs(metrics["old_sparse_exact"]["NDCG@10"] - s_ann_m["ndcg10"]) < 1e-12
    s_bc_m = json.loads((SRC_BC / "summary.json").read_text())["metrics"]["static"]["Overall"]["sparse_exact"]
    assert metrics["old_sparse_exact_bank_cent"]["hits10"] == s_bc_m["hits10"]
    assert abs(metrics["old_sparse_exact_bank_cent"]["NDCG@10"] - s_bc_m["ndcg10"]) < 1e-12

    # Check top-10 exact agreement main vs fp16 / ann
    fp16_same_top10 = sum(arm_ranks["nli_absorbing_graph"][q][:10] == arm_ranks["nli_absorbing_graph_fp16"][q][:10] for q in qids)
    ann_same_top10 = sum(arm_ranks["nli_absorbing_graph"][q][:10] == arm_ranks["nli_absorbing_graph_ann"][q][:10] for q in qids)
    ann_overlap = sum(len(set(arm_ranks["nli_absorbing_graph"][q][:10]) & set(arm_ranks["nli_absorbing_graph_ann"][q][:10])) for q in qids)

    # Top-3 / Top-10 category breakdown (gold incompleteness diagnostic)
    cat_top3 = {
        a: topk_category_breakdown(arm_ranks[a], qrels, 3)
        for a in ("nli_absorbing_graph", "wo_nli_absorption", "wo_bank_centering", "sparsecl_msmarco", "bge_dense")
    }
    cat_top10 = {
        a: topk_category_breakdown(arm_ranks[a], qrels, 10)
        for a in ("nli_absorbing_graph", "wo_nli_absorption", "wo_bank_centering", "sparsecl_msmarco", "bge_dense")
    }
    cat_pcon_summary = {
        cat: {
            "count": len(vals),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "frac_gt_05": float(np.mean(np.asarray(vals) > 0.5)),
        }
        for cat, vals in sorted(cat_pcon.items())
    }

    # Paired bootstrap + Wilcoxon stats
    comparisons = {}
    for other in (
        "wo_nli_absorption", "wo_bank_centering", "wo_directed_graph", "post_graph_nli",
        "state_contrast_graph", "probes_mean_centered", "probes_mean_raw", "old_sparse_exact",
        "sparsecl_msmarco", "sparsecl_hotpotqa", "sparsecl_arguana", "bge_dense", "bm25",
    ):
        comparisons[f"main_vs_{other}"] = {
            "R@3": paired_stats([per_q_r["nli_absorbing_graph"][3][q] for q in qids], [per_q_r[other][3][q] for q in qids]),
            "R@5": paired_stats([per_q_r["nli_absorbing_graph"][5][q] for q in qids], [per_q_r[other][5][q] for q in qids]),
            "R@10": paired_stats([per_q_r["nli_absorbing_graph"][10][q] for q in qids], [per_q_r[other][10][q] for q in qids]),
            "NDCG@10": paired_stats([per_q_ndcg["nli_absorbing_graph"][q] for q in qids], [per_q_ndcg[other][q] for q in qids]),
        }

    # Stage 3: Strict uncached per-query online latency benchmark (100 queries, 1 warmup, synced)
    print("=== Stage 3: Uncached online latency benchmark (100 queries) ===", flush=True)
    def bench_online(scorer, label, use_ann=False):
        g_key = "ann_graph_exact_probes" if use_ann else "sparse_exact"
        # Warmup on query 0
        st0 = cache_state[qids[0]]
        nb0, w0, deg0 = (st0["nb_an"], st0["w_an"], st0["deg_an"]) if use_ann else (st0["nb_ex"], st0["w_ex"], st0["deg_ex"])
        nb0_t, w0_t, deg0_t = torch.from_numpy(nb0).to(device), torch.from_numpy(w0).to(device), torch.from_numpy(deg0).to(device)
        bank0_t = torch.from_numpy(bank64).to(device)
        _ = bank0_t @ torch.from_numpy(probes64[0].mean(axis=0)).to(device)
        _ = scorer([(st0["qtxt"], texts[id_to_idx[st0["eids"][j]]]) for j in st0["top30_ex"]])
        torch.cuda.synchronize(device)

        scan_ms, init_ms, topm_ms, nli_ms, final_ms, rank_ms, tot_ms = ([] for _ in range(7))
        init_iters_l, final_iters_l = [], []
        cpu_bicg_ms = []
        vsum_t = torch.from_numpy(vec_sum).to(device)

        for q_i, qid in enumerate(qids):
            st = cache_state[qid]
            qidx = st["qidx"]
            eids = st["eids"]
            qtxt = st["qtxt"]
            pmean_t = torch.from_numpy(probes64[q_i].mean(axis=0)).to(device)
            vq_t = bank64_t[qidx]
            nb_k, w_k, deg_k = (st["nb_an"], st["w_an"], st["deg_an"]) if use_ann else (st["nb_ex"], st["w_ex"], st["deg_ex"])
            nb_t = torch.from_numpy(nb_k).to(device)
            w_t = torch.from_numpy(w_k).to(device)
            deg_t = torch.from_numpy(deg_k).to(device)

            # Single-side centered exact scan on GPU (excluding qidx via masking -inf)
            torch.cuda.synchronize(device)
            t_all = perf_counter()
            t0 = perf_counter()
            mu_t = (vsum_t - vq_t) / (n_full - 1)
            diff_t = pmean_t - mu_t
            # s_i = (v_i - mu)^T diff = v_i^T diff - mu^T diff (constant cancels in u = s - min(s))
            s_all = bank64_t @ diff_t - (mu_t @ diff_t)
            s_excl_t = torch.cat([s_all[:qidx], s_all[qidx + 1:]])
            u_t = s_excl_t - torch.min(s_excl_t)
            torch.cuda.synchronize(device)
            t1 = perf_counter()

            # Initial sparse graph solve on GPU
            f0_t, it0, _ = solve_jacobi_gpu(nb_t, w_t, deg_t, u_t, LAM, None)
            torch.cuda.synchronize(device)
            t2 = perf_counter()

            # Top-30 selection (GPU topk + deterministic CPU tie-break on boundary if needed)
            vals30, idx30 = torch.topk(f0_t, k=TOP_M + 5)
            f0_cand = vals30.cpu().numpy()
            i_cand = idx30.cpu().numpy()
            # Tie-safe order on the Top-35 candidate slice (verify 30th != 31st)
            if f0_cand[TOP_M - 1] > f0_cand[TOP_M]:
                sel30 = i_cand[:TOP_M].tolist()
            else:
                sel30 = topk_stable(f0_t.cpu().numpy(), eids, TOP_M)
            pairs = [(qtxt, texts[id_to_idx[eids[j]]]) for j in sel30]
            t3 = perf_counter()

            # Local Top-30 NLI (uncached!)
            probs = scorer(pairs)
            torch.cuda.synchronize(device)
            t4 = perf_counter()

            # Final sparse absorbing solve on GPU
            bd_t = torch.full((n_full - 1,), BETA * D_TAIL, dtype=torch.float64, device=device)
            bd_t[torch.tensor(sel30, dtype=torch.long, device=device)] = torch.tensor(
                [BETA * (1.0 - float(p)) for p in probs], dtype=torch.float64, device=device
            )
            f_t, it1, _ = solve_jacobi_gpu(nb_t, w_t, deg_t, u_t, LAM, bd_t)
            torch.cuda.synchronize(device)
            t5 = perf_counter()

            # Final Top-10 rank
            vals10, idx10 = torch.topk(f_t, k=15)
            fc = vals10.cpu().numpy()
            ic = idx10.cpu().numpy()
            if fc[9] > fc[10]:
                top10 = ic[:10].tolist()
            else:
                top10 = topk_stable(f_t.cpu().numpy(), eids, 10)
            t6 = perf_counter()

            scan_ms.append((t1 - t0) * 1000.0)
            init_ms.append((t2 - t1) * 1000.0)
            topm_ms.append((t3 - t2) * 1000.0)
            nli_ms.append((t4 - t3) * 1000.0)
            final_ms.append((t5 - t4) * 1000.0)
            rank_ms.append((t6 - t5) * 1000.0)
            tot_ms.append((t6 - t_all) * 1000.0)
            init_iters_l.append(it0)
            final_iters_l.append(it1)

            # Spot-check CPU BiCGSTAB timing on first 10 queries
            if label == "exact_cuda_fp32" and q_i < 10:
                u_cpu = u_t.cpu().numpy()
                bd_cpu = bd_t.cpu().numpy()
                tc0 = perf_counter()
                _, _ = solve_bicgstab_cpu(nb_k, w_k, deg_k, u_cpu, LAM, None)
                _, _ = solve_bicgstab_cpu(nb_k, w_k, deg_k, u_cpu, LAM, bd_cpu)
                cpu_bicg_ms.append((perf_counter() - tc0) * 1000.0)

        res = {
            "scan": timing_summary(scan_ms),
            "init_solve": timing_summary(init_ms),
            "topm_select": timing_summary(topm_ms),
            "nli_top30": timing_summary(nli_ms),
            "final_solve": timing_summary(final_ms),
            "rank_top10": timing_summary(rank_ms),
            "total_online": timing_summary(tot_ms),
            "init_jacobi_iters_mean": float(np.mean(init_iters_l)),
            "final_jacobi_iters_mean": float(np.mean(final_iters_l)),
        }
        if cpu_bicg_ms:
            res["cpu_bicgstab_both_solves_10q"] = timing_summary(cpu_bicg_ms)
        return res

    # Also measure single-query BGE probe encoding latency on GPU (4 probes)
    from memory_retrieval.encoders import FrozenEncoder, MODEL_ROOT
    t_bge_load = perf_counter()
    bge_enc = FrozenEncoder("bge", MODEL_ROOT, device="cuda")
    bge_load_s = perf_counter() - t_bge_load
    probe_enc_ms = []
    # Warmup
    _ = bge_enc.encode_groups({"w": ["warmup sentence one", "warmup sentence two", "warmup sentence three", "warmup sentence four"]})
    req_by_q = ann_summary["provenance"]["generation"]["request_by_query"]
    for qid in qids[:30]:
        rec = json.loads((SRC_ANN / f"requests/anchored_four_dimension/{req_by_q[qid]}.json").read_text())
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        _ = bge_enc.encode_groups({"p": rec["texts"]})
        torch.cuda.synchronize(device)
        probe_enc_ms.append((perf_counter() - t0) * 1000.0)

    timings = {
        "exact_cuda_fp32": bench_online(scorer_fp32, "exact_cuda_fp32", use_ann=False),
        "exact_cuda_fp16": bench_online(scorer_fp16, "exact_cuda_fp16", use_ann=False),
        "ann_cuda_fp32": bench_online(scorer_fp32, "ann_cuda_fp32", use_ann=True),
        "probe_4_bge_gpu_30q": timing_summary(probe_enc_ms),
        "bge_load_seconds": bge_load_s,
        "nli_load_fp32_seconds": load_fp32_s,
        "nli_load_fp16_seconds": load_fp16_s,
        "bm25_build_seconds": bm25_build_sec,
        "bm25_query": timing_summary(bm25_q_ms),
        "bge_exact_query_with_cpu_sort": timing_summary(bge_q_ms),
        "precompute_gram_edge_seconds": pre_sec,
        "dedup_nli_fp32_seconds": nli_all_fp32_s,
        "dedup_nli_fp16_seconds": nli_all_fp16_s,
        "historical_graph_build": ann_summary["build"],
        "historical_corpus_bge_sum_forward_seconds": ann_summary["provenance"]["encoding"]["corpus"]["sum_forward_seconds"],
        "historical_llm_wall_seconds_100q": ann_summary["provenance"]["generation"]["wall_seconds_this_invocation"],
        "historical_sparsecl_msmarco_timing": {
            "coarse_build_s": json.loads((SRC_SCL_M / "coarse.json").read_text())["build_seconds"],
            "retrieval": json.loads((SRC_SCL_M / "summary.json").read_text())["metrics"]["sparsecl_msmarco"]["retrieval"],
        },
        "total_script_seconds": perf_counter() - t_start,
    }

    # Verify strict GPU vs CPU scan/solve timing note + dump summary
    summary = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "n_corpus_total": n_full,
        "n_corpus_per_query": n_full - 1,
        "n_queries": len(queries),
        "n_targets": sum(len(v) for v in qrels.values()),
        "params": {"top_m": TOP_M, "d_tail": D_TAIL, "beta": BETA, "lambda": LAM, "k": STATE_CONTRAST_K, "sigma_edge": STATE_CONTRAST_EDGE_SIGMA},
        "threshold_range": [float(min(thr_list)), float(max(thr_list))],
        "self_checks": checks,
        "max_residual_init": max_res_init,
        "max_residual_final": max_res_final,
        "token_stats": tok_stats,
        "nli_identity_fp32": id_fp32,
        "nli_identity_fp16": id_fp16,
        "fp16_vs_fp32_prob_err": fp16_err,
        "fp16_same_top10_queries": fp16_same_top10,
        "ann_same_top10_queries": ann_same_top10,
        "ann_top10_overlap": ann_overlap,
        "metrics": metrics,
        "comparisons": comparisons,
        "cat_top3": cat_top3,
        "cat_top10": cat_top10,
        "cat_pcon_in_main_top30": cat_pcon_summary,
        "timings": timings,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    # Persist rankings for any follow-up audit
    rdir = out_dir / "rankings"
    rdir.mkdir(exist_ok=True)
    for name, rmap in arm_ranks.items():
        (rdir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps({"query_id": q, "ranked": rmap[q], "scores": arm_scores[name][q]}) for q in qids) + "\n"
        )

    print("\n=== RESULTS SUMMARY ===", flush=True)
    order_show = [
        "bm25", "bge_dense", "hybrid_rrf",
        "sparsecl_msmarco", "sparsecl_hotpotqa", "sparsecl_arguana",
        "old_sparse_exact", "old_ann_graph_ann_probes", "old_sparse_exact_bank_cent",
        "probes_mean_raw", "probes_mean_centered", "probes_max_raw",
        "state_contrast_graph", "wo_nli_absorption", "wo_bank_centering", "wo_directed_graph",
        "post_graph_nli", "nli_absorbing_graph_ann", "nli_absorbing_graph_fp16", "nli_absorbing_graph",
    ]
    print(f"{'Arm':30s} {'R@1':>7s} {'R@3':>7s} {'R@5':>7s} {'R@10':>7s} {'NDCG@10':>8s} {'Top1':>5s} {'R@30':>7s} {'err':>8s}")
    for k in order_show:
        m = metrics[k]
        r30 = f"{m['R@30']*100:6.2f}%" if "R@30" in m else "      -"
        err = f"{m['pytrec_raw_err']:.1e}" if m["pytrec_raw_err"] is not None else "-"
        print(f"{k:30s} {m['R@1']*100:6.2f}% {m['R@3']*100:6.2f}% {m['R@5']*100:6.2f}% {m['R@10']*100:6.2f}% {m['NDCG@10']:8.4f} {m['top1_queries']:5d} {r30:>7s} {err:>8s}")
    print("\n=== TIMING SUMMARY (mean / p50 / p95 ms) ===", flush=True)
    for k in ("exact_cuda_fp32", "exact_cuda_fp16", "ann_cuda_fp32"):
        t = timings[k]
        print(f"{k}: total={t['total_online']['mean_ms']:.2f} / {t['total_online']['p50_ms']:.2f} / {t['total_online']['p95_ms']:.2f} ms | "
              f"scan={t['scan']['mean_ms']:.2f} init={t['init_solve']['mean_ms']:.2f} nli={t['nli_top30']['mean_ms']:.2f} final={t['final_solve']['mean_ms']:.2f} "
              f"(iters {t['init_jacobi_iters_mean']:.0f}/{t['final_jacobi_iters_mean']:.0f})")
    print(f"4-probe BGE GPU encode (30q): {timings['probe_4_bge_gpu_30q']['mean_ms']:.2f} ms")
    print(f"CPU BiCGSTAB both solves (10q): {timings['exact_cuda_fp32']['cpu_bicgstab_both_solves_10q']['mean_ms']:.2f} ms")
    md = build_report(summary)
    report_path.write_text(md, encoding="utf-8")
    print(f"Saved full output to {out_dir / 'summary.json'} and {report_path} (total {timings['total_script_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

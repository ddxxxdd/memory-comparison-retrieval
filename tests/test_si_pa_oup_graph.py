from contextlib import redirect_stdout
from inspect import signature
from io import BytesIO, StringIO
import itertools
import json
import sys
import types

import numpy as np
import pytest

from memory_retrieval import experiment
from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import (
    ANCHORED_FOUR_DIM_PROMPT,
    GRAPH_METHODS,
    NLI_ABSORBING_GRAPH_METHOD,
    SI_PA_OUP_ACTIVE_DEGREE_EPS,
    SI_PA_OUP_ALPHA,
    SI_PA_OUP_BETA,
    SI_PA_OUP_CON_METHOD,
    SI_PA_OUP_D_TAIL,
    SI_PA_OUP_TOP_M,
    SI_PA_OUP_TRI_METHOD,
    SI_PA_UD_METHOD,
    STATE_CONTRAST_EDGE_SIGMA,
    STATE_CONTRAST_K,
    STATE_CONTRAST_METHOD,
    build_state_contrast_graph,
    compute_si_pa_oup_scores,
    compute_si_pa_ud_scores,
    solve_obstacle_uphill_parw,
)
from memory_retrieval.cli import run_cli
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, write_jsonl
from memory_retrieval.nli import (
    DEFAULT_NLI_BACKEND,
    DEFAULT_NLI_BATCH_SIZE,
    DEFAULT_NLI_MODEL,
    LocalNLIScorer,
    resolve_entailment_index,
    resolve_tri_label_indices,
    validate_tri_probs,
)


def documents(ids):
    return [Memory(mid, f"text for {mid}", "test") for mid in ids]


class TriStubScorer:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def score_tri_probs(self, pairs):
        self.calls.append(list(pairs))
        return [self.mapping[h] for _, h in pairs]

    def __call__(self, pairs):
        return [t[2] for t in self.score_tri_probs(pairs)]


def _oup_residual(f, b, w, alpha):
    diff = np.maximum(0.0, f[None, :] - f[:, None])
    return float(np.max(np.abs(f - alpha * np.sum(w * diff, axis=1) - b)))


def test_main_method_and_locked_constants():
    assert experiment.MAIN_METHOD == SI_PA_OUP_TRI_METHOD == "si_pa_oup_tri_graph"
    assert SI_PA_OUP_CON_METHOD == "si_pa_oup_con_graph"
    for name in (
        STATE_CONTRAST_METHOD,
        NLI_ABSORBING_GRAPH_METHOD,
        SI_PA_UD_METHOD,
        SI_PA_OUP_CON_METHOD,
        SI_PA_OUP_TRI_METHOD,
    ):
        assert name in GRAPH_METHODS
    assert (
        SI_PA_OUP_TOP_M,
        SI_PA_OUP_D_TAIL,
        SI_PA_OUP_BETA,
        SI_PA_OUP_ALPHA,
        SI_PA_OUP_ACTIVE_DEGREE_EPS,
    ) == (30, 1.0, 0.5, 1.0, 1e-6)
    assert "q_vec" not in signature(compute_si_pa_oup_scores).parameters


@pytest.mark.parametrize(
    "id2label,expected",
    [
        ({0: "entailment", 1: "neutral", 2: "contradiction"}, (0, 1, 2)),
        ({0: "Contradiction", 1: "ENTAILMENT", 2: " neutral "}, (1, 2, 0)),
        ({"0": "neutral", "1": "contradiction", "2": "entailment"}, (2, 0, 1)),
    ],
)
def test_resolve_tri_label_indices_and_entailment(id2label, expected):
    assert resolve_tri_label_indices(id2label) == expected
    assert resolve_entailment_index(id2label) == expected[0]


@pytest.mark.parametrize(
    "bad_map",
    [
        {},
        {0: "entailment", 1: "neutral"},
        {0: "neutral", 1: "contradiction"},
        {0: "entailment", 1: "contradiction"},
        {0: "entailment", 1: "entailment", 2: "contradiction"},
        {0: "entailment", 1: "neutral", 2: "contradiction", 3: "neutral"},
    ],
)
def test_resolve_tri_label_indices_rejects_missing_or_duplicate(bad_map):
    with pytest.raises(ValueError):
        resolve_tri_label_indices(bad_map)


def test_validate_tri_probs_simplex_and_bounds():
    valid = validate_tri_probs([[0.1, 0.2, 0.7], [-1e-7, 1.0 + 1e-7, 0.0]], 2)
    assert valid == [(0.1, 0.2, 0.7), (0.0, 1.0, 0.0)]
    assert validate_tri_probs([], 0) == []
    for bad in (
        [[0.2, 0.8]],
        [[0.1, 0.2, 0.6]],  # sum=0.9 violates simplex
        [[0.2, 0.3, 0.5002]],  # error 2e-4 > 1e-4
        [[float("nan"), 0.5, 0.5]],
        [[-0.01, 0.51, 0.5]],
        [[0.1, 1.01, 0.0]],
    ):
        with pytest.raises(ValueError):
            validate_tri_probs(bad, 1)


def test_local_nli_scorer_score_tri_probs_dynamic_id2label_and_backcompat(tmp_path, monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda n: None

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch.no_grad = _NoGrad

    class _FakeLogits:
        def __init__(self, data):
            self._data = data

        def cpu(self):
            return self

        def numpy(self):
            return self._data

    def fake_softmax(logits, dim=-1):
        arr = np.asarray(logits, dtype=np.float64)
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        exps = np.exp(shifted)
        return _FakeLogits(exps / np.sum(exps, axis=dim, keepdims=True))

    fake_torch.softmax = fake_softmax

    # Non-default order: 0=contradiction, 1=entailment, 2=neutral
    class _FakeConfig:
        id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

    class _FakeModel:
        def eval(self):
            return self

        def __call__(self, **kwargs):
            n = len(kwargs["input_ids"])
            return types.SimpleNamespace(logits=np.tile(np.array([[3.0, -2.0, 0.0]]), (n, 1)))

    class _FakeTokenizer:
        def __call__(self, premises, hypotheses, **kwargs):
            return {"input_ids": [[1] * len(p) for p in premises]}

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.__version__ = "0.0.0-mock"
    fake_transformers.AutoConfig = types.SimpleNamespace(from_pretrained=lambda *a, **k: _FakeConfig())
    fake_transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: _FakeTokenizer())
    fake_transformers.AutoModelForSequenceClassification = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: _FakeModel()
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    scorer = LocalNLIScorer(backend="pytorch_fp32")
    tri = scorer.score_tri_probs([("new", "old a"), ("longer new", "old b")])
    con = scorer([("new", "old a"), ("longer new", "old b")])
    ident = scorer.identity()

    assert ident["entailment_index"] == 1
    assert ident["neutral_index"] == 2
    assert ident["contradiction_index"] == 0
    assert len(tri) == 2
    for row, c in zip(tri, con):
        assert pytest.approx(sum(row), abs=1e-12) == 1.0
        assert row[2] > 0.9 > row[1] > row[0]
        assert pytest.approx(row[2], abs=1e-15) == c


def test_greedy_solver_residual_tie_invariance_and_nonlinearity():
    rng = np.random.default_rng(20261229)
    for _ in range(50):
        m = 15
        w = rng.uniform(0.0, 1.0, size=(m, m)) * (rng.random((m, m)) < 0.4)
        np.fill_diagonal(w, 0.0)
        b = rng.choice([0.0, 0.2, 0.5, 1.0], size=m) if _ < 10 else rng.uniform(0.0, 2.0, size=m)
        alpha = float(rng.choice([0.0, 0.5, 1.0, 5.0]))
        f = solve_obstacle_uphill_parw(b, w, alpha=alpha)
        assert _oup_residual(f, b, w, alpha) < 1e-12
        assert np.all(f >= b - 1e-12)

        perm = rng.permutation(m)
        inv = np.argsort(perm)
        f_perm = solve_obstacle_uphill_parw(b[perm], w[np.ix_(perm, perm)], alpha=alpha)[inv]
        np.testing.assert_allclose(f_perm, f, rtol=0, atol=1e-12)

    # Universal nonlinearity counterexample (Theorem 4(i))
    w_nl = np.array([[0.0, 1.0], [1.0, 0.0]])
    f_a = solve_obstacle_uphill_parw([1.0, 0.0], w_nl, alpha=1.0)
    f_b = solve_obstacle_uphill_parw([0.0, 1.0], w_nl, alpha=1.0)
    f_ab = solve_obstacle_uphill_parw([1.0, 1.0], w_nl, alpha=1.0)
    np.testing.assert_allclose(f_a + f_b, [1.5, 1.5], atol=1e-15)
    np.testing.assert_allclose(f_ab, [1.0, 1.0], atol=1e-15)


def test_bellman_optimal_edge_gating_equivalence_exhaustive():
    rng = np.random.default_rng(1234)
    m = 5
    for _ in range(10):
        w = rng.uniform(0.0, 1.2, size=(m, m))
        np.fill_diagonal(w, 0.0)
        b = rng.uniform(0.1, 1.5, size=m)
        alpha = float(rng.choice([0.5, 1.0, 2.0]))
        f = solve_obstacle_uphill_parw(b, w, alpha=alpha)
        for i in range(m):
            best = max(
                (b[i] + alpha * sum(a[j] * w[i, j] * f[j] for j in range(m) if j != i))
                / (1.0 + alpha * sum(a[j] * w[i, j] for j in range(m) if j != i))
                for a in itertools.product((0.0, 1.0), repeat=m)
            )
            assert abs(f[i] - best) < 1e-12


def test_zero_pullback_ancestor_bound_monotonicity_and_corollary2_dominance():
    rng = np.random.default_rng(20261231)
    for _ in range(25):
        n = 36
        vecs = rng.normal(size=(n + 4, 12))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        bank, probes = vecs[:n], vecs[n:]
        docs = documents([f"d-{i:02d}" for i in range(n)])
        weights = build_state_contrast_graph(bank, docs)
        raw = rng.uniform(0.0, 1.0, size=(n, 3))
        probs = raw / raw.sum(axis=1, keepdims=True)
        tri_map = {doc.content: tuple(map(float, probs[i])) for i, doc in enumerate(docs)}
        scorer = TriStubScorer(tri_map)

        res_tri = compute_si_pa_oup_scores("q", probes, bank, docs, weights, scorer, mode="tri")
        res_con = compute_si_pa_oup_scores("q", probes, bank, docs, weights, scorer, mode="con")
        scores_ud = compute_si_pa_ud_scores("q", probes, bank, docs, weights, scorer)

        assert res_tri["max_residual"] < 1e-12
        assert res_con["max_residual"] < 1e-12
        sel = res_tri["selected_indices"]
        sel_set = set(sel.tolist())
        tail = [i for i in range(n) if i not in sel_set]

        # 0% downward pullback on ALL nodes
        assert np.all(res_tri["scores"][sel] >= res_tri["post_scores"][sel] - 1e-12)
        assert np.all(res_con["scores"][sel] >= res_con["post_scores"][sel] - 1e-12)

        # Tail frozen & unconditional zero tail cliff
        np.testing.assert_array_equal(res_tri["scores"][tail], res_tri["post_scores"][tail])
        np.testing.assert_array_equal(res_con["scores"][tail], res_con["post_scores"][tail])
        assert res_tri["scores"][sel].min() >= res_tri["scores"][tail].max() - 1e-12
        assert res_con["scores"][sel].min() >= res_con["scores"][tail].max() - 1e-12

        # Corollary 2: pointwise dominance f^{OUP-Con} >= f^{UD}
        assert np.all(res_con["scores"] >= scores_ud - 1e-12)

        # Strict reachable-ancestor non-overtaking bound (Theorem 4(ii))
        w_tri = res_tri["uphill_weights"]
        f_tri = res_tri["scores"][sel]
        b_tri = res_tri["post_scores"][sel]
        active_adj = (w_tri > 0) & (f_tri[None, :] > f_tri[:, None] + 1e-12)
        for local_i in range(len(sel)):
            seen = {local_i}
            stack = [local_i]
            while stack:
                cur = stack.pop()
                for nxt in np.flatnonzero(active_adj[cur]):
                    if int(nxt) not in seen:
                        seen.add(int(nxt))
                        stack.append(int(nxt))
            pool = list(seen)
            max_b = float(b_tri[pool].max())
            assert f_tri[local_i] <= max_b + 1e-12
            if b_tri[local_i] < max_b - 1e-9:
                for c_idx in pool:
                    if b_tri[c_idx] >= max_b - 1e-15:
                        assert f_tri[local_i] < f_tri[c_idx] + 1e-12

        # Global P_con monotonicity & Tri P_ent suppression monotonicity
        pick = int(sel[0])
        h_pick = docs[pick].content
        pe0, pn0, pc0 = tri_map[h_pick]
        if pc0 < 0.95:
            tri_up = dict(tri_map)
            new_pc = min(1.0, pc0 + 0.05)
            new_pe = pe0 * (1.0 - new_pc) / max(1e-12, 1.0 - pc0)
            tri_up[h_pick] = (new_pe, max(0.0, 1.0 - new_pc - new_pe), new_pc)
            # normalize exact simplex rounding
            s_row = sum(tri_up[h_pick])
            tri_up[h_pick] = tuple(x / s_row for x in tri_up[h_pick])
            res_con_up = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_up), mode="con")
            res_tri_up = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_up), mode="tri")
            assert np.all(res_con_up["scores"] >= res_con["scores"] - 1e-12)
            assert np.all(res_tri_up["scores"] >= res_tri["scores"] - 1e-12)

        if pn0 > 0.05:
            tri_ent = dict(tri_map)
            tri_ent[h_pick] = (pe0 + 0.05, pn0 - 0.05, pc0)
            res_tri_ent = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_ent), mode="tri")
            assert np.all(res_tri_ent["scores"] <= res_tri["scores"] + 1e-12)

    # d_tail < 1 cliff counterexample (Theorem 5(a))
    docs = documents(["a", "b", "c"])
    zero_w = np.zeros((3, 3))
    b3 = np.eye(3)
    p3 = np.tile(np.array([[0.7072, np.sqrt(1.0 - 0.7072**2 - 0.01), 0.1]]), (4, 1))
    res_cliff3 = compute_si_pa_oup_scores(
        "q", p3, b3, docs, zero_w,
        TriStubScorer({d.content: (0.0, 1.0, 0.0) for d in docs}),
        top_m=1, d_tail=0.2, beta=0.5,
    )
    assert res_cliff3["scores"][0] < res_cliff3["scores"][1]


def test_theorem5_perturbation_and_truncation_bounds():
    rng = np.random.default_rng(777)
    n, m = 45, 15
    alpha, beta = 1.0, 0.5
    for _ in range(15):
        vecs = rng.normal(size=(n + 4, 10))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        bank, probes = vecs[:n], vecs[n:]
        docs = documents([f"m-{i:02d}" for i in range(n)])
        weights = build_state_contrast_graph(bank, docs)
        raw = rng.uniform(0.0, 1.0, size=(n, 3))
        probs = raw / raw.sum(axis=1, keepdims=True)
        tri_map = {doc.content: tuple(map(float, probs[i])) for i, doc in enumerate(docs)}
        res_con = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_map), mode="con", top_m=m)
        res_tri = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_map), mode="tri", top_m=m)
        res_full_con = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_map), mode="con", top_m=n)

        sel = res_con["selected_indices"]
        tail = np.setdiff1d(np.arange(n), sel)
        scaled = weights / res_con["scale_factor"] if res_con["scale_factor"] != 1.0 else weights
        f_m = float(res_con["prior_scores"][sel].max())
        b_m = res_con["post_scores"][sel]
        osc = float(b_m.max() - b_m.min())
        d_max_m = float(scaled[np.ix_(sel, sel)].sum(axis=1).max())
        p_con_all = probs[:, 2]
        d_cut_max = float(np.max(scaled[np.ix_(sel, tail)] @ p_con_all[tail]))

        # (c) Truncation bound (5.4)
        diff_trunc = res_full_con["scores"][sel] - res_con["scores"][sel]
        assert diff_trunc.min() >= -1e-12
        assert diff_trunc.max() <= alpha * d_cut_max * (f_m - float(b_m.min())) + 1e-12

        # (b) Perturbation bounds (5.1) and (5.2)
        pc = probs[:, 2].copy()
        pe = probs[:, 0].copy()
        pc_t = np.clip(pc + rng.uniform(-0.04, 0.04, size=n), 0.0, 1.0)
        pe_t = np.clip(pe + rng.uniform(-0.04, 0.04, size=n), 0.0, 1.0 - pc_t)
        pn_t = np.maximum(0.0, 1.0 - pc_t - pe_t)
        eps_c = float(np.max(np.abs(pc_t[sel] - pc[sel])))
        eps_e = float(np.max(np.abs(pe_t[sel] - pe[sel])))
        tri_map_t = {doc.content: (float(pe_t[i]), float(pn_t[i]), float(pc_t[i])) for i, doc in enumerate(docs)}
        res_con_t = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_map_t), mode="con", top_m=m)
        res_tri_t = compute_si_pa_oup_scores("q", probes, bank, docs, weights, TriStubScorer(tri_map_t), mode="tri", top_m=m)

        b_con = (beta * f_m + alpha * d_max_m * osc) * eps_c
        b_tri = beta * f_m * eps_c + alpha * d_max_m * osc * (eps_c + eps_e)
        assert float(np.max(np.abs(res_con_t["scores"][sel] - res_con["scores"][sel]))) <= b_con + 1e-12
        assert float(np.max(np.abs(res_tri_t["scores"][sel] - res_tri["scores"][sel]))) <= b_tri + 1e-12


def test_experiment_cli_default_runs_si_pa_oup_tri_and_con(tmp_path, monkeypatch):
    memories = [Memory(f"s1-{j}", f"mem {j}", "test", "s1") for j in range(3)]
    queries = [{"query_id": "q0", "content": "query new", "scenario_id": "s1", "source_ref": {"type": "T1"}}]
    gold = [{"query_id": "q0", "conflict_old_memory_ids": ["s1-2"],
             "target_details": {"s1-2": {"source": "stale_native", "relation": "conflict"}}}]
    for name, rows in (("memories", [m.to_dict() for m in memories]), ("queries", queries), ("gold", gold)):
        write_jsonl(tmp_path / f"{name}.jsonl", rows)

    settings = Settings(llm_base_url="https://example.test/v1", llm_api_key="test", llm_model="mock-llm")
    monkeypatch.setattr(experiment.Settings, "from_env", lambda path: settings)
    monkeypatch.setattr(experiment.importlib.metadata, "version", lambda name: f"mock-{name}")
    root = tmp_path / "models"
    root.mkdir()

    def fake_urlopen(request, **kwargs):
        body = json.loads(request.data)
        assert body["messages"][0]["content"] == ANCHORED_FOUR_DIM_PROMPT
        payload = {
            "model": "mock-llm",
            "choices": [{"finish_reason": "stop",
                         "message": {"content": json.dumps({"violation_probes": [f"old {i}" for i in range(4)]})}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr("memory_retrieval.api.urlopen", fake_urlopen)

    text_vecs = {
        "mem 0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "mem 1": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "mem 2": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "query new": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        **{f"old {i}": np.array([0.0, 0.0, 1.0], dtype=np.float32) for i in range(4)},
    }

    class FakeEncoder:
        def __init__(self, name, base):
            self.identity = {"model": "test-bge", "token_audit": {}}

        def encode_groups(self, groups):
            vecs = {}
            for key, texts in groups.items():
                vecs[key] = np.stack([text_vecs[t] for t in texts])
                self.identity["token_audit"][key] = {"unknown_tokens": 0, "would_truncate": 0}
            return vecs, self.identity, {key: 0 for key in groups}

    monkeypatch.setattr(experiment, "FrozenEncoder", FakeEncoder)

    class LoadableTriScorer:
        def __init__(self):
            self.loaded = False

        def load(self):
            self.loaded = True

        def score_tri_probs(self, pairs):
            assert self.loaded
            return [(0.02, 0.03, 0.95) if "mem 2" in h else (0.8, 0.19, 0.01) for _, h in pairs]

        def __call__(self, pairs):
            return [t[2] for t in self.score_tri_probs(pairs)]

        def identity(self):
            return {
                "model": DEFAULT_NLI_MODEL,
                "requested_backend": "auto",
                "actual_backend": "onnx_fp32",
                "device": "cpu",
                "gpu_name": None,
                "precision": "float32",
                "batch_size": DEFAULT_NLI_BATCH_SIZE,
                "quantization": None,
            }

    real_run = experiment.run
    monkeypatch.setattr(
        "memory_retrieval.cli.run",
        lambda dataset, args, output, methods: real_run(dataset, args, output, methods, nli_scorer=LoadableTriScorer()),
    )
    with redirect_stdout(StringIO()):
        out_default = run_cli(["--dataset", str(tmp_path), "--output", str(tmp_path / "run_oup_default"), "--model-root", str(root)])
    cfg = json.loads((out_default / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["methods_run"] == ["si_pa_oup_tri_graph"]
    meta = cfg["si_pa_oup_tri_graph"]
    assert meta["stage2_mode"] == "tri"
    assert meta["stage2_operator"] == "nonlinear_obstacle_uphill_parw_bellman_fixed_point"
    assert meta["graph_k"] == STATE_CONTRAST_K
    assert meta["edge_threshold"] == f"non_diagonal_cosine_mean_plus_{STATE_CONTRAST_EDGE_SIGMA:g}_population_std"
    assert meta["nli_actual_backend"] == "onnx_fp32"

    with redirect_stdout(StringIO()):
        out_both = run_cli([
            "--dataset", str(tmp_path), "--output", str(tmp_path / "run_oup_both"),
            "--model-root", str(root), "--arms", "si_pa_oup_con_graph", "si_pa_ud_graph",
        ])
    cfg_both = json.loads((out_both / "run_config.json").read_text(encoding="utf-8"))
    assert cfg_both["methods_run"] == ["si_pa_oup_con_graph", "si_pa_ud_graph"]
    assert cfg_both["si_pa_oup_con_graph"]["stage2_mode"] == "con"

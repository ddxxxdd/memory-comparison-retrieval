from contextlib import redirect_stdout
from inspect import signature
from io import BytesIO, StringIO
import json

import numpy as np
import pytest

from memory_retrieval import experiment
from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import (
    ANCHORED_FOUR_DIM_PROMPT,
    GRAPH_METHODS,
    NLI_ABSORBING_GRAPH_METHOD,
    SI_PA_UD_ACTIVE_DEGREE_EPS,
    SI_PA_UD_ALPHA,
    SI_PA_UD_BETA,
    SI_PA_UD_D_TAIL,
    SI_PA_UD_METHOD,
    SI_PA_UD_TOP_M,
    STATE_CONTRAST_EDGE_SIGMA,
    STATE_CONTRAST_K,
    STATE_CONTRAST_METHOD,
    build_state_contrast_graph,
    compute_si_pa_ud_scores,
    scale_directed_graph,
)
from memory_retrieval.cli import run_cli
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, write_jsonl
from memory_retrieval.nli import DEFAULT_NLI_BACKEND, DEFAULT_NLI_BATCH_SIZE, DEFAULT_NLI_MODEL


def documents(ids):
    return [Memory(mid, f"text for {mid}", "test") for mid in ids]


def exact_si_pa_ud_reference(
    probes,
    bank,
    docs,
    weights,
    p_con_by_id,
    *,
    top_m=SI_PA_UD_TOP_M,
    d_tail=SI_PA_UD_D_TAIL,
    beta=SI_PA_UD_BETA,
    alpha=SI_PA_UD_ALPHA,
    active_degree_eps=SI_PA_UD_ACTIVE_DEGREE_EPS,
):
    bank_mean = bank.mean(axis=0)
    old_state = (bank - bank_mean) @ (probes.mean(axis=0) - bank_mean)
    initial = old_state - old_state.min()

    raw_deg = weights.sum(axis=1)
    active = raw_deg > 0
    if np.any(active) and float(raw_deg[active].mean()) > active_degree_eps:
        scaled = weights / float(raw_deg[active].mean())
    else:
        scaled = weights.copy()

    lap = np.diag(scaled.sum(axis=1)) - scaled
    prior = np.linalg.solve(np.eye(len(bank)) + alpha * lap, initial)
    selected = rank(prior, docs)[:top_m]

    abandon = np.full(len(bank), d_tail, dtype=np.float64)
    for idx in selected:
        abandon[idx] = 1.0 - p_con_by_id[docs[idx].memory_id]
    post = prior / (1.0 + beta * abandon)

    sel = np.asarray(selected, dtype=np.intp)
    sub_w = scaled[np.ix_(sel, sel)]
    sub_d = abandon[sel]
    uphill_w = np.maximum(0.0, sub_d[:, None] - sub_d[None, :]) * sub_w
    np.fill_diagonal(uphill_w, 0.0)
    uphill_lap = np.diag(uphill_w.sum(axis=1)) - uphill_w
    stage2 = np.linalg.solve(np.eye(len(sel)) + alpha * uphill_lap, post[sel])

    final = post.copy()
    final[sel] = stage2
    return selected, prior, post, final


def test_main_method_and_locked_constants_preserve_history():
    assert SI_PA_UD_METHOD == "si_pa_ud_graph"
    assert STATE_CONTRAST_METHOD == "state_contrast_graph"
    assert NLI_ABSORBING_GRAPH_METHOD == "nli_absorbing_graph"
    assert STATE_CONTRAST_METHOD in GRAPH_METHODS
    assert NLI_ABSORBING_GRAPH_METHOD in GRAPH_METHODS
    assert SI_PA_UD_METHOD in GRAPH_METHODS
    assert (
        SI_PA_UD_TOP_M,
        SI_PA_UD_D_TAIL,
        SI_PA_UD_BETA,
        SI_PA_UD_ALPHA,
        SI_PA_UD_ACTIVE_DEGREE_EPS,
    ) == (30, 1.0, 0.5, 1.0, 1e-6)
    assert "q_vec" not in signature(compute_si_pa_ud_scores).parameters


def test_scale_directed_graph_preserves_ratios_and_guards_degenerate():
    weights = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],  # degree = 1.0
            [0.0, 0.0, 3.0, 0.0],  # degree = 3.0
            [0.0, 0.0, 0.0, 0.0],  # isolated row: must be excluded from mean and stay 0
            [2.0, 0.0, 0.0, 0.0],  # degree = 2.0
        ],
        dtype=np.float64,
    )
    scaled, mean_active = scale_directed_graph(weights)
    assert mean_active == pytest.approx(2.0)
    np.testing.assert_allclose(scaled, weights / 2.0, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(scaled[2], np.zeros(4))
    # Relative out-degree ratios are preserved (unlike row normalization, which sets all active rows to 1).
    deg = scaled.sum(axis=1)
    assert deg[1] / deg[0] == pytest.approx(3.0)
    assert deg[3] / deg[0] == pytest.approx(2.0)

    # Empty and all-zero graphs return a copy and scale=1.0.
    empty = np.zeros((0, 0), dtype=np.float64)
    scaled_empty, empty_mean = scale_directed_graph(empty)
    assert scaled_empty.shape == (0, 0) and scaled_empty is not empty and empty_mean == 1.0

    zeros = np.zeros((4, 4), dtype=np.float64)
    scaled_zeros, zero_mean = scale_directed_graph(zeros)
    np.testing.assert_array_equal(scaled_zeros, zeros)
    assert scaled_zeros is not zeros and zero_mean == 1.0

    # Degenerate near-zero guard: mean_active_degree <= eps returns unscaled copy and 1.0.
    at_eps = np.array([[0.0, 1e-6], [1e-6, 0.0]], dtype=np.float64)
    scaled_at_eps, mean_at_eps = scale_directed_graph(at_eps, eps=1e-6)
    np.testing.assert_array_equal(scaled_at_eps, at_eps)
    assert scaled_at_eps is not at_eps and mean_at_eps == 1.0

    below_eps = np.array([[0.0, 5e-7], [0.0, 0.0]], dtype=np.float64)
    scaled_below_eps, mean_below_eps = scale_directed_graph(below_eps, eps=1e-6)
    np.testing.assert_array_equal(scaled_below_eps, below_eps)
    assert scaled_below_eps is not below_eps and mean_below_eps == 1.0

    # Just above eps scales normally.
    above_eps = np.array([[0.0, 2e-6], [0.0, 0.0]], dtype=np.float64)
    scaled_above_eps, mean_above_eps = scale_directed_graph(above_eps, eps=1e-6)
    assert mean_above_eps == pytest.approx(2e-6)
    np.testing.assert_allclose(scaled_above_eps, [[0.0, 1.0], [0.0, 0.0]], rtol=0, atol=1e-15)

    for bad in (
        np.array([0.0, 1.0]),
        np.zeros((2, 3)),
        np.array([[0.0, -0.1], [0.0, 0.0]]),
        np.array([[0.0, float("nan")], [0.0, 0.0]]),
        np.array([[0.0, float("inf")], [0.0, 0.0]]),
        np.array([[0.1, 0.0], [0.0, 0.0]]),
    ):
        with pytest.raises(ValueError):
            scale_directed_graph(bad)
    for bad_eps in (-1e-9, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            scale_directed_graph(weights, eps=bad_eps)


def test_empty_and_singleton_banks():
    probes = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    calls = []

    def stub_scorer(pairs):
        calls.append(list(pairs))
        return [0.75] * len(pairs)

    empty_scores = compute_si_pa_ud_scores(
        "new fact", probes, np.empty((0, 2)), [], np.zeros((0, 0)), stub_scorer
    )
    assert empty_scores.shape == (0,) and empty_scores.dtype == np.float64
    assert calls == []

    docs = documents(["only-one"])
    bank = np.array([[1.0, 0.0]])
    weights = build_state_contrast_graph(bank, docs)
    single_scores = compute_si_pa_ud_scores("new fact", probes, bank, docs, weights, stub_scorer)
    assert calls == [[("new fact", docs[0].content)]]
    np.testing.assert_array_equal(single_scores, [0.0])


def test_exact_reference_at_or_below_top_m():
    rng = np.random.default_rng(20261229)
    vectors = rng.normal(size=(16, 12))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    bank, probes = vectors[:12], vectors[12:16]
    docs = documents([f"m-{i:02d}" for i in range(len(bank))])
    weights = build_state_contrast_graph(bank, docs)
    p_map = {doc.memory_id: float(i) / (len(docs) - 1) for i, doc in enumerate(docs)}
    content_to_id = {doc.content: doc.memory_id for doc in docs}
    seen = []

    def stub_scorer(pairs):
        seen.extend(pairs)
        return [p_map[content_to_id[h]] for _, h in pairs]

    actual = compute_si_pa_ud_scores("new state", probes, bank, docs, weights, stub_scorer)
    selected, _, _, expected = exact_si_pa_ud_reference(probes, bank, docs, weights, p_map)

    assert len(seen) == len(docs) == 12
    assert [content_to_id[h] for _, h in seen] == [docs[i].memory_id for i in selected]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_exact_reference_above_top_m_and_tail_p_con_invariance():
    rng = np.random.default_rng(20261230)
    vectors = rng.normal(size=(40, 16))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    bank, probes = vectors[:36], vectors[36:40]
    docs = documents([f"mem-{i:02d}" for i in range(len(bank))])
    weights = build_state_contrast_graph(bank, docs)
    p_map = {doc.memory_id: 0.9 if i % 3 == 0 else 0.05 for i, doc in enumerate(docs)}
    content_to_id = {doc.content: doc.memory_id for doc in docs}
    calls = []

    def stub_scorer(pairs):
        calls.append(list(pairs))
        return [p_map[content_to_id[h]] for _, h in pairs]

    actual = compute_si_pa_ud_scores("new policy", probes, bank, docs, weights, stub_scorer)
    selected, _, post, expected = exact_si_pa_ud_reference(probes, bank, docs, weights, p_map)

    assert len(calls) == 1 and len(calls[0]) == 30
    assert all(premise == "new policy" for premise, _ in calls[0])
    assert [content_to_id[h] for _, h in calls[0]] == [docs[i].memory_id for i in selected]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    tail_indices = sorted(set(range(len(docs))) - set(selected))
    assert len(tail_indices) == 6
    # Tail scores remain strictly frozen at Stage-1 posterior prior scores.
    np.testing.assert_allclose(actual[tail_indices], post[tail_indices], rtol=0, atol=1e-12)

    # Changing hypothetical P(con) on tail items (>30) has zero effect.
    p_map_tail_changed = dict(p_map)
    for idx in tail_indices:
        p_map_tail_changed[docs[idx].memory_id] = 1.0
    actual_tail_changed = compute_si_pa_ud_scores(
        "new policy", probes, bank, docs, weights,
        lambda pairs: [p_map_tail_changed[content_to_id[h]] for _, h in pairs],
    )
    np.testing.assert_array_equal(actual_tail_changed, actual)

    # Verify d_tail=1.0 differs from d_tail=0.0 on the exact same Top-30 scores.
    _, _, _, expected_zero_tail = exact_si_pa_ud_reference(
        probes, bank, docs, weights, p_map, d_tail=0.0
    )
    assert not np.allclose(actual, expected_zero_tail, atol=1e-12)


def test_zero_drag_and_strict_dag_no_overtake_bound():
    # Craft 3 orthogonal unit vectors where node 0 has highest prior, node 1 is intermediate, node 2 is lowest.
    # Give strong bidirectional graph edges between all pairs; set P_con = [1.0, 0.2, 0.0] -> d = [0.0, 0.8, 1.0].
    bank = np.eye(3, dtype=np.float64)
    # Choose unit probes aligned with node 0 > node 1 > node 2.
    p0 = np.array([0.85, 0.45, np.sqrt(1.0 - 0.85**2 - 0.45**2)], dtype=np.float64)
    probes = np.tile(p0, (4, 1))
    docs = documents(["strong", "mid", "weak"])
    weights = np.array(
        [
            [0.0, 5.0, 5.0],
            [5.0, 0.0, 5.0],
            [5.0, 5.0, 0.0],
        ],
        dtype=np.float64,
    )
    p_map = {"strong": 1.0, "mid": 0.2, "weak": 0.0}
    content_to_id = {doc.content: doc.memory_id for doc in docs}

    scores = compute_si_pa_ud_scores(
        "update", probes, bank, docs, weights,
        lambda pairs: [p_map[content_to_id[h]] for _, h in pairs],
    )
    _, _, post, _ = exact_si_pa_ud_reference(probes, bank, docs, weights, p_map)

    # Zero drag when d_i == 0 (strong node has P_con == 1.0).
    assert scores[0] == pytest.approx(post[0], abs=1e-15)
    # Weak and mid nodes strictly benefit by walking uphill toward stronger evidence,
    # yet cannot overtake the convex hull upper bound of their uphill targets.
    assert post[1] < scores[1] < post[0]
    assert post[2] < scores[2] < max(post[0], post[1])
    assert scores[2] < scores[1] < scores[0]


def test_unconditional_zero_tail_cliff_and_global_scale_invariance():
    for seed in (101, 202, 303):
        rng = np.random.default_rng(seed)
        vectors = rng.normal(size=(49, 16))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        bank, probes = vectors[:45], vectors[45:49]
        docs = documents([f"doc-{i:02d}" for i in range(len(bank))])
        weights = build_state_contrast_graph(bank, docs)
        # Adversarial P_con: even selected nodes get P_con = 0.0 sometimes.
        p_vals = rng.choice([0.0, 0.05, 0.4, 1.0], size=len(docs))
        p_map = {doc.memory_id: float(p_vals[i]) for i, doc in enumerate(docs)}
        content_to_id = {doc.content: doc.memory_id for doc in docs}
        scorer = lambda pairs: [p_map[content_to_id[h]] for _, h in pairs]

        scores = compute_si_pa_ud_scores("change", probes, bank, docs, weights, scorer)
        selected, _, post, _ = exact_si_pa_ud_reference(probes, bank, docs, weights, p_map)
        sel_set = set(selected)
        tail = [i for i in range(len(docs)) if i not in sel_set]

        # Strict convex hull bound on every selected node against all selected nodes with d_j <= d_i.
        abandon = np.full(len(docs), SI_PA_UD_D_TAIL, dtype=np.float64)
        for idx in selected:
            abandon[idx] = 1.0 - p_map[docs[idx].memory_id]
        for i in selected:
            uphill_pool = [j for j in selected if abandon[j] <= abandon[i] + 1e-15]
            assert post[uphill_pool].min() - 1e-12 <= scores[i] <= post[uphill_pool].max() + 1e-12

        # Unconditional zero tail cliff.
        assert scores[selected].min() >= scores[tail].max() - 1e-12

        # Global scale invariance: c * E -> identical scores for non-degenerate graphs.
        if np.any(weights.sum(axis=1) > 0):
            for factor in (0.01, 7.5, 1000.0):
                rescaled = compute_si_pa_ud_scores("change", probes, bank, docs, factor * weights, scorer)
                np.testing.assert_allclose(rescaled, scores, rtol=0, atol=1e-12)


def test_ties_break_stably_by_ascending_memory_id():
    bank = np.tile(np.array([[1.0, 0.0, 0.0]]), (36, 1))
    probes = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    docs = documents([f"m-{i:02d}" for i in reversed(range(36))])
    weights = np.zeros((36, 36), dtype=np.float64)
    seen_ids = []
    content_to_id = {doc.content: doc.memory_id for doc in docs}

    def stub_scorer(pairs):
        seen_ids.extend(content_to_id[h] for _, h in pairs)
        return [0.2] * len(pairs)

    scores = compute_si_pa_ud_scores("update", probes, bank, docs, weights, stub_scorer)
    assert seen_ids == [f"m-{i:02d}" for i in range(30)]
    np.testing.assert_array_equal(scores, np.zeros(36))
    assert [docs[i].memory_id for i in rank(scores, docs)] == [f"m-{i:02d}" for i in range(36)]


def test_invalid_inputs_and_bad_scorer_output_fail():
    bank = np.eye(3)
    probes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    docs = documents(["a", "b", "c"])
    weights = np.zeros((3, 3))
    ok_scorer = lambda p: [0.5] * len(p)

    for kwargs in (
        {"top_m": 0},
        {"top_m": True},
        {"d_tail": -0.1},
        {"beta": float("nan")},
        {"alpha": -0.5},
        {"alpha": float("inf")},
        {"active_degree_eps": -1e-6},
    ):
        with pytest.raises(ValueError):
            compute_si_pa_ud_scores("q", probes, bank, docs, weights, ok_scorer, **kwargs)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores(123, probes, bank, docs, weights, ok_scorer)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, bank, docs, weights, "not-callable")
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes[:3], bank, docs, weights, ok_scorer)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, 2.0 * bank, docs, weights, ok_scorer)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, bank, docs[:2], weights, ok_scorer)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, bank, docs, np.eye(3), ok_scorer)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, bank, docs, np.zeros((2, 2)), ok_scorer)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, bank, docs, np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), ok_scorer)
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, bank, docs, weights, lambda p: [0.5])
    with pytest.raises(ValueError):
        compute_si_pa_ud_scores("q", probes, bank, docs, weights, lambda p: [1.2] * len(p))


def test_cli_default_runs_si_pa_ud_and_records_metadata_and_timing(tmp_path, monkeypatch):
    memories = [Memory(f"s1-{j}", f"mem {j}", "test", "s1") for j in range(3)]
    queries = [{"query_id": "q0", "content": "query new", "scenario_id": "s1", "source_ref": {"type": "T1"}}]
    gold = [{"query_id": "q0", "conflict_old_memory_ids": ["s1-2"],
             "target_details": {"s1-2": {"source": "stale_native", "relation": "conflict"}}}]
    for name, rows in (("memories", [m.to_dict() for m in memories]), ("queries", queries), ("gold", gold)):
        write_jsonl(tmp_path / f"{name}.jsonl", rows)

    settings = Settings(llm_base_url="https://example.test/v1", llm_api_key="test", llm_model="mock-llm")
    monkeypatch.setattr(experiment.Settings, "from_env", lambda path: settings)
    requested_packages = []

    def fake_version(name):
        requested_packages.append(name)
        return f"mock-{name}"

    monkeypatch.setattr(experiment.importlib.metadata, "version", fake_version)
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
    call_order = []

    class LoadableStubScorer:
        def __init__(self):
            self.loaded = False

        def load(self):
            call_order.append("load")
            self.loaded = True

        def __call__(self, pairs):
            assert self.loaded
            call_order.append("score")
            return [0.95 if "mem 2" in h else 0.01 for _, h in pairs]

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
        lambda dataset, args, output, methods: real_run(dataset, args, output, methods, nli_scorer=LoadableStubScorer()),
    )
    with redirect_stdout(StringIO()):
        output = run_cli(["--dataset", str(tmp_path), "--output", str(tmp_path / "run_default"),
                          "--model-root", str(root), "--arms", "si_pa_ud_graph"])

    assert call_order == ["load", "score"]
    cfg = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["methods_run"] == ["si_pa_ud_graph"]
    assert cfg["device"] == "auto"
    assert cfg["actual_device"] == "cpu"
    assert cfg["models"]["nli"]["actual_backend"] == "onnx_fp32"
    assert cfg["packages"]["onnxruntime"] == "mock-onnxruntime"
    assert "onnxruntime" in requested_packages

    meta = cfg["si_pa_ud_graph"]
    assert meta == {
        "initial_score": "single_side_centered_four_probe_arithmetic_mean_shifted_by_scene_minimum",
        "new_state_score_used": False,
        "graph_k": STATE_CONTRAST_K,
        "edge_threshold": f"non_diagonal_cosine_mean_plus_{STATE_CONTRAST_EDGE_SIGMA:g}_population_std",
        "edge_weight": "directed_positive_excess_no_symmetrization",
        "row_normalized": False,
        "global_active_degree_scaling": True,
        "active_degree_eps": SI_PA_UD_ACTIVE_DEGREE_EPS,
        "top_m": SI_PA_UD_TOP_M,
        "d_tail": SI_PA_UD_D_TAIL,
        "abandon_weight": "one_minus_nli_contradiction_prob_on_top_m_else_d_tail",
        "beta": SI_PA_UD_BETA,
        "alpha": SI_PA_UD_ALPHA,
        "stage2_domain": "top_m_evidence_uphill_dag",
        "tail_frozen_in_stage2": True,
        "nli_model": DEFAULT_NLI_MODEL,
        "nli_backend": DEFAULT_NLI_BACKEND,
        "batch_size": DEFAULT_NLI_BATCH_SIZE,
        "solver": "exact_dense_linear_solve_stage1_all_stage2_top_m",
        "nli_actual_backend": "onnx_fp32",
        "nli_device": "cpu",
        "nli_gpu_name": None,
        "nli_precision": "float32",
    }

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert list(report["arms"]) == ["si_pa_ud_graph"]
    assert "nli_load" in report["timing"] and report["timing"]["nli_load"] >= 0.0
    assert "anchored_graph_and_scoring" in report["timing"]
    assert report["groups"]["all"]["methods"]["si_pa_ud_graph"]["at_k"]["3"]["hits"] == 1

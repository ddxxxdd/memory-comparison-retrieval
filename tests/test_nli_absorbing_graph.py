from contextlib import redirect_stdout
from inspect import signature
from io import BytesIO, StringIO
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
    NLI_ABSORBING_BETA,
    NLI_ABSORBING_D_TAIL,
    NLI_ABSORBING_GRAPH_METHOD,
    NLI_ABSORBING_LAMBDA,
    NLI_ABSORBING_TOP_M,
    STATE_CONTRAST_METHOD,
    build_state_contrast_graph,
    compute_nli_absorbing_graph_scores,
)
from memory_retrieval.cli import run_cli
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, write_jsonl
from memory_retrieval.nli import (
    DEFAULT_NLI_BACKEND,
    DEFAULT_NLI_BATCH_SIZE,
    DEFAULT_NLI_MODEL,
    ONNX_OPSET,
    SUPPORTED_NLI_BACKENDS,
    LocalNLIScorer,
    iter_length_sorted_batches,
    resolve_contradiction_index,
    validate_contradiction_probs,
)


def documents(ids):
    return [Memory(mid, f"text for {mid}", "test") for mid in ids]


def exact_reference(query_text, probes, bank, docs, weights, p_con_by_id,
                    *, top_m=30, d_tail=1.0, beta=0.5, lam=2.5):
    bank_mean = bank.mean(axis=0)
    probe_mean = probes.mean(axis=0)
    old_state = (bank - bank_mean) @ (probe_mean - bank_mean)
    initial = old_state - old_state.min()
    laplacian = np.diag(weights.sum(axis=1)) - weights
    base_system = np.eye(len(bank)) + lam * laplacian
    first = np.linalg.solve(base_system, initial)
    selected = rank(first, docs)[:top_m]
    abandon = np.full(len(bank), d_tail, dtype=np.float64)
    for idx in selected:
        abandon[idx] = 1.0 - p_con_by_id[docs[idx].memory_id]
    final = np.linalg.solve(base_system + beta * np.diag(abandon), initial)
    return selected, first, final


def test_main_method_and_locked_constants_preserve_state_contrast():
    assert NLI_ABSORBING_GRAPH_METHOD == "nli_absorbing_graph"
    assert STATE_CONTRAST_METHOD == "state_contrast_graph"
    assert STATE_CONTRAST_METHOD in GRAPH_METHODS
    assert NLI_ABSORBING_GRAPH_METHOD in GRAPH_METHODS
    assert (NLI_ABSORBING_TOP_M, NLI_ABSORBING_D_TAIL, NLI_ABSORBING_BETA, NLI_ABSORBING_LAMBDA) == (30, 1.0, 0.5, 2.5)
    assert DEFAULT_NLI_MODEL == "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    assert DEFAULT_NLI_BACKEND == "auto"
    assert DEFAULT_NLI_BATCH_SIZE == 8
    assert ONNX_OPSET >= 14
    assert SUPPORTED_NLI_BACKENDS == (
        "auto",
        "pytorch_cuda_fp32",
        "pytorch_cuda_fp16",
        "onnx_fp32",
        "pytorch_fp32",
    )
    assert "q_vec" not in signature(compute_nli_absorbing_graph_scores).parameters


@pytest.mark.parametrize(
    "id2label,expected",
    [
        ({0: "entailment", 1: "neutral", 2: "contradiction"}, 2),
        ({0: "Contradiction", 1: "neutral", 2: "entailment"}, 0),
        ({"0": "entailment", "1": " CONTRADICTION ", "2": "neutral"}, 1),
    ],
)
def test_resolve_contradiction_index_dynamically(id2label, expected):
    assert resolve_contradiction_index(id2label) == expected


@pytest.mark.parametrize(
    "bad_map",
    [
        {},
        {0: "entailment", 1: "neutral"},
        {0: "contradiction", 1: "contradiction"},
        {"bad": "contradiction"},
        {-1: "contradiction"},
        {0: 123},
    ],
)
def test_resolve_contradiction_index_rejects_invalid_mappings(bad_map):
    with pytest.raises(ValueError):
        resolve_contradiction_index(bad_map)


def test_prob_validation_and_length_sorted_batching():
    np.testing.assert_allclose(validate_contradiction_probs([-1e-7, 0.5, 1.0 + 1e-7], 3), [0.0, 0.5, 1.0])
    for bad in ([0.1, 0.2], [float("nan"), 0.2, 0.3], [-0.01, 0.2, 0.3], [0.1, 1.01, 0.3]):
        with pytest.raises(ValueError):
            validate_contradiction_probs(bad, 3)

    pairs = [("new", "a" * length) for length in (40, 5, 18, 2, 100, 12, 7, 25, 1, 60)]
    batches = list(iter_length_sorted_batches(pairs, batch_size=4))
    assert [len(b) for _, b in batches] == [4, 4, 2]
    seen_indices = [idx for idxs, _ in batches for idx in idxs]
    assert sorted(seen_indices) == list(range(len(pairs)))
    lengths = [len(p) + len(h) for _, batch in batches for p, h in batch]
    assert lengths == sorted(lengths)
    with pytest.raises(ValueError):
        list(iter_length_sorted_batches(pairs, batch_size=0))


def test_local_nli_scorer_validation_and_empty_short_circuit():
    scorer = LocalNLIScorer()
    empty = scorer([])
    assert empty.shape == (0,) and empty.dtype == np.float64
    ident = scorer.identity()
    assert ident["model"] == DEFAULT_NLI_MODEL
    assert ident["requested_backend"] == "auto"
    assert ident["actual_backend"] is None
    assert ident["device"] is None
    assert ident["gpu_name"] is None
    assert ident["precision"] is None
    assert ident["quantization"] is None
    assert ident["batch_size"] == 8
    assert ident["local_files_only"] is True

    for kwargs in (
        {"backend": "onnx_int8"},
        {"backend": "int8"},
        {"backend": "cuda_int8"},
        {"backend": "pytorch_cuda_fp32", "device": "cpu"},
        {"backend": "pytorch_cuda_fp16", "device": "cpu"},
        {"device": "mps"},
        {"device": "gpu"},
        {"batch_size": 0},
        {"max_length": 0},
        {"cpu_threads": 0},
        {"opset": 13},
    ):
        with pytest.raises(ValueError):
            LocalNLIScorer(**kwargs)


def test_empty_and_singleton_banks():
    probes = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    calls = []

    def stub_scorer(pairs):
        calls.append(list(pairs))
        return [0.75] * len(pairs)

    empty_scores = compute_nli_absorbing_graph_scores(
        "new fact", probes, np.empty((0, 2)), [], np.zeros((0, 0)), stub_scorer
    )
    assert empty_scores.shape == (0,) and empty_scores.dtype == np.float64
    assert calls == []

    docs = documents(["only-one"])
    bank = np.array([[1.0, 0.0]])
    weights = build_state_contrast_graph(bank, docs)
    single_scores = compute_nli_absorbing_graph_scores("new fact", probes, bank, docs, weights, stub_scorer)
    assert calls == [[("new fact", docs[0].content)]]
    np.testing.assert_array_equal(single_scores, [0.0])


def test_bank_at_or_below_top_m_scores_every_candidate():
    rng = np.random.default_rng(20261222)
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

    actual = compute_nli_absorbing_graph_scores("new state", probes, bank, docs, weights, stub_scorer)
    selected, _, expected = exact_reference("new state", probes, bank, docs, weights, p_map)

    assert len(seen) == len(docs) == 12
    assert [content_to_id[h] for _, h in seen] == [docs[i].memory_id for i in selected]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_bank_above_top_m_scores_only_top_30_and_applies_d_tail_1():
    rng = np.random.default_rng(20261223)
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

    actual = compute_nli_absorbing_graph_scores("new policy", probes, bank, docs, weights, stub_scorer)
    selected, _, expected = exact_reference("new policy", probes, bank, docs, weights, p_map,
                                            top_m=30, d_tail=1.0, beta=0.5, lam=2.5)

    assert len(calls) == 1 and len(calls[0]) == 30
    assert all(premise == "new policy" for premise, _ in calls[0])
    assert [content_to_id[h] for _, h in calls[0]] == [docs[i].memory_id for i in selected]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    # Changing hypothetical P(con) on tail items (>30) must have zero effect on final scores.
    tail_indices = set(range(len(docs))) - set(selected)
    assert len(tail_indices) == 6
    p_map_tail_changed = dict(p_map)
    for idx in tail_indices:
        p_map_tail_changed[docs[idx].memory_id] = 1.0
    actual_tail_changed = compute_nli_absorbing_graph_scores(
        "new policy", probes, bank, docs, weights,
        lambda pairs: [p_map_tail_changed[content_to_id[h]] for _, h in pairs],
    )
    np.testing.assert_array_equal(actual_tail_changed, actual)

    # Verify d_tail=1.0 differs from d_tail=0.0 on the exact same Top-30 scores.
    _, _, expected_zero_tail = exact_reference("new policy", probes, bank, docs, weights, p_map,
                                               top_m=30, d_tail=0.0, beta=0.5, lam=2.5)
    assert not np.allclose(actual, expected_zero_tail, atol=1e-12)


def test_ties_break_stably_by_ascending_memory_id():
    # Identical vectors yield identical initial scores f^(0) = 0 across all 36 docs.
    bank = np.tile(np.array([[1.0, 0.0, 0.0]]), (36, 1))
    probes = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    shuffled_ids = [f"m-{i:02d}" for i in reversed(range(36))]
    docs = documents(shuffled_ids)
    weights = np.zeros((36, 36), dtype=np.float64)
    seen_ids = []
    content_to_id = {doc.content: doc.memory_id for doc in docs}

    def stub_scorer(pairs):
        seen_ids.extend(content_to_id[h] for _, h in pairs)
        return [0.2] * len(pairs)

    scores = compute_nli_absorbing_graph_scores("update", probes, bank, docs, weights, stub_scorer)
    assert seen_ids == [f"m-{i:02d}" for i in range(30)]
    np.testing.assert_array_equal(scores, np.zeros(36))
    assert [docs[i].memory_id for i in rank(scores, docs)] == [f"m-{i:02d}" for i in range(36)]


def test_invalid_inputs_and_bad_scorer_output_fail():
    bank = np.eye(3)
    probes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    docs = documents(["a", "b", "c"])
    weights = np.zeros((3, 3))

    for kwargs in ({"top_m": 0}, {"d_tail": -0.1}, {"beta": float("nan")}, {"lam": -1.0}):
        with pytest.raises(ValueError):
            compute_nli_absorbing_graph_scores("q", probes, bank, docs, weights, lambda p: [0.5] * len(p), **kwargs)
    with pytest.raises(ValueError):
        compute_nli_absorbing_graph_scores(123, probes, bank, docs, weights, lambda p: [0.5] * len(p))
    with pytest.raises(ValueError):
        compute_nli_absorbing_graph_scores("q", probes, bank, docs, weights, "not-callable")
    with pytest.raises(ValueError):
        compute_nli_absorbing_graph_scores("q", probes, bank, docs, np.eye(3), lambda p: [0.5] * len(p))
    with pytest.raises(ValueError):
        compute_nli_absorbing_graph_scores("q", probes, bank, docs, weights, lambda p: [0.5])
    with pytest.raises(ValueError):
        compute_nli_absorbing_graph_scores("q", probes, bank, docs, weights, lambda p: [1.2] * len(p))


def test_cli_defaults_and_run_config_metadata(tmp_path, monkeypatch):
    memories = [Memory(f"s1-{j}", f"mem {j}", "test", "s1") for j in range(3)]
    queries = [{"query_id": "q0", "content": "query new", "scenario_id": "s1", "source_ref": {"type": "T1"}}]
    gold = [{"query_id": "q0", "conflict_old_memory_ids": ["s1-2"],
             "target_details": {"s1-2": {"source": "stale_native", "relation": "conflict"}}}]
    for name, rows in (("memories", [m.to_dict() for m in memories]), ("queries", queries), ("gold", gold)):
        write_jsonl(tmp_path / f"{name}.jsonl", rows)

    settings = Settings(llm_base_url="https://example.test/v1", llm_api_key="test", llm_model="mock-llm")
    monkeypatch.setattr(experiment.Settings, "from_env", lambda path: settings)
    monkeypatch.setattr(experiment.importlib.metadata, "version", lambda name: "test")
    root = tmp_path / "models"
    root.mkdir()

    def fake_urlopen(request, **kwargs):
        body = json.loads(request.data)
        assert body["messages"][0]["content"] == ANCHORED_FOUR_DIM_PROMPT
        payload = {"model": "mock-llm", "choices": [{"finish_reason": "stop",
                   "message": {"content": json.dumps({"violation_probes": [f"old {i}" for i in range(4)]})}}],
                   "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}}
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

    class StubScorer:
        def __call__(self, pairs):
            return [0.95 if "mem 2" in h else 0.01 for _, h in pairs]

        def identity(self):
            return {"model": DEFAULT_NLI_MODEL, "requested_backend": "onnx_fp32",
                    "actual_backend": "stub", "batch_size": 8, "quantization": None}

    # Verify run_cli still runs the historical nli_absorbing_graph arm when requested explicitly.
    real_run = experiment.run
    monkeypatch.setattr("memory_retrieval.cli.run",
                        lambda dataset, args, output, methods: real_run(dataset, args, output, methods, nli_scorer=StubScorer()))
    with redirect_stdout(StringIO()):
        output = run_cli(["--dataset", str(tmp_path), "--output", str(tmp_path / "run"),
                          "--model-root", str(root), "--arms", "nli_absorbing_graph"])

    cfg = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["methods_run"] == ["nli_absorbing_graph"]
    meta = cfg["nli_absorbing_graph"]
    assert meta["top_m"] == 30
    assert meta["d_tail"] == 1.0
    assert meta["beta"] == 0.5
    assert meta["lambda"] == 2.5
    assert cfg["device"] == "auto"
    assert meta["nli_model"] == DEFAULT_NLI_MODEL
    assert meta["nli_backend"] == "auto"
    assert meta["batch_size"] == 8
    assert meta["new_state_score_used"] is False
    assert meta["a_positive_gate"] is False
    assert cfg["models"]["nli"]["actual_backend"] == "stub"
    assert cfg["models"]["nli"]["quantization"] is None
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert list(report["arms"]) == ["nli_absorbing_graph"]
    assert report["groups"]["all"]["methods"]["nli_absorbing_graph"]["at_k"]["3"]["hits"] == 1


@pytest.mark.parametrize(
    "option,value",
    [("--nli-backend", "int8"), ("--nli-backend", "cuda_int8"), ("--nli-batch-size", "0"), ("--device", "mps")],
)
def test_cli_rejects_invalid_nli_options_before_loading_data(option, value):
    with pytest.raises(SystemExit):
        run_cli(["--dataset", "unused", option, value])


def test_auto_routing_and_device_validation(monkeypatch):
    from memory_retrieval.encoders import resolve_device, validate_device_spec

    assert validate_device_spec("AUTO") == "auto"
    assert validate_device_spec("cuda") == "cuda"
    assert validate_device_spec("cuda:01") == "cuda:1"
    for bad in ("mps", "gpu", "cuda:-1", 123):
        with pytest.raises(ValueError):
            validate_device_spec(bad)

    fake_cuda_on = types.ModuleType("torch")
    fake_cuda_on.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_name=lambda i: f"MockGPU-{i}",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_on)
    assert resolve_device("auto") == ("cuda:0", "MockGPU-0")
    assert resolve_device("cuda:1") == ("cuda:1", "MockGPU-1")
    assert resolve_device("cpu") == ("cpu", None)
    assert LocalNLIScorer(backend="auto")._select_backend_and_device() == ("pytorch_cuda_fp32", "cuda:0", "MockGPU-0")
    assert LocalNLIScorer(backend="auto", device="cpu")._select_backend_and_device() == ("onnx_fp32", "cpu", None)
    assert LocalNLIScorer(backend="pytorch_cuda_fp16")._select_backend_and_device() == (
        "pytorch_cuda_fp16", "cuda:0", "MockGPU-0"
    )
    with pytest.raises(RuntimeError):
        resolve_device("cuda:2")

    fake_cuda_off = types.ModuleType("torch")
    fake_cuda_off.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_off)
    assert resolve_device("auto") == ("cpu", None)
    assert LocalNLIScorer(backend="auto")._select_backend_and_device() == ("onnx_fp32", "cpu", None)
    with pytest.raises(RuntimeError):
        LocalNLIScorer(backend="pytorch_cuda_fp32")._select_backend_and_device()
    with pytest.raises(RuntimeError):
        LocalNLIScorer(backend="pytorch_cuda_fp16")._select_backend_and_device()


def test_nli_load_timing_actual_backend_and_onnxruntime_package(tmp_path, monkeypatch):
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
        payload = {"model": "mock-llm", "choices": [{"finish_reason": "stop",
                   "message": {"content": json.dumps({"violation_probes": [f"old {i}" for i in range(4)]})}}],
                   "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}}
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
            return {"model": DEFAULT_NLI_MODEL, "requested_backend": "onnx_fp32",
                    "actual_backend": "onnx_fp32", "device": "cpu", "gpu_name": None,
                    "precision": "float32", "batch_size": 8, "quantization": None}

    real_run = experiment.run
    monkeypatch.setattr(
        "memory_retrieval.cli.run",
        lambda dataset, args, output, methods: real_run(dataset, args, output, methods, nli_scorer=LoadableStubScorer()),
    )
    with redirect_stdout(StringIO()):
        output = run_cli(["--dataset", str(tmp_path), "--output", str(tmp_path / "run_ort"),
                          "--model-root", str(root), "--arms", "nli_absorbing_graph"])

    assert call_order == ["load", "score"]
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert "nli_load" in report["timing"] and report["timing"]["nli_load"] >= 0.0
    assert "anchored_graph_and_scoring" in report["timing"]
    cfg = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["nli_absorbing_graph"]["nli_actual_backend"] == "onnx_fp32"
    assert cfg["nli_absorbing_graph"]["nli_device"] == "cpu"
    assert cfg["nli_absorbing_graph"]["nli_precision"] == "float32"
    assert cfg["actual_device"] == "cpu"
    assert cfg["packages"]["onnxruntime"] == "mock-onnxruntime"
    assert "onnxruntime" in requested_packages


def test_local_nli_scorer_falls_back_to_pytorch_when_onnx_unavailable(tmp_path, monkeypatch):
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

    class _FakeConfig:
        id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}

    class _FakeModel:
        def eval(self):
            return self

        def __call__(self, **kwargs):
            n = len(kwargs["input_ids"])
            return types.SimpleNamespace(logits=np.tile(np.array([[-2.0, 0.0, 3.0]]), (n, 1)))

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
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))

    def _fail_export(*args, **kwargs):
        raise RuntimeError("mock onnx export unavailable")

    monkeypatch.setattr("memory_retrieval.nli._export_onnx_fp32", _fail_export)

    scorer = LocalNLIScorer(backend="onnx_fp32", onnx_cache_dir=tmp_path / "onnx_cache", fallback_to_pytorch=True)
    with pytest.warns(RuntimeWarning, match="Falling back from onnx_fp32 to pytorch_fp32"):
        probs = scorer([("short", "old a"), ("much longer text", "old b")])

    ident = scorer.identity()
    assert ident["requested_backend"] == "onnx_fp32"
    assert ident["actual_backend"] == "pytorch_fp32"
    assert ident["quantization"] is None
    assert ident["contradiction_index"] == 2
    assert ident["fallback_reason"] == "RuntimeError: mock onnx export unavailable"
    assert probs.shape == (2,)
    assert np.all((probs > 0.9) & (probs <= 1.0))

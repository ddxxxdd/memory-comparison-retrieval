from io import BytesIO
import json

import numpy as np
import pytest

from memory_retrieval import api
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory
from memory_retrieval.dataset import Dataset
from scripts import run_stale_v2_official_faiss_efficiency as runner


@pytest.fixture
def scene():
    docs = [Memory(f"m{number:03d}", f"Previous activity {number}", "text", "scene") for number in range(110)]
    return Dataset({}, docs, [{"query_id": "query", "scenario_id": "scene", "content": "New condition",
                               "source_ref": {"type": "T1"}}], [])


class Encoder:
    def __init__(self):
        self.calls = []

    def encode_groups(self, groups):
        texts = groups["texts"]
        self.calls.append(len(texts))
        vectors = np.random.default_rng(len(texts)).normal(size=(len(texts), 8)).astype(np.float32)
        return {"texts": vectors / np.linalg.norm(vectors, axis=1, keepdims=True)}, {}, {}


@pytest.mark.parametrize("method", runner.METHODS)
def test_samples_use_one_fresh_common_index_for_every_vector_method(method, scene, tmp_path, monkeypatch):
    import faiss

    faiss.omp_set_num_threads(4)
    encoders = {name: Encoder() for name in runner.legacy.model_names(method)}
    searches = []
    real_search = runner.TimedIndex.search

    def track_search(wrapper, vectors, depth, *, params):
        index = wrapper.index
        searches.append((len(vectors), depth, params.efSearch, index.hnsw.efConstruction,
                         index.hnsw.nb_neighbors(0), index.metric_type, index.ntotal))
        return real_search(wrapper, vectors, depth, params=params)

    monkeypatch.setattr(runner.TimedIndex, "search", track_search)
    monkeypatch.setattr(runner, "generated_texts", lambda *args: (["First", "Second", "Third", "Fourth"], 1.5))
    folder = tmp_path / method / "query"
    folder.mkdir(parents=True)
    row = runner.run_sample(method, scene, encoders, None, folder)
    assert len({item["memory_id"] for item in row["top10"]}) == 10
    steps = row["steps"]
    assert all(steps[name] >= 0 for name in runner.STEPS)
    assert row["build_seconds"] + row["online_seconds"] == pytest.approx(row["total_seconds"])
    assert (steps["lexical_index_seconds"] > 0) == (method in {"bm25", "hybrid"})
    if method == "bm25":
        assert not searches and not encoders
    else:
        generated = method in runner.GENERATION
        vector_count = 4 if generated else 1
        assert searches == [(vector_count, 100, 128, 100, 32, faiss.METRIC_INNER_PRODUCT, 110)]
        assert encoders["bge"].calls == [110, vector_count]
        assert steps["index_build_seconds"] > 0 and steps["coarse_search_seconds"] > 0
        assert steps["llm_seconds"] == (1.5 if generated else 0)
    if method.startswith("sparsecl_"):
        assert encoders[method.removeprefix("sparsecl_")].calls == [110, 1]
        assert steps["sparse_bank_encode_seconds"] > 0 and steps["sparse_query_encode_seconds"] > 0
    assert (steps["graph_build_seconds"] > 0) == (method == runner.ANN)
    assert (steps["calibrated_retrieve_seconds"] > 0) == (method == runner.ANN)


def test_hybrid_keeps_lexical_only_candidates_and_dense_recall_contribution():
    docs = [Memory(f"m{number:04d}", "Previous activity", "text", "scene") for number in range(1000)]
    ids = np.array([doc.memory_id for doc in docs], dtype=object)
    bank = np.ones((len(ids), 1), dtype=np.float32)
    lexical = np.zeros(len(ids), dtype=np.float64)
    lexical[:] = np.arange(len(ids))
    times = dict.fromkeys(runner.STEPS, 0.0)

    class Index:
        def search(self, vectors, depth, *, params):
            return np.ones((1, depth)), np.arange(depth).reshape(1, -1)

    top10 = runner.rank_vectors(Index(), bank, bank[:1], ids, times, lambda field, call: call(),
                               lexical=(lexical, docs))
    assert top10[0] == {"memory_id": ids[0], "score": 1 / 61 + 1 / 1060}
    assert {"memory_id": ids[-1], "score": 1 / 61} in top10


@pytest.mark.parametrize("method", runner.GENERATION)
def test_official_generation_retains_prompt_and_sends_one_fresh_request(method, scene, tmp_path, monkeypatch):
    sent = []
    query, = scene.queries
    settings = Settings(llm_base_url="https://api.deepseek.com", llm_model="deepseek-flash", llm_api_key="fixture")
    generic = method == runner.legacy.GENERIC
    prior_body = (runner.legacy.generic.payload(query, settings.llm_model) if generic else
                  runner.suite.llm_request(query, runner.suite.ANCHOR, settings.llm_model))

    def simulate(request, timeout):
        sent.append((request.full_url, json.loads(request.data)))
        key = "queries" if generic else "violation_probes"
        output = {key: ["One", "Two", "Three", "Four"] + (["Extra"] if generic else [])}
        return BytesIO(json.dumps({"model": "reported-alias", "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(output)}}]}).encode())

    monkeypatch.setattr(api, "urlopen", simulate)
    texts, _ = runner.generated_texts(method, query, settings, tmp_path, lambda: 0.0)
    assert texts == ["One", "Two", "Three", "Four"]
    expected = {name: value for name, value in prior_body.items() if name != "reasoning_effort"}
    expected["thinking"] = {"type": "disabled"}
    assert sent == [("https://api.deepseek.com/chat/completions", expected)]
    record = runner.read(tmp_path / "request.json")
    assert record["events"][0]["cached"] is False
    if generic:
        assert record["processed"]["truncated_to_four"] is True
    with pytest.raises(FileExistsError):
        runner.generated_texts(method, query, settings, tmp_path, lambda: 0.0)
    assert len(sent) == 1


def test_guard_enforces_the_official_post_and_cooperative_cancellation(tmp_path, monkeypatch):
    hooks = []
    monkeypatch.setattr(runner.sys, "addaudithook", hooks.append)
    monkeypatch.setattr(runner, "install_opener", lambda _opener: None)
    url = "https://api.deepseek.com/v1/chat/completions"
    runner.guard_requests(tmp_path, url)
    audit, = hooks
    audit("urllib.Request", (url, b"{}", {}, "POST"))
    for destination, method in ((url, "GET"), ("https://example.invalid", "POST")):
        with pytest.raises(ValueError, match="Unexpected HTTP"):
            audit("urllib.Request", (destination, b"{}", {}, method))
    (tmp_path / runner.previous.STOP_FILE).touch()
    with pytest.raises(runner.previous.StopRequested):
        audit("urllib.Request", (url, b"{}", {}, "POST"))


def test_provider_cache_and_off_peak_price_use_recorded_token_counts():
    usage = {"prompt_tokens": 400, "completion_tokens": 80, "total_tokens": 480}
    records = [
        {"seconds": 2, "response": {"usage": {**usage, "prompt_cache_hit_tokens": 300, "prompt_cache_miss_tokens": 100}}},
        {"seconds": 4, "response": {"usage": usage}},
    ]
    result = runner.request_usage(records, runner.OFF_PEAK_CNY)
    assert result["tokens"] == {"prompt": 800, "completion": 160, "total": 960, "cache_hit": 300, "cache_miss": 500}
    assert result["usage_count"] == 2 and result["provider_cache_count"] == 1
    assert result["llm_median_seconds"] == 3
    assert result["off_peak_cny_estimate"] == pytest.approx(0.001146)

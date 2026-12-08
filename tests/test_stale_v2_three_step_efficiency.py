from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import BaseHandler, OpenerDirector

import numpy as np
import pytest

from memory_retrieval import api
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, sha256_file
from memory_retrieval.dataset import Dataset
from scripts import run_stale_v2_three_step_efficiency as runner


@pytest.fixture
def scene():
    docs = [Memory(f"m{index:02d}", f"Old text {index}", "text", "scene1") for index in range(15)]
    return Dataset({}, docs, [{"query_id": "q1", "scenario_id": "scene1", "content": "New state",
                               "source_ref": {"type": "T1"}}], [])


class Encoder:
    def __init__(self, name, root):
        self.calls = []

    def encode_groups(self, groups):
        texts = groups["texts"]
        self.calls.append(tuple(texts))
        values = np.random.default_rng(len(texts)).normal(size=(len(texts), 8)).astype(np.float32)
        return {"texts": values / np.linalg.norm(values, axis=1, keepdims=True)}, {}, {}


@pytest.mark.parametrize("method", runner.OURS)
def test_three_step_timing_invokes_the_frozen_backend(method, scene, tmp_path, monkeypatch):
    elapsed = [0.0]
    calls = []
    graph_class = runner.sparse_ann.SparseGraph

    class ClockedText(str):
        def strip(self):
            elapsed[0] += 1.0
            return super().strip()

    class ClockedScore:
        def __init__(self, score):
            self.score = score

        def __float__(self):
            elapsed[0] += 1.0
            return float(self.score)

    class TimedGraph(graph_class):
        def __init__(self, bank, ids, *, approximate):
            super().__init__(bank, ids, approximate=approximate)
            calls.append(("build", approximate))
            self.index_seconds = 2.0 if approximate else 0.0
            elapsed[0] += 5.0

        def retrieve(self, probes, **config):
            calls.append(("retrieve", config))
            elapsed[0] += 3.0
            result = super().retrieve(probes, **config)
            result.scores = [ClockedScore(score) for score in result.scores]
            return result

    def generate(method, query, settings, directory, clock):
        assert method == runner.legacy.OUR and query == scene.queries[0]
        return [f"Probe {index}" for index in range(4)], 7.0

    monkeypatch.setattr(runner.sparse_ann, "SparseGraph", TimedGraph)
    monkeypatch.setattr(runner.legacy, "generated_texts", generate)
    scene.memories = [replace(doc, content=ClockedText(f" {doc.content} ")) for doc in scene.memories]
    encoder = Encoder("bge", tmp_path)
    directory = tmp_path / method / "q1"
    row = runner.run_generated_sample(method, scene, encoder, None, directory, clock=lambda: elapsed[0])
    approximate = method == runner.ANN
    assert calls == [("build", approximate), ("retrieve", {"approximate_probes": approximate,
                                                          "calibrate_centrality": True, "count": 10})]
    assert list(map(len, encoder.calls)) == [15, 4]
    assert encoder.calls[0][0] == "Old text 0"
    assert row["steps"]["bank_encode_seconds"] == 0.0
    assert row["steps"]["index_build_seconds"] == 2.0 * approximate
    assert row["steps"]["graph_build_seconds"] == 5.0 - 2.0 * approximate
    assert row["steps"]["calibrated_retrieve_seconds"] == 13.0
    assert (row["build_seconds"], row["online_seconds"], row["total_seconds"]) == (5.0, 20.0, 25.0)
    assert len(row["top10"]) == 10


def test_generic_scoring_and_timing_match_the_previous_baseline(scene, tmp_path, monkeypatch):
    method = runner.legacy.GENERIC
    monkeypatch.setattr(runner.legacy, "generated_texts", lambda *args: (["One", "Two", "Three", "Four"], 7.0))
    encoder = Encoder("bge", tmp_path)
    directory = tmp_path / method / "q1"
    previous = runner.legacy.run_sample(method, scene, {"bge": encoder}, None, directory, clock=lambda: 0.0)
    current = runner.run_generated_sample(method, scene, encoder, None, directory, clock=lambda: 0.0)
    previous["steps"]["calibrated_retrieve_seconds"] = 0.0
    assert current == previous


def test_generation_methods_emit_three_physical_requests_with_fresh_timing(scene, tmp_path, monkeypatch):
    requests, encoders = [], []

    def urlopen(request, timeout):
        body = json.loads(request.data)
        requests.append(body)
        prompt = body["messages"][0]["content"]
        key = "queries" if prompt == runner.legacy.generic.PROMPT else "violation_probes"
        content = json.dumps({key: [f"Probe {index}" for index in range(4)]})
        response = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        return BytesIO(json.dumps(response).encode())

    def new_encoder(name, root):
        encoders.append(Encoder(name, root))
        return encoders[-1]

    monkeypatch.setattr(api, "urlopen", urlopen)
    monkeypatch.setattr(runner.legacy, "FrozenEncoder", new_encoder)
    monkeypatch.setattr(runner, "METHODS", runner.GENERATION)
    monkeypatch.setattr(runner.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    sentinel = tmp_path / "historical.sqlite3"
    settings = Settings(llm_base_url="https://fixture.invalid/v1", llm_model="fixture-model", llm_api_key="fixture",
                        cache_path=sentinel)
    protocol = {"model_root": str(tmp_path), "cpu_affinity": dict.fromkeys(runner.METHODS, [0, 1, 2, 3])}
    for method in runner.METHODS:
        folder = tmp_path / method
        folder.mkdir()
        runner.run_method(method, [scene], settings, folder, protocol)
        assert (folder / "q1" / "response_cache.sqlite3").is_file()

    assert len(requests) == 3 and requests[1] == requests[2] and requests[0] != requests[1]
    assert all(json.loads(body["messages"][1]["content"]) == {"query": "New state"} for body in requests)
    assert all(list(map(len, encoder.calls)) == [15, 4] for encoder in encoders)
    assert not sentinel.exists()
    result = runner.summarize(tmp_path, [scene], protocol)
    assert all(row["fresh_llm_requests"] == row["physical_attempts"] == 1 and row["cache_hits"] == 0
               for row in result.values())
    with pytest.raises(FileExistsError):
        runner.run_method(runner.EXACT, [scene], settings, tmp_path / runner.EXACT, protocol)
    assert len(requests) == 3


def test_assign_cpus_uses_one_hardware_thread_per_physical_core(tmp_path):
    count = 4 * len(runner.METHODS)
    available = range(2 * count)
    for cpu in available:
        topology = tmp_path / f"cpu{cpu}/topology"
        topology.mkdir(parents=True)
        core = cpu % count
        (topology / "thread_siblings_list").write_text(f"{core},{core + count}")
        (topology / "physical_package_id").write_text("0")
    affinity = runner.assign_cpus(available, tmp_path)
    assert set(affinity) == set(runner.METHODS)
    assert all(len(cpus) == 4 for cpus in affinity.values())
    assert [cpu for cpus in affinity.values() for cpu in cpus] == list(range(count))
    with pytest.raises(ValueError, match="physical cores"):
        runner.assign_cpus(range(count - 1), tmp_path)


def test_launch_spawns_all_workers_before_sending_start_or_waiting(tmp_path):
    commands, completed = [], []
    cpus = {method: [offset] for offset, method in enumerate(runner.METHODS)}

    class StartPipe(BytesIO):
        def write(self, value):
            assert len(commands) == len(cpus)
            assert value == b"1"
            return super().write(value)

    class Worker:
        def __init__(self, command):
            self.command = command
            self.stdin = StartPipe()

        def poll(self):
            assert len(commands) == len(cpus) and self.stdin.closed
            if self.command[-1] not in completed:
                completed.append(self.command[-1])
            return 0

    def spawn(command, *, cwd, stdin, stdout, stderr):
        assert not completed
        assert cwd == runner.ROOT and Path(stdout.name).exists()
        assert stdin == runner.subprocess.PIPE and stderr == runner.subprocess.STDOUT
        commands.append(command)
        return Worker(command)

    runner.launch_workers(tmp_path, cpus, spawn=spawn)
    assert [command[-2:] for command in commands] == [["--worker", method] for method in runner.METHODS]
    assert [command[2] for command in commands] == [str(cpus[method][0]) for method in runner.METHODS]
    assert completed == list(runner.METHODS)


def test_nonzero_worker_exit_requests_cooperative_shutdown(tmp_path, monkeypatch):
    methods = runner.GENERATION
    monkeypatch.setattr(runner, "METHODS", methods)
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    stop = tmp_path / runner.STOP_FILE
    observed_stop = set()
    failure = methods[1]

    class Worker:
        def __init__(self, method):
            self.method = method
            self.stdin = BytesIO()

        def poll(self):
            if self.method == failure:
                return 23
            if stop.exists():
                observed_stop.add(self.method)
                return 0
            return None

        def wait(self):
            pytest.fail("The controller must detect failure before it waits on an individual worker")

        def terminate(self):
            pytest.fail("In-flight workers must be allowed to save their responses on a peer failure")

    cpus = {method: [offset] for offset, method in enumerate(methods)}
    with pytest.raises(ValueError, match="23"):
        runner.launch_workers(tmp_path, cpus, spawn=lambda command, **kwargs: Worker(command[-1]))
    assert observed_stop == set(methods) - {failure}


@pytest.mark.parametrize("method", (runner.legacy.GENERIC, runner.ANN))
def test_cancellation_saves_current_response_and_stops_before_next_scene(method, scene, tmp_path, monkeypatch):
    requests = []

    def urlopen(request, timeout):
        (tmp_path / runner.STOP_FILE).touch()
        requests.append(request)
        key = "queries" if method == runner.legacy.GENERIC else "violation_probes"
        content = json.dumps({key: ["One", "Two", "Three", "Four"]})
        return BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    monkeypatch.setattr(api, "urlopen", urlopen)
    monkeypatch.setattr(runner.legacy, "FrozenEncoder", Encoder)
    settings = Settings(llm_base_url="https://fixture.invalid/v1", llm_model="fixture-model", llm_api_key="fixture")
    next_scene = replace(scene, queries=[{**scene.queries[0], "query_id": "q2"}])
    folder = tmp_path / method
    folder.mkdir()
    with pytest.raises(runner.StopRequested):
        runner.run_method(method, [scene, next_scene], settings, folder, {"model_root": str(tmp_path)})
    assert len(requests) == 1
    record = runner.read(folder / "q1" / "request.json")
    assert record["error"] is None and record["response"] is not None
    assert (folder / "q1" / "timing.json").is_file()
    assert not (folder / "q2").exists()


@pytest.mark.parametrize("method", runner.GENERATION)
def test_cancellation_during_old_bank_encode_skips_generation(method, scene, tmp_path, monkeypatch):
    class CancelledEncoder(Encoder):
        def encode_groups(self, groups):
            (tmp_path / runner.STOP_FILE).touch()
            return super().encode_groups(groups)

    monkeypatch.setattr(runner.legacy, "generated_texts", lambda *args: pytest.fail("Unexpected generation"))
    directory = tmp_path / method / "q1"
    directory.mkdir(parents=True)
    with pytest.raises(runner.StopRequested):
        runner.run_generated_sample(method, scene, CancelledEncoder("bge", tmp_path), None, directory)


@pytest.mark.parametrize("stop_at,expected_sends", (("sqlite_init", 0), ("retry_backoff", 1)))
def test_http_guard_stops_before_the_next_send(stop_at, expected_sends, scene, tmp_path, monkeypatch):
    stop = tmp_path / runner.STOP_FILE
    hooks, sends = [], []

    def audit(event, *args):
        for hook in hooks:
            hook(event, args)

    class FakeServer(BaseHandler):
        def https_open(self, request):
            sends.append(request)
            if len(sends) > expected_sends:
                pytest.fail("HTTP send continued after cancellation")
            raise HTTPError(request.full_url, 429, "fixture rate limit", {}, BytesIO())

    opener = OpenerDirector()
    opener.add_handler(FakeServer())
    monkeypatch.setattr(runner.sys, "addaudithook", hooks.append)
    monkeypatch.setattr(runner.sys, "audit", audit)
    monkeypatch.setattr(api, "urlopen", opener.open)
    runner.guard_http_attempts(tmp_path)

    if stop_at == "sqlite_init":
        connect = api.sqlite3.connect

        def connect_after_stop(*args, **kwargs):
            stop.touch()
            return connect(*args, **kwargs)

        monkeypatch.setattr(api.sqlite3, "connect", connect_after_stop)
    else:
        monkeypatch.setattr(api.time, "sleep", lambda _seconds: stop.touch())

    method = runner.ANN
    directory = tmp_path / method / "q1"
    directory.mkdir(parents=True)
    settings = Settings(llm_base_url="https://fixture.invalid/v1", llm_model="fixture-model", llm_api_key="fixture",
                        max_retries=8)
    with pytest.raises(runner.StopRequested):
        runner.run_generated_sample(method, scene, Encoder("bge", tmp_path), settings, directory)
    assert len(sends) == expected_sends
    record = runner.read(directory / "request.json")
    assert record["response"] is None and record["error"]["type"] == "StopRequested"
    assert record["seconds"] > 0
    assert [event["http_status"] for event in record["events"]] == [429] * expected_sends


def stage_completion(folder):
    folder.mkdir()
    (folder / "report.zh.md").write_bytes(b"Timing report\n")
    runner.write(folder / "comparison.json", {"methods": {}})
    hashes = {name: sha256_file(folder / name) for name in runner.COMPLETION_ARTIFACTS}
    runner.write(folder / "completion.json", {"status": "complete", "artifacts_sha256": hashes})


def test_publish_report_recovers_from_failed_rename_without_rerunning(tmp_path, monkeypatch):
    work, output, report = (tmp_path / name for name in ("work", "run", "summary.md"))
    stage_completion(work)
    rename = runner.rename_directory_noreplace

    def failed_rename(*args):
        raise PermissionError("simulated publish interruption")

    monkeypatch.setattr(runner, "rename_directory_noreplace", failed_rename)
    with pytest.raises(PermissionError, match="simulated"):
        runner.publish_report(work, output, report)
    assert (work / "completion.json").exists() and not output.exists() and not report.exists()
    monkeypatch.setattr(runner, "rename_directory_noreplace", rename)
    monkeypatch.setattr(runner, "WORK", work)
    monkeypatch.setattr(runner, "OUTPUT", output)
    monkeypatch.setattr(runner, "REPORT", report)
    monkeypatch.setattr(runner, "prepare", lambda: pytest.fail("Report recovery must not prepare a new run"))
    runner.main(["--publish-report"])
    assert not work.exists() and (output / "comparison.json").exists()
    assert report.read_bytes() == (output / "report.zh.md").read_bytes()


def test_publish_report_recovers_after_rename_without_overwriting(tmp_path, monkeypatch):
    work, output, report = (tmp_path / name for name in ("work", "run", "summary.md"))
    stage_completion(work)
    publish = runner.publish_once

    def failed_publish(*args):
        raise PermissionError("simulated report-link failure")

    monkeypatch.setattr(runner, "publish_once", failed_publish)
    with pytest.raises(PermissionError, match="simulated"):
        runner.publish_report(work, output, report)
    assert not work.exists() and (output / "completion.json").exists() and not report.exists()
    monkeypatch.setattr(runner, "publish_once", publish)
    runner.publish_report(work, output, report)
    runner.publish_report(work, output, report)
    assert report.read_bytes() == (output / "report.zh.md").read_bytes()
    report.write_bytes(b"Other report\n")
    with pytest.raises(FileExistsError):
        runner.publish_report(work, output, report)
    assert report.read_bytes() == b"Other report\n"


@pytest.mark.parametrize("source_name", ("work", "run"))
def test_publish_report_rejects_missing_comparison(tmp_path, source_name):
    work, output = tmp_path / "work", tmp_path / "run"
    report = tmp_path / "summary.md"
    source = tmp_path / source_name
    stage_completion(source)
    (source / "comparison.json").unlink()
    with pytest.raises(ValueError, match="comparison.json"):
        runner.publish_report(work, output, report)
    assert source.exists() and not report.exists()

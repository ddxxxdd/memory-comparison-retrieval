from io import StringIO
import json
from types import SimpleNamespace

import numpy as np
import pytest

from memory_retrieval import api
from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import build_state_contrast_graph, compute_state_contrast_scores
from memory_retrieval.config import Settings
from memory_retrieval.data import Memory, fingerprint, sha256_file, write_json, write_jsonl
from scripts import run_stale_v2_dev30_state_contrast_fresh as fresh


def documents(count):
    return [Memory(f"m-{index:03d}", f"memory {index}", "test", "scene") for index in range(count)]


def test_prompt_lock_rejects_drift_and_accepts_exact_hash():
    expected = "locked-prompt-hash"
    assert fresh.validate_prompt_hash(expected, expected)["match"] is True
    with pytest.raises(ValueError, match="does not match"):
        fresh.validate_prompt_hash("changed-prompt-hash", expected)


@pytest.fixture
def locked_dev30_inputs(tmp_path, monkeypatch):
    pytest.importorskip("pytrec_eval")
    from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
    from scripts import run_stale_v2_frozen_bank_centrality_eval as corpus_checks

    source, base, data = (tmp_path / name for name in ("source", "base", "augmented"))
    stage = source / "main"
    selection_path, decision_path = tmp_path / "selection.json", tmp_path / "decision.json"
    selected, queries, memories, source_gold, base_gold = [], [], [], [], []
    checkpoint_hashes = {}
    for index in range(30):
        scene_id, query_id, native_id = f"scene_{index}", f"query_{index}", f"memory_{index}"
        query = {"scenario_id": scene_id, "query_id": query_id, "content": f"Query {index}",
                 "source_ref": {"type": "T1" if index < 15 else "T2"}}
        selected.append({"query": query, "native_id": native_id})
        queries.append(query)
        memories.append(Memory(native_id, f"Memory {index}", {"record_type": "history"}, scene_id).to_dict())
        gold = {"query_id": query_id, "conflict_old_memory_ids": [native_id], "target_details": {}}
        base_gold.append(gold)
        source_gold.append({**gold, "review_status": "reviewed"})
        checkpoint = f"scenes/{scene_id}/complete.json"
        write_json(stage / checkpoint, {"query_id": query_id})
        checkpoint_hashes[checkpoint] = sha256_file(stage / checkpoint)

    write_json(selection_path, {"selection": {"scenes": selected}})
    for directory, gold_rows in ((source / "inputs", source_gold), (base, base_gold)):
        for name, rows in (("queries.jsonl", queries), ("memories.jsonl", memories), ("gold.jsonl", gold_rows)):
            write_jsonl(directory / name, rows)
    write_json(data / "manifest.json", {"base_files_sha256": {path.name: sha256_file(path) for path in base.iterdir()}})
    protocol = {
        "manifest_sha256": sha256_file(data / "manifest.json"),
        "input_sha256": {path.name: sha256_file(path) for path in (source / "inputs").iterdir()},
        "prompt_sha256": {frozen.VARIANT: frozen.PROMPT_SHA256},
        "package_sha256": {"bipolar_graph.py": sha256_file(fresh.ROOT / "memory_retrieval/bipolar_graph.py")},
    }
    write_json(source / "protocol.json", protocol)
    write_json(stage / "protocol.json", {"suite_protocol_sha256": fingerprint(protocol)})
    checkpoint_hashes["protocol.json"] = sha256_file(stage / "protocol.json")
    write_json(stage / "completion.json", {"status": "complete", "stage": "main", "sha256": checkpoint_hashes})
    write_json(decision_path, {"source_protocol_sha256": sha256_file(source / "protocol.json"),
                               "source_main_completion_sha256": sha256_file(stage / "completion.json")})

    for name, path in (("SOURCE", source), ("BASE", base), ("DATA", data), ("SELECTION", selection_path)):
        monkeypatch.setattr(fresh, name, path)
    selection_hash = sha256_file(selection_path)
    monkeypatch.setattr(frozen, "DEV_SELECTION_SHA256", selection_hash)
    monkeypatch.setattr(frozen, "EXPECTED_TARGETS", len(source_gold))
    monkeypatch.setattr(corpus_checks, "DEV_SUMMARY", decision_path)
    monkeypatch.setattr(corpus_checks, "DEV_SUMMARY_SHA256", sha256_file(decision_path))
    return source_gold, base_gold, selection_hash


def test_locked_gold_layouts(locked_dev30_inputs):
    source_gold, base_gold, _ = locked_dev30_inputs
    _, _, _, loaded_source, _, loaded_base, *_ = fresh.load_locked_dev30()
    assert loaded_source == {row["query_id"]: [row] for row in source_gold}
    assert loaded_base == {row["query_id"]: [row] for row in base_gold}


def test_offline_run_writes_report_and_verifiable_manifests(tmp_path, monkeypatch, locked_dev30_inputs):
    _, _, selection_hash = locked_dev30_inputs
    output, report_path = tmp_path / "output", tmp_path / "report.md"
    output.mkdir()
    response = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
        {"violation_probes": ["Probe one", "Probe two", "Probe three", "Probe four"]})}}]})
    monkeypatch.setattr(api, "urlopen", lambda request, timeout: StringIO(response))

    class FixtureEncoder:
        def __init__(self, name, model_root):
            self.identity = {"token_audit": {}}

        def encode_groups(self, groups):
            self.identity["token_audit"].update(dict.fromkeys(groups, {}))
            vectors = {group: np.tile([1.0, 0.0], (len(texts), 1)) for group, texts in groups.items()}
            return vectors, self.identity, dict.fromkeys(groups, 0.0)

    elapsed = 0.0

    def timed(operation, seconds):
        def measured(*args):
            nonlocal elapsed
            result = operation(*args)
            elapsed += seconds
            return result
        return measured

    monkeypatch.setattr(fresh, "FrozenEncoder", FixtureEncoder)
    monkeypatch.setattr(fresh, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    monkeypatch.setattr(fresh, "compute_state_contrast_scores", timed(compute_state_contrast_scores, 0.125))
    monkeypatch.setattr(fresh, "evaluate_groups", timed(fresh.evaluate_groups, 2.0))
    monkeypatch.setattr(fresh, "write_jsonl", timed(write_jsonl, 1.0))
    settings = Settings(llm_base_url="https://fixture.invalid/v1", llm_api_key="fixture-key", llm_model="fixture")
    args = SimpleNamespace(probe_workers=1, model_root=tmp_path / "model")
    assert fresh.run(output, report_path, args, settings, {}) == output

    config = json.loads((output / "run_config.json").read_bytes())
    completion = json.loads((output / "completion.json").read_bytes())
    summary = json.loads((output / "summary.json").read_bytes())
    assert config["status"] == "completed"
    assert config["dev_selection_sha256"] == selection_hash
    assert completion["status"] == "complete"
    assert completion["ranking_count"] == summary["ranking_count"] == 240
    actual_hashes = {path.relative_to(output).as_posix(): sha256_file(path)
                     for path in output.rglob("*") if path.is_file()}
    actual_hashes.pop("completion.json")
    assert completion["sha256"] == actual_hashes
    actual_hashes.pop("run_config.json")
    assert config["artifacts_sha256"] == actual_hashes

    assert report_path.read_bytes() == (output / "report.zh.md").read_bytes()
    report = report_path.read_text(encoding="utf-8")
    assert "从输入读取前计至两库评估和排名文件写出后" in report
    assert "主包复算完整方法评分的平均耗时" in report
    assert "完整方法在两库所有场景中的线性方程最大残差" in report
    assert "两库排名计算完成后，使用金标评估" in report
    timing = summary["timing_seconds"]
    scene_timings = summary["stage_audit"]
    assert len(scene_timings) == 60
    assert all(row["core_recompute_seconds"] == 0.125 and "equation_check_seconds" not in row
               for row in scene_timings)
    assert timing["core_recompute_mean_seconds"] == {"augmented": 0.125, "native": 0.125}
    assert "equation_check_mean_seconds" not in timing
    assert timing["run_wall"] == 60 * 0.125 + 2 * 2.0 + 8 * 1.0
    assert all(arm_timing["backend_total"] == 0.0 for corpus in summary["corpora"].values()
               for arm_timing in corpus["timing_mean_seconds"].values())
    assert summary["max_exact_equation_residual"] == max(row[fresh.FULL] for row in summary["scene_residuals"])


def test_process_environment_conflicts_are_reported_without_values(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("LLM_BASE_URL=https://provider.test/v1\nLLM_API_KEY=file-test-secret\nLLM_MODEL=model-a\n",
                        encoding="utf-8")

    assert fresh.process_env_override_differences(env_path, {
        "LLM_BASE_URL": "https://provider.test/v1",
        "LLM_API_KEY": "file-test-secret",
    }) == ()
    differences = fresh.process_env_override_differences(env_path, {
        "LLM_BASE_URL": "https://provider.test/v1",
        "LLM_API_KEY": "different-process-secret",
    })
    assert differences == ("LLM_API_KEY",)
    with pytest.raises(ValueError) as error:
        fresh.require_env_matches_file(env_path, {
            "LLM_BASE_URL": "https://provider.test/v1",
            "LLM_API_KEY": "different-process-secret",
        })
    assert "LLM_API_KEY" in str(error.value)
    assert "different-process-secret" not in str(error.value)
    assert "file-test-secret" not in str(error.value)


def test_four_arms_match_the_core_formula_and_expose_separate_timing():
    generator = np.random.default_rng(20261215)
    vectors = generator.normal(size=(30, 16))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    bank, query, probes = vectors[:24], vectors[24], vectors[25:29]
    docs = documents(len(bank))
    weights = build_state_contrast_graph(bank, docs)

    scores, audit = fresh.score_ablation_arms(query, probes, bank, weights, docs)
    reference = compute_state_contrast_scores(query, probes, bank, weights)

    assert set(scores) == set(fresh.ARMS)
    np.testing.assert_allclose(scores[fresh.FULL], reference, rtol=0, atol=1e-12)
    assert audit["full_reference_max_abs_error"] <= 1e-12
    assert audit["full_reference_rank_order_identical"] is True
    assert set(audit["state_components_seconds"]) == set(fresh.ARMS)
    assert set(audit["system_setup_seconds"]) == set(fresh.ARMS)
    assert set(audit["solve_seconds"]) == set(fresh.ARMS)
    assert set(audit["equation_residual_inf"]) == set(fresh.ARMS)
    assert all(value >= 0 for value in audit["state_components_seconds"].values())
    assert all(value >= 0 for value in audit["system_setup_seconds"].values())
    assert audit["core_recompute_seconds"] >= 0
    assert max(audit["equation_residual_inf"].values()) < 1e-10

    bank_mean = bank.mean(axis=0)
    centered_bank = bank - bank_mean
    old_score = centered_bank @ (probes.mean(axis=0) - bank_mean)
    new_score = centered_bank @ (query - bank_mean)
    old_initial = old_score - old_score.min()
    query_initial = new_score - new_score.min()
    penalty = np.maximum(0.0, new_score - old_score)
    degree = weights.sum(axis=1)
    laplacian = np.diag(degree) - weights
    identity = np.eye(len(bank))

    expected = {
        fresh.FULL: np.linalg.solve(
            identity + fresh.STATE_CONTRAST_LAMBDA * laplacian
            + fresh.STATE_CONTRAST_BETA * np.diag(penalty), old_initial),
        fresh.NO_PROBES: np.linalg.solve(
            identity + fresh.STATE_CONTRAST_LAMBDA * laplacian, query_initial),
        fresh.NO_CONTRAST: np.linalg.solve(
            identity + fresh.STATE_CONTRAST_LAMBDA * laplacian, old_initial),
        fresh.NO_GRAPH: np.linalg.solve(
            identity + fresh.STATE_CONTRAST_BETA * np.diag(penalty), old_initial),
    }
    for arm in fresh.ARMS:
        np.testing.assert_allclose(scores[arm], expected[arm], rtol=0, atol=1e-12)
        assert fresh.rank(scores[arm], docs) == fresh.rank(expected[arm], docs)
    for arm in fresh.ARMS:
        assert audit["solve_seconds"][arm] >= 0
        assert rank(scores[arm], docs)
    full_timing = fresh.method_timing_attribution(fresh.FULL, 0.004, 0.003, 0.002, 0.001, 0.0005)
    no_graph_timing = fresh.method_timing_attribution(fresh.NO_GRAPH, 0.004, 0.003, 0.002, 0.001, 0.0005)
    assert full_timing["state_components"] == 0.003
    assert full_timing["system_setup"] == 0.002
    assert full_timing["backend_total"] == pytest.approx(0.0105)
    assert no_graph_timing["graph"] == 0.0
    assert no_graph_timing["state_components"] == 0.003
    assert no_graph_timing["backend_total"] == pytest.approx(0.0065)


def test_existing_output_or_report_is_refused(tmp_path):
    output = tmp_path / "existing-output"
    output.mkdir()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        fresh.validate_new_paths(output, tmp_path / "report.md")

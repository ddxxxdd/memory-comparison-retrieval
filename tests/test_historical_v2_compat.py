import json
from pathlib import Path
import sys
import types

from memory_retrieval.bipolar_graph import ANCHORED_PROMPT_SHA256
from scripts import historical_v2_compat


def test_historical_protocol_selects_the_immutable_snapshot():
    manifest_path = (Path(__file__).parents[1] / "historical_v2_20261125" / "manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = dict(manifest["package_sha256"])

    implementation = historical_v2_compat.select_implementation(
        expected, historical_v2_compat.ROOT / "memory_retrieval"
    )

    assert implementation.source == "snapshot"
    assert implementation.package_root == historical_v2_compat.SNAPSHOT_ROOT
    implementation.verify()
    assert implementation.graph.ANCHORED_PROMPT_SHA256 == ANCHORED_PROMPT_SHA256
    assert implementation.experiment.MAIN_METHOD == "anchored_bipolar_diffusion"


def test_current_package_is_selected_only_when_all_hashes_match(tmp_path):
    source = tmp_path / "memory_retrieval"
    source.mkdir()
    expected = {}
    for name in ("one.py", "two.py"):
        path = source / name
        path.write_text(name, encoding="utf-8")
        expected[name] = historical_v2_compat.sha256_file(path)

    implementation = historical_v2_compat.select_implementation(expected, source)

    assert implementation.source == "current"
    implementation.verify()


def test_historical_protocol_hashes_pass_the_suite_verify_files():
    manifest_path = (Path(__file__).parents[1] / "historical_v2_20261125" / "manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = dict(manifest["package_sha256"])
    pytrec_module = sys.modules.setdefault("pytrec_eval", types.ModuleType("pytrec_eval"))
    scipy_module = sys.modules.setdefault("scipy", types.ModuleType("scipy"))
    stats_module = sys.modules.setdefault("scipy.stats", types.ModuleType("scipy.stats"))
    stats_module.wilcoxon = lambda *args, **kwargs: None
    scipy_module.stats = stats_module
    from scripts import run_stale_v2_suite as suite

    implementation = historical_v2_compat.select_implementation(
        expected, historical_v2_compat.ROOT / "memory_retrieval"
    )
    suite.verify_files(historical_v2_compat.SNAPSHOT_ROOT, expected)
    suite.activate_historical_implementation(implementation)
    assert suite.BM25.__module__ == f"{historical_v2_compat.SNAPSHOT_PACKAGE}.baselines"
    assert suite.reciprocal_rank_fusion.__module__ == f"{historical_v2_compat.SNAPSHOT_PACKAGE}.baselines"
    assert suite.score_candidates.__module__ == f"{historical_v2_compat.SNAPSHOT_PACKAGE}.sparsecl"
    assert suite.fused_order.__module__ == f"{historical_v2_compat.SNAPSHOT_PACKAGE}.sparsecl"
    assert suite.MODEL_LOCK is implementation.modules["encoders"].MODEL_LOCK
    assert suite.MODEL_ROOT == suite.EXTERNAL_MODEL_ROOT

    current_expected = {
        path.name: historical_v2_compat.sha256_file(path)
        for path in (historical_v2_compat.ROOT / "memory_retrieval").iterdir()
        if path.is_file() and path.name in expected
    }
    current = historical_v2_compat.select_implementation(
        current_expected, historical_v2_compat.ROOT / "memory_retrieval"
    )
    assert current.source == "current"
    suite.activate_historical_implementation(current)
    assert suite.BM25.__module__ == "memory_retrieval.baselines"
    assert suite.score_candidates.__module__ == "memory_retrieval.sparsecl"
    assert pytrec_module.__name__ == "pytrec_eval"

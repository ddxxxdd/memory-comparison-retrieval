"""Offline paired PARW component ablations on the locked STALE V2 Dev partition."""

import ast
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def offline(event, args):
    blocked = {"torch", "transformers", "sentence_transformers", "onnxruntime", "openai"}
    if event.startswith("socket.") or (event == "import" and args[0].split(".")[0] in blocked):
        raise RuntimeError(f"Offline evaluation blocked {event}")


sys.addaudithook(offline)
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "4"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from memory_retrieval.data import Memory, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_dev_bank_centrality as dev
from scripts import run_stale_v2_frozen_bank_centrality_eval as old
from scripts.run_stale_v2_dev_neg_sparse_mutex import rename_directory_noreplace
from scripts.summarize_stale_v2_paper_evidence import BOOTSTRAPS, SEED, aggregate, paired_statistics, per_scene_metrics

cache = dev.frozen
require = cache.require
OUT = cache.EXPERIMENTS / "stale-v2-dev30-parw-ablation-20261210"
REFERENCE = cache.EXPERIMENTS / "stale-v2-historical60-parw-20261210/gemini_single_scene.py"
REFERENCE_SHA = "7bfb45bfe5899c27bf164dd727558d29a4cfeaf74bd0397a5b60e757883cd408"
CONTROL_FILE = dev.OUTPUT / "arms" / f"{old.POST}.jsonl"
CONTROL_SHA = "ff5a72aa5cf2d3f4b95b25f02cfa01c891277e250b6884f160b6e0548a0a425f"
FULL = "parw_full"
PRIMARY = ("no_centering", "max_instead_of_logmeanexp", "no_graph", "no_absorption", "no_edge_background")
CONTROLS = ("post_division_same_beta", "post_subtraction_unit", "source_only", old.POST)
ARMS = (FULL, *PRIMARY, *CONTROLS)
PARAMS = {"eta": 4.0, "beta": 8.0, "lambda": 2.5, "graph_k": 5, "edge_sigma": 2.0, "logmeanexp_temperature": 15.0}


def reference_function():
    tree = ast.parse(cache.checked_bytes(REFERENCE, REFERENCE_SHA))
    scorer, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "parw_zero_hack"]
    namespace = {"np": np}
    exec(compile(ast.Module(body=[scorer], type_ignores=[]), str(REFERENCE), "exec"), namespace)
    return namespace[scorer.name]


def normalized(values):
    values = values.astype(np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    require(np.isfinite(norms).all() and np.allclose(norms, 1, atol=1e-5, rtol=0), "Invalid frozen BGE inputs")
    return values / norms


def kernel(similarities):
    return np.exp(-PARAMS["eta"] * np.maximum(0., 1. - similarities))


def laplacian(similarities, cutoff):
    affinities = similarities.copy()
    np.fill_diagonal(affinities, -1.)
    weights = np.zeros_like(affinities)
    for index, row in enumerate(affinities):
        neighbors = np.argpartition(-row, PARAMS["graph_k"])[:PARAMS["graph_k"]]
        weights[index, neighbors] = np.maximum(0., row[neighbors] - cutoff)
    weights = 0.5 * (weights + weights.T)
    return np.diag(weights.sum(axis=1)) - weights


def source_and_penalty(probes, query, smooth=True):
    best = probes.max(axis=1)
    temp = PARAMS["logmeanexp_temperature"]
    source = best + (1. / temp) * np.log(np.mean(np.exp(temp * (probes - best[:, None])), axis=1)) if smooth else best
    return source - source.min(), np.maximum(0., query - best)


def score(bank, query, probes, reference):
    cosines = bank @ bank.T
    others = cosines[~np.eye(len(bank), dtype=bool)]
    cutoff = float(others.mean() + PARAMS["edge_sigma"] * others.std())
    graph = laplacian(cosines, cutoff)
    identity = np.eye(len(bank))
    propagation = identity + PARAMS["lambda"] * graph
    bank_mean = kernel(cosines).mean(axis=1)
    raw_probes, raw_query = kernel(bank @ probes.T), kernel(bank @ query)
    centered_probes = raw_probes - bank_mean[:, None] - raw_probes.mean(axis=0)[None, :] + bank_mean.mean()
    centered_query = raw_query - bank_mean - raw_query.mean() + bank_mean.mean()
    source, penalty = source_and_penalty(centered_probes, centered_query)
    raw_source, raw_penalty = source_and_penalty(raw_probes, raw_query)
    max_source, _ = source_and_penalty(centered_probes, centered_query, False)
    strength = PARAMS["beta"] * penalty
    operator = propagation + np.diag(strength)
    full = np.linalg.solve(operator, source)
    propagated = np.linalg.solve(propagation, source)
    expected = reference(bank, query, probes)
    error = float(np.max(np.abs(full - expected)))
    require(error <= 1e-12 and np.array_equal(np.argsort(-full, kind="stable"), np.argsort(-expected, kind="stable")),
            "Full implementation differs from original Gemini function")
    scores = {FULL: full, "no_centering": np.linalg.solve(propagation + np.diag(PARAMS["beta"] * raw_penalty), raw_source),
              "max_instead_of_logmeanexp": np.linalg.solve(operator, max_source), "no_graph": source / (1. + strength),
              "no_absorption": propagated, "no_edge_background": np.linalg.solve(
                  identity + PARAMS["lambda"] * laplacian(cosines, 0.) + np.diag(strength), source),
              "post_division_same_beta": propagated / (1. + strength), "post_subtraction_unit": propagated - penalty,
              "source_only": source}
    require(all(np.isfinite(values).all() for values in scores.values()), "Nonfinite score")
    require(np.all(full <= propagated + 1e-12) and np.all(full >= -1e-12), "Unexpected absorption behavior")
    return scores, {"gemini_max_error": error, "active_absorption": int(np.count_nonzero(strength)),
                    "nonisolated": int(np.count_nonzero(np.diag(graph))), "edges": int(np.sum(graph < 0) // 2),
                    "residual_inf": float(np.max(np.abs(operator @ full - source)))}


def secondary_inputs(selected, protocol):
    manifest = json.loads(cache.checked_bytes(old.suite.DATA / "manifest.json", protocol["manifest_sha256"]))
    hashes = manifest["base_files_sha256"]
    requested_queries = {item[0]["query_id"] for item in selected.values()}
    fields = (("queries", "scenario_id", "source_ref", selected.keys()), ("memories", "scenario_id", "source_ref", selected.keys()),
              ("gold", "query_id", "target_details", requested_queries))
    return [cache.selected_jsonl(old.BASE / f"{name}.jsonl", key, next_key, wanted, hashes[f"{name}.jsonl"])
            for name, key, next_key, wanted in fields], hashes


def evaluate(output, label, dataset, rankings, raw_query_tops):
    _, _, _, verification = old.suite.evaluate_rankings(dataset, rankings)
    per_scene = per_scene_metrics(dataset, rankings)
    scopes = {"Overall": {query["query_id"] for query in dataset.queries},
              **{group: {query["query_id"] for query in dataset.queries if query["source_ref"]["type"] == group} for group in ("T1", "T2")}}
    groups = {name: aggregate(per_scene, ids) for name, ids in scopes.items()}
    pairs = paired_statistics(per_scene, scopes["Overall"], tuple((FULL, arm) for arm in (*PRIMARY, *CONTROLS)))
    full_index = {row["query_id"]: row for row in rankings[FULL]}
    moves = []
    for arm in (*PRIMARY, *CONTROLS):
        for row, gold in zip(rankings[arm], dataset.gold, strict=True):
            qid = row["query_id"]
            require(qid == gold["query_id"], "Gold order mismatch")
            def top_ids(record):
                return {item["memory_id"] for item in record["ranked_candidates"][:10]}
            targets = set(gold["conflict_old_memory_ids"])
            before, after = top_ids(row) & targets, top_ids(full_index[qid]) & targets
            moves.append({"query_id": qid, "baseline": arm, "full_recovered": sorted(after - before), "full_dropped": sorted(before - after),
                          "outside_query_top10_recovered": sorted(after - before - raw_query_tops[qid]),
                          "outside_query_top10_dropped": sorted(before - after - raw_query_tops[qid])})
    write_jsonl(output / label / "rankings.jsonl", (row for records in rankings.values() for row in records))
    write_json(output / label / "per_scene.json", per_scene)
    write_jsonl(output / label / "target_changes.jsonl", moves)
    return {"groups": groups, "pairs": pairs, "verification": verification, "changes": {
        arm: {key: sum(len(move[key]) for move in moves if move["baseline"] == arm) for key in
              ("full_recovered", "full_dropped", "outside_query_top10_recovered", "outside_query_top10_dropped")} for arm in (*PRIMARY, *CONTROLS)}}


def run(output):
    reference = reference_function()
    decision = json.loads(cache.checked_bytes(old.DEV_SUMMARY, old.DEV_SUMMARY_SHA256))
    old.suite.verify_files(cache.SOURCE, {"protocol.json": decision["source_protocol_sha256"],
                                          "main/completion.json": decision["source_main_completion_sha256"]})
    selected, queries, memories, golds, test_hashes, protocol, hashes = dev.load_inputs(cache.SOURCE, cache.DEV_SELECTION, cache.EXPERIMENTS / dev.LOCKED_TEST)
    (base_queries, base_memories, base_golds), base_hashes = secondary_inputs(selected, protocol)
    cache.checked_bytes(CONTROL_FILE, CONTROL_SHA)
    published = {row["query_id"]: row for row in read_jsonl(CONTROL_FILE)}
    require(len(published) == len(selected) == 30, "Expected 30 frozen controls")
    write_json(output / "protocol.json", {"scope": "locked_dev30", "parameters": PARAMS, "arms": ARMS,
        "primary_single_changes": PRIMARY, "additional_controls": CONTROLS, "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0,
        "selection_sha256": cache.DEV_SELECTION_SHA256, "dev_scenes": list(selected), "prompt_sha256": cache.PROMPT_SHA256,
        "source": cache.SOURCE.name, "protocol_sha256": decision["source_protocol_sha256"], "main_completion_sha256": decision["source_main_completion_sha256"],
        "stage_checkpoints": {scene: hashes[f"scenes/{scene}/complete.json"] for scene in selected}, "base_inputs_sha256": base_hashes,
        "reference_sha256": REFERENCE_SHA, "control_sha256": CONTROL_SHA, "runner_sha256": sha256_file(Path(__file__)),
        "bootstrap": {"seed": SEED, "draws": BOOTSTRAPS, "strata": ["T1", "T2"]}, "holm_family_per_corpus": len(ARMS) - 1})
    corpora = ("augmented", "native")
    datasets = {name: Dataset({}, [], [], []) for name in corpora}
    rows = {name: {arm: [] for arm in ARMS} for name in corpora}
    query_tops = {name: {} for name in corpora}
    model, diagnostics = {}, []
    stage = cache.SOURCE / "main"
    for scene, (locked_query, native_id) in selected.items():
        query, = queries[scene]
        qid = query["query_id"]
        gold, = golds[qid]
        native_gold, = base_golds[qid]
        require(base_queries[scene] == [query] and query == locked_query and native_gold["conflict_old_memory_ids"] == [native_id], "Scope or M_old mismatch")
        _, vectors, transition, saved = cache.load_scene(stage, hashes, query, memories[scene], gold, protocol["llm"], model)
        augmented_docs = [Memory.from_dict(row) for row in memories[scene]]
        native_docs = [Memory.from_dict(row) for row in base_memories[scene]]
        native_positions = old.base_positions(augmented_docs, native_docs)
        require(all(dev.native_hash(doc.content) not in test_hashes for doc in native_docs if doc.memory_id == native_id), "Native item overlaps Test")
        probes = vectors["anchored_violation_probes"]
        for label in corpora:
            docs, bank, graph, labels = (augmented_docs, vectors["memories"], transition, gold) if label == "augmented" else (
                native_docs, vectors["memories"][native_positions], None, native_gold)
            ids = [doc.memory_id for doc in docs]
            control, _ = old.score_scene(qid, scene, ids, bank, probes, graph)
            if label == "augmented":
                require(all(control[arm] == saved[arm][0] for arm in old.CONTROLS) and control[old.POST] == published[qid],
                        f"Historical control replay mismatch: {qid}")
            rows[label][old.POST].append(control[old.POST])
            inputs = normalized(bank), normalized(vectors["queries"][0]), normalized(probes)
            scores, audit = score(*inputs, reference)
            for arm, values in scores.items():
                rows[label][arm].append(ranked_row(query, docs, arm, values))
            direct = ranked_row(query, docs, "raw_query", inputs[0] @ inputs[1])
            query_tops[label][qid] = {item["memory_id"] for item in direct["ranked_candidates"][:10]}
            diagnostics.append({"corpus": label, "scene": scene, "bank_size": len(docs), **audit})
            datasets[label].queries.append(query)
            datasets[label].memories.extend(docs)
            datasets[label].gold.append(labels)
    results = {name: evaluate(output, name, datasets[name], rows[name], query_tops[name]) for name in corpora}
    require(results["augmented"]["groups"]["Overall"][old.POST]["hits10"] == 146, "Historical benchmark mismatch")
    write_jsonl(output / "scene_audit.jsonl", diagnostics)
    write_json(output / "summary.json", results)
    (output / "runner.py").write_bytes(Path(__file__).read_bytes())
    write_json(output / "completion.json", {"status": "complete", "sha256": {
        path.relative_to(output).as_posix(): sha256_file(path) for path in sorted(output.rglob("*")) if path.is_file()}})


if __name__ == "__main__":
    require(not OUT.exists(), "Refusing to overwrite an existing Dev ablation")
    with TemporaryDirectory(dir=OUT.parent, prefix=".dev30-parw-") as temporary:
        directory = Path(temporary) / "result"
        run(directory)
        rename_directory_noreplace(directory, OUT)
    print(f"Verified Dev ablations written to {OUT}")

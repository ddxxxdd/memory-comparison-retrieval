"""Compare frozen linear-cosine PARW with saved Gaussian rankings on Dev 30 and historical 60."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_stale_v2_dev_parw_ablation as parw

import numpy as np
from memory_retrieval.data import Memory, read_jsonl, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset, load_dataset
from memory_retrieval.experiment import ranked_row

cache, old, require = parw.cache, parw.old, parw.require
GAUSS, LINEAR = "gaussian_beta8", "linear_cosine_beta4"
LINEAR_BETA = 4.0
CORPORA = ("augmented", "native")
OUT = cache.EXPERIMENTS / "stale-v2-linear-vs-gaussian-dev30-history60-20261211"
REPORT = parw.ROOT / "reports/stale_v2_linear_vs_gaussian_dev30_history60.md"
DEV_MANIFEST = "a8eab54a92e97421608dfb8f53e35e597591d9998cae4d9ebd42f5b4c3fa54bd"
HIST_SUMMARY = "7fe44d870e105ffbf8c2eda84a2758abf05e9503011f43743df20f3c0c7e4680"


def linear_scores(bank, query, probes):
    require(probes.shape == (4, bank.shape[1]) and query.shape == (bank.shape[1],)
            and len(bank) > parw.PARAMS["graph_k"], "Invalid per-scene inputs")
    mean = bank.mean(axis=0)
    centered = bank - mean
    source, penalty = parw.source_and_penalty(centered @ (probes - mean).T, centered @ (query - mean))
    similarities = bank @ bank.T
    background = similarities[~np.eye(len(bank), dtype=bool)]
    cutoff = background.mean() + parw.PARAMS["edge_sigma"] * background.std()
    graph = parw.laplacian(similarities, cutoff)
    scores = np.linalg.solve(np.eye(len(bank)) + parw.PARAMS["lambda"] * graph + np.diag(LINEAR_BETA * penalty), source)
    require(np.isfinite(scores).all(), "Invalid linear scores")
    return scores


def checked_json(path, digest):
    return json.loads(cache.checked_bytes(path, digest))


def dev_scenes(protocol):
    source = cache.SOURCE
    old.suite.verify_files(source, {"protocol.json": protocol["protocol_sha256"],
                                    "main/completion.json": protocol["main_completion_sha256"]})
    selected, queries, memories, golds, _, suite_protocol, hashes = parw.dev.load_inputs(
        source, cache.DEV_SELECTION, cache.EXPERIMENTS / parw.dev.LOCKED_TEST)
    (native_queries, native_memories, native_golds), _ = parw.secondary_inputs(selected, suite_protocol)
    require(list(selected) == protocol["dev_scenes"], "Dev selection changed")
    model = {}
    for scene, (query, native_id) in selected.items():
        qid = query["query_id"]
        gold, = golds[qid]
        native_gold, = native_golds[qid]
        require(queries[scene] == native_queries[scene] == [query] and native_gold["conflict_old_memory_ids"] == [native_id],
                "Dev query or native target mismatch")
        _, vectors, _, _ = cache.load_scene(source / "main", hashes, query, memories[scene], gold, suite_protocol["llm"], model)
        docs = [Memory.from_dict(row) for row in memories[scene]]
        native = [Memory.from_dict(row) for row in native_memories[scene]]
        bank = vectors["memories"]
        yield query, vectors["queries"][0], vectors["anchored_violation_probes"], (
            (docs, bank, gold), (native, bank[old.base_positions(docs, native)], native_gold))


def historical_scenes(summary, dev_ids):
    source = cache.EXPERIMENTS / summary["source"]
    manifest = checked_json(source / "completion.json", summary["source_completion_sha256"])["artifacts_sha256"]
    hashes = summary["source_files_sha256"]
    require(all(manifest[name] == value for name, value in hashes.items()), "Historical source manifest mismatch")
    old.suite.verify_files(source, hashes)
    selected = old.unique_index(json.loads((source / "selection.json").read_bytes())["scenarios"], "scenario_id")
    require(len(selected) == 60 and dev_ids.isdisjoint(selected), "Historical split overlaps Dev or has missing queries")
    dataset = load_dataset(source / "inputs")
    native = load_dataset(old.BASE, query_ids=[query["query_id"] for query in dataset.queries])
    require(native.queries == dataset.queries, "Historical native query order mismatch")
    probes = json.loads((source / "anchored_probes.json").read_bytes())
    vectors = [np.load(source / f"encoders/bge/{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in ("memories", "queries", "anchored_violation_probes")]
    bank, queries, anchors = vectors
    require([values.shape for values in vectors] == [(16188, 768), (60, 768), (240, 768)] and len(probes) == 60,
            "Unexpected historical BGE cache")
    augmented_groups, native_groups = dataset.groups(), native.groups()
    for index, (query, probe, gold, native_gold) in enumerate(zip(dataset.queries, probes, dataset.gold, native.gold, strict=True)):
        scene, qid = query["scenario_id"], query["query_id"]
        require(qid == selected[scene]["query_id"] == probe["query_id"] == gold["query_id"] == native_gold["query_id"]
                and probe["query_content"] == query["content"] and len(probe["violation_probes"]) == 4, "Historical alignment mismatch")
        indices = augmented_groups[scene][0]
        docs = [dataset.memories[position] for position in indices]
        native_docs = [native.memories[position] for position in native_groups[scene][0]]
        scene_bank = bank[indices]
        yield query, queries[index], anchors[4 * index:4 * index + 4], (
            (docs, scene_bank, gold), (native_docs, scene_bank[old.base_positions(docs, native_docs)], native_gold))


def compare(output, name, scenes, controls, reference, size, totals):
    datasets = {label: Dataset({}, [], [], []) for label in CORPORA}
    rankings = {label: {GAUSS: [], LINEAR: []} for label in CORPORA}
    seen = set()
    max_error = 0.0
    for query, query_vec, probes, banks in scenes:
        scene, qid = query["scenario_id"], query["query_id"]
        require(scene not in seen, f"Duplicate scene: {scene}")
        seen.add(scene)
        for label, (docs, bank, gold) in zip(CORPORA, banks, strict=True):
            inputs = parw.normalized(bank), parw.normalized(query_vec), parw.normalized(probes)
            saved = controls[label][qid]
            replay = ranked_row(query, docs, GAUSS, reference(*inputs))
            require(saved["scenario_id"] == scene and saved["library_size"] == len(docs) and
                    [item["memory_id"] for item in replay["ranked_candidates"]] ==
                    [item["memory_id"] for item in saved["ranked_candidates"]], f"Gaussian ranking changed: {scene}/{label}")
            error = max(abs(left["score"] - right["score"]) for left, right in zip(
                replay["ranked_candidates"], saved["ranked_candidates"], strict=True))
            require(error <= 1e-12, f"Gaussian score changed: {scene}/{label}")
            max_error = max(max_error, error)
            rankings[label][GAUSS].append(dict(saved, method=GAUSS))
            rankings[label][LINEAR].append(ranked_row(query, docs, LINEAR, linear_scores(*inputs)))
            datasets[label].queries.append(query)
            datasets[label].memories.extend(docs)
            datasets[label].gold.append(gold)
    require(len(seen) == size, "Incomplete selection")
    result = {"scene_ids": sorted(seen), "gaussian_replay_max_abs_error": max_error, "corpora": {}}
    for label, (memories, targets) in zip(CORPORA, totals, strict=True):
        dataset, rows = datasets[label], rankings[label]
        old.check_corpus(dataset, {"T1": size // 2, "T2": size // 2}, memories, targets)
        ids = {query["query_id"] for query in dataset.queries}
        require(ids == controls[label].keys(), "Gaussian cohort mismatch")
        _, _, _, verification = old.suite.evaluate_rankings(dataset, rows)
        metrics = parw.per_scene_metrics(dataset, rows)
        scopes = {"Overall": ids, **{group: {qid for qid in ids if metrics[LINEAR][qid]["type"] == group} for group in ("T1", "T2")}}
        result["corpora"][label] = {"verification": verification, "groups": {key: parw.aggregate(metrics, values) for key, values in scopes.items()},
                                   "paired": parw.paired_statistics(metrics, ids, ((LINEAR, GAUSS),))[0]}
        write_json(output / name / label / "per_scene.json", metrics)
        write_jsonl(output / name / label / "rankings.jsonl", (row for method in rows.values() for row in method))
    return result


def markdown(results):
    lines = ["# STALE V2：线性余弦版与高斯核版配对复测", "",
             "Dev 30 和与之零重叠的历史 60 分开评估；两种旧库分别构图。每个场景复用原四探针、原句和冻结 BGE 向量，无 API、无模型加载或推理。",
             "比较预定配置：线性余弦双中心化 β=4 对高斯核双中心化 η=4、β=8。其余相同：平滑聚合 15、k=5、阈值为非自身余弦均值加两倍标准差、λ=2.5。差异不能只归因于核函数。", ""]
    for split, split_name in (("dev30", "锁定 Dev 30"), ("history60", "历史 60")):
        lines.extend([f"## {split_name}", "", "| 旧库 | 方法 | R@3 | R@5 | R@10 | NDCG@10 | 前十金标 | 官方命中 | 已标相容席位 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        intervals = []
        for label, title in (("augmented", "扩增"), ("native", "纯原生")):
            corpus = results[split]["corpora"][label]
            for method, method_name in ((GAUSS, "高斯核"), (LINEAR, "线性余弦")):
                row = corpus["groups"]["Overall"][method]
                lines.append(f"| {title} | {method_name} | {row['recall3']:.2%} | {row['recall5']:.2%} | {row['recall10']:.2%} | "
                             f"{row['ndcg10']:.4f} | {row['hits10']}/{row['targets']} | {row['native_hits10']}/{row['scenes']} | {row['compatible10'] if label == 'augmented' else '—'} |")
            pair = corpus["paired"]
            lower, upper = pair["recall10_ci95"]
            low_ndcg, high_ndcg = pair["ndcg10_ci95"]
            intervals.append(f"- {title}（线性减高斯）：ΔR@10 {pair['delta_recall10']*100:+.2f} 个百分点 [{lower*100:+.2f}, {upper*100:+.2f}]；"
                             f"ΔNDCG@10 {pair['delta_ndcg10']:+.4f} [{low_ndcg:+.4f}, {high_ndcg:+.4f}]。")
        lines.extend(["", *intervals, ""])
    lines.append("R@K 为微平均，NDCG@10 按查询平均；区间为按 T1/T2 分层、逐场景配对的 20,000 次 bootstrap（seed=20261122），非同时区间。"
                 "全部高斯完整排名按场景复现后使用历史存档，两个方法的指标经 pytrec_eval 复核。分层结果及来源哈希见同名运行目录。")
    return "\n".join(lines) + "\n"


def run(output):
    dev_manifest = checked_json(parw.OUT / "completion.json", DEV_MANIFEST)["sha256"]
    protocol = checked_json(parw.OUT / "protocol.json", dev_manifest["protocol.json"])
    history_dir = parw.REFERENCE.parent
    history = checked_json(history_dir / "summary.json", HIST_SUMMARY)
    require(protocol["parameters"] == parw.PARAMS and parw.PARAMS == {"eta": 4., "beta": 8., "lambda": 2.5,
            "graph_k": 5, "edge_sigma": 2., "logmeanexp_temperature": 15.}, "Frozen Gaussian protocol changed")
    reference = parw.reference_function()
    dev_controls = {}
    for label in CORPORA:
        path = f"{label}/rankings.jsonl"
        old.suite.verify_files(parw.OUT, {path: dev_manifest[path]})
        dev_controls[label] = old.unique_index([row for row in read_jsonl(parw.OUT / path) if row["method"] == parw.FULL], "query_id")
    old.suite.verify_files(history_dir, {"rankings.jsonl": history["ranking_sha256"]})
    saved = [row for row in read_jsonl(history_dir / "rankings.jsonl") if row["method"] == "graph_with_absorption"]
    hist_controls = {label: old.unique_index([row for row in saved if row["corpus"] == label], "query_id") for label in CORPORA}
    write_json(output / "protocol.json", {"arms": [GAUSS, LINEAR], "gaussian": parw.PARAMS, "linear": {**{k: v for k, v in parw.PARAMS.items() if k != "eta"}, "beta": LINEAR_BETA},
        "dev_source": str(cache.SOURCE), "dev_gaussian_manifest_sha256": DEV_MANIFEST, "dev_protocol": protocol,
        "historical_source": history["source"], "historical_gaussian_summary_sha256": HIST_SUMMARY,
        "historical_input_sha256": history["source_files_sha256"], "historical_gaussian_rankings_sha256": history["ranking_sha256"],
        "gaussian_scorer_sha256": parw.REFERENCE_SHA, "helper_sha256": sha256_file(Path(parw.__file__)), "runner_sha256": sha256_file(Path(__file__)),
        "bootstrap": {"seed": parw.SEED, "draws": parw.BOOTSTRAPS, "strata": ["T1", "T2"]}, "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0})
    results = {"dev30": compare(output, "dev30", dev_scenes(protocol), dev_controls, reference, 30, [(8203, 173), (7888, 30)])}
    print("Dev 30 complete; checking independent historical 60", flush=True)
    results["history60"] = compare(output, "history60", historical_scenes(history, set(results["dev30"]["scene_ids"])),
                                   hist_controls, reference, 60, [(16188, 333), (15581, 60)])
    write_json(output / "summary.json", results)
    (output / "report.zh.md").write_text(markdown(results), encoding="utf-8")
    (output / "runner.py").write_bytes(Path(__file__).read_bytes())
    write_json(output / "completion.json", {"status": "complete", "sha256": {path.relative_to(output).as_posix(): sha256_file(path)
               for path in sorted(output.rglob("*")) if path.is_file()}})


if __name__ == "__main__":
    if not OUT.exists():
        cache.require_new_output(REPORT)
        with TemporaryDirectory(dir=OUT.parent, prefix=".linear-gaussian-") as stage:
            directory = Path(stage) / "result"
            run(directory)
            parw.rename_directory_noreplace(directory, OUT)
    manifest = json.loads((OUT / "completion.json").read_bytes())
    require(manifest["status"] == "complete", "Incomplete output")
    old.suite.verify_files(OUT, manifest["sha256"])
    cache.publish_once(REPORT, (OUT / "report.zh.md").read_bytes())
    print(f"Verified report: {REPORT}")

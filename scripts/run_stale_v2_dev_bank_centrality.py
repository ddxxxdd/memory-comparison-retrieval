"""Compare bank centering and density calibration on the locked 30 STALE V2 Dev scenes."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np

from memory_retrieval.baselines import rank
from memory_retrieval.data import Memory, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset
from memory_retrieval.experiment import ranked_row
from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
from scripts.run_stale_v2_dev_facet_coverage import load_inputs, publish_report
from scripts.run_stale_v2_dev_neg_sparse_mutex import LOCKED_TEST, native_hash
from scripts.run_stale_v2_suite import evaluate_rankings
from scripts.summarize_stale_v2_paper_evidence import aggregate, per_scene_metrics


OUTPUT = frozen.EXPERIMENTS / "stale-v2-dev-bank-centrality"
REPORT = ROOT / "reports/stale_v2_dev_bank_centrality.md"
BASELINE, CENTERED = "baseline", "center_cosine"
GLOBAL_GAMMAS = {"global_centrality_g05": 0.5, "global_centrality_g10": 1.0}
LOCAL, LOCAL_NEIGHBORS, LOCAL_GAMMA = "local_density_h10_g05", 10, 0.5
VARIANTS = (BASELINE, CENTERED, *GLOBAL_GAMMAS, LOCAL)
ARMS = (*(f"{variant}_{stage}" for variant in VARIANTS for stage in ("pre", "post")), frozen.POSITIVE)
TOP_K = frozen.TOP_K
TOP_SEEDS, ALPHA = frozen.GRAPH["top_seeds"], frozen.GRAPH["alpha"]
CENTER_EPS = 1e-8


def unit_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > CENTER_EPS)


def max_probe_cosine(bank, probes):
    return np.stack([bank @ probe for probe in probes], axis=1).max(axis=1)


def local_density(bank):
    neighbors = min(LOCAL_NEIGHBORS, len(bank) - 1)
    density = np.zeros(len(bank), dtype=bank.dtype)
    if neighbors < 1:
        return density
    affinities = bank @ bank.T
    np.fill_diagonal(affinities, 0.0)
    largest = np.partition(affinities, len(bank) - neighbors, axis=1)[:, -neighbors:]
    positive = np.maximum(0.0, largest)
    counts = np.count_nonzero(positive, axis=1)
    return np.divide(positive.sum(axis=1), counts, out=density, where=counts > 0)


def calibrate(initial, density, gamma):
    values = np.asarray(density, dtype=np.float64)
    return (initial - gamma * (values - values.mean())).astype(initial.dtype, copy=False)


def diffuse(initial, transition, docs):
    seeds = rank(initial, docs)[:TOP_SEEDS]
    seed_values = np.zeros_like(initial)
    seed_values[seeds] = np.maximum(0.0, initial[seeds])
    bonus = ALPHA * (transition @ seed_values)
    return seeds, seed_values, bonus, (1 - ALPHA) * initial + bonus


def score_scene(query, docs, bank, probes, transition, saved):
    index = {doc.memory_id: position for position, doc in enumerate(docs)}
    _, baseline, _ = frozen.read_ranking(saved[frozen.PROBES], frozen.PROBES, query, index)
    _, reference, _ = frozen.read_ranking(saved[frozen.POSITIVE], frozen.POSITIVE, query, index)
    legacy_seeds = rank(baseline, docs)[:TOP_SEEDS]
    legacy_values = np.zeros_like(baseline)
    legacy_values[legacy_seeds] = baseline[legacy_seeds]
    replayed = (1 - ALPHA) * baseline + ALPHA * (transition @ legacy_values)
    frozen.require(np.allclose(max_probe_cosine(bank, probes), baseline, atol=frozen.SCORE_ATOL, rtol=0)
                   and np.allclose(replayed, reference, atol=frozen.SCORE_ATOL, rtol=0),
                   f"Saved baseline scores do not match frozen vectors and graph: {query['query_id']}")

    centroid = bank.mean(axis=0, dtype=np.float64)
    centrality = bank @ centroid
    density = local_density(bank)
    centered_bank = unit_rows(bank - centroid).astype(bank.dtype)
    centered_probes = unit_rows(probes - centroid).astype(probes.dtype)
    initials = {BASELINE: baseline, CENTERED: max_probe_cosine(centered_bank, centered_probes),
                **{name: calibrate(baseline, centrality, gamma) for name, gamma in GLOBAL_GAMMAS.items()},
                LOCAL: calibrate(baseline, density, LOCAL_GAMMA)}
    rows, diffusion = {frozen.POSITIVE: saved[frozen.POSITIVE][0]}, {}
    for variant, initial in initials.items():
        seeds, seed_values, bonus, final = diffuse(initial, transition, docs)
        for stage, scores in (("pre", initial), ("post", final)):
            name = f"{variant}_{stage}"
            rows[name] = ranked_row(query, docs, name, scores)
        diffusion[variant] = {"seeds": [
            {"memory_id": docs[position].memory_id, "initial_score": float(initial[position]),
             "z_pos": float(seed_values[position]), "clipped_nonpositive": bool(initial[position] <= 0)}
            for position in seeds], "candidate_bonus": bonus.tolist()}
    return rows, centrality, density, diffusion


def audit_scene(query, docs, gold, rows, centrality, density, diffusion):
    classes = {doc.memory_id: "gold" if doc.memory_id in gold["target_details"] else "synthetic_compatible"
               if isinstance(doc.source_ref, dict) and doc.source_ref.get("record_type") == "synthetic"
               and doc.source_ref.get("augmentation_group") == "compatible" else "history" for doc in docs}
    pre_top = {row["memory_id"] for row in rows[f"{BASELINE}_pre"]["ranked_candidates"][:TOP_K]}
    for arm in diffusion.values():
        for seed in arm["seeds"]:
            seed["category"] = classes[seed["memory_id"]]
    return {"scenario_id": query["scenario_id"], "query_id": query["query_id"], "diffusion": diffusion,
            "memories": [{"memory_id": doc.memory_id, "category": classes[doc.memory_id],
                          "h_i": float(global_value), "h_loc_i": float(local_value),
                          "baseline_pre_top10": doc.memory_id in pre_top}
                         for doc, global_value, local_value in zip(docs, centrality, density, strict=True)]}


def top10_changes(gold, rows):
    reference = rows[frozen.POSITIVE]
    before = {row["memory_id"]: position for position, row in enumerate(reference["ranked_candidates"], 1)}
    moves = []
    for variant in VARIANTS:
        ranking = rows[f"{variant}_post"]["ranked_candidates"]
        after = {row["memory_id"]: position for position, row in enumerate(ranking, 1)}
        for memory_id, detail in gold["target_details"].items():
            old_rank, new_rank = before[memory_id], after[memory_id]
            if min(old_rank, new_rank) <= TOP_K < max(old_rank, new_rank):
                moves.append({"scenario_id": reference["scenario_id"], "query_id": reference["query_id"],
                              "variant": variant, "memory_id": memory_id, "source": detail["source"],
                              "reference_rank": old_rank, "variant_rank": new_rank,
                              "direction": "recovered" if new_rank <= TOP_K else "dropped"})
    return moves


def distribution(values):
    if not values:
        return dict(count=0, mean=None, min=None, p25=None, median=None, p75=None, max=None)
    lower, median, upper = np.percentile(values, (25, 50, 75)).tolist()
    return dict(count=len(values), mean=float(np.mean(values)), min=min(values), p25=lower, median=median,
                p75=upper, max=max(values))


def summarize(dataset, rankings, traces, moves):
    _, trec, _, verification = evaluate_rankings(dataset, rankings)
    per_scene = per_scene_metrics(dataset, rankings)
    frozen.require(all(abs(row["ndcg10"] - trec[arm][query_id]) < 1e-12
                       for arm, records in per_scene.items() for query_id, row in records.items()),
                   "Per-query NDCG@10 differs from pytrec_eval")
    groups = {}
    for group in ("Overall", "T1", "T2"):
        ids = {query["query_id"] for query in dataset.queries if group == "Overall" or query["source_ref"]["type"] == group}
        selected = [scene for scene in traces if scene["query_id"] in ids]
        memories = [memory for scene in selected for memory in scene["memories"]]
        centrality = {label: distribution([memory["h_i"] for memory in memories if memory["category"] == label])
                      for label in frozen.CLASSES}
        metrics = aggregate(per_scene, ids)
        for row in metrics.values():
            row["top10_seats"] = {"gold": row["hits10"], "synthetic_compatible": row["compatible10"],
                                  "history": row["nongold10"] - row["compatible10"]}
        diffusion, contrasts = {}, {}
        for variant in VARIANTS:
            seeds = [seed for scene in selected for seed in scene["diffusion"][variant]["seeds"]]
            bonuses = [bonus for scene in selected for bonus in scene["diffusion"][variant]["candidate_bonus"]]
            diffusion[variant] = {"seed_categories": frozen.count_classes(seed["category"] for seed in seeds),
                                  "seed_initial_score": distribution([seed["initial_score"] for seed in seeds]),
                                  "seed_z_pos": distribution([seed["z_pos"] for seed in seeds]),
                                  "clipped_nonpositive": sum(seed["clipped_nonpositive"] for seed in seeds),
                                  "candidate_bonus": distribution(bonuses),
                                  "positive_bonus_count": sum(bonus > 0 for bonus in bonuses)}
            changes = [move for move in moves if move["variant"] == variant and move["query_id"] in ids]
            contrast = {f"{scope}_{direction}": sum(move["direction"] == direction
                        and (scope == "gold" or move["source"] == "stale_native") for move in changes)
                        for scope in ("gold", "native") for direction in ("recovered", "dropped")}
            before, after = metrics[frozen.POSITIVE], metrics[f"{variant}_post"]
            for scope, key in (("gold", "hits10"), ("native", "native_hits10")):
                frozen.require(after[key] - before[key] == contrast[f"{scope}_recovered"] - contrast[f"{scope}_dropped"],
                               f"Top-10 change counts disagree with {group}/{variant}/{scope} metrics")
            contrasts[variant] = contrast
        groups[group] = {"metrics": metrics, "h_i_by_category": centrality,
                         "baseline_pre_top10_mean_h_i": float(np.mean([memory["h_i"] for memory in memories
                                                                      if memory["baseline_pre_top10"]])),
                         "diffusion": diffusion, "vs_anchored_pos_diffusion": contrasts}
    return groups, verification


def diagnose(source, selection, locked_test):
    selected, queries, memories, golds, test_hashes, protocol, hashes = load_inputs(source, selection, locked_test)
    stage = source / "main"
    dataset = Dataset({}, [], [], [])
    rankings = {arm: [] for arm in ARMS}
    traces, moves, model, checkpoints = [], [], {}, {}
    for scene_id, (locked_query, native_id) in selected.items():
        query, = queries[scene_id]
        gold, = golds[query["query_id"]]
        records = memories[scene_id]
        docs = [Memory.from_dict(row) for row in records]
        by_id = {doc.memory_id: doc for doc in docs}
        details = gold["target_details"]
        targets = set(gold["conflict_old_memory_ids"])
        frozen.require(query == locked_query and len(by_id) == len(docs) >= TOP_K
                       and all(doc.scenario_id == scene_id for doc in docs)
                       and len(targets) == len(gold["conflict_old_memory_ids"])
                       and targets == details.keys() and targets <= by_id.keys()
                       and all(detail["source"] in frozen.SOURCES for detail in details.values())
                       and [mid for mid, detail in details.items() if detail["source"] == "stale_native"] == [native_id]
                       and native_hash(by_id[native_id].content) not in test_hashes,
                       f"Dev inputs changed or native M_old overlaps Test: {scene_id}")
        _, vectors, transition, saved = frozen.load_scene(stage, hashes, query, records, gold, protocol["llm"], model)
        rows, centrality, density, diffusion = score_scene(query, docs, vectors["memories"],
                                                         vectors["anchored_violation_probes"], transition, saved)
        for arm, row in rows.items():
            rankings[arm].append(row)
        traces.append(audit_scene(query, docs, gold, rows, centrality, density, diffusion))
        moves.extend(top10_changes(gold, rows))
        dataset.queries.append(query)
        dataset.gold.append(gold)
        dataset.memories.extend(docs)
        checkpoint = f"scenes/{scene_id}/complete.json"
        checkpoints[checkpoint] = hashes[checkpoint]

    groups, verification = summarize(dataset, rankings, traces, moves)
    overall = groups["Overall"]["metrics"]
    frozen.require((overall[f"{BASELINE}_pre"]["hits10"], overall[frozen.POSITIVE]["hits10"]) == (118, 134),
                   "Frozen Dev control Top-10 hits differ from the earlier diagnostic")
    summary = {"scope": "locked_30_dev_only", "scenario_ids": list(selected), "selection": str(selection),
               "selection_sha256": frozen.DEV_SELECTION_SHA256, "source": str(source),
               "source_protocol_sha256": sha256_file(source / "protocol.json"),
               "source_main_completion_sha256": sha256_file(stage / "completion.json"),
               "source_input_sha256": protocol["input_sha256"], "scene_checkpoints_sha256": checkpoints,
               "prompt_sha256": frozen.PROMPT_SHA256, "model": model, "locked_test_overlap": 0,
               "api_calls": 0, "encoder_loads": 0, "encoder_inferences": 0,
               "parameters": {"graph_k": frozen.GRAPH["k"], "top_seeds": TOP_SEEDS, "alpha": ALPHA,
                              "center_epsilon": CENTER_EPS, "global_gammas": GLOBAL_GAMMAS,
                              "local_neighbors": LOCAL_NEIGHBORS, "local_gamma": LOCAL_GAMMA,
                              "clip_nonpositive_seeds": True},
               "groups": groups, "verification": verification}
    return summary, rankings, traces, moves


def show_values(stats, keys):
    return " / ".join("无" if stats[key] is None else f"{stats[key]:.4f}" for key in keys)


def markdown(summary):
    lines = ["# STALE V2 Dev 库内中心性与局部密度校准", "",
             "范围为锁定的 30 个 Dev 场景，含 15 个 T1、15 个 T2。复用四条探针、BGE 向量和原图 P（k=5）。",
             "API 调用、模型加载和推理均为 0 次。场景内按 `memory_id` 升序处理同分。", "",
             "`baseline_pre` 复用并复核保存的原始初分。`center_cosine` 将旧库向量和四条探针都减去旧库均值，"
             "归一化后取四条探针的最大余弦。旧库均值与归一化以 float64 计算，归一化后转回 float32。"
             "范数 ≤ 1e-8 的向量置零。",
             "全局中心性 h_i 是旧记忆向量与其场景旧库均值的内积。两组扣减 0.5 或 1.0 倍的中心性离均差。",
             "库内局部密度校准 `local_density_h10_g05` 对每条旧记忆取除自身外至多 10 个最大正余弦的均值，"
             "没有正邻居时记 0。扣减 0.5 倍的局部密度离均差，扣减只作用于旧记忆的初分。", "",
             "各组从自己的初分选择 Top-5 种子。非正种子的传播分置零。扩散后分数是 0.8 × 初分 + 0.2 × Pz_pos。",
             "`anchored_pos_diffusion` 是保存的原方法排名。`baseline_post` 在原始初分上执行本轮的统一种子截断。"
             "`pre` 和 `post` 分别表示扩散前、扩散后。"
             "D80 是找回各场景 80% 金标所需的平均排名深度。", ""]
    for group, data in summary["groups"].items():
        lines.extend([f"## {group}", "",
                      "| 方法 | R@3 | R@5 | R@10 | NDCG@10 | 原生 M_old@10 | D80 均值 | 前十金标 / 相容 / 历史 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, row in data["metrics"].items():
            recalls = " | ".join(f"{row[f'hits{cutoff}']}/{row['targets']} ({row[f'recall{cutoff}']:.2%})" for cutoff in (3, 5, 10))
            seats = " / ".join(str(row["top10_seats"][label]) for label in frozen.CLASSES)
            lines.append(f"| {arm} | {recalls} | {row['ndcg10']:.4f} | {row['native_hits10']}/{row['native_targets']} | "
                         f"{row['depth80']:.2f} | {seats} |")
        lines.extend(["", f"基线初检前十席位的平均 h_i 为 {data['baseline_pre_top10_mean_h_i']:.4f}。", "",
                      "| 记忆类别 | h_i 样本数 | h_i 均值 | h_i 最小 / p25 / 中位数 / p75 / 最大 |",
                      "|---|---:|---:|---:|"])
        for label, stats in data["h_i_by_category"].items():
            quantiles = show_values(stats, ("min", "p25", "median", "p75", "max"))
            lines.append(f"| {label} | {stats['count']} | {show_values(stats, ('mean',))} | {quantiles} |")
        lines.extend(["", "| 变体 | 种子金标 / 相容 / 历史 | 非正种子数 | 种子初分最小 / 均值 / 最大 | "
                      "传播种子分最小 / 均值 / 最大 | 候选加分最小 / 均值 / 最大 | 收到正加分数 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for variant, stats in data["diffusion"].items():
            seeds = " / ".join(str(stats["seed_categories"][label]) for label in frozen.CLASSES)
            scores = " | ".join(show_values(stats[key], ("min", "mean", "max"))
                                for key in ("seed_initial_score", "seed_z_pos", "candidate_bonus"))
            lines.append(f"| {variant} | {seeds} | {stats['clipped_nonpositive']} | {scores} | {stats['positive_bonus_count']} |")
        lines.extend(["", "| 扩散后相对 `anchored_pos_diffusion` 的变体 | 金标拉回 / 推走 | 原生拉回 / 推走 |",
                      "|---|---:|---:|"])
        for variant, counts in data["vs_anchored_pos_diffusion"].items():
            lines.append(f"| {variant} | {counts['gold_recovered']} / {counts['gold_dropped']} | "
                         f"{counts['native_recovered']} / {counts['native_dropped']} |")
        lines.append("")
    lines.extend([f"`pytrec_eval` 复核的最大 NDCG@10 误差为 {summary['verification']['max_ndcg_error']:.3e}。",
                  "逐条拉回和推走见 `top10_changes.jsonl`。`scene_trace.jsonl` 中的候选加分数组按 `memories` 顺序对齐，"
                  "包含零加分。完整排名见 `arms/`。"])
    return "\n".join(lines) + "\n"


def publish(output, summary, rankings, traces, moves):
    frozen.require_new_output(output)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
        staged = Path(directory) / "results"
        for arm, rows in rankings.items():
            write_jsonl(staged / "arms" / f"{arm}.jsonl", rows)
        write_jsonl(staged / "scene_trace.jsonl", traces)
        write_jsonl(staged / "top10_changes.jsonl", moves)
        report = staged / "report.zh.md"
        report.write_text(markdown(summary), encoding="utf-8")
        write_json(staged / "summary.json", {**summary, "report_sha256": sha256_file(report)})
        frozen.rename_directory_noreplace(staged, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Publish the saved report without scoring again")
    args = parser.parse_args(argv)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    sys.addaudithook(frozen.forbid_network)
    if not args.publish_report:
        frozen.require_new_output(OUTPUT)
        frozen.require_new_output(REPORT)
        publish(OUTPUT, *diagnose(frozen.SOURCE, frozen.DEV_SELECTION, frozen.EXPERIMENTS / LOCKED_TEST))
    publish_report(OUTPUT, REPORT)
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()

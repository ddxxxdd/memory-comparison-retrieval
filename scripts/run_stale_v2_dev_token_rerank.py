"""Compare frozen BGE token MaxSim reranking on the locked STALE V2 Dev set."""

import argparse
from itertools import groupby
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

import numpy as np

from memory_retrieval.data import Memory, sha256_file, write_json, write_jsonl
from memory_retrieval.dataset import Dataset
from memory_retrieval.encoders import BATCH_SIZE, FrozenEncoder, MODEL_ROOT
from scripts import run_stale_v2_dev_30scene_error_taxonomy as frozen
from scripts import run_stale_v2_dev_facet_coverage as facet
from scripts.run_stale_v2_dev_neg_sparse_mutex import LOCKED_TEST, native_hash
from scripts.run_stale_v2_suite import evaluate_rankings
from scripts.summarize_stale_v2_paper_evidence import aggregate, per_scene_metrics


OUTPUT = frozen.EXPERIMENTS / "stale-v2-dev-token-rerank"
REPORT = ROOT / "reports/stale_v2_dev_token_rerank.md"
BASELINE = frozen.POSITIVE
UNWEIGHTED, FOCUS = "token_maxsim_unweighted", "token_maxsim_focus"
ARMS = (BASELINE, UNWEIGHTED, FOCUS)
CONTRASTS = ((UNWEIGHTED, BASELINE), (FOCUS, BASELINE), (FOCUS, UNWEIGHTED))
POOL_SIZE, TOP_K = facet.POOL_SIZE, facet.TOP_K
TOKEN_GAIN, GAMMA, EPSILON = 0.2, 1.0, 0.1
STOP_WORDS = frozenset("""
    a an the and or as at be been being by do does did for from had has have he her hers him
    his i in into is it its me my mine of on our ours she that their theirs them these they
    this those to us was we were what which who with you your yours are am
""".split())
NEGATIVE_CONTRACTION = re.compile(r"\b([a-z]+)n['\u2019]t\b", re.IGNORECASE)
NEGATIVE_STEMS = {"ca": "can", "wo": "will", "sha": "shall", "ai": "is"}
AUXILIARY_SUFFIX = re.compile(r"(?<=\w)['\u2019](ll|d)\b", re.IGNORECASE)
CONTRACTION_SUFFIX = re.compile(r"(?<=\w)['\u2019](?:m|re|s|ve)\b", re.IGNORECASE)
D_COMPLEMENT = re.compile(
    r"\s+(?:(?:already|always|ever|even|just|never|not|often|only|really|recently|still)\s+)*([a-z]+)\b",
    re.IGNORECASE,
)
HAD_COMPLEMENTS = frozenset("""
    been begun better bled bought brought built caught done driven eaten fallen fed felt fled found given gone
    gotten had heard held kept known led left lost made met paid proven said sat seen sent shown sold spoken
    spent taken taught thought told understood worn written
""".split())
ED_BASE_FORMS = frozenset("""
    bleed breed cede embed exceed feed heed need proceed rebreed seed shed shred sled speed succeed weed
""".split())


def expand_auxiliary(match):
    if match[1].lower() == "ll":
        return " will"
    complement = D_COMPLEMENT.match(match.string, match.end())
    if complement is None:
        return " would"
    word = complement[1].lower()
    regular_participle = len(word) >= 4 and word.endswith("ed") and word not in ED_BASE_FORMS
    return " had" if word in HAD_COMPLEMENTS or regular_participle else " would"


def expand_contractions(text):
    text = NEGATIVE_CONTRACTION.sub(lambda match: f"{NEGATIVE_STEMS.get(match[1].lower(), match[1])} not", text)
    return AUXILIARY_SUFFIX.sub(expand_auxiliary, text)


def encode_tokens(encoder, texts):
    import torch

    tokenizer = encoder.tokenizer
    special_ids = set(tokenizer.all_special_ids)
    encoded = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            text_batch = [expand_contractions(text) for text in texts[start:start + BATCH_SIZE]]
            batch = tokenizer(text_batch, padding=True, truncation=True, max_length=encoder.length,
                              return_offsets_mapping=True, return_tensors="pt")
            offsets = batch.pop("offset_mapping").tolist()
            hidden = encoder.model(**batch, return_dict=True).last_hidden_state
            frozen.require(hidden.shape == (*batch["input_ids"].shape, frozen.DIMENSIONS)
                           and hidden.dtype == torch.float32, "Invalid frozen BGE token representation")
            for row, (text, token_ids, token_offsets) in enumerate(zip(text_batch, batch["input_ids"].tolist(), offsets, strict=True)):
                pieces = tokenizer.convert_ids_to_tokens(token_ids)
                word_ids = batch.word_ids(batch_index=row)
                suffix_offsets = {offset for match in CONTRACTION_SUFFIX.finditer(text)
                                  for offset in range(match.start(), match.end())}
                retained = []
                for word_id, group in groupby(range(len(pieces)), key=word_ids.__getitem__):
                    if word_id is None:
                        continue
                    positions = [position for position in group if token_ids[position] not in special_ids
                                 and token_offsets[position][0] not in suffix_offsets
                                 and any(character.isalnum() for character in pieces[position])]
                    word = "".join(pieces[position].removeprefix("##") for position in positions).casefold()
                    if word not in STOP_WORDS:
                        retained.extend(positions)
                vectors = hidden[row, retained].numpy()
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                frozen.require(np.isfinite(norms).all() and np.all(norms > 0), "Invalid BGE token norm")
                encoded.append(([pieces[position] for position in retained], vectors / norms))
    return encoded


def focus_weights(probe, query):
    if not len(query):
        return None, np.ones(len(probe), dtype=np.float64)
    background = np.clip((probe @ query.T).max(axis=1), -1.0, 1.0).astype(np.float64)
    weights = np.maximum(EPSILON, (1.0 - np.maximum(0.0, background)) ** GAMMA)
    return background, weights


def maxsim_scores(probes, candidates, weights):
    scores = np.full((len(candidates), len(probes), 2), -1.0, dtype=np.float64)
    for candidate_index, candidate in enumerate(candidates):
        if not len(candidate):
            continue
        for probe_index, (probe, probe_weights) in enumerate(zip(probes, weights, strict=True)):
            if len(probe):
                best = np.clip((probe @ candidate.T).max(axis=1), -1.0, 1.0)
                scores[candidate_index, probe_index] = (best.mean(dtype=np.float64), np.average(best, weights=probe_weights))
    return scores.max(axis=1)


def minmax(scores):
    lowest = scores.min()
    span = scores.max() - lowest
    return (scores - lowest) / span if span > 0 else np.zeros_like(scores)


def rerank_scene(encoder, query, probes, docs_by_id, baseline):
    candidates = baseline["ranked_candidates"]
    head = candidates[:POOL_SIZE]
    texts = [query["content"].strip(), *probes, *(docs_by_id[row["memory_id"]].content.strip() for row in head)]
    encoded = encode_tokens(encoder, texts)
    query_tokens = encoded[0][1]
    probe_tokens = encoded[1:1 + len(probes)]
    candidate_tokens = encoded[1 + len(probes):]
    weights, traces = [], []
    for text, (pieces, vectors) in zip(probes, probe_tokens, strict=True):
        background, values = focus_weights(vectors, query_tokens)
        weights.append(values)
        traces.append({"probe": text, "tokens": [
            {"piece": piece, "query_maxsim": None if background is None else float(background[index]),
             "weight": float(values[index])} for index, piece in enumerate(pieces)]})
    scores = maxsim_scores([vectors for _, vectors in probe_tokens], [vectors for _, vectors in candidate_tokens], weights)
    base = np.asarray([row["score"] for row in head], dtype=np.float64)
    trace = {"probes": traces, "candidates": [{"memory_id": row["memory_id"], "baseline_rank": index + 1,
                                             "baseline_score": row["score"]} for index, row in enumerate(head)]}
    rankings = {BASELINE: baseline}
    for arm, token_scores in zip((UNWEIGHTED, FOCUS), scores.T, strict=True):
        fused = (1.0 - TOKEN_GAIN) * base + TOKEN_GAIN * minmax(token_scores)
        order = sorted(range(len(head)), key=lambda index: (-fused[index], head[index]["memory_id"]))
        ranked = [head[index] for index in order] + candidates[POOL_SIZE:]
        rankings[arm] = {**baseline, "method": arm, "ranked_candidates": [
            {**row, "baseline_score": row["score"], "score": float(len(ranked) - position)}
            for position, row in enumerate(ranked)]}
        for position, index in enumerate(order, 1):
            trace["candidates"][index][arm] = {"maxsim": float(token_scores[index]),
                                               "fused_score": float(fused[index]), "rank": position}
    return rankings, trace, len(texts)


def evaluate(dataset, rankings, probe_rankings):
    _, trec, _, verification = evaluate_rankings(dataset, rankings)
    per_scene = per_scene_metrics(dataset, rankings)
    frozen.require(all(abs(row["ndcg10"] - trec[arm][query_id]) < 1e-12
                       for arm, records in per_scene.items() for query_id, row in records.items()),
                   "Per-query NDCG@10 differs from pytrec_eval")
    golds = {gold["query_id"]: gold for gold in dataset.gold}
    by_query = {arm: {row["query_id"]: row for row in records} for arm, records in rankings.items()}
    by_query[frozen.PROBES] = probe_rankings
    groups, comparisons = {}, {}
    for group in ("Overall", "T1", "T2"):
        ids = [query["query_id"] for query in dataset.queries if group == "Overall" or query["source_ref"]["type"] == group]
        groups[group] = aggregate(per_scene, ids)
        comparisons[group] = [{"before": before, "after": after, **facet.changes(by_query, golds, ids, before, after)}
                              for after, before in CONTRASTS]
    baseline = groups["Overall"][BASELINE]
    frozen.require((baseline["hits10"], baseline["native_hits10"], baseline["compatible10"], round(baseline["ndcg10"], 4))
                   == (134, 21, 100, 0.7178), "Frozen Dev baseline differs from the saved diagnostic")
    return groups, comparisons, verification


def diagnose():
    source = frozen.SOURCE
    selection = frozen.DEV_SELECTION
    selected, queries, memories, golds, test_hashes, protocol, hashes = facet.load_inputs(
        source, selection, frozen.EXPERIMENTS / LOCKED_TEST)
    stage = source / "main"
    dataset = Dataset({}, [], [], [])
    rankings = {arm: [] for arm in ARMS}
    traces, probe_rankings, saved_model, checkpoint_hashes = {}, {}, {}, {}
    encoder, encoded_texts = None, 0
    for scene_id, (locked_query, native_id) in selected.items():
        query, = queries[scene_id]
        query_id = query["query_id"]
        gold, = golds[query_id]
        records = memories[scene_id]
        docs = [Memory.from_dict(row) for row in records]
        by_id = {doc.memory_id: doc for doc in docs}
        targets = set(gold["conflict_old_memory_ids"])
        details = gold["target_details"]
        frozen.require(query == locked_query and len(by_id) == len(docs) and len(docs) >= POOL_SIZE
                       and all(doc.scenario_id == scene_id for doc in docs)
                       and len(gold["conflict_old_memory_ids"]) == len(targets)
                       and targets == details.keys() and targets <= by_id.keys()
                       and all(detail["source"] in frozen.SOURCES for detail in details.values())
                       and [mid for mid, detail in details.items() if detail["source"] == "stale_native"] == [native_id]
                       and native_hash(by_id[native_id].content) not in test_hashes,
                       f"Dev inputs changed or native M_old overlaps Test: {scene_id}")
        probes, _, _, saved = frozen.load_scene(stage, hashes, query, records, gold, protocol["llm"], saved_model)
        for arm in (BASELINE, frozen.PROBES):
            frozen.read_ranking(saved[arm], arm, query, by_id)
        baseline, = saved[BASELINE]
        if encoder is None:
            encoder = FrozenEncoder("bge", MODEL_ROOT)
            frozen.require(encoder.tokenizer.is_fast
                           and all(encoder.identity.get(key) == value for key, value in frozen.BGE_IDENTITY.items())
                           and encoder.identity["model_files_sha256"] == saved_model["model_files_sha256"],
                           "Local BGE assets or configuration differ from the saved checkpoint")
            encoder.model.cpu().float().eval()
        scored, traces[scene_id], text_count = rerank_scene(encoder, query, probes, by_id, baseline)
        encoded_texts += text_count
        for arm, row in scored.items():
            rankings[arm].append(row)
        probe_rankings[query_id], = saved[frozen.PROBES]
        dataset.queries.append(query)
        dataset.gold.append(gold)
        dataset.memories.extend(docs)
        checkpoint = f"scenes/{scene_id}/complete.json"
        checkpoint_hashes[checkpoint] = hashes[checkpoint]
    groups, comparisons, verification = evaluate(dataset, rankings, probe_rankings)
    summary = {"scope": "locked_30_dev_only", "scenario_ids": list(selected), "selection": str(selection),
               "selection_sha256": frozen.DEV_SELECTION_SHA256, "source": str(source),
               "source_protocol_sha256": sha256_file(source / "protocol.json"),
               "source_main_completion_sha256": sha256_file(stage / "completion.json"),
               "source_input_sha256": protocol["input_sha256"], "scene_checkpoints_sha256": checkpoint_hashes,
               "prompt_sha256": frozen.PROMPT_SHA256, "graph": frozen.GRAPH,
               "model": {**encoder.identity, "pooling": "token", "representation": "last_hidden_state"},
               "api_calls": 0, "encoder_loads": 1, "encoded_texts": encoded_texts, "locked_test_overlap": 0,
               "parameters": {"pool_size": POOL_SIZE, "top_k": TOP_K, "token_weight": TOKEN_GAIN,
                              "gamma": GAMMA, "epsilon": EPSILON, "normalization": "token_only_per_scene_pool_minmax",
                              "stop_words": sorted(STOP_WORDS)},
               "groups": groups, "comparisons": comparisons, "verification": verification}
    return summary, rankings, traces


def markdown(summary):
    lines = ["# STALE V2 Dev 冻结 BGE 词元精排", "",
             "锁定的 30 个开发场景复用现行四条探针与一步正扩散完整排名。",
             f"两组精排共享 {summary['encoded_texts']} 条文本的本地 BGE 编码，API 调用为 0。",
             "融合分为 0.8 × 正扩散原始分 + 0.2 × 归一化词元分。"
             "词元分在前 20 名内做 Min–Max 归一化，常数分映射为零。第 21 名起沿用原顺序。",
             "焦点权重的指数为 1，下限为 0.1。分词前将 `n't` 类缩写展开为显式 `not`。"
             "将 `'ll` 展开为 `will`，按后续词将 `'d` 展开为 `had` 或 `would`，歧义时用 `would`。"
             "按完整的 WordPiece 词过滤停用词，去掉附着的 `'m`、`'ve` 等后缀，保留显式否定词。"
             "清洗后原句无词元时使用等权，探针或候选无词元时匹配分取 −1。",
             "精排文件的 `score` 表示排名顺序，`baseline_score` 保存历史原分。"
             "逐词权重和候选融合分见 `token_trace.json`。", ""]
    for group, metrics in summary["groups"].items():
        lines.extend([f"## {group}", "",
                      "| 方法 | Recall@10 | NDCG@10 | 原生 M_old@10 | 已标相容@10 |",
                      "|---|---:|---:|---:|---:|"])
        for arm, row in metrics.items():
            lines.append(f"| {arm} | {row['hits10']}/{row['targets']} ({row['recall10']:.2%}) | {row['ndcg10']:.4f} | "
                         f"{row['native_hits10']}/{row['native_targets']} | {row['compatible10']} |")
        lines.extend(["", "| 对比 | 第 11–20 名拉回 | 原前十推出 | 原生拉回/推出 |",
                      "|---|---:|---:|---:|"])
        for row in summary["comparisons"][group]:
            lines.append(f"| {row['after']} vs {row['before']} | {row['recovered_from_11_to_20']} | "
                         f"{row['top10_dropped']} | {row['native_recovered']}/{row['native_dropped']} |")
        lines.append("")
    lines.append(f"逐查询 `pytrec_eval` 复核的最大 NDCG 误差为 {summary['verification']['max_ndcg_error']:.3e}。")
    return "\n".join(lines) + "\n"


def publish(summary, rankings, traces):
    with TemporaryDirectory(dir=OUTPUT.parent, prefix=f".{OUTPUT.name}-") as directory:
        staged = Path(directory) / "results"
        for arm, rows in rankings.items():
            write_jsonl(staged / "arms" / f"{arm}.jsonl", rows)
        report = staged / "report.zh.md"
        report.write_text(markdown(summary), encoding="utf-8")
        write_json(staged / "summary.json", {**summary, "report_sha256": sha256_file(report)})
        write_json(staged / "token_trace.json", traces)
        frozen.rename_directory_noreplace(staged, OUTPUT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-report", action="store_true", help="Publish the saved report without reranking")
    args = parser.parse_args(argv)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.addaudithook(frozen.forbid_network)
    if not args.publish_report:
        frozen.require_new_output(OUTPUT)
        frozen.require_new_output(REPORT)
        publish(*diagnose())
    facet.publish_report(OUTPUT, REPORT)
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()

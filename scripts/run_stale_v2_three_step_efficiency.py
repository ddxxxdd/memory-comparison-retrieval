"""Measure the locked 60 scenes with independent, concurrent cold method runs."""

import argparse
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

STARTED = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"

import numpy as np

from memory_retrieval import sparse_ann
from memory_retrieval.baselines import rank
from memory_retrieval.data import canonical_json, fingerprint, sha256_file
from memory_retrieval.encoders import CPU_THREADS
from scripts import run_stale_v2_efficiency as legacy
from scripts.run_stale_v2_dev_30scene_error_taxonomy import (
    checked_bytes, publish_once, rename_directory_noreplace, require_new_output,
)


OUTPUT = ROOT / "runs/experiments/stale-v2-60scene-three-step-efficiency"
WORK = OUTPUT.with_name(f".{OUTPUT.name}-work")
REPORT = ROOT / "reports/stale_v2_60scene_three_step_efficiency.md"
STOP_FILE = ".stop"
COMPLETION_ARTIFACTS = ("comparison.json", "report.zh.md")
EXACT, ANN = "three_step_sparse_exact", "three_step_faiss_hnsw"
OURS = (EXACT, ANN)
METHODS = (*legacy.METHODS[:-1], *OURS)
GENERATION = (legacy.GENERIC, *OURS)
STEPS = (*legacy.STEPS, "calibrated_retrieve_seconds")
ONLINE = (*legacy.ONLINE_STEPS, STEPS[-1])
TOTALS = {"build_seconds": legacy.BUILD_STEPS, "online_seconds": ONLINE, "total_seconds": STEPS}
STEP_LABELS = ("旧库编码", "索引构建", "邻接构建及库统计", "LLM 生成", "原句编码", "生成文本编码",
               "基线粗召回", "基线打分", "基线排序", "三步法校准检索、扩散及排序")
LABELS = dict(zip(METHODS, ("BM25", "BGE Dense", "Hybrid", "SparseCL ArguAna", "SparseCL MS MARCO",
                          "SparseCL HotpotQA", "通用冲突四改写", "三步法（分块精确）", "三步法（Faiss HNSW）"),
                  strict=True))
DEPENDENCIES = ("run_stale_v2_efficiency.py", "run_stale_v2_generic_conflict_comparison.py",
                "run_stale_v2_free_four_probes.py", "run_stale_v2_suite.py", "run_stale_unseen_60scene.py",
                "run_stale_v2_60scene_llm_rewrite_baseline.py", "run_stale_v2_dev_30scene_error_taxonomy.py",
                "run_stale_v2_dev_neg_sparse_mutex.py")
read, write, require = legacy.read, legacy.atomic_json, legacy.require
suite = legacy.generic.suite


def assign_cpus(available, topology, *, methods=None):
    methods = METHODS if methods is None else methods
    packages = {}
    for cpu in sorted(available):
        path = topology / f"cpu{cpu}/topology"
        package = (path / "physical_package_id").read_text().strip()
        siblings = (path / "thread_siblings_list").read_text().strip()
        packages.setdefault(package, {}).setdefault(siblings, cpu)
    width = CPU_THREADS
    cores = next((list(group.values()) for group in packages.values() if len(group) >= width * len(methods)), None)
    require(cores is not None, f"Need {width * len(methods)} distinct physical cores on one package")
    return {method: cores[index * width:(index + 1) * width] for index, method in enumerate(methods)}


def load_scenes():
    scenes, provenance = legacy.load_inputs(legacy.SOURCE)
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", scene.queries[0]["query_id"]) for scene in scenes),
            "Unsafe query ID in the locked selection")
    return scenes, provenance


def prepare():
    require_new_output(OUTPUT)
    require_new_output(WORK)
    require_new_output(REPORT)
    require(shutil.which("taskset") is not None, "Linux taskset is required for per-method CPU affinity")
    require(CPU_THREADS == sparse_ann.FAISS_THREADS == 4, "Expected the frozen four-thread setup")
    import faiss

    cpus = assign_cpus(os.sched_getaffinity(0), Path("/sys/devices/system/cpu"))
    scenes, provenance = load_scenes()
    env_hash = sha256_file(ROOT / ".env")
    settings = legacy.generic.control_source.file_settings()
    protocol = legacy.make_protocol(provenance, settings, legacy.MODEL_ROOT)
    require(protocol["env_sha256"] == env_hash, ".env changed during preflight")
    protocol.pop("script_sha256")
    protocol.update({"version": 2, "methods": list(METHODS), "method_concurrency": len(METHODS),
                     "cpu_affinity": cpus, "scripts_sha256": suite.hash_files(ROOT / "scripts", (
                         Path(__file__).name, *DEPENDENCIES)),
                     "graph": {"gamma": 1.0, "k": sparse_ann.GRAPH_K, "top_seeds": sparse_ann.TOP_SEEDS,
                               "alpha": sparse_ann.ALPHA, "cache_k": sparse_ann.CACHED_K,
                               "exact_block_rows": sparse_ann.EXACT_BLOCK, "ann_probe_k": sparse_ann.PROBE_K,
                               "hnsw_m": sparse_ann.HNSW_M, "hnsw_ef_construction": sparse_ann.EF_CONSTRUCTION,
                               "hnsw_ef_graph": sparse_ann.GRAPH_EF, "hnsw_ef_search": sparse_ann.SEARCH_EF,
                               "faiss_version": faiss.__version__},
                     "timing": {"total": "sum of the build and online steps; model loading reported separately",
                                "execution": "one isolated process per method, scenes serial in each process",
                                "cache": "fresh method/query directories; no reused results or resume",
                                "calibrated_retrieve": "probe search, calibration, seed selection, diffusion and Top-10 list assembly",
                                "worker_wall": "worker entry through all sample writes, including startup and model loading",
                                "batch_wall": "entry through workers and coverage/source verification, before reports"}})
    return scenes, protocol


class StopRequested(Exception):
    pass


def check_running(work):
    if (work / STOP_FILE).exists():
        raise StopRequested


def guard_http_attempts(work):
    def before_request(event, _args):
        if event == "urllib.Request":
            check_running(work)

    sys.addaudithook(before_request)


def run_generated_sample(method, scene, encoder, settings, directory, clock=time.perf_counter):
    docs, query = scene.memories, scene.queries[0]
    contents = [doc.content.strip() for doc in docs]
    times = dict.fromkeys(STEPS, 0.0)
    bank = legacy.timed(times, "bank_encode_seconds", lambda: legacy.encode(encoder, contents), clock)
    three_step, approximate = method in OURS, method == ANN
    if three_step:
        ids = [doc.memory_id for doc in docs]
        graph = legacy.timed(times, "graph_build_seconds",
                             lambda: sparse_ann.SparseGraph(bank, ids, approximate=approximate), clock)
        times["index_build_seconds"] = graph.index_seconds
        times["graph_build_seconds"] -= graph.index_seconds
    check_running(directory.parent.parent)
    variant = legacy.OUR if three_step else method
    texts, times["llm_seconds"] = legacy.generated_texts(variant, query, settings, directory, clock)
    probes = legacy.timed(times, "generated_encode_seconds", lambda: legacy.encode(encoder, texts), clock)
    if three_step:
        def retrieve_top10():
            retrieved = graph.retrieve(probes, approximate_probes=approximate, calibrate_centrality=True, count=10)
            return [{"memory_id": ids[position], "score": float(score)}
                    for position, score in zip(retrieved.positions, retrieved.scores, strict=True)]

        top10 = legacy.timed(times, "calibrated_retrieve_seconds", retrieve_top10, clock)
    else:
        scores = legacy.timed(times, "score_seconds",
                              lambda: np.max(np.stack([bank @ probe for probe in probes], axis=1), axis=1), clock)
        top10 = legacy.timed(times, "sort_seconds", lambda: [
            {"memory_id": docs[index].memory_id, "score": float(scores[index])} for index in rank(scores, docs)[:10]], clock)
    return {"method": method, "scenario_id": query["scenario_id"], "query_id": query["query_id"],
            "type": query["source_ref"]["type"], "memories": len(docs), "steps": times,
            **{name: sum(times[step] for step in steps) for name, steps in TOTALS.items()}, "top10": top10}


def run_method(method, scenes, settings, folder, protocol, *, sample=None, started=STARTED):
    check_running(folder.parent)
    model_started = time.perf_counter()
    encoders = {name: legacy.FrozenEncoder(name, Path(protocol["model_root"]))
                for name in legacy.model_names(method)}
    model_load = time.perf_counter() - model_started if encoders else 0.0
    for offset, scene in enumerate(scenes, 1):
        check_running(folder.parent)
        directory = folder / scene.queries[0]["query_id"]
        directory.mkdir()
        if sample is not None:
            row = sample(method, scene, encoders, settings, directory)
        elif method in GENERATION:
            row = run_generated_sample(method, scene, encoders["bge"], settings, directory)
        else:
            row = legacy.run_sample(method, scene, encoders, settings, directory)
            row["steps"][STEPS[-1]] = 0.0
        write(directory / "timing.json", row)
        print(f"{method} {offset}/{len(scenes)} {row['query_id']} {row['total_seconds']:.6f}s", flush=True)
    write(folder / "worker.json", {"method": method, "protocol_sha256": fingerprint(protocol),
                                  "pid": os.getpid(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                                  "model_load_seconds": model_load, "started_monotonic": started,
                                  "finished_monotonic": time.perf_counter()})


def worker(method):
    try:
        protocol = read(WORK / "protocol.json")
        require(sorted(os.sched_getaffinity(0)) == protocol["cpu_affinity"][method], f"CPU affinity differs for {method}")
        scenes, provenance = load_scenes()
        require(provenance == protocol["source"], "Worker inputs differ from preflight")
        settings = None
        if method in GENERATION:
            require(sha256_file(ROOT / ".env") == protocol["env_sha256"], ".env changed before worker startup")
            settings = legacy.generic.control_source.file_settings()
            require(settings.llm_identity() == protocol["llm"] and sha256_file(ROOT / ".env") == protocol["env_sha256"],
                    "Worker LLM configuration differs from preflight")
        require(sys.stdin.buffer.read(1) == b"1", "Expected a start signal from the benchmark controller")
        if method in GENERATION:
            guard_http_attempts(WORK)
        run_method(method, scenes, settings, WORK / method, protocol)
    except StopRequested:
        print(f"{method} stopped after another worker failed", flush=True)
    except Exception:
        (WORK / STOP_FILE).touch()
        raise


def launch_workers(work, cpus, spawn=subprocess.Popen, *, methods=None, script=__file__):
    methods = METHODS if methods is None else methods
    processes = {}
    try:
        for method in methods:
            folder = work / method
            folder.mkdir()
            affinity = ",".join(map(str, cpus[method]))
            command = ["taskset", "-c", affinity, sys.executable, "-B", "-u", str(script), "--worker", method]
            with (folder / "worker.log").open("xb") as log:
                processes[method] = spawn(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        for process in processes.values():
            try:
                process.stdin.write(b"1")
                process.stdin.close()
            except BrokenPipeError:
                pass
        print(f"Started {len(processes)} concurrent method workers", flush=True)
        exits = {}
        while len(exits) < len(processes):
            for method, process in processes.items():
                if method in exits:
                    continue
                status = process.poll()
                if status is not None:
                    exits[method] = status
                    if status:
                        (work / STOP_FILE).touch()
                        print(f"{method} failed with status {status}; waiting for in-flight samples to finish", flush=True)
            if len(exits) < len(processes):
                time.sleep(0.05)
    finally:
        unfinished = [process for process in processes.values() if process.poll() is None]
        for process in unfinished:
            process.terminate()
        for process in unfinished:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    require(not (work / STOP_FILE).exists() and all(code == 0 for code in exits.values()),
            f"Method worker failed or stopped, see logs in {work}: {exits}")


def summarize(work, scenes, protocol, *, methods=None, steps=STEPS, totals=TOTALS):
    selected = METHODS if methods is None else methods
    methods = {}
    for method in selected:
        folder = work / method
        info = read(folder / "worker.json")
        require(info["method"] == method and info["protocol_sha256"] == fingerprint(protocol)
                and info["cpu_affinity"] == protocol["cpu_affinity"][method], f"Worker identity differs for {method}")
        rows, physical_attempts = [], 0
        for scene in scenes:
            query, docs = scene.queries[0], scene.memories
            query_id = query["query_id"]
            directory = folder / query_id
            row = read(directory / "timing.json")
            require((row["method"], row["scenario_id"], row["query_id"], row["type"], row["memories"])
                    == (method, query["scenario_id"], query_id, query["source_ref"]["type"], len(docs)),
                    f"Sample identity differs for {method}/{query_id}")
            times = row["steps"]
            require(set(times) == set(steps) and all(math.isfinite(value) and value >= 0 for value in times.values())
                    and all(row[name] == sum(times[step] for step in fields) for name, fields in totals.items()),
                    f"Invalid step timing for {method}/{query_id}")
            ranked = {item["memory_id"] for item in row["top10"]}
            require(len(ranked) == len(row["top10"]) == min(10, len(docs))
                    and ranked <= {doc.memory_id for doc in docs}
                    and all(math.isfinite(item["score"]) for item in row["top10"]),
                    f"Invalid Top-10 for {method}/{query_id}")
            if method in GENERATION:
                record = read(directory / "request.json")
                attempts = record["events"]
                require(record["error"] is None and record["response"] is not None
                        and record["seconds"] == times["llm_seconds"]
                        and sum(event["status"] == "ok" for event in attempts) == 1
                        and all(event["cached"] is False for event in attempts),
                        f"Missing fresh generation for {method}/{query_id}")
                physical_attempts += len(attempts)
            rows.append(row)
        summed = {name: sum(row[name] for row in rows) for name in totals}
        worker_wall = info["finished_monotonic"] - info["started_monotonic"]
        require(math.isfinite(worker_wall) and math.isfinite(info["model_load_seconds"])
                and 0 <= info["model_load_seconds"] <= worker_wall, f"Invalid worker timing for {method}")
        methods[method] = {"scenes": len(rows), "steps": {key: sum(row["steps"][key] for row in rows) for key in steps},
                           **summed, "model_load_seconds": info["model_load_seconds"], "worker_wall_seconds": worker_wall,
                           "total_including_model_load_seconds": summed["total_seconds"] + info["model_load_seconds"],
                           "fresh_llm_requests": len(rows) if method in GENERATION else 0,
                           "physical_attempts": physical_attempts, "cache_hits": 0}
    return methods


def render(result):
    lines = ["# STALE V2 60 场景三步法效率对比", "",
             "沿用锁定的 60 场景（30 T1、30 T2，16,188 条旧记忆）。九个独立方法进程并行，各占四个不同物理核。"
             "每个方法内场景依次运行，旧库编码、索引与图均当次计算，三组生成方法分别发送真实请求。",
             "完整步骤时间为建库与在线步骤之和。进程墙钟另含模型加载、输入校验、结果落盘及调度等待。"
             "并行批次墙钟为实际经过时间，模型权重使用相同的本地冻结文件。",
             f"本批墙钟（截至结果验证）为 {result['batch_wall_seconds']:.3f} 秒。", "",
             "| 方法 | 建库合计(s) | 在线合计(s) | 完整步骤(s) | 模型加载(s) | 完整步骤含加载(s) | 进程墙钟(s) | 平均完整(s) | 平均在线(s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, row in result["methods"].items():
        scenes = row["scenes"]
        times = [row[key] for key in (*TOTALS, "model_load_seconds", "total_including_model_load_seconds", "worker_wall_seconds")]
        times += [row["total_seconds"] / scenes, row["online_seconds"] / scenes]
        lines.append("| " + LABELS[method] + " | " + " | ".join(f"{value:.6f}" for value in times) + " |")
    lines += ["", "以下分项为秒/场景。索引与邻接时间互斥。三步法的一次检索调用合计计入最后一列，"
              "包含精确扫描或向量召回、中心性校准、选种、一步正向扩散和 Top-10 排序。",
              "0 表示该方法无需此项，或该项已计入三步法的合并列。", "",
              "| 方法 | " + " | ".join(STEP_LABELS) + " |", "|---|" + "---:|" * len(STEPS)]
    for method, row in result["methods"].items():
        fields = " | ".join(f"{row['steps'][step] / row['scenes']:.6f}" for step in STEPS)
        lines.append(f"| {LABELS[method]} | {fields} |")
    lines += ["", "| 生成方法 | 新请求 | 含重试的物理尝试 | 缓存命中 |", "|---|---:|---:|---:|"]
    for method in GENERATION:
        row = result["methods"][method]
        lines.append(f"| {LABELS[method]} | {row['fresh_llm_requests']} | {row['physical_attempts']} | {row['cache_hits']} |")
    lines += ["", "两个三步法使用同一提示词和生成配置，各自重新生成。解读精确与近似后端的时间差时，"
              "应同时看索引、邻接构建和检索列，整体时间还包含两组各自的生成延迟。"]
    return "\n".join(lines) + "\n"


def publish_report(work, output, report):
    source = work if work.exists() or work.is_symlink() else output
    require(source.is_dir() and not source.is_symlink(), "A complete comparison is required")
    manifest = source / "completion.json"
    require(manifest.is_file() and not manifest.is_symlink(), "Missing completion manifest")
    completion = read(manifest)
    hashes = completion["artifacts_sha256"]
    require(completion["status"] == "complete" and set(hashes) == set(COMPLETION_ARTIFACTS),
            "Invalid completion manifest")
    checked_bytes(source / "comparison.json", hashes["comparison.json"])
    content = checked_bytes(source / "report.zh.md", hashes["report.zh.md"])
    if source == work:
        rename_directory_noreplace(work, output)
    publish_once(report, content)


def interrupt_workers(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify inputs, assets, configuration and CPU layout only")
    mode.add_argument("--publish-report", action="store_true", help="Publish the existing report without running again")
    mode.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker)
        return
    if args.publish_report:
        publish_report(WORK, OUTPUT, REPORT)
        return
    scenes, protocol = prepare()
    if args.check:
        print(canonical_json({"status": "check_passed", "counts": protocol["source"]["counts"],
                              "cpu_affinity": protocol["cpu_affinity"], "llm": protocol["llm"], "output": str(OUTPUT)}))
        return
    WORK.mkdir(mode=0o700)
    write(WORK / "protocol.json", protocol)
    signal.signal(signal.SIGTERM, interrupt_workers)
    launch_workers(WORK, protocol["cpu_affinity"])
    methods = summarize(WORK, scenes, protocol)
    suite.verify_files(legacy.SOURCE, protocol["source"]["sha256"])
    suite.verify_files(ROOT / "memory_retrieval", protocol["package_sha256"])
    suite.verify_files(ROOT / "scripts", protocol["scripts_sha256"])
    require(sha256_file(ROOT / ".env") == protocol["env_sha256"], ".env changed during the benchmark")
    result = {"protocol": protocol, "methods": methods, "batch_wall_seconds": time.perf_counter() - STARTED}
    write(WORK / "comparison.json", result)
    report = render(result)
    (WORK / "report.zh.md").write_text(report, encoding="utf-8")
    write(WORK / "completion.json", {"status": "complete", "methods": len(methods), "scenes_per_method": len(scenes),
                                      "artifacts_sha256": suite.hash_files(WORK, COMPLETION_ARTIFACTS)})
    publish_report(WORK, OUTPUT, REPORT)
    print(report, flush=True)


if __name__ == "__main__":
    main()

"""Rebuild a retrieval matrix from request evidence, without importing the app."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .report import distribution, write_csv
from .retrieval import LEVELS, SHARES, matrix, sequence


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_cell(path, queries):
    info = read(path / "summary.json")
    rows = [json.loads(line) for line in (path / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    dense = [r for r in rows if r["case"] == "dense"]
    if any(r["case"] not in {"dense", "health"} for r in rows):
        raise ValueError(f"Invalid case in {path}")
    if [r["query"] for r in dense] != queries or len(rows) != len({r["id"] for r in rows}):
        raise ValueError(f"Request sequence mismatch in {path}")
    ok = [r for r in rows if not r["error"]]
    if info["n"] != sum(r["case"] == "dense" for r in ok) or len(ok) != info["n"] + info["probes"]:
        raise ValueError(f"Success count mismatch in {path}")
    if len(dense) != info["n"] + info["failed"] or len(rows) - len(dense) != info["probes"] + info["failed_probes"]:
        raise ValueError(f"Error count mismatch in {path}")
    return info, rows, read(path / "loop.json")


def summarize(cells):
    wall = sum(info["wall"] for info, _, _ in cells)
    all_rows = [r for _, rows, _ in cells for r in rows]
    queries = [r for r in all_rows if r["case"] == "dense"]
    dense = [r for r in queries if not r["error"]]
    probes = [r for r in all_rows if r["case"] == "health"]
    health = [r for r in probes if not r["error"]]
    latency = distribution(r["latency_ms"] for r in dense)
    errors = Counter(r["error"] for r in queries if r["error"])
    rejected = distribution(r["latency_ms"] for r in queries if r["error"] == "queue_full")
    wait = distribution(r["queue_ms"] for r in dense if r.get("queue_ms") is not None)
    expired = distribution(r["latency_ms"] for r in queries if r["error"] == "queue_timeout")
    checks = distribution(r["latency_ms"] for r in health)
    loop = distribution(t for _, _, values in cells for t in values)
    lag = distribution(r["lag_ms"] for r in probes)
    samples = {k: [x for r in dense for x in r["spans"].get(k, [])] for k in ("encode", "chroma", "retrieve")}
    actual_rps = [s["rps"] for s, _, _ in cells]
    return {
        "queries": len(queries),
        "failed": len(queries) - len(dense),
        "success": len(dense),
        "queue_full": errors["queue_full"],
        "queue_timeout": errors["queue_timeout"],
        "execution_timeout": errors["execution_timeout"],
        "other_errors": sum(
            n for code, n in errors.items() if code not in {"queue_full", "queue_timeout", "execution_timeout"}
        ),
        "reject_p95_ms": rejected.get("p95"),
        "queue_timeout_p95_ms": expired.get("p95"),
        "wait_p95_ms": wait.get("p95"),
        "success_rps": round(len(dense) / wall, 3),
        "min_run_rps": min(actual_rps),
        "max_run_rps": max(actual_rps),
        "p50_ms": latency.get("p50"),
        "p95_ms": latency.get("p95"),
        "p99_ms": latency.get("p99"),
        "probe_n": len(probes),
        "probe_failed": len(probes) - len(health),
        "health_p50_ms": checks.get("p50"),
        "health_p95_ms": checks.get("p95"),
        "probe_schedule_p95_ms": lag.get("p95"),
        "loop_n": loop.get("n", 0),
        "loop_p95_ms": loop.get("p95"),
        "loop_max_ms": loop.get("max"),
        "cpu_pct": round(sum(s["cpu"] * s["wall"] for s, _, _ in cells) / wall, 2),
        "rss_mib": max(s["rss"] for s, _, _ in cells),
        "encodes": len(samples["encode"]),
        "chroma_queries": len(samples["chroma"]),
        **{k + "_mean_ms": round(mean(v), 3) if v else None for k, v in samples.items()},
        "encode_share_pct": round(100 * sum(samples["encode"]) / sum(samples["retrieve"]), 2)
        if sum(samples["retrieve"])
        else None,
        "top5_hits": sum(r["hit"] for r in dense),
    }


def validate_calls(row, version, hot):
    if version not in ("V0", "V1", "V2-async", "V3-bounded"):
        return
    should_encode = version == "V0" or row["query"] != hot
    if len(row["spans"].get("chroma", [])) != 1 or len(row["spans"].get("encode", [])) != int(should_encode):
        raise ValueError(f"{version} unexpected encode or Chroma count for {row['id']}")


def collect(base):
    manifest = read(base / "manifest.json")
    if not manifest.get("finished"):
        raise ValueError("Run incomplete: use a directory with a finished manifest")
    if manifest["version"] in ("V2-async", "V3-bounded") and (
        not manifest.get("offload") or manifest.get("rag_workers") != 1 or manifest.get("query_cache_size") != 1024
    ):
        raise ValueError("Expected one retrieval worker and V1 cache settings")
    if manifest["version"] == "V3-bounded" and not manifest.get("limits"):
        raise ValueError("Missing retrieval limits")
    groups, levels, all_queries = defaultdict(list), defaultdict(list), defaultdict(set)
    by_request, runs, recoveries = {}, [], []
    expected = list(matrix(manifest["seed"], manifest["rounds"]))
    if [tuple(x) for x in manifest["steps"]] != expected:
        raise ValueError("Unexpected steps")
    for rep, c, share in expected:
        label = f"run{rep + 1}-c{c:02d}-hot{share:03d}"
        hot, queries = sequence(manifest["seed"], rep, share)
        cell = read_cell(base / label, queries)
        info, rows, _ = cell
        if info["peak"] != c:
            raise ValueError(f"Peak concurrency mismatch in {label}")
        if manifest["version"] == "V3-bounded" and info["failed"]:
            check = read(base / label / "recovery.json")
            if check["query"] != queries[0]:
                raise ValueError("Unexpected recovery question")
            recoveries.append(dict(group=label, **check))
        groups[c, share].append(cell)
        levels[c].append(cell)
        runs.append(dict(run=rep + 1, concurrency=c, hot_pct=share, **summarize([cell])))
        for r in rows:
            if r["case"] != "dense":
                continue
            if r["error"] in {"queue_full", "queue_timeout"}:
                spans = r.get("spans", {})
                if spans.get("encode") or spans.get("chroma") or spans.get("retrieve"):
                    raise ValueError("Work performed for rejected request")
            if not r["error"]:
                validate_calls(r, manifest["version"], hot)
                if manifest["version"] == "V3-bounded" and r.get("queue_ms") is None:
                    raise ValueError("Missing queue duration")
                if len(r["order"]) != 5 or len(set(r["order"])) != 5:
                    raise ValueError("Invalid top five")
                all_queries[r["query"]].add(tuple(r["order"]))
            by_request[label, r["id"]] = (r["query"], r.get("order"), r["error"])
    idle = summarize([read_cell(base / name, []) for name in ("idle", "idle-after")])
    grid = [dict(concurrency=c, hot_pct=s, **summarize(groups[c, s])) for c in LEVELS for s in SHARES]
    pooled = [dict(concurrency=c, **summarize(levels[c])) for c in LEVELS]
    by_share = [dict(hot_pct=s, **summarize([cell for c in LEVELS for cell in groups[c, s]])) for s in SHARES]
    total = summarize([cell for group in levels.values() for cell in group])
    counts = Counter(len(v) for v in all_queries.values())
    return dict(
        manifest=manifest,
        idle=idle,
        grid=grid,
        pooled=pooled,
        by_share=by_share,
        runs=runs,
        recoveries=recoveries,
        total=total,
        unique=len(all_queries),
        unstable=len(all_queries) - counts[1],
    ), by_request


def compare(before, after):
    a, b = before[0]["manifest"], after[0]["manifest"]
    if b.get("version") == "V3-bounded" and a.get("version") in ("V2-async", "V3-bounded"):
        for key in ("query_cache_size", "rag_workers", "offload"):
            if a[key] != b[key]:
                raise ValueError("Baseline configuration differs: " + key)
    if a.get("version") == "V1" and b.get("version") == "V2-async":
        if a.get("offload") or a.get("query_cache_size") != b["query_cache_size"]:
            raise ValueError("Expected inline V1 with the same query cache capacity")
    for key in (
        "model_digest",
        "corpus_vectors",
        "dataset",
        "workload",
        "seed",
        "steps",
        "torch_threads",
        "device",
        "dtype",
        "packages",
        "logical_cores",
        "platform",
        "python",
    ):
        if a[key] != b[key]:
            raise ValueError("Baseline configuration differs: " + key)
    if before[1].keys() != after[1].keys():
        raise ValueError("Different request IDs")
    changes = Counter()
    invalid = Counter()
    for key, (query, order, error) in before[1].items():
        q, new, err = after[1][key]
        if q != query:
            raise ValueError("Question order changed")
        group = "-".join(key[0].split("-")[1:])
        if error or err:
            invalid[group] += 1
        elif new != order:
            changes[group] += 1
    rows = []
    for old, cur in zip(before[0]["grid"], after[0]["grid"], strict=True):
        c, share = cur["concurrency"], cur["hot_pct"]
        group = f"c{c:02d}-hot{share:03d}"
        row = dict(
            concurrency=c,
            hot_pct=share,
            changed_top5=changes[group],
            unpaired=invalid[group],
            invalid_or_changed_top5=changes[group] + invalid[group],
        )
        for metric in (
            "success_rps",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "health_p95_ms",
            "loop_p95_ms",
            "cpu_pct",
            "rss_mib",
            "encodes",
            "failed",
            "probe_failed",
        ):
            row["old_" + metric] = old[metric]
            row["new_" + metric] = cur[metric]
            if old[metric] and cur[metric] is not None:
                row["change_pct_" + metric] = round(100 * (cur[metric] / old[metric] - 1), 2)
        rows.append(row)
    return rows


def ms(val):
    return f"{val:.1f}" if val is not None else "—"


def render_limits(report):
    cfg = report["manifest"]["limits"]
    checks = report["recoveries"]
    t = report["total"]
    lines = [
        "## 过载保护",
        "",
        f"1 个工作线程，最多等待 {cfg['queue_size']} 个请求，排队上限 {cfg['queue_timeout_s']:g} 秒，执行预算 {cfg['execution_timeout_s']:g} 秒。",
        f"成功 {t['success']} 次，队满拒绝 {t['queue_full']} 次，排队超时 {t['queue_timeout']} 次，执行超时 {t['execution_timeout']} 次，其他错误 {t['other_errors']} 次。",
        f"每组出现检索失败时，在整组结束后单独重查首题，成功 {sum(not x['error'] for x in checks)}/{len(checks)} 次。复查不计入性能数据。",
        "",
        "拒绝和超时单独统计。成功请求 P95 的样本数发生变化，不能把延迟差异全部归因于检索变快。",
        "",
        "|并发|成功 / 总数|队满|排队超时|执行超时|其他错误|成功排队 P95 ms|拒绝响应 P95 ms|排队超时响应 P95 ms|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["pooled"]:
        lines.append(
            f"|{r['concurrency']}|{r['success']}/{r['queries']}|{r['queue_full']}|{r['queue_timeout']}|{r['execution_timeout']}|"
            f"{r['other_errors']}|{ms(r['wait_p95_ms'])}|{ms(r['reject_p95_ms'])}|{ms(r['queue_timeout_p95_ms'])}|"
        )
    return lines + [""]


def render_comparison(report):
    prev = report["baseline"]
    old, new = prev["total"], report["total"]
    changed = sum(r["changed_top5"] for r in report["changes"])
    invalid = sum(r["unpaired"] for r in report["changes"])
    lines = [
        f"## {prev['version']} → {report['manifest']['version']} 对照",
        "",
        f"按全部批次累计耗时计算，成功吞吐为 {old['success_rps']:.2f} → {new['success_rps']:.2f} 次/秒。"
        f"实际编码 {old['encodes']} → {new['encodes']} 次，Chroma 查询 {old['chroma_queries']} → {new['chroma_queries']} 次。"
        f"有 {invalid} 次因失败无法配对。其余 {new['queries'] - invalid} 次中，前五个片段顺序变化 {changed} 次。",
        "",
        "### 按并发比较响应时间",
        "",
        "以下各列按原版本 → 当前版本排列，延迟单位为毫秒，分位数只统计成功请求。每档合并五种热点占比。",
        "",
        "|并发|健康检查 P95|循环延迟 P95|检索 P95|成功 RPS|健康探测失败 / 总数|",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b in zip(prev["pooled"], report["pooled"], strict=True):
        lines.append(
            f"|{a['concurrency']}|{ms(a['health_p95_ms'])} → {ms(b['health_p95_ms'])}|"
            f"{ms(a['loop_p95_ms'])} → {ms(b['loop_p95_ms'])}|{ms(a['p95_ms'])} → {ms(b['p95_ms'])}|"
            f"{a['success_rps']:.2f} → {b['success_rps']:.2f}|{a['probe_failed']}/{a['probe_n']} → {b['probe_failed']}/{b['probe_n']}|"
        )
    lines += [
        "",
        "### 按热点占比比较检索性能",
        "",
        "每档热点占比合并五档并发。每组清空缓存后预热一道题。100% 表示每次都复用这道题，实际流量的重复率仍需另测。",
        "",
        "|热点占比|原 RPS|新 RPS|原检索 P95 ms|新检索 P95 ms|原编码次数|新编码次数|",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b in zip(prev["by_share"], report["by_share"], strict=True):
        lines.append(
            f"|{a['hot_pct']}%|{a['success_rps']:.2f}|{b['success_rps']:.2f}|"
            f"{ms(a['p95_ms'])}|{ms(b['p95_ms'])}|{a['encodes']}|{b['encodes']}|"
        )
    return lines + ["", "[逐组对比及变化百分比](comparison.csv)", ""]


def render_md(report):
    m, idle, total = report["manifest"], report["idle"], report["total"]
    lines = [
        f"# {m['version']} · 教材向量检索性能",
        "",
        f"本机单进程，{m['device']}，Qwen3-Embedding-0.6B，PyTorch {m['torch_threads']} 线程。"
        f"每轮 25 种组合，每组 60 次请求，随机顺序共 {m['rounds']} 轮。"
        "索引含 261 个固定教材片段，仅测向量检索。",
        "",
        f"共发出 **{total['queries']}** 次检索，失败 **{total['failed']}** 次。"
        f"成功请求共观测到 **{total['encodes']}** 次编码和 **{total['chroma_queries']}** 次 Chroma 查询。"
        f"带载期间另发出 {total['probe_n']} 次健康探测，失败 {total['probe_failed']} 次。",
        "",
        *(render_limits(report) if m.get("limits") else []),
        *(render_comparison(report) if "baseline" in report else []),
        "## 并发与响应时间",
        "",
        "合并同一并发下的五种热点占比，延迟单位为毫秒。",
        "",
        "|并发|成功 RPS|检索 P50|检索 P95|健康 P95|事件循环延迟 P95|平均 CPU 核数|峰值 RSS MiB|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"|空闲|—|—|—|{ms(idle['health_p95_ms'])}|{ms(idle['loop_p95_ms'])}|{idle['cpu_pct'] / 100:.2f}|{idle['rss_mib']:.0f}|",
    ]
    for r in report["pooled"]:
        lines.append(
            f"|{r['concurrency']}|{r['success_rps']:.2f}|{ms(r['p50_ms'])}|{ms(r['p95_ms'])}|"
            f"{ms(r['health_p95_ms'])}|{ms(r['loop_p95_ms'])}|{r['cpu_pct'] / 100:.2f}|{r['rss_mib']:.0f}|"
        )
    lines += [
        "",
        "## 检索链路",
        "",
        f"每次实际编码平均 {total['encode_mean_ms']} ms，Chroma 查询平均 {total['chroma_mean_ms']} ms。"
        f"编码在服务端检索函数累计耗时中占 {total['encode_share_pct']}%。"
        "这项占比不包含网络、排队、答案生成或 SSE。",
        "",
        f"本次覆盖 {report['unique']} 个不同题目。同一问题前五个片段的 ID 顺序出现变化的题目数为 {report['unstable']}。"
        "对照程序逐请求比较片段顺序。热点查询会被重复加权，因此不使用本轮命中率评估教材问答质量。",
        "",
        "## 完整矩阵",
        "",
        "|并发|热点占比|成功 RPS|P95 ms|健康 P95 ms|编码次数|检索失败|探测失败|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["grid"]:
        lines.append(
            f"|{r['concurrency']}|{r['hot_pct']}%|{r['success_rps']:.2f}|{ms(r['p95_ms'])}|"
            f"{ms(r['health_p95_ms'])}|{r['encodes']}|{r['failed']}|{r['probe_failed']}|"
        )
    lines += [
        "",
        "## 实验口径",
        "",
        "- 每组先预热一道固定题。热点占比表示正式请求中再次使用这道题的比例，其余请求在组内互不重复。同轮使用相同题池。",
        "- 每秒独立发送 3 次健康探测。空闲对照取负载前后各 15 秒。循环延迟是 20 ms 定时器的额外等待时间，长阻塞会减少有效采样次数。",
        "- 吞吐以成功数除以各组累计墙钟时间。分位数按成功请求原始延迟合并后计算。CPU 按时间加权，单个逻辑核满载对应 100%。",
        "- 单组只有 60 次检索，50 并发时大部分请求集中在首批。数据反映有限批次下的排队与延迟，不能直接推断长期稳定容量。",
        "- 计时从已登录、本地模型已加载的状态开始，不包含启动、预热和建库时间。负载发生器与服务器共享一台机器。",
        "",
        "[按并发汇总](levels.csv) · [分组结果](matrix.csv) · [逐轮结果](runs.csv) · [运行配置](manifest.json)",
    ]
    return "\n".join(lines) + "\n"


def export(base, previous=None):
    evidence = collect(base)
    report = evidence[0]
    if previous:
        before = collect(previous)
        report["changes"] = compare(before, evidence)
        for check in report["recoveries"]:
            q, order, err = before[1][check["group"], "dense-0"]
            check["matches_baseline"] = not (err or check["error"]) and check["order"] == order and check["query"] == q
        report["baseline"] = dict(
            version=before[0]["manifest"]["version"],
            total=before[0]["total"],
            by_share=before[0]["by_share"],
            pooled=before[0]["pooled"],
            idle=before[0]["idle"],
        )
        write_csv(base / "comparison.csv", report["changes"])
    if report["recoveries"]:
        write_csv(base / "recovery.csv", report["recoveries"])
    for key, name in [("pooled", "levels"), ("grid", "matrix"), ("runs", "runs"), ("by_share", "hotspots")]:
        write_csv(base / f"{name}.csv", report[key])
    (base / "overview.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (base / "report.md").write_text(render_md(report), encoding="utf-8")
    template = Path(__file__).with_name("retrieval.html").read_text(encoding="utf-8")
    payload = json.dumps(
        {k: v for k, v in report.items() if k != "manifest"}
        | {k: report["manifest"][k] for k in ("version", "device", "rounds")}
        | {"threads": report["manifest"]["torch_threads"], "limits": report["manifest"].get("limits")},
        ensure_ascii=False,
    )
    (base / "report.html").write_text(template.replace("__RESULT__", payload.replace("<", "\\u003c")), encoding="utf-8")
    print(json.dumps(report["total"], indent=2))
    print("Distinct queries", report["unique"], "with changed order", report["unstable"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    export(args.base, args.baseline)

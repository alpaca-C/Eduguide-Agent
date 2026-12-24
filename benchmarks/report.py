"""Derive reproducible statistics from request-level evidence."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from statistics import mean

from .scenarios import CHATS


def distribution(values):
    values = sorted(values)
    if not values:
        return {}

    def percentile(p):
        index = (len(values) - 1) * p / 100
        i = int(index)
        return round(values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (index - i), 3)

    return {
        "n": len(values),
        "mean": round(mean(values), 3),
        "max": max(values),
        **{f"p{p}": percentile(p) for p in (50, 90, 95, 99)},
    }


def attach_traces(rows, path, live):
    by_id = {r["id"]: r for r in rows}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.endswith("\n"):
                break  # A timed-out handler may still be flushing.
            trace = json.loads(line)
            row = by_id.get(trace["id"])
            if row is not None:
                row.update(spans=trace["spans"], counts=trace["counts"], route=trace.get("route"))
    for row in rows:
        if row["error"]:
            continue
        if "spans" not in row:
            row["error"] = "missing_trace"
        elif row["case"] in CHATS:
            if row["route"] in (None, "", "unknown", "error"):
                row["error"] = "agent_error"
            elif row["counts"].get("llm_errors"):
                row["error"] = "model_error_or_retry"
            elif not live and row["route"] != CHATS[row["case"]][1]:
                row["error"] = "unexpected_route"
            elif not live and row["case"] != "greeting" and not row["counts"].get("rag_chunks"):
                row["error"] = "no_evidence"


def summarize(rows, wall):
    ok = [r for r in rows if not r["error"]]
    errors = Counter(r["error"] for r in rows if r["error"])
    counts = Counter()
    stages = defaultdict(list)
    for row in rows:
        counts.update(row.get("counts", {}))
        for name, times in row.get("spans", {}).items():
            stages[name].extend(times)
    return {
        "offered": len(rows),
        "sent": len(rows) - errors["dropped"],
        "success": len(ok),
        "success_rps": round(len(ok) / wall, 4),
        "error_rate": sum(errors.values()) / len(rows),
        "errors": dict(errors),
        "statuses": dict(Counter(str(r["status"]) for r in rows if "status" in r)),
        "routes": dict(Counter(r["route"] for r in rows if r.get("route"))),
        "totals": dict(counts),
        "stages_ms": {name: distribution(values) for name, values in sorted(stages.items())},
        "lag_ms": distribution(r["lag_ms"] for r in rows),
        **{
            field: distribution(r[field] for r in ok if field in r)
            for field in (
                "latency_ms",
                "scheduled_ms",
                "headers_ms",
                "first_event_ms",
                "first_answer_ms",
                "rounds",
                "tools",
                "hits",
                "chunks",
                "answer_chars",
            )
        },
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def save_step(directory, step, rows, wall, peak, series, cases, options):
    directory.mkdir()
    with (directory / "requests.jsonl").open("w", encoding="utf-8") as f:
        for row in sorted(rows, key=lambda r: int(r["id"][1:])):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_csv(directory / "resources.csv", series)
    result = {
        "step": step,
        "wall_s": round(wall, 4),
        "peak_inflight": peak,
        "resources": {key: distribution(r[key] for r in series) for key in series[0] if key != "offset_ms"},
        "overall": summarize(rows, wall),
        "cases": {
            case: summarize([r for r in rows if r["case"] == case], wall)
            for case in dict.fromkeys(cases)
            if any(r["case"] == case for r in rows)
        },
        "violations": [],
    }
    for case, info in result["cases"].items():
        if info["success"] == 0 or info["error_rate"] > options["max_error_rate"]:
            result["violations"].append(case + "/errors")
        if options["p95_ms"] and info["latency_ms"].get("p95", 0) > options["p95_ms"]:
            result["violations"].append(case + "/p95")
    return result


def flat(report):
    for run in report["runs"]:
        for case, info in run["cases"].items():
            yield {
                "step": run["step"],
                "case": case,
                "offered": info["offered"],
                "success": info["success"],
                "dropped": info["errors"].get("dropped", 0),
                "error_pct": round(100 * info["error_rate"], 4),
                "success_rps": info["success_rps"],
                **{p + "_ms": info["latency_ms"].get(p) for p in ("p50", "p95", "p99")},
                "first_answer_p95_ms": info["first_answer_ms"].get("p95"),
                "first_event_p95_ms": info["first_event_ms"].get("p95"),
                "lag_p95_ms": info["lag_ms"].get("p95"),
                **{
                    k: info["totals"].get(k, 0)
                    for k in ("llm_calls", "llm_errors", "input_tokens", "output_tokens", "rag_chunks")
                },
            }


def comparison(before, after):
    def comparable(report):
        ignored = {"p95_ms", "max_error_rate", "startup_timeout"}
        return {k: v for k, v in report["options"].items() if k not in ignored}

    if comparable(before) != comparable(after):
        raise ValueError("Load or model settings differ from baseline")
    prior = {(r["step"], r["case"]): r for r in flat(before)}
    current = list(flat(after))
    if prior.keys() != {(r["step"], r["case"]) for r in current}:
        raise ValueError("Baseline and current run must contain the same steps and scenarios")
    lines = [
        "## 与基线相比",
        "",
        f"基线版本 `{before['commit']}`，当前版本 `{after['commit']}`。",
        "",
        "|负载|场景|P95 变化|成功吞吐变化|错误率变化（百分点）|",
        "|---|---|---:|---:|---:|",
    ]
    for row in current:
        base = prior[row["step"], row["case"]]

        def delta(key):
            if not base[key] or row[key] is None:
                return "—"
            return f"{row[key] / base[key] - 1:+.1%}"

        lines.append(
            f"|{row['step']}|{row['case']}|{delta('p95_ms')}|{delta('success_rps')}|"
            f"{row['error_pct'] - base['error_pct']:+.2f}|"
        )
    return lines


def save_report(root, report, baseline=None):
    (root / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = list(flat(report))
    write_csv(root / "summary.csv", rows)
    mode = "真实 LLM" if report["options"]["live"] else "模拟 LLM，Token 为固定测试值"
    lines = [
        "# EduGuide 压测报告",
        "",
        f"{mode} · `{report['commit']}` · {report['platform']}",
        "",
        "时间单位为毫秒。分位数只统计成功请求。错误率包含客户端丢弃，吞吐按整档实测耗时计算。",
        "首答指浏览器可收到的首个非空答案片段。样本少于 100 时请谨慎解释 P99。",
        "",
        "|负载|场景|成功 / 计划|丢弃|错误率|成功 RPS|P50|P95|P99|首答 P95|模型调用|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        fields = [
            r["step"],
            r["case"],
            f"{r['success']} / {r['offered']}",
            r["dropped"],
            f"{r['error_pct']:.2f}%",
            r["success_rps"],
            r["p50_ms"],
            r["p95_ms"],
            r["p99_ms"],
            r["first_answer_p95_ms"],
            r["llm_calls"],
        ]
        lines.append("|" + "|".join("—" if x is None else str(x) for x in fields) + "|")
    if baseline:
        lines.extend(["", *comparison(baseline, report)])
    for run in report["runs"]:
        m, res = run["overall"], run["resources"]
        lines.extend(
            [
                "",
                "## " + run["step"],
                "",
                f"成功 {m['success_rps']} 请求/秒，峰值在途 {run['peak_inflight']}，"
                f"客户端调度延迟 P95 为 {m['lag_ms']['p95']} ms。",
                f"服务端峰值 RSS 为 {res['target_rss_mib']['max']} MiB，"
                f"CPU 峰值为 {res['target_cpu_pct']['max']}%（单核为 100%）。",
                f"错误分布 `{m['errors']}`，超限项 `{run['violations']}`。",
                "",
                "阶段按调用统计，包含嵌套和并行操作，不能直接相加。",
                "",
                "|阶段|次数|平均|P95|最大|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, s in m["stages_ms"].items():
            lines.append(f"|{name}|{s['n']}|{s['mean']}|{s['p95']}|{s['max']}|")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

"""Publish aggregate paired latency statistics from one consistent, read-only runtime journal snapshot."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import median
from tempfile import NamedTemporaryFile

from cardest_doctor.framework.pg_audit import digest

ARMS = ("baseline", "candidate")
METRICS = {
    "online_elapsed_ms": "在线端到端",
    "estimator_wall_ms": "在线估计器",
    "feature_ms": "特征构建",
    "model_ms": "模型推理",
    "card_vector_ms": "组装基数向量",
    "wall_ms": "数据库调用往返",
    "planning_ms": "PG 规划",
    "execution_ms": "PG 执行",
}
GROUPS = {
    "overall": ("全部", None, None),
    "golden": ("Golden", "golden", None),
    "blind": ("Blind", "blind", None),
    "changed": ("计划改变", None, True),
    "unchanged": ("计划相同", None, False),
    "golden_changed": ("Golden · 改变", "golden", True),
    "golden_unchanged": ("Golden · 相同", "golden", False),
    "blind_changed": ("Blind · 改变", "blind", True),
    "blind_unchanged": ("Blind · 相同", "blind", False),
}
STATUSES = ("both_ok", "baseline_only_timeout", "candidate_only_timeout", "both_timeout")


def read_journal(folder):
    with (folder / "cohort.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    protocol = json.loads((folder / "protocol.json").read_bytes())
    if digest(records) != protocol["cohort_sha256"]:
        raise ValueError("Cohort digest differs from the timing protocol")
    cohort = {(r["split"], r["id"]): r for r in records}
    if len(cohort) != len(records):
        raise ValueError("Duplicate query in cohort")
    active = Counter()
    completed = defaultdict(dict)
    db = sqlite3.connect((folder / "observations.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("BEGIN")
        settings = {k: json.loads(v) for k, v in db.execute("SELECT k,v FROM settings")}
        if settings.get("protocol") != protocol:
            raise ValueError("SQLite journal and protocol disagree")
        at = datetime.now(timezone.utc).isoformat()
        for state, attempts, observations in db.execute(
            "SELECT p.state, COUNT(DISTINCT p.attempt), COUNT(o.position) FROM pairs p "
            "LEFT JOIN observations o USING(attempt) GROUP BY p.state"
        ):
            active[state] = {"attempts": attempts, "arm_observations": observations}
        # Project only latency and evidence flags so many thousands of node trees
        # never occupy memory. A running or failed retry cannot join a valid pair.
        fields = ["split", "id", "pair", "phase", "arm", "position", "expected_shape_sha256",
                  "status", "timeout_ms", "online_elapsed_endpoint", "count_witness.truth_checked"]
        metric_paths = {k: ("estimator." + k if k in ("feature_ms", "model_ms", "card_vector_ms") else k)
                        for k in METRICS}
        projection = ", ".join("json_extract(o.body, '$." + k + "')" for k in fields + list(metric_paths.values()))
        query = ("SELECT p.split,p.query_id,p.pair,o.position," + projection + " FROM pairs p "
                 "JOIN observations o USING(attempt) WHERE p.state='complete' ORDER BY p.attempt,o.position")
        for split, ident, pair, pos, *values in db.execute(query):
            row = dict(zip(fields + list(metric_paths), values))
            config = cohort[(split, ident)]
            first = config["first_arm"] if pair % 2 == 0 else ARMS[1 - ARMS.index(config["first_arm"])]
            arm = first if pos == 1 else ARMS[1 - ARMS.index(first)]
            if (pos not in (1, 2) or not 0 <= pair <= config["measured_pairs"]
                    or (row["split"], row["id"], row["pair"], row["position"], row["arm"], row["phase"]) !=
                    (split, ident, pair, pos, arm, "measure" if pair else "warmup")
                    or row["expected_shape_sha256"] != config[arm + "_shape"]
                    or row["timeout_ms"] != protocol["timeout_ms"]):
                raise ValueError("Pair binding differs from cohort or observed arm order")
            if row["status"] == "ok":
                keys = ("execution_ms", "planning_ms", "wall_ms")
                if protocol["estimator_mode"] == "online":
                    keys = METRICS
                    if row["online_elapsed_endpoint"] != "db_result":
                        raise ValueError("Inconsistent online timing endpoint")
                if row["count_witness.truth_checked"] != 1 or any(
                    row[k] is None or not math.isfinite(row[k]) or row[k] < 0 for k in keys
                ):
                    raise ValueError("Completed observation lacks its verified count or timing")
            elif row["status"] != "timeout":
                raise ValueError("Unexpected status in a completed pair")
            members = completed[(split, ident)].setdefault(pair, {})
            if arm in members:
                raise ValueError("Duplicate observation for the same completed arm")
            members[arm] = {"status": row["status"], **{k: row[k] for k in METRICS}}
        if any(set(p) != set(ARMS) for row in completed.values() for p in row.values()):
            raise ValueError("Completed pair is missing an arm")
        if sum(len(p) for p in completed.values()) != active.get("complete", {}).get("attempts", 0):
            raise ValueError("Completed pair count differs from journal")
    finally:
        db.close()
    return cohort, completed, protocol, settings.get("server_settings", {}), dict(active), at


def outcome(pair):
    b, c = (pair[a]["status"] == "timeout" for a in ARMS)
    return "both_timeout" if b and c else "baseline_only_timeout" if b else "candidate_only_timeout" if c else "both_ok"


def percentile(values, q):
    vals = sorted(values)
    pos = (len(vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def metric_stats(queries, metric):
    b_times, c_times, deltas, ratios = [], [], [], []
    for pairs in queries:
        measures = [(pair["baseline"][metric], pair["candidate"][metric]) for pair in pairs]
        if any(b is None or c is None for b, c in measures):
            continue
        b_times.append(median(b for b, c in measures))
        c_times.append(median(c for b, c in measures))
        deltas.append(median(c-b for b, c in measures))
        if all(b > 0 for b, c in measures):
            ratios.append(median(c/b for b, c in measures))
    if not b_times:
        return {"queries": 0, "queries_with_defined_ratio": 0}
    return {
        "queries": len(b_times), "queries_with_defined_ratio": len(ratios),
        "baseline_median_ms": median(b_times), "candidate_median_ms": median(c_times),
        "baseline_p95_ms": percentile(b_times, .95), "candidate_p95_ms": percentile(c_times, .95),
        "median_paired_delta_ms": median(deltas), "median_paired_ratio": median(ratios) if ratios else None,
        "min_paired_delta_ms": min(deltas), "max_paired_delta_ms": max(deltas),
        "min_paired_ratio": min(ratios, default=None), "max_paired_ratio": max(ratios, default=None),
        "p95_paired_ratio": percentile(ratios, .95) if ratios else None,
        "sum_baseline_query_medians_ms": sum(b_times), "sum_candidate_query_medians_ms": sum(c_times),
        "ratio_of_sum_query_medians": sum(c_times)/sum(b_times) if sum(b_times) else None,
        "candidate_faster_queries": sum(d < 0 for d in deltas),
        "candidate_slower_queries": sum(d > 0 for d in deltas),
        "tied_queries": sum(d == 0 for d in deltas),
    }


def summarize_group(keys, cohort, complete):
    warmups, measurements = Counter(), Counter()
    complete_queries = censored_queries = touched_queries = partially_finished = 0
    total_pairs = 0
    full_success, warm_success = [], []
    for key in keys:
        observed = complete.get(key, {})
        target = cohort[key]["measured_pairs"]
        total_pairs += target
        if 0 in observed:
            warmups[outcome(observed[0])] += 1
            if outcome(observed[0]) == "both_ok":
                warm_success.append([observed[0]])
        pairs = [value for i, value in observed.items() if i > 0]
        states = [outcome(pair) for pair in pairs]
        measurements.update(states)
        if pairs:
            touched_queries += 1
        if len(pairs) != target:
            partially_finished += int(bool(pairs))
            continue
        complete_queries += 1
        if all(state == "both_ok" for state in states):
            full_success.append(pairs)
        else:
            censored_queries += 1

    def counts(counter, planned):
        done = sum(counter.values())
        return {"planned": planned, "complete": done, "pending": planned-done,
                **{status: counter[status] for status in STATUSES}}

    return {
        "queries": {"planned": len(keys), "with_measured_pair": touched_queries,
                    "fully_measured": complete_queries, "pending": len(keys)-complete_queries,
                    "partially_measured": partially_finished, "no_measured_pair": len(keys)-touched_queries,
                    "fully_measured_with_timeout": censored_queries, "fully_measured_all_ok": len(full_success)},
        "warmup_pairs": counts(warmups, len(keys)), "measured_pairs": counts(measurements, total_pairs),
        "warmup_timings": {k: metric_stats(warm_success, k) for k in ("online_elapsed_ms", "execution_ms")},
        "timings": {k: metric_stats(full_success, k) for k in METRICS},
    }


def report(folder):
    cohort, complete, protocol, settings, attempts, at = read_journal(folder)
    groups = {}
    for name, (_, split, changed) in GROUPS.items():
        keys = [key for key, row in cohort.items() if (split is None or row["split"] == split)
                and (changed is None or row["changed"] == changed)]
        groups[name] = summarize_group(keys, cohort, complete)
    return {
        "schema": 1, "snapshot_utc": at,
        "state": "complete" if not groups["overall"]["measured_pairs"]["pending"] and
                 not groups["overall"]["warmup_pairs"]["pending"] else "partial",
        "protocol": {k: v for k, v in protocol.items() if k != "target"},
        "server_settings": settings, "attempts": attempts, "groups": groups,
        "unit": "ms", "primary_estimand": "median across fully measured uncensored queries of each query's "
        "median candidate / baseline among matched post-warmup pairs; each query has equal weight",
    }


def value(v, digits=2):
    return "—" if v is None else f"{v:,.{digits}f}"


def pct(v):
    return "—" if v is None else f"{100*(v-1):+.2f}%"


def markdown(s):
    g = s["groups"]["overall"]
    q, measured, warm = (g[k] for k in ("queries", "measured_pairs", "warmup_pairs"))
    mode = s["protocol"]["estimator_mode"]
    primary = "online_elapsed_ms" if mode == "online" else "execution_ms"
    lines = [
        "# IMDB 配对运行时间", "",
        f"截至 {s['snapshot_utc']}，共 {q['planned']:,} 条查询。**{q['fully_measured']:,} 条已完成全部正式配对**，"
        f"其中 {q['fully_measured_all_ok']:,} 条在两端的全部正式运行均成功。"
        f"尚有 {q['pending']:,} 条查询未完成全部配对。正式配对已完成 {measured['complete']:,}/{measured['planned']:,}，"
        f"预热配对已完成 {warm['complete']:,}/{warm['planned']:,}。", "",
    ]
    t = g["timings"][primary]
    if t["queries"]:
        lines.extend([
            f"在上述 {t['queries']:,} 条完整可比查询中，候选相对基线的{METRICS[primary]}时间配对变化中位数为 "
            f"**{pct(t['median_paired_ratio'])}**，配对耗时差中位数为 **{t['median_paired_delta_ms']:+,.2f} ms**。"
            f"每条查询各占一份权重。若按每条查询的耗时中位数分别求和，候选总耗时变化为 "
            f"{pct(t['ratio_of_sum_query_medians'])}。", "",
        ])
    if s["state"] == "partial":
        lines.extend(["当前为阶段性结果。实验顺序先覆盖目标查询与计划改变的查询，已完成部分的分布会随进度改变。", ""])
    lines += ["## 覆盖与超时", "",
              f"每条查询先预热一组。正式配对次数由协议指定，目标查询 {s['protocol']['pairs']['target']} 组、"
              f"其他计划改变的查询 {s['protocol']['pairs']['changed']} 组、计划相同的查询 "
              f"{s['protocol']['pairs']['remaining']} 组。每组两端先后执行，组间反转顺序。"
              f"数据库单次执行超时阈值 {s['protocol']['timeout_ms']/1000:g} 秒。", "",
              "| 分组 | 查询数 | 完成全部正式配对的查询 | 待完成查询 | 完整可比查询 | 正式配对 完成/计划 | 两端成功 | 仅基线超时 | 仅候选超时 | 双端超时 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, (label, _, _) in GROUPS.items():
        group = s["groups"][key]
        queries, pairs = group["queries"], group["measured_pairs"]
        lines.append(f"| {label} | {queries['planned']} | {queries['fully_measured']} | {queries['pending']} | "
                     f"{queries['fully_measured_all_ok']} | {pairs['complete']}/{pairs['planned']} | "
                     + " | ".join(str(pairs[k]) for k in STATUSES) + " |")
    warm_timings = g["warmup_timings"][primary]
    lines += ["", f"预热配对单列。两端成功 {warm['both_ok']}、仅基线超时 {warm['baseline_only_timeout']}、"
              f"仅候选超时 {warm['candidate_only_timeout']}、双端超时 {warm['both_timeout']}。"
              f"预热成功配对的{METRICS[primary]}中位数分别为 {value(warm_timings.get('baseline_median_ms'))} / "
              f"{value(warm_timings.get('candidate_median_ms'))} ms（基线 / 候选）。", "",
              "## 正式耗时", "",
              "配对差按“候选减基线”计算，比值按“候选除以基线”计算。先在每条查询内取中位数，再跨查询取中位数。"
              "跨查询的两端中位数之差通常与配对差中位数不同。仅纳入全部正式配对两端均成功的查询。"
              "超时作为删失单列，未补入固定时长。", "",
              "| 分组 | 指标 | 查询数 | 基线中位数（ms） | 候选中位数（ms） | 配对差（ms） | 配对比值变化 | 候选快 / 慢 / 相同（查询数） |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, (label, _, _) in GROUPS.items():
        for metric in dict.fromkeys((primary, "execution_ms")):
            t = s["groups"][key]["timings"][metric]
            lines.append(f"| {label} | {METRICS[metric]} | {t['queries']} | "
                         f"{value(t.get('baseline_median_ms'))} | {value(t.get('candidate_median_ms'))} | "
                         f"{value(t.get('median_paired_delta_ms'))} | {pct(t.get('median_paired_ratio'))} | "
                         + (" / ".join(str(t[k]) for k in ("candidate_faster_queries", "candidate_slower_queries", "tied_queries"))
                            if t["queries"] else "—") + " |")
    lines += ["", "## 单条查询的耗时变化范围", "",
              "每条查询对正式配对的耗时差和比值分别取中位数。下表给出这些查询级结果的最小值和最大值。"
              "负值表示候选更快，正值表示候选更慢。只有每次基线耗时均大于零的查询参与百分比统计。", "",
              "| 分组 | 指标 | 查询数（耗时差 / 百分比） | 最小耗时差（ms） | 最大耗时差（ms） | 最小变化 | 最大变化 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for key in ("overall", "changed", "unchanged"):
        for metric in dict.fromkeys((primary, "execution_ms")):
            t = s["groups"][key]["timings"][metric]
            lines.append(f"| {GROUPS[key][0]} | {METRICS[metric]} | {t['queries']} / {t['queries_with_defined_ratio']} | "
                         f"{value(t.get('min_paired_delta_ms'))} | {value(t.get('max_paired_delta_ms'))} | "
                         f"{pct(t.get('min_paired_ratio'))} | {pct(t.get('max_paired_ratio'))} |")
    lines += ["", "## 时间构成", "",
              "| 全部完整可比查询 | 基线（ms） | 候选（ms） | 配对差（ms） |",
              "|---|---:|---:|---:|"]
    for metric, label in METRICS.items():
        t = g["timings"][metric]
        if t["queries"]:
            lines.append(f"| {label} | {value(t['baseline_median_ms'],3)} | "
                         f"{value(t['candidate_median_ms'],3)} | {value(t['median_paired_delta_ms'],3)} |")
    if mode == "online":
        lines += ["", "在线端到端从开始构建当次特征计到数据库返回结果，包含计算两阶段模型、传送基数、规划与执行。"
                  "预先固定的数据库统计、查询辅助特征中的原生 PG 基数和执行前的计划预检位于计时窗口外。"
                  "数据库调用同时包含 PG 规划和执行。各栏独立取中位数。"]
    lines += ["", "同一查询先后运行可能受到缓存、并行 worker 和系统负载影响。"
              "对计划相同和改变的查询分别报告。附带 JSON 给出各分组内查询耗时中位数的 P95、查询耗时中位数之和、"
              "尝试状态和服务器设置。公开结果仅包含分组统计。", ""]
    return "\n".join(lines)


def atomic_write(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    result = report(args.run_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output_dir/"report.md", markdown(result))
    atomic_write(args.output_dir/"summary.json", json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"state": result["state"], **result["groups"]["overall"]["queries"]}))


if __name__ == "__main__":
    main()

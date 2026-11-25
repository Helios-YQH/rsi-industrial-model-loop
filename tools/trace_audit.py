"""Audit one traced run: how many model calls were truncated, did the plan fall
back, were candidate configurations duplicated or behavioural no-ops; plus the
drift-loop view (stages, worst stage, alarms, recovery actions, rollbacks and
cost totals) read from the ``monitor.stage`` / ``drift.alarm`` / ... spans.

Reads ``<run>/<dataset>/trace.jsonl`` (falling back to a reconstruction from
``protocol.json`` / ``record.json`` for old runs), writes ``health.json`` next to
the run and prints the same report as markdown:

    python -m tools.trace_audit --run results/dev/run
    python -m tools.trace_audit --run results/dev/run --dataset A --strict
    python -m tools.trace_audit --run results/dev/run --require-monitor

``--strict`` exits with status 1 when any call was truncated or any round fell
back to fallback jobs, which is what a CI-style check wants.  ``--require-monitor``
additionally exits with status 1 when the audited run has no ``monitor.stage``
span at all (old traces predating the drift-loop instrumentation), so a new-run
CI check can demand the monitoring data without changing ``--strict``.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from app.trace import read_trace
from tools.show_trace import summarize_drift
from tools.trace_from_protocol import (
    DATASETS,
    attr,
    build_spans,
    discover_datasets,
    resolve_dataset_dir,
    span_parse_status,
    truncation_reasons,
)

FALLBACK_SPANS = ("plan.fallback", "decision.fallback")


# ---------------------------------------------------------------------------
# per-dataset statistics
# ---------------------------------------------------------------------------

def _round_of(span):
    round_index = attr(span, "contest.round")
    return round_index if isinstance(round_index, int) else None


def _span_name(span):
    return span.get("name") or "?"


def load_spans(dataset_dir):
    """``(spans, source)`` for one dataset; reconstructs old runs without trace.jsonl."""
    dataset_dir = Path(dataset_dir)
    trace_path = dataset_dir / "trace.jsonl"
    if trace_path.is_file():
        spans = list(read_trace(trace_path))
        if spans:
            return spans, "trace.jsonl"
    return build_spans(dataset_dir), "backfilled(protocol/record)"


def _fallbacks(dataset, spans, by_round):
    """Fallback rounds (plan unusable, fallback jobs executed) with their reason."""
    fallbacks = []
    for index in sorted(by_round):
        round_spans = by_round[index]
        round_span = next((span for span in round_spans if span.get("name") == "round"), None)
        source = attr(round_span, "contest.plan.source", attr(round_span, "contest.plan_source"))
        event = next((event for span in round_spans for event in span.get("events") or ()
                      if isinstance(event, dict) and event.get("name") == "fallback"), None)
        fallback_span = next((span for span in round_spans if span.get("name") in FALLBACK_SPANS), None)
        if source != "prior" and event is None and fallback_span is None:
            continue
        attributes = (event or {}).get("attributes") if isinstance(event, dict) else None
        attributes = attributes if isinstance(attributes, dict) else {}
        reason = (attributes.get("reason") or attr(fallback_span, "contest.plan.fallback_reason")
                  or attr(round_span, "contest.plan.fallback_reason")
                  or "plan output unusable; executed fallback jobs")
        attempts = attr(round_span, "contest.plan.attempts")
        fallbacks.append({"dataset": dataset, "round": index, "reason": str(reason),
                          "attempts": attempts})
    # A fallback can also be recorded as its own zero-duration span
    # (``plan.fallback`` / ``decision.fallback``) outside the round summary path.
    for span in spans:
        if span.get("name") not in FALLBACK_SPANS:
            continue
        index = _round_of(span)
        if index is None or any(item["round"] == index for item in fallbacks):
            continue
        fallbacks.append({"dataset": dataset, "round": index,
                          "reason": str(attr(span, "contest.plan.fallback_reason")
                                        or attr(span, "contest.decision.reason")
                                        or "fallback span"),
                          "attempts": attr(span, "contest.plan.attempts")})
    return sorted(fallbacks, key=lambda item: item["round"])


def audit_dataset(dataset_dir, spans):
    """Build the health dict of one dataset from its spans."""
    dataset = Path(dataset_dir).name
    by_round = collections.defaultdict(list)
    for span in spans:
        index = _round_of(span)
        if index is not None:
            by_round[index].append(span)

    planner_calls = sum(1 for span in spans if span.get("name") == "agent.plan")
    decision_calls = sum(1 for span in spans if span.get("name") == "agent.decision")

    truncated = []
    invalid = []
    provider_errors = []
    for span in spans:
        reasons = truncation_reasons(span)
        if reasons:
            truncated.append({
                "round": _round_of(span),
                "span": _span_name(span),
                "attempt": attr(span, "contest.plan.attempt", attr(span, "contest.decision.attempt")),
                "reasons": reasons,
                "output_tokens": attr(span, "gen_ai.usage.output_tokens"),
                "max_tokens": attr(span, "gen_ai.request.max_tokens"),
            })
        status = span_parse_status(span)
        if status == "invalid":
            invalid.append({"round": _round_of(span), "span": _span_name(span), "status": status})
        elif status == "provider_error":
            provider_errors.append({"round": _round_of(span), "span": _span_name(span),
                                    "status": status})

    # -- duplicate training configurations (same config hash executed twice) --
    configs = collections.defaultdict(lambda: {"rounds": set(), "jobs": set()})
    for span in spans:
        if span.get("name") != "train.job":
            continue
        config_hash = attr(span, "contest.job.config_hash")
        if not config_hash:
            continue
        configs[config_hash]["rounds"].add(_round_of(span))
        configs[config_hash]["jobs"].add(attr(span, "contest.job.name"))
    duplicate_configs = [{
        "config_hash": config_hash,
        "count": sum(1 for span in spans if span.get("name") == "train.job"
                     and attr(span, "contest.job.config_hash") == config_hash),
        "rounds": sorted(index for index in data["rounds"] if index is not None),
        "jobs": sorted(name for name in data["jobs"] if name),
    } for config_hash, data in configs.items() if len(data["rounds"]) > 1]

    # -- different configs with exactly the same measured metric (no-op fields) --
    config_by_name = {}
    for span in spans:
        if span.get("name") == "train.job":
            config_by_name[(_round_of(span), attr(span, "contest.job.name"))] = \
                attr(span, "contest.job.config_hash")
    measured_groups = collections.defaultdict(lambda: {"hashes": set(), "jobs": set(), "rounds": set()})
    for span in spans:
        if span.get("name") != "host.measure":
            continue
        round_index = _round_of(span)
        name = attr(span, "contest.measure.name")
        measured = attr(span, "contest.measure.measured")
        config_hash = config_by_name.get((round_index, name))
        if measured is None or not config_hash:
            continue
        key = round(float(measured), 12)
        measured_groups[key]["hashes"].add(config_hash)
        measured_groups[key]["jobs"].add(name)
        measured_groups[key]["rounds"].add(round_index)
    same_measured = [{
        "measured": measured,
        "config_hashes": sorted(data["hashes"]),
        "jobs": sorted(name for name in data["jobs"] if name),
        "rounds": sorted(index for index in data["rounds"] if index is not None),
    } for measured, data in measured_groups.items() if len(data["hashes"]) > 1]

    # -- token usage per round (context growth) --
    input_tokens = []
    for index in sorted(by_round):
        total = sum(attr(span, "gen_ai.usage.input_tokens") or 0 for span in by_round[index]
                    if span.get("name") in ("agent.plan", "agent.decision"))
        input_tokens.append({"round": index, "input_tokens": total})
    for position, row in enumerate(input_tokens):
        row["delta"] = (row["input_tokens"] - input_tokens[position - 1]["input_tokens"]
                        if position else None)

    # -- where each round's plan came from --
    sources = collections.Counter()
    for index in sorted(by_round):
        round_span = next((span for span in by_round[index] if span.get("name") == "round"), None)
        source = attr(round_span, "contest.plan.source", attr(round_span, "contest.plan_source"))
        if source is None:
            summary = next((span for span in by_round[index] if span.get("name") == "round.summary"), None)
            source = attr(summary, "contest.plan.source", attr(summary, "contest.plan_source"))
        sources[source or "unknown"] += 1

    total_input = sum(attr(span, "gen_ai.usage.input_tokens") or 0 for span in spans)
    total_output = sum(attr(span, "gen_ai.usage.output_tokens") or 0 for span in spans)
    fallbacks = _fallbacks(dataset, spans, by_round)
    drift = summarize_drift(spans, dataset=dataset)

    return {
        "rounds": sorted(by_round),
        "round_count": len(by_round),
        "planner_calls": planner_calls,
        "decision_calls": decision_calls,
        "truncated_calls": len(truncated),
        "truncated": truncated,
        "invalid_parses": len(invalid),
        "invalid": invalid,
        "provider_errors": len(provider_errors),
        "provider_error_spans": provider_errors,
        "fallback_count": len(fallbacks),
        "fallbacks": fallbacks,
        "duplicate_configs": duplicate_configs,
        "same_measured": same_measured,
        "input_tokens": input_tokens,
        "plan_sources": dict(sources),
        "tokens": {"input": total_input, "output": total_output},
        # -- drift loop (docs/trace-schema.md); empty for traces recorded before it --
        "stage_count": drift["stage_count"],
        "worst_stage": drift["worst_stage"],
        "worst_score": drift["worst_score"],
        "mean_score": drift["mean_score"],
        "std": drift["std"],
        "drift_alarms": drift["alarm_count"],
        "recovery_actions": len(drift["recoveries"]),
        "rollbacks": len(drift["rollbacks"]),
        "deploy_checks": len(drift["deploy_checks"]),
        "cost_totals": drift["cost_totals"],
        "drift": drift,
    }


# ---------------------------------------------------------------------------
# run level
# ---------------------------------------------------------------------------

def audit_run(run_dir, dataset=None, output=None):
    """Audit a run (all datasets or one), write ``health.json`` and return it."""
    run_dir = Path(run_dir)
    if dataset:
        dataset_dirs = [(dataset, resolve_dataset_dir(run_dir, dataset))]
        root_dir = run_dir if (run_dir / dataset).is_dir() else dataset_dirs[0][1]
    else:
        names = discover_datasets(run_dir)
        if names:
            dataset_dirs = [(name, resolve_dataset_dir(run_dir, name)) for name in names]
            root_dir = run_dir
        else:
            dataset_dirs = [(run_dir.name, run_dir)]
            root_dir = run_dir
    datasets = {}
    sources = {}
    for name, directory in dataset_dirs:
        if not directory.is_dir():
            continue
        spans, source = load_spans(directory)
        datasets[name] = audit_dataset(directory, spans)
        sources[name] = source

    totals = {}
    for key in ("round_count", "planner_calls", "decision_calls", "truncated_calls",
                "invalid_parses", "fallback_count", "provider_errors", "stage_count",
                "drift_alarms", "recovery_actions", "rollbacks", "deploy_checks"):
        totals[key] = sum(stats[key] for stats in datasets.values())
    totals["duplicate_configs"] = sum(len(stats["duplicate_configs"]) for stats in datasets.values())
    totals["same_measured"] = sum(len(stats["same_measured"]) for stats in datasets.values())

    strict_failures = []
    for name, stats in datasets.items():
        if stats["truncated_calls"]:
            strict_failures.append(f"{name}: {stats['truncated_calls']} 次调用截断")
        if stats["fallback_count"]:
            strict_failures.append(f"{name}: {stats['fallback_count']} 轮回退到先验 jobs")
    health = {
        "run": str(run_dir),
        "sources": sources,
        "datasets": datasets,
        "totals": totals,
        "monitor_present": any(stats["drift"]["monitor_spans"] for stats in datasets.values()),
        "monitor_datasets": [name for name, stats in datasets.items()
                             if stats["drift"]["monitor_spans"]],
        "strict_ok": not strict_failures,
        "strict_failures": strict_failures,
    }
    target = Path(output) if output is not None else root_dir / "health.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(health, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    health["health_path"] = str(target)
    return health


# ---------------------------------------------------------------------------
# markdown report
# ---------------------------------------------------------------------------

def _round_label(value):
    return f"round-{value:02d}" if isinstance(value, int) else "round-?"


def _show(value):
    """Compact markdown value for the drift-loop report rows."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def format_health(health):
    """Render the health dict as the markdown printed on stdout."""
    run_path = Path(health["run"])
    title = (f"{run_path.parent.name}/{run_path.name}"
             if run_path.name in DATASETS else (run_path.name or health["run"]))
    lines = [f"# Trace 体检 · {title}", ""]
    datasets = health["datasets"]
    lines.append(f"- 数据集：{', '.join(datasets) or '—'}")
    lines.append("- 来源：" + ("；".join(f"{name}: {source}"
                                     for name, source in health["sources"].items()) or "—"))
    lines += ["", "| 数据集 | 轮次 | plan 调用 | decision 调用 | 截断 | 非法解析 | 回退 | 重复配置 | 同 measured 异配置 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, stats in datasets.items():
        lines.append("| " + " | ".join(str(value) for value in (
            name, stats["round_count"], stats["planner_calls"], stats["decision_calls"],
            stats["truncated_calls"], stats["invalid_parses"], stats["fallback_count"],
            len(stats["duplicate_configs"]), len(stats["same_measured"]))) + " |")
    totals = health["totals"]
    lines += ["", f"合计：截断 {totals['truncated_calls']} 次，回退 {totals['fallback_count']} 轮，"
                  f"非法解析 {totals['invalid_parses']} 次，provider 错误 {totals['provider_errors']} 次。"]

    # -- drift loop: stages / worst stage / recovery / cost -----------------
    lines += ["", "## 阶段与最差阶段", ""]
    lines += ["| 数据集 | 阶段数 | mean | worst | worst_stage | std | 方向 |",
              "|---|---|---|---|---|---|---|"]
    for name, stats in datasets.items():
        drift = stats["drift"]
        lines.append("| " + " | ".join([
            name, str(stats["stage_count"]), _show(stats["mean_score"]),
            _show(stats["worst_score"]), _show(stats["worst_stage"]), _show(stats["std"]),
            "越低越好" if drift["direction"] == "lower" else "越高越好",
        ]) + " |")
    stage_rows = [(name, stage) for name, stats in datasets.items()
                  for stage in stats["drift"]["stages"]]
    if stage_rows:
        lines.append("")
        for name, stage in stage_rows:
            rounds = ", ".join(_round_label(index) for index in stage["rounds"]) or "—"
            kind = f"，kind={stage['kind']}" if stage["kind"] is not None else ""
            lines.append(f"- {name} 阶段 `{stage['id']}`: score={_show(stage['score'])}, "
                         f"n={_show(stage['n'])}, 轮次={rounds}{kind}")
    else:
        lines += ["", "- 无"]

    lines += ["", "## 漂移告警与恢复", ""]
    printed_drift = False
    for name, stats in datasets.items():
        drift = stats["drift"]
        if not (drift["alarm_checks"] or drift["recoveries"] or drift["deploy_checks"]
                or drift["rollbacks"] or drift["diagnoses"] or drift["stream"]):
            continue
        printed_drift = True
        counts = collections.Counter(action for item in drift["recoveries"]
                                     for action in item["actions"])
        action_text = "、".join(f"{action}×{count}" for action, count in sorted(counts.items()))
        parts = [f"告警 {drift['alarm_count']}/{drift['alarm_checks']} 次"]
        parts.append(f"recovery {len(drift['recoveries'])} 次"
                     + (f"（{action_text}）" if action_text else ""))
        parts.append(f"rollback {len(drift['rollbacks'])} 次")
        parts.append(f"deploy 检查 {len(drift['deploy_checks'])} 次")
        if drift["stream"]:
            parts.append(f"stage.stream {len(drift['stream'])} 条")
        lines.append(f"- {name}: " + "，".join(parts))
        for alarm in drift["alarms"]:
            threshold = (f" threshold={_show(alarm['threshold'])}"
                         if alarm["threshold"] is not None else "")
            lines.append(f"  - {_round_label(alarm['round'])} `{alarm['signal'] or '?'}` "
                         f"value={_show(alarm['value'])}{threshold} → "
                         f"{'告警' if alarm['alarm'] else '正常'}")
        for item in drift["diagnoses"]:
            lines.append(f"  - {_round_label(item['round'])} 归因 `{item['kind'] or '?'}`: "
                         f"{item['evidence'] or '—'}")
        for item in drift["recoveries"]:
            actions = "、".join(item["actions"]) or "?"
            source = (f"，from={_round_label(item['from_round'])}"
                      if item["from_round"] is not None else "")
            lines.append(f"  - {_round_label(item['round'])} recovery `{actions}`{source}: "
                         f"{item['reason'] or '—'}")
        for item in drift["deploy_checks"]:
            lines.append(f"  - {_round_label(item['round'])} deploy `{item['decision'] or '?'}` "
                         f"candidate={_show(item['candidate'])} "
                         f"parent={_show(item['parent_value'])} → new={_show(item['new_value'])} "
                         f"margin={_show(item['margin'])} passed={_show(item['passed'])}")
        for item in drift["rollbacks"]:
            target = (f"{_round_label(item['from'])} → {_round_label(item['to'])}"
                      if item["from"] is not None or item["to"] is not None else "round-?")
            lines.append(f"  - {_round_label(item['round'])} 回滚 {target}: "
                         f"{item['reason'] or '—'}")
    if not printed_drift:
        lines.append("- 无")

    lines += ["", "## 成本", ""]
    lines += ["| 数据集 | labels | train_rows | tokens_input | tokens_output | "
              "wall_seconds |", "|---|---|---|---|---|---|"]
    for name, stats in datasets.items():
        cost = stats["cost_totals"]
        lines.append("| " + " | ".join([name] + [
            _show(cost.get(field)) for field in (
                "labels", "train_rows", "tokens_input", "tokens_output",
                "wall_seconds")]) + " |")
    if not any(stats["cost_totals"] for stats in datasets.values()):
        lines += ["", "- 无 cost.summary span"]

    lines += ["", "## monitor span", ""]
    if health.get("monitor_datasets"):
        lines.append(f"- 有：{', '.join(health['monitor_datasets'])}"
                     f"（阶段数合计 {totals.get('stage_count', 0)}）")
    else:
        lines.append("- 无 monitor.stage span（旧 trace；--require-monitor 会失败）")

    lines += ["", "## 回退轮", ""]
    fallbacks = [(name, item) for name, stats in datasets.items() for item in stats["fallbacks"]]
    if not fallbacks:
        lines.append("- 无")
    for name, item in fallbacks:
        attempts = f"，attempts={item['attempts']}" if item.get("attempts") is not None else ""
        lines.append(f"- {name} {_round_label(item['round'])}: {item['reason']}{attempts}")

    lines += ["", "## 截断调用", ""]
    truncated = [(name, item) for name, stats in datasets.items() for item in stats["truncated"]]
    if not truncated:
        lines.append("- 无")
    for name, item in truncated[:30]:
        attempt = f" attempt={item['attempt']}" if item.get("attempt") is not None else ""
        lines.append(f"- {name} {_round_label(item['round'])} `{item['span']}`{attempt}: "
                     f"{', '.join(item['reasons'])} "
                     f"(output={item['output_tokens']}, max={item['max_tokens']})")
    if len(truncated) > 30:
        lines.append(f"- …… 共 {len(truncated)} 条，其余省略")

    lines += ["", "## 每轮 input tokens 增长", ""]
    for name, stats in datasets.items():
        parts = []
        for row in stats["input_tokens"]:
            delta = "—" if row["delta"] is None else f"{row['delta']:+d}"
            parts.append(f"r{row['round']}: {row['input_tokens']} ({delta})")
        lines.append(f"- {name}: " + (", ".join(parts) if parts else "—"))

    lines += ["", "## plan source 分布", ""]
    for name, stats in datasets.items():
        sources = ", ".join(f"{key}={value}" for key, value in stats["plan_sources"].items()) or "—"
        lines.append(f"- {name}: {sources}")

    lines += ["", "## 重复训练配置（同 config_hash）", ""]
    duplicates = [(name, item) for name, stats in datasets.items() for item in stats["duplicate_configs"]]
    if not duplicates:
        lines.append("- 无")
    for name, item in duplicates:
        lines.append(f"- {name} `{item['config_hash']}` ×{item['count']} "
                     f"(rounds={item['rounds']}, jobs={item['jobs']})")

    lines += ["", "## 疑似 no-op（不同配置同 measured）", ""]
    noops = [(name, item) for name, stats in datasets.items() for item in stats["same_measured"]]
    if not noops:
        lines.append("- 无")
    for name, item in noops:
        lines.append(f"- {name} measured={item['measured']}: jobs={item['jobs']}, "
                     f"hashes={item['config_hashes']}, rounds={item['rounds']}")

    lines += ["", "## 结论", ""]
    if health["strict_ok"]:
        lines.append("- PASS：没有截断调用，也没有回退轮。")
    else:
        lines.append("- FAIL（--strict 会以状态 1 退出）：")
        lines += [f"- {failure}" for failure in health["strict_failures"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path,
                        help="Run root (contains A/B/C) or one dataset directory")
    parser.add_argument("--dataset", choices=DATASETS, help="Only this dataset")
    parser.add_argument("--strict", action="store_true",
                        help="Exit with status 1 when a call was truncated or a round fell back")
    parser.add_argument("--require-monitor", dest="require_monitor", action="store_true",
                        help="Exit with status 1 when no monitor.stage span is present (old traces)")
    parser.add_argument("--output", type=Path, help="health.json path")
    args = parser.parse_args(argv)
    health = audit_run(args.run, dataset=args.dataset, output=args.output)
    report = format_health(health)
    print(report)
    print(f"wrote {health['health_path']}")
    if args.strict and not health["strict_ok"]:
        raise SystemExit(1)
    if args.require_monitor and not health["monitor_present"]:
        print("--require-monitor: 没有任何 monitor.stage span（旧 trace 未记录漂移闭环）")
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

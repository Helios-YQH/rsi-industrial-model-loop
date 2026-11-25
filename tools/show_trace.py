"""Render one dataset run as a readable span trace (markdown or HTML).

The primary source is the JSONL trace written by ``app/trace.py``
(``<run>/<dataset>/trace.jsonl``).  Runs recorded before tracing existed have no
such file; they fall back to a reconstruction from ``record.json`` +
``protocol.json`` via :mod:`tools.trace_from_protocol`, so
``results/final-qwen27b/run-01`` can be viewed directly too.

    python -m tools.show_trace --run results/final-qwen27b/run-01 --dataset A
    python -m tools.show_trace --run results/dev/run/A --round 3 --html trace.html

Each round shows its span timeline, the full planner/decision prompts and
responses, token usage, the training-candidate and host-measurement tables, the
decision outcome and the flags worth a look (truncated calls, fallback, parse
errors).  The drift-loop spans (``monitor.stage`` / ``drift.alarm`` /
``diagnose.attribution`` / ``recovery.action`` / ``deploy.check`` / ``rollback`` /
``cost.summary`` / ``stage.stream``) are shown in the round timeline and
summarised once per dataset; traces without them render a single "无" instead.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import statistics
from pathlib import Path

from app.trace import read_trace
from tools.trace_from_protocol import (
    attr,
    build_spans,
    discover_datasets,
    resolve_dataset_dir,
    span_parse_status,
    truncation_reasons,
)

FLAG_EVENTS = ("truncated", "fallback", "duplicate_pruned", "noop_detected", "provider_error")
_DURATION_UNKNOWN = "contest.backfilled.duration_known"
_SPAN_PRIORITY = {"run.start": 0, "run": 0, "round": 1, "round.summary": 4}
DRIFT_SPAN_NAMES = ("monitor.stage", "drift.alarm", "diagnose.attribution", "recovery.action",
                    "deploy.check", "rollback", "cost.summary", "stage.stream")
_COST_FIELDS = {
    "labels": ("contest.cost.labels",),
    "train_rows": ("contest.cost.train_rows",),
    "tokens_input": ("contest.cost.tokens_input", "contest.cost.tokens_in"),
    "tokens_output": ("contest.cost.tokens_output", "contest.cost.tokens_out"),
    "wall_seconds": ("contest.cost.wall_seconds",),
}
COST_FIELD_NAMES = tuple(_COST_FIELDS)


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------

def _fmt_duration(span):
    if attr(span, _DURATION_UNKNOWN, True) is False:
        return "—"
    start, end = span.get("start_ms"), span.get("end_ms")
    if not isinstance(start, int) or not isinstance(end, int):
        return "—"
    milliseconds = max(0, end - start)
    if milliseconds < 1000:
        return f"{milliseconds}ms"
    return f"{milliseconds / 1000:.1f}s"


def _fmt_time(span, base):
    start = span.get("start_ms")
    return f"+{int(start) - base}ms" if isinstance(start, int) else "—"


def _fmt_value(value):
    if isinstance(value, float):
        return f"{value:.12g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "—" if value is None else str(value)


def _cell(value):
    """Escape text for a markdown table cell."""
    return str(_fmt_value(value)).replace("|", "\\|").replace("\n", " ")


def _fenced(text):
    """Fenced code block that also survives text containing backticks."""
    text = text if isinstance(text, str) else ("" if text is None else str(text))
    fence = "````" if "```" in text else "```"
    body = text.rstrip("\n")
    return f"{fence}\n{body}\n{fence}" if body else f"{fence}\n{fence}"


# ---------------------------------------------------------------------------
# drift-loop span parsing (docs/trace-schema.md, "漂移流闭环 span")
# ---------------------------------------------------------------------------

def _number(value):
    """``value`` as a finite float (numeric strings accepted), else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _compact_number(value):
    """A parsed number that keeps the integer type (``600`` rather than ``600.0``)."""
    number = _number(value)
    if number is None:
        return None
    return int(number) if number.is_integer() else number


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "y", "on"):
            return True
        if text in ("0", "false", "no", "n", "off"):
            return False
    return None


def _as_text_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed if item is not None]
        return [text] if text else []
    items = value if isinstance(value, (list, tuple)) else [value]
    return [str(item) for item in items if item is not None]


def _short_text(value, limit=120):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def _first_attr(span, *keys, default=None):
    for key in keys:
        value = attr(span, key)
        if value is not None:
            return value
    return default


def _round_of_span(span):
    value = attr(span, "contest.round")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _round_text(value):
    return f"round-{value:02d}" if isinstance(value, int) and not isinstance(value, bool) else "round-?"


def _note_parts(*pairs):
    """``("label", value)`` pairs as timeline note fragments, skipping missing values."""
    return [f"{label}={_fmt_value(value)}" for label, value in pairs if value is not None]


def _score_direction(spans, dataset=None):
    """Whether a higher stage score is better.

    Prefers an explicit ``contest.monitor.direction`` / ``contest.stage.direction``,
    then the metric name, then the dataset (A macro-F1 is higher-better, B/C RMSE
    is lower-better, matching ``app.monitor.stage_metrics(direction=...)``).
    """
    for span in spans:
        for key in ("contest.monitor.direction", "contest.stage.direction", "contest.direction"):
            raw = attr(span, key)
            if raw is None:
                continue
            text = str(raw).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
            if text in ("lower", "lowerisbetter", "min", "minimize", "asc", "-1"):
                return "lower"
            if text in ("higher", "higherisbetter", "max", "maximize", "desc", "1"):
                return "higher"
    metric = ""
    for span in spans:
        for key in ("contest.metric", "contest.measure.metric"):
            value = attr(span, key)
            if isinstance(value, str) and value:
                metric = value.lower()
                break
        if metric:
            break
    if any(token in metric for token in ("rmse", "mae", "mse", "loss", "error", "mape")):
        return "lower"
    if dataset is None:
        for span in spans:
            value = attr(span, "contest.dataset")
            if value is not None:
                dataset = value
                break
    if dataset is not None and str(dataset).strip().upper() in ("B", "C"):
        return "lower"
    return "higher"


def summarize_drift(spans, dataset=None):
    """Parse the drift-loop spans into one dataset-level summary.

    Never raises on old/malformed traces: without any drift-loop span the summary
    keeps empty lists and ``None`` metrics so callers can render "无".
    """
    spans = [span for span in spans if isinstance(span, dict)]
    summary = {
        "has_drift": any(span.get("name") in DRIFT_SPAN_NAMES for span in spans),
        "stages": [],
        "stage_count": 0,
        "mean_score": None,
        "worst_score": None,
        "worst_stage": None,
        "std": None,
        "direction": _score_direction(spans, dataset),
        "alarms": [],
        "alarm_count": 0,
        "alarm_checks": 0,
        "monitor_spans": 0,
        "diagnoses": [],
        "recoveries": [],
        "deploy_checks": [],
        "rollbacks": [],
        "cost_totals": {},
        "stream": [],
        "stream_sources": {},
    }
    stage_index = {}
    aggregates = {}
    for span in spans:
        name = span.get("name")
        if name == "monitor.stage":
            summary["monitor_spans"] += 1
            for key in ("mean", "worst", "std", "worst_stage"):
                value = attr(span, f"contest.monitor.{key}")
                if value is not None:
                    aggregates[key] = value
            stage_id = _first_attr(span, "contest.stage.id", "contest.stage.name", "contest.stage")
            score = _number(_first_attr(span, "contest.stage.score", "contest.stage.metric"))
            if stage_id is None and score is None:
                # A dataset-level aggregate-only monitor.stage span: it feeds
                # mean/worst/std/worst_stage but is not a stage row of its own.
                continue
            stage_id = str(stage_id) if stage_id is not None else f"stage-{len(stage_index) + 1}"
            stage = stage_index.get(stage_id)
            if stage is None:
                stage = {"id": stage_id, "kind": None, "score": None, "n": None, "rounds": []}
                stage_index[stage_id] = stage
                summary["stages"].append(stage)
            kind = attr(span, "contest.stage.kind")
            if kind is not None:
                stage["kind"] = kind
            if score is not None:
                stage["score"] = score
            count = _compact_number(attr(span, "contest.stage.n"))
            if count is not None:
                stage["n"] = count
            round_index = _round_of_span(span)
            if round_index is not None and round_index not in stage["rounds"]:
                stage["rounds"].append(round_index)
        elif name == "drift.alarm":
            summary["alarm_checks"] += 1
            summary["alarms"].append({
                "round": _round_of_span(span),
                "signal": attr(span, "contest.drift.signal"),
                "value": _number(attr(span, "contest.drift.value")),
                "threshold": _number(attr(span, "contest.drift.threshold")),
                "alarm": _as_bool(attr(span, "contest.drift.alarm")),
            })
        elif name == "diagnose.attribution":
            summary["diagnoses"].append({
                "round": _round_of_span(span),
                "kind": attr(span, "contest.diagnose.kind"),
                "evidence": _short_text(attr(span, "contest.diagnose.evidence"), 200),
            })
        elif name == "recovery.action":
            summary["recoveries"].append({
                "round": _round_of_span(span),
                "actions": _as_text_list(attr(span, "contest.recovery.action")),
                "reason": _short_text(attr(span, "contest.recovery.reason"), 200),
                "from_round": _compact_number(attr(span, "contest.recovery.from_round")),
            })
        elif name == "deploy.check":
            summary["deploy_checks"].append({
                "round": _round_of_span(span),
                "candidate": attr(span, "contest.deploy.candidate"),
                "parent_value": _number(attr(span, "contest.deploy.parent_value")),
                "new_value": _number(_first_attr(span, "contest.deploy.new_value",
                                                "contest.deploy.candidate_value")),
                "margin": _number(attr(span, "contest.deploy.margin")),
                "passed": _as_bool(attr(span, "contest.deploy.passed")),
                "decision": attr(span, "contest.deploy.decision"),
            })
        elif name == "rollback":
            summary["rollbacks"].append({
                "round": _round_of_span(span),
                "from": _compact_number(attr(span, "contest.rollback.from")),
                "to": _compact_number(attr(span, "contest.rollback.to")),
                "reason": _short_text(attr(span, "contest.rollback.reason"), 200),
            })
        elif name == "cost.summary":
            totals = summary["cost_totals"]
            for field, keys in _COST_FIELDS.items():
                value = _number(_first_attr(span, *keys))
                if value is not None:
                    totals[field] = totals.get(field, 0) + value
        elif name == "stage.stream":
            source = attr(span, "contest.stream.source")
            summary["stream"].append({
                "round": _round_of_span(span),
                "stage": attr(span, "contest.stream.stage"),
                "rows": _compact_number(attr(span, "contest.stream.rows")),
                "source": source,
            })
            if source is not None:
                key = str(source)
                summary["stream_sources"][key] = summary["stream_sources"].get(key, 0) + 1

    summary["stage_count"] = len(summary["stages"])
    summary["cost_totals"] = {field: _compact_number(total)
                              for field, total in summary["cost_totals"].items()}
    stages = summary["stages"]
    scores = [stage["score"] for stage in stages if stage["score"] is not None]
    direction = summary["direction"]
    mean = _number(aggregates.get("mean"))
    summary["mean_score"] = mean if mean is not None else (
        sum(scores) / len(scores) if scores else None)
    worst = _number(aggregates.get("worst"))
    if worst is None and scores:
        worst = max(scores) if direction == "lower" else min(scores)
    summary["worst_score"] = worst
    worst_stage = aggregates.get("worst_stage")
    if worst_stage is not None:
        summary["worst_stage"] = str(worst_stage)
    elif worst is not None:
        summary["worst_stage"] = next(
            (stage["id"] for stage in stages if stage["score"] == worst), None)
    std = _number(aggregates.get("std"))
    summary["std"] = std if std is not None else (
        statistics.pstdev(scores) if scores else None)
    summary["alarm_count"] = sum(1 for alarm in summary["alarms"] if alarm["alarm"] is True)
    return summary


def _usage_line(span):
    inputs = attr(span, "gen_ai.usage.input_tokens")
    outputs = attr(span, "gen_ai.usage.output_tokens")
    limit = attr(span, "gen_ai.request.max_tokens")
    parts = [f"input={_fmt_value(inputs)}", f"output={_fmt_value(outputs)}"]
    if limit is not None:
        parts.append(f"max_tokens={_fmt_value(limit)}")
    finish = attr(span, "gen_ai.response.finish_reasons")
    if finish:
        parts.append("finish=" + _fmt_value(finish))
    return " ".join(parts)


def _note(span):
    """One-line summary of a span for the timeline table."""
    name = span.get("name")
    notes = []
    if name in ("agent.plan", "agent.decision"):
        attempt = attr(span, "contest.plan.attempt", attr(span, "contest.decision.attempt"))
        if attempt is not None:
            notes.append(f"attempt={attempt}")
        status = span_parse_status(span)
        if status is not None:
            notes.append(f"parse={status}")
        notes.append(_usage_line(span))
    elif name == "train.job":
        notes.append(f"job={_fmt_value(attr(span, 'contest.job.name'))}")
        notes.append(f"trained={_fmt_value(attr(span, 'contest.job.trained_epochs'))}")
        notes.append(f"kept={_fmt_value(attr(span, 'contest.job.kept_epoch'))}")
        config_hash = attr(span, "contest.job.config_hash")
        if config_hash:
            notes.append(f"hash={config_hash}")
    elif name == "host.measure":
        notes.append(f"name={_fmt_value(attr(span, 'contest.measure.name'))}")
        notes.append(f"local={_fmt_value(attr(span, 'contest.measure.local'))}")
        notes.append(f"measured={_fmt_value(attr(span, 'contest.measure.measured'))}")
    elif name == "round":
        notes.append(f"plan={_fmt_value(attr(span, 'contest.plan.source', attr(span, 'contest.plan_source')))}")
        notes.append(f"parent={_fmt_value(attr(span, 'contest.parent_metric'))}")
    elif name == "round.summary":
        notes.append(f"selected={_fmt_value(attr(span, 'contest.selected'))}")
        notes.append(f"kept_parent={_fmt_value(attr(span, 'contest.kept_parent'))}")
    elif name in ("run.start", "run"):
        notes.append(f"model={_fmt_value(attr(span, 'contest.model'))}")
        notes.append(f"rounds={_fmt_value(attr(span, 'contest.rounds'))}")
    elif name == "monitor.stage":
        notes += _note_parts(
            ("stage", _first_attr(span, "contest.stage.id", "contest.stage.name")),
            ("kind", attr(span, "contest.stage.kind")),
            ("score", _number(_first_attr(span, "contest.stage.score", "contest.stage.metric"))),
            ("n", _compact_number(attr(span, "contest.stage.n"))),
        )
        aggregates = [f"{label}={_fmt_value(attr(span, key))}" for label, key in (
            ("mean", "contest.monitor.mean"), ("worst", "contest.monitor.worst"),
            ("std", "contest.monitor.std"), ("worst_stage", "contest.monitor.worst_stage"))
            if attr(span, key) is not None]
        if aggregates:
            notes.append("summary: " + " · ".join(aggregates))
    elif name == "drift.alarm":
        notes += _note_parts(
            ("signal", attr(span, "contest.drift.signal")),
            ("value", _number(attr(span, "contest.drift.value"))),
            ("threshold", _number(attr(span, "contest.drift.threshold"))),
            ("alarm", _as_bool(attr(span, "contest.drift.alarm"))),
        )
    elif name == "diagnose.attribution":
        notes += _note_parts(
            ("kind", attr(span, "contest.diagnose.kind")),
            ("evidence", _short_text(attr(span, "contest.diagnose.evidence"), 80) or None),
        )
    elif name == "recovery.action":
        notes += _note_parts(
            ("action", "/".join(_as_text_list(attr(span, "contest.recovery.action"))) or None),
            ("from_round", _compact_number(attr(span, "contest.recovery.from_round"))),
            ("reason", _short_text(attr(span, "contest.recovery.reason"), 80) or None),
        )
    elif name == "deploy.check":
        notes += _note_parts(
            ("decision", attr(span, "contest.deploy.decision")),
            ("candidate", attr(span, "contest.deploy.candidate")),
            ("parent", _number(attr(span, "contest.deploy.parent_value"))),
            ("new", _number(_first_attr(span, "contest.deploy.new_value",
                                        "contest.deploy.candidate_value"))),
            ("margin", _number(attr(span, "contest.deploy.margin"))),
            ("passed", _as_bool(attr(span, "contest.deploy.passed"))),
        )
    elif name == "rollback":
        notes += _note_parts(
            ("from", _compact_number(attr(span, "contest.rollback.from"))),
            ("to", _compact_number(attr(span, "contest.rollback.to"))),
            ("reason", _short_text(attr(span, "contest.rollback.reason"), 80) or None),
        )
    elif name == "cost.summary":
        notes += _note_parts(
            ("labels", _compact_number(_first_attr(span, *_COST_FIELDS["labels"]))),
            ("train_rows", _compact_number(_first_attr(span, *_COST_FIELDS["train_rows"]))),
            ("tokens_input", _compact_number(_first_attr(span, *_COST_FIELDS["tokens_input"]))),
            ("tokens_output", _compact_number(_first_attr(span, *_COST_FIELDS["tokens_output"]))),
            ("wall_seconds", _number(_first_attr(span, *_COST_FIELDS["wall_seconds"]))),
        )
    elif name == "stage.stream":
        notes += _note_parts(
            ("stage", attr(span, "contest.stream.stage")),
            ("rows", _compact_number(attr(span, "contest.stream.rows"))),
            ("source", attr(span, "contest.stream.source")),
        )
        source = attr(span, "contest.stream.source")
        if source is not None and str(source) != "public":
            notes.append("⚠ 非 public source")
    for event in span.get("events") or ():
        if isinstance(event, dict) and event.get("name"):
            notes.append(f"event={event['name']}")
    return " · ".join(part for part in notes if part)


# ---------------------------------------------------------------------------
# span grouping
# ---------------------------------------------------------------------------

def _group_rounds(spans):
    """``(run-level spans, {round: [spans in display order]})``."""
    order = {span.get("span_id"): index for index, span in enumerate(spans)}
    rounds, run_spans = {}, []
    for span in spans:
        round_index = attr(span, "contest.round")
        if isinstance(round_index, int):
            rounds.setdefault(round_index, []).append(span)
        else:
            run_spans.append(span)
    for round_spans in rounds.values():
        round_spans.sort(key=lambda span: (span.get("start_ms") or 0,
                                           _SPAN_PRIORITY.get(span.get("name"), 2),
                                           order.get(span.get("span_id"), 0)))
    return run_spans, dict(sorted(rounds.items()))


def _join(spans, name):
    return [span for span in spans if span.get("name") == name]


def _measured_by_name(round_spans):
    measured = {}
    for span in _join(round_spans, "host.measure"):
        measured[attr(span, "contest.measure.name")] = span
    return measured


# ---------------------------------------------------------------------------
# round rendering
# ---------------------------------------------------------------------------

def _render_call(span, lines):
    name = span.get("name")
    attempt = attr(span, "contest.plan.attempt", attr(span, "contest.decision.attempt"))
    status = span_parse_status(span)
    title = f"{name}" + (f" · attempt {attempt}" if attempt is not None else "")
    if status is not None:
        title += f" · parse_status={status}"
    lines += [f"#### {title}", "", f"- usage: {_usage_line(span)}"]
    response_id = attr(span, "gen_ai.response.id")
    if response_id:
        lines.append(f"- response id: `{response_id}`")
    if name == "agent.plan":
        lines.append(f"- jobs: requested={_fmt_value(attr(span, 'contest.plan.jobs_requested'))} "
                     f"valid={_fmt_value(attr(span, 'contest.plan.jobs_valid'))}")
    if name == "agent.decision":
        lines += [
            f"- allowed: {_fmt_value(attr(span, 'contest.decision.allowed'))}",
            f"- selected: {_fmt_value(attr(span, 'contest.decision.selected'))}",
            f"- kept_parent: {_fmt_value(attr(span, 'contest.decision.kept_parent'))}",
            f"- next_plan: {_fmt_value(attr(span, 'contest.decision.next_plan'))}",
        ]
        reason = attr(span, "contest.decision.reason")
        if reason:
            lines.append(f"- reason: {reason}")
    for event in span.get("events") or ():
        if isinstance(event, dict) and event.get("name"):
            lines.append(f"- event `{event['name']}`: {_fmt_value(event.get('attributes'))}")
    lines.append(f"- 耗时: {_fmt_duration(span)}")
    lines.append("")
    for label, key in (("system prompt", "contest.prompt.system"),
                       ("user prompt", "contest.prompt.user"),
                       ("response", "contest.response.text")):
        value = attr(span, key)
        if isinstance(value, str) and value.strip():
            lines += [f"**{label}**", "", _fenced(value), ""]


def _render_training(round_spans, lines):
    jobs = _join(round_spans, "train.job")
    measured = _measured_by_name(round_spans)
    if not jobs:
        return
    lines += ["### 训练候选", "", "| job | 配置 | trained / kept epochs | local | measured | 秒 |",
              "|---|---|---|---|---|---|"]
    for span in jobs:
        name = attr(span, "contest.job.name")
        config = attr(span, "contest.job.config")
        config_text = json.dumps(config, ensure_ascii=False) if isinstance(config, dict) else ""
        if not config_text:
            config_text = attr(span, "contest.job.config_hash") or ""
        measured_span = measured.get(name)
        measured_value = (attr(measured_span, "contest.measure.measured") if measured_span
                          else attr(span, "contest.job.measured"))
        lines.append("| " + " | ".join([
            _cell(name),
            _cell(config_text),
            f"{_fmt_value(attr(span, 'contest.job.trained_epochs'))} / "
            f"{_fmt_value(attr(span, 'contest.job.kept_epoch'))}",
            _fmt_value(attr(span, "contest.job.local")),
            _fmt_value(measured_value),
            _fmt_value(attr(span, "contest.job.seconds")),
        ]) + " |")
    lines.append("")


def _render_measures(round_spans, lines):
    measures = _join(round_spans, "host.measure")
    if not measures:
        return
    lines += ["### 宿主独立测量", "", "| artifact | name | local | measured | metric |",
              "|---|---|---|---|---|"]
    for span in measures:
        lines.append("| " + " | ".join([
            _cell(attr(span, "contest.measure.artifact_id")),
            _cell(attr(span, "contest.measure.name")),
            _fmt_value(attr(span, "contest.measure.local")),
            _fmt_value(attr(span, "contest.measure.measured")),
            _fmt_value(attr(span, "contest.measure.metric")),
        ]) + " |")
    lines.append("")


def _render_summary(round_spans, lines):
    summaries = _join(round_spans, "round.summary")
    if not summaries:
        return
    lines += ["### 轮末汇总", ""]
    for span in summaries:
        lines += [
            f"- selected: {_fmt_value(attr(span, 'contest.selected'))}",
            f"- kept_parent: {_fmt_value(attr(span, 'contest.kept_parent'))}",
            f"- parent_before: {_fmt_value(attr(span, 'contest.parent_before'))}",
            f"- plan.source: {_fmt_value(attr(span, 'contest.plan.source', attr(span, 'contest.plan_source')))}",
            f"- tokens: input={_fmt_value(attr(span, 'contest.tokens.input'))} "
            f"output={_fmt_value(attr(span, 'contest.tokens.output'))}",
            f"- seconds: {_fmt_value(attr(span, 'contest.seconds'))}",
        ]
        attempts = attr(span, "contest.decision.attempts")
        if attempts:
            lines.append(f"- decision.attempts: {_fmt_value(attempts)}")
    lines.append("")


def _render_flags(round_spans, lines):
    flags, seen = [], set()

    def add(text):
        if text not in seen:
            seen.add(text)
            flags.append(text)

    for span in round_spans:
        name = span.get("name")
        for reason in truncation_reasons(span):
            add(f"截断 `{name}`: {reason} (output={_fmt_value(attr(span, 'gen_ai.usage.output_tokens'))}, "
                f"max_tokens={_fmt_value(attr(span, 'gen_ai.request.max_tokens'))})")
        status = span_parse_status(span)
        if status is not None and status != "ok":
            add(f"解析状态 `{name}`: {status}")
        for event in span.get("events") or ():
            if not isinstance(event, dict) or event.get("name") not in FLAG_EVENTS:
                continue
            event_attributes = event.get("attributes") or {}
            reason = event_attributes.get("reason") if isinstance(event_attributes, dict) else None
            if event["name"] == "fallback":
                add("回退：plan 回退到 fallback jobs" + (f"（{reason}）" if reason else ""))
            elif event["name"] == "truncated":
                add(f"截断事件 `{name}`" + (f"（{reason}）" if reason else ""))
            else:
                add(f"事件 `{event['name']}`: {_fmt_value(event_attributes)}")
    for span in _join(round_spans, "round"):
        source = attr(span, "contest.plan.source", attr(span, "contest.plan_source"))
        if source == "prior" and not any("回退" in flag for flag in flags):
            add("回退：plan source=prior（历史 trace 的固定计划回退）")
    lines += ["### 标记", ""]
    lines += [f"- {flag}" for flag in flags] if flags else ["- 无"]
    lines.append("")


def _render_drift_summary(spans, lines, dataset=None):
    """Dataset-level 漂移闭环 summary: stages, alarms, recovery, cost, stream."""
    drift = summarize_drift(spans, dataset=dataset)
    lines += ["## 漂移闭环汇总", ""]
    if not drift["has_drift"]:
        lines += ["- 无（该 trace 没有 monitor.stage / drift.alarm / recovery.action / "
                  "deploy.check / cost.summary span）", ""]
        return

    lines += ["### 阶段指标", ""]
    if drift["stages"]:
        lines += ["| stage | kind | score | n | 轮次 |", "|---|---|---|---|---|"]
        for stage in drift["stages"]:
            rounds = ", ".join(_round_text(index) for index in stage["rounds"]) or "—"
            lines.append("| " + " | ".join([
                _cell(stage["id"]), _cell(stage["kind"]), _fmt_value(stage["score"]),
                _fmt_value(stage["n"]), _cell(rounds),
            ]) + " |")
        lines.append("")
        summary = [f"阶段数={drift['stage_count']}"]
        if drift["mean_score"] is not None:
            summary.append(f"mean={_fmt_value(drift['mean_score'])}")
        if drift["worst_score"] is not None:
            summary.append(f"worst={_fmt_value(drift['worst_score'])}")
        if drift["worst_stage"] is not None:
            summary.append(f"worst_stage={drift['worst_stage']}")
        if drift["std"] is not None:
            summary.append(f"std={_fmt_value(drift['std'])}")
        summary.append("方向=" + ("越低越好" if drift["direction"] == "lower" else "越高越好"))
        lines += ["- " + " · ".join(summary), ""]
    else:
        lines += ["- 无", ""]

    lines += ["### 漂移告警", ""]
    if drift["alarm_checks"]:
        lines.append(f"- 检查 {drift['alarm_checks']} 次 · 告警 {drift['alarm_count']} 次")
        for alarm in drift["alarms"]:
            threshold = (f" · 阈值={_fmt_value(alarm['threshold'])}"
                         if alarm["threshold"] is not None else "")
            lines.append(f"- {_round_text(alarm['round'])} `{alarm['signal'] or '?'}` "
                         f"value={_fmt_value(alarm['value'])}{threshold} → "
                         f"{'告警' if alarm['alarm'] else '正常'}")
    else:
        lines.append("- 无")
    lines.append("")

    lines += ["### 漂移归因", ""]
    if drift["diagnoses"]:
        for item in drift["diagnoses"]:
            lines.append(f"- {_round_text(item['round'])} `{item['kind'] or '?'}`: "
                         f"{item['evidence'] or '—'}")
    else:
        lines.append("- 无")
    lines.append("")

    lines += ["### 恢复动作", ""]
    if drift["recoveries"]:
        for item in drift["recoveries"]:
            actions = "/".join(item["actions"]) or "?"
            source = (f"（from_round={item['from_round']}）"
                      if item["from_round"] is not None else "")
            reason = f"：{item['reason']}" if item["reason"] else ""
            lines.append(f"- {_round_text(item['round'])} `{actions}`{source}{reason}")
    else:
        lines.append("- 无")
    lines.append("")

    lines += ["### 上线判定与回滚", ""]
    if drift["deploy_checks"] or drift["rollbacks"]:
        lines.append(f"- deploy 检查 {len(drift['deploy_checks'])} 次 · "
                     f"回滚 {len(drift['rollbacks'])} 次")
        for item in drift["deploy_checks"]:
            lines.append(f"- {_round_text(item['round'])} `{item['decision'] or '?'}` "
                         f"candidate={_fmt_value(item['candidate'])} "
                         f"parent={_fmt_value(item['parent_value'])} → "
                         f"new={_fmt_value(item['new_value'])} "
                         f"margin={_fmt_value(item['margin'])} "
                         f"passed={_fmt_value(item['passed'])}")
        for item in drift["rollbacks"]:
            lines.append(f"- {_round_text(item['round'])} 回滚 "
                         f"{_round_text(item['from'])} → {_round_text(item['to'])}"
                         + (f"：{item['reason']}" if item["reason"] else ""))
    else:
        lines.append("- 无（deploy.check / rollback 均无）")
    lines.append("")

    lines += ["### 成本合计", ""]
    if drift["cost_totals"]:
        lines += ["| " + " | ".join(COST_FIELD_NAMES) + " |",
                  "|" + "---|" * len(COST_FIELD_NAMES)]
        lines.append("| " + " | ".join(
            _fmt_value(drift["cost_totals"].get(field)) for field in COST_FIELD_NAMES) + " |")
        lines.append("")
    else:
        lines += ["- 无", ""]

    lines += ["### 阶段流（stage.stream）", ""]
    if drift["stream"]:
        for item in drift["stream"]:
            warning = (" ⚠ 非 public source"
                       if item["source"] is not None and str(item["source"]) != "public" else "")
            lines.append(f"- {_round_text(item['round'])} stage={_fmt_value(item['stage'])} "
                         f"rows={_fmt_value(item['rows'])} source={_fmt_value(item['source'])}{warning}")
    else:
        lines.append("- 无")
    lines.append("")


def _render_round(round_index, round_spans, base, lines):
    round_span = next(iter(_join(round_spans, "round")), None)
    plan_source = attr(round_span, "contest.plan.source", attr(round_span, "contest.plan_source")) \
        if round_span else None
    parent_metric = attr(round_span, "contest.parent_metric") if round_span else None
    lines += [f"## Round {round_index}", ""]
    header = []
    if parent_metric is not None:
        header.append(f"parent_metric={_fmt_value(parent_metric)}")
    if plan_source is not None:
        header.append(f"plan.source={plan_source}")
    if round_span is not None:
        header.append(f"耗时={_fmt_duration(round_span)}")
    if header:
        lines += ["- " + " · ".join(header), ""]

    lines += ["### 时间线", "", "| 起始 | 耗时 | span | status | 说明 |", "|---|---|---|---|---|"]
    for span in round_spans:
        status = (span.get("status") or {}).get("code") if isinstance(span.get("status"), dict) else None
        message = (span.get("status") or {}).get("message") if isinstance(span.get("status"), dict) else None
        status_text = f"{status}" + (f": {message}" if message else "") if status else "—"
        lines.append("| " + " | ".join([
            _fmt_time(span, base), _fmt_duration(span), _cell(span.get("name") or "?"),
            _cell(status_text), _cell(_note(span)),
        ]) + " |")
    lines.append("")

    calls = [span for span in round_spans if span.get("name") in ("agent.plan", "agent.decision")]
    if calls:
        lines += ["### 模型调用", ""]
        for span in calls:
            _render_call(span, lines)
    _render_training(round_spans, lines)
    _render_measures(round_spans, lines)
    decisions = _join(round_spans, "agent.decision")
    if decisions:
        lines += ["### 决策摘要", ""]
        for span in decisions:
            attempt = attr(span, "contest.decision.attempt")
            status = span_parse_status(span)
            lines.append(f"- attempt {_fmt_value(attempt)} · parse={_fmt_value(status)} · "
                         f"selected={_fmt_value(attr(span, 'contest.decision.selected'))} · "
                         f"kept_parent={_fmt_value(attr(span, 'contest.decision.kept_parent'))} · "
                         f"next_plan={_fmt_value(attr(span, 'contest.decision.next_plan'))}")
        lines.append("")
    _render_summary(round_spans, lines)
    _render_flags(round_spans, lines)


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------

def load_spans(run_dir, dataset=None):
    """``(dataset dir, spans, source label)``; reconstructs old runs when needed."""
    dataset_dir = resolve_dataset_dir(Path(run_dir), dataset)
    trace_path = dataset_dir / "trace.jsonl"
    if trace_path.is_file():
        spans = list(read_trace(trace_path))
        if spans:
            return dataset_dir, spans, "trace.jsonl"
    spans = build_spans(dataset_dir) if dataset_dir.is_dir() else []
    return dataset_dir, spans, "回填（record.json + protocol.json，原 run 无 trace.jsonl）"


def render_run(run_dir, dataset=None, round_index=None):
    """Render one dataset of a run as markdown (never raises on missing files)."""
    dataset_dir, spans, source = load_spans(run_dir, dataset)
    dataset = dataset if dataset else dataset_dir.name
    run_name = dataset_dir.parent.name or Path(run_dir).name
    trace_ids = {span.get("trace_id") for span in spans if span.get("trace_id")}
    # The trace id is "<run>-<dataset>"; prefer it so a relocated trace keeps its run name.
    for trace_id in sorted(trace_ids):
        if isinstance(trace_id, str) and trace_id.endswith(f"-{dataset}"):
            run_name = trace_id[:-(len(dataset) + 1)]
            break
    lines = [f"# Trace · {run_name} · {dataset}", "", f"- 来源：{source}"]
    if spans:
        lines.append(f"- trace_id: {', '.join(sorted(trace_ids)) or '—'}")
        backed_up = any(attr(span, "contest.backfilled") for span in spans)
        if backed_up:
            lines.append("- 回填标记：`contest.backfilled=true`（时间线由 protocol/record 重建，"
                         "模型调用耗时不可还原）")
    if not spans:
        lines += ["", "_该 run 没有 trace.jsonl，也没有可回填的 protocol.json / record.json。_", ""]
        return "\n".join(lines) + "\n"

    run_spans, rounds = _group_rounds(spans)
    base = min((span.get("start_ms") for span in spans if isinstance(span.get("start_ms"), int)),
               default=0)
    run_span = next(iter(_join(run_spans, "run.start")), None) or next(iter(_join(run_spans, "run")), None)
    model = attr(run_span, "contest.model") if run_span else None
    plan_limit = attr(run_span, "contest.max_output_tokens") if run_span else None
    lines.append(f"- spans: {len(spans)} · 轮次: {len(rounds)}"
                 + (f" · 模型: {model}" if model else "")
                 + (f" · max_output_tokens: {plan_limit}" if plan_limit is not None else ""))
    lines.append("")

    _render_drift_summary(spans, lines, dataset=dataset)

    selected_rounds = [round_index] if isinstance(round_index, int) else list(rounds)
    if isinstance(round_index, int) and round_index not in rounds:
        lines += [f"_第 {round_index} 轮不在该 trace 中（现有轮次：{', '.join(map(str, rounds))}）。_", ""]
        return "\n".join(lines) + "\n"
    for index in selected_rounds:
        _render_round(index, rounds[index], base, lines)
    return "\n".join(lines).rstrip() + "\n"


def to_html(markdown_text):
    """Convert the small markdown subset emitted above into one standalone HTML page."""
    blocks, code, code_language, inside = [], [], "", False
    fence_length = 0
    table_rows = []

    def flush_table():
        nonlocal table_rows
        if not table_rows:
            return
        header, rows = table_rows[0], table_rows[1:]
        parts = ["<table><thead><tr>"]
        parts += [f"<th>{html.escape(cell)}</th>" for cell in header]
        parts.append("</tr></thead><tbody>")
        for row in rows:
            parts.append("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>")
        parts.append("</tbody></table>")
        blocks.append("".join(parts))
        table_rows = []

    for line in markdown_text.splitlines():
        stripped = line.strip()
        ticks = len(stripped) - len(stripped.lstrip("`")) if stripped.startswith("`") else 0
        if inside:
            if ticks >= fence_length and not stripped.strip("`"):
                language = f' class="language-{html.escape(code_language)}"' if code_language else ""
                blocks.append(f"<pre><code{language}>{html.escape(chr(10).join(code))}</code></pre>")
                code, code_language, inside, fence_length = [], "", False, 0
            else:
                code.append(line)
            continue
        if ticks >= 3:
            flush_table()
            fence_length = ticks
            code_language = stripped[ticks:].strip()
            inside = True
            continue
        if line.startswith("|"):
            cells = [cell.replace("\\|", "|") for cell in line.strip().strip("|").split("|")]
            if all(set(cell) <= set("-: ") for cell in cells):
                continue
            table_rows.append(cells)
            continue
        flush_table()
        if line.startswith("#### "):
            blocks.append("<h4>" + html.escape(line[5:]) + "</h4>")
        elif line.startswith("### "):
            blocks.append("<h3>" + html.escape(line[4:]) + "</h3>")
        elif line.startswith("## "):
            blocks.append("<h2>" + html.escape(line[3:]) + "</h2>")
        elif line.startswith("# "):
            blocks.append("<h1>" + html.escape(line[2:]) + "</h1>")
        elif line.startswith("- "):
            blocks.append("<div class=item>" + html.escape(line[2:]) + "</div>")
        elif line.startswith("**") and line.endswith("**") and len(line) > 4:
            blocks.append("<h5>" + html.escape(line[2:-2]) + "</h5>")
        elif line.strip():
            blocks.append("<p>" + html.escape(line) + "</p>")
    flush_table()
    body = "\n".join(blocks)
    return ("<!doctype html><meta charset=utf-8><title>Trace</title>"
            "<style>body{font:14px/1.5 system-ui,sans-serif;max-width:1200px;margin:24px auto;"
            "padding:0 16px;color:#1f2328}h2{border-top:1px solid #d0d7de;padding-top:16px}"
            "pre{background:#f6f8fa;padding:12px;overflow:auto;border-radius:6px;font-size:12px}"
            "table{border-collapse:collapse;width:100%;font-size:12px;margin:8px 0}"
            "th,td{border:1px solid #d0d7de;padding:4px 8px;text-align:left;vertical-align:top}"
            "th{background:#f6f8fa}.item{margin:2px 0}h5{margin:8px 0 0;color:#57606a}"
            "</style><body>" + body + "</body>")


def _parse_round_argument(value):
    """``--round 3`` or the legacy ``--round <dataset>/round-03`` path."""
    if value is None:
        return None, None
    text = str(value)
    if text.isdigit():
        return int(text), None
    path = Path(text)
    if path.is_dir():
        digits = "".join(character for character in path.name if character.isdigit())
        return (int(digits) if digits else None), path
    raise SystemExit(f"--round must be a round number or a round-XX directory, got {value!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path,
                        help="Run root (contains A/B/C) or one dataset directory")
    parser.add_argument("--dataset", choices=("A", "B", "C"),
                        help="Dataset of the run; inferred when --run already is one")
    parser.add_argument("--round", default=None,
                        help="Only this round number (or a legacy round-XX directory)")
    parser.add_argument("--html", type=Path, help="Also write an HTML version")
    args = parser.parse_args(argv)
    round_index, round_dir = _parse_round_argument(args.round)
    run_dir, dataset = args.run, args.dataset
    if round_dir is not None:
        # Backwards compatible with the old `--round <run>/<dataset>/round-XX` CLI.
        run_dir, dataset = round_dir.parents[1], round_dir.parent.name
    if dataset is None:
        datasets = discover_datasets(run_dir)
        dataset = datasets[0] if len(datasets) == 1 else None
        if dataset is None and ((run_dir / "trace.jsonl").is_file()
                                or (run_dir / "record.json").is_file()
                                or list(run_dir.glob("round-*"))):
            dataset = run_dir.name
        if dataset is None:
            parser.error("--dataset is required for a multi-dataset run "
                         f"(found {', '.join(datasets) or 'none'})")
    markdown_text = render_run(run_dir, dataset, round_index=round_index)
    print(markdown_text)
    if args.html:
        args.html.write_text(to_html(markdown_text), encoding="utf-8")
        print(f"wrote {args.html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Backfill a JSONL trace for runs recorded before ``app/trace.py`` existed.

Older runs have no ``trace.jsonl``: every model call is stored in
``<run>/<dataset>/round-XX/protocol.json`` (request + response frames), the round
outcome in ``record.json`` and every candidate report in
``work/experiments/<job>/candidate/training.json``.  This tool rebuilds the spans
defined by ``docs/trace-schema.md`` from those files so the viewer and the auditor
work on old runs too:

    python -m tools.trace_from_protocol --run results/final-qwen27b/run-01
    python -m tools.trace_from_protocol --run results/final-qwen27b/run-01/A \\
        --output _tmp/A-trace.jsonl

Every generated span carries ``contest.backfilled=true`` so nobody mistakes a
reconstruction for a live trace.  Timestamps come from the OpenAI-compatible
response ids (``cmpl-..._<epoch-ns>_<hex>``) and from the training reports;
model-call latency is not recoverable, those spans are marked
``contest.backfilled.duration_known=false``.

The read/parse helpers at the bottom of this module are shared by
``tools/show_trace.py`` and ``tools/trace_audit.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from app.trace import read_trace

DATASETS = ("A", "B", "C")
METRICS = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
BASE_MS = 1_700_000_000_000
_ROUND_RE = re.compile(r"round-(\d+)")
_CALL_TS_RE = re.compile(r"(\d{19})")


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------

def read_json(path, default=None):
    """Read a JSON file, returning ``default`` when it is missing or broken."""
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def attr(span, key, default=None):
    """Read one span attribute (tolerates half-written records)."""
    if not isinstance(span, dict):
        return default
    attributes = span.get("attributes")
    if not isinstance(attributes, dict):
        return default
    return attributes.get(key, default)


def span_parse_status(span):
    """The parse status of a model-call span, whichever key the writer used."""
    for key in ("contest.plan.parse_status", "contest.decision.parse_status",
                "contest.llm.parse_status"):
        value = attr(span, key)
        if value is not None:
            return value
    return None


def truncation_reasons(span):
    """Why a span looks like a truncated model call (empty list when it is fine)."""
    reasons = []
    output = attr(span, "gen_ai.usage.output_tokens")
    limit = attr(span, "gen_ai.request.max_tokens")
    if isinstance(output, int) and isinstance(limit, int) and limit > 0 and output >= limit:
        reasons.append("output_tokens_at_max_tokens")
    if span_parse_status(span) == "truncated":
        reasons.append("parse_status_truncated")
    if any(isinstance(event, dict) and event.get("name") == "truncated"
           for event in span.get("events") or ()):
        reasons.append("truncated_event")
    return reasons


def discover_datasets(run_dir):
    """Dataset names under a run root (or the dataset dir itself)."""
    run_dir = Path(run_dir)
    found = [dataset for dataset in DATASETS if (run_dir / dataset).is_dir()]
    if found:
        return found
    return [run_dir.name] if run_dir.name in DATASETS else []


def resolve_dataset_dir(run_dir, dataset=None):
    """Return the ``<run>/<dataset>`` directory, accepting either path level."""
    run_dir = Path(run_dir)
    if dataset:
        candidate = run_dir / dataset
        if candidate.is_dir() or not run_dir.is_dir():
            return candidate
        return run_dir if run_dir.name == dataset else candidate
    for name in DATASETS:
        candidate = run_dir / name
        if candidate.is_dir():
            return candidate
    return run_dir


def round_dirs(dataset_dir):
    """``round-XX`` directories of one dataset, in round order."""
    dataset_dir = Path(dataset_dir)
    rounds = []
    for path in dataset_dir.glob("round-*"):
        match = _ROUND_RE.fullmatch(path.name)
        if match and path.is_dir():
            rounds.append((int(match.group(1)), path))
    return [path for _, path in sorted(rounds)]


def json_payload(text):
    """Parse a model reply, tolerating markdown fences and surrounding prose."""
    if not isinstance(text, str):
        raise ValueError("response text is not a string")
    text = text.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("\n```"):
        text = text.split("\n", 1)[1].removesuffix("\n```").strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def job_config_hash(job):
    """Stable fingerprint of a job configuration, same shape as ``app.plan.job_hash``."""
    if not isinstance(job, dict):
        return None
    payload = {key: value for key, value in job.items() if key != "name"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# protocol / record parsing
# ---------------------------------------------------------------------------

def _request(frame):
    request = frame.get("request") if isinstance(frame, dict) else None
    return request if isinstance(request, dict) else {}


def _response(frame):
    """Return ``(inner_response, outer_response)``; old and new layouts differ."""
    outer = frame.get("response") if isinstance(frame, dict) else None
    outer = outer if isinstance(outer, dict) else {}
    inner = outer.get("response")
    return (inner if isinstance(inner, dict) else outer), outer


def response_text(frame):
    inner, outer = _response(frame)
    for source in (inner, outer):
        try:
            content = source["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            content = None
        if isinstance(content, str):
            return content
        if isinstance(source.get("text"), str):
            return source["text"]
    return ""


def response_usage(frame):
    inner, outer = _response(frame)
    for source in (inner, outer):
        usage = source.get("usage")
        if isinstance(usage, dict):
            return usage
    return {}


def response_id(frame):
    inner, outer = _response(frame)
    return outer.get("call_id") or inner.get("id")


def response_model(frame):
    inner, outer = _response(frame)
    return inner.get("model") or outer.get("model")


def call_timestamp_ms(frame):
    """Epoch milliseconds encoded in ``cmpl-req_<id>_<epoch-ns>_<hex>`` response ids."""
    match = _CALL_TS_RE.search(str(response_id(frame) or ""))
    if not match:
        return None
    nanoseconds = int(match.group(1))
    return nanoseconds // 1_000_000 if nanoseconds > 10 ** 18 else None


def prompt_parts(frame):
    """``(system, user)`` text of a request frame."""
    system, users = "", []
    messages = _request(frame).get("messages")
    for message in messages if isinstance(messages, list) else ():
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content
                              if isinstance(part, dict) and isinstance(part.get("text"), str))
        if not isinstance(content, str):
            continue
        if role == "system" and not system:
            system = content
        elif role == "user":
            users.append(content)
    return system, "\n\n".join(users)


def parsed_reply(frame):
    """Parsed JSON reply, or ``None`` when the model output is truncated / invalid."""
    try:
        return json_payload(response_text(frame))
    except (TypeError, ValueError):
        return None


def classified_frames(round_dir):
    """Split a round's protocol frames into ``(plan_frames, decision_frames)``.

    Old data has no operation name on the request; plan calls are the ones with
    the smaller ``max_tokens`` (900 vs 1200) and decision replies carry
    ``artifact_id``.  A failed reply falls back to the token limit, which keeps
    the three truncated plan attempts of a fallback round classified correctly.
    """
    frames = read_json(Path(round_dir) / "protocol.json", [])
    frames = [frame for frame in frames if isinstance(frame, dict)] if isinstance(frames, list) else []
    limits = [limit for limit in (_request(frame).get("max_tokens") for frame in frames)
              if isinstance(limit, int)]
    plan_limit = min(limits) if limits else None
    plans, decisions = [], []
    for frame in frames:
        reply = parsed_reply(frame)
        if isinstance(reply, dict) and "artifact_id" in reply:
            decisions.append(frame)
        elif isinstance(reply, dict) and isinstance(reply.get("jobs"), list):
            plans.append(frame)
        elif plan_limit is not None and _request(frame).get("max_tokens") != plan_limit:
            decisions.append(frame)
        else:
            plans.append(frame)
    return plans, decisions


def _decision_context(decision_frames):
    """``(parent_artifact_id, allowed_artifact_ids)`` from a decision request payload."""
    for frame in decision_frames:
        _, user = prompt_parts(frame)
        try:
            payload = json.loads(user)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        parent = payload.get("parent") if isinstance(payload.get("parent"), dict) else {}
        parent_id = parent.get("id") if isinstance(parent.get("id"), str) else None
        jobs = [item.get("id") for item in payload.get("jobs") or ()
                if isinstance(item, dict) and isinstance(item.get("id"), str)]
        allowed = ([parent_id] if parent_id else []) + jobs
        return parent_id, allowed
    return None, []


def _authoritative_jobs(plan_frames):
    """First parseable plan reply (the round's validated executed jobs later on)."""
    for index, frame in enumerate(plan_frames, 1):
        reply = parsed_reply(frame)
        if isinstance(reply, dict) and isinstance(reply.get("jobs"), list):
            jobs = [job for job in reply["jobs"] if isinstance(job, dict)]
            if jobs:
                return jobs, index
    return None, len(plan_frames)


def _plan_source(plan_frames, executed_jobs):
    """Where the executed plan came from: agent / fixed fallback / stored next_plan.

    This backfill path targets archived runs, so the fallback check recognises only the
    legacy ``prior-`` job-name prefix those runs executed; new runs write their
    ``contest.plan.source`` attribute to trace.jsonl and are not reconstructed here.
    """
    jobs, _ = _authoritative_jobs(plan_frames)
    if jobs:
        return "agent"
    if not plan_frames:
        return "next_plan"
    executed = [job.get("name") for job in executed_jobs if isinstance(job, dict)]
    if executed and all(isinstance(name, str) and name.startswith("prior-") for name in executed):
        return "prior"
    return "unknown"


def _created_ms(report):
    text = report.get("created_at") if isinstance(report, dict) else None
    if not isinstance(text, str) or not text:
        return None
    try:
        return int(datetime.fromisoformat(text).timestamp() * 1000)
    except ValueError:
        return None


def _training_reports(round_dir):
    """``{job name: (training report, history path)}`` from this round's experiments."""
    reports = {}
    experiments = Path(round_dir) / "work" / "experiments"
    for candidate in sorted(experiments.glob("*") if experiments.is_dir() else ()):
        report = read_json(candidate / "candidate" / "training.json")
        if not isinstance(report, dict):
            continue
        history = candidate / "candidate" / "history.jsonl"
        reports[candidate.name] = (report, str(history) if history.is_file() else None)
    return reports


# ---------------------------------------------------------------------------
# span construction
# ---------------------------------------------------------------------------

class _Ids:
    """Span id generator; the run span id is reserved before its children."""

    def __init__(self):
        self._counter = 0

    def next(self):
        self._counter += 1
        return f"span-backfill-{self._counter:06d}"


def _span(ids, name, parent_id, trace_id, start, end, attributes, events=None,
          duration_known=True, span_id=None):
    record = {
        "trace_id": trace_id,
        "span_id": span_id or ids.next(),
        "parent_span_id": parent_id,
        "name": name,
        "kind": "internal",
        "start_ms": int(start),
        "end_ms": int(end),
        "status": {"code": "OK", "message": None},
        "attributes": {"contest.run_id": trace_id, "contest.backfilled": True,
                       **(attributes or {})},
        "events": list(events or ()),
    }
    if not duration_known:
        record["attributes"]["contest.backfilled.duration_known"] = False
    return record


def _frame_call_span(ids, name, frame, *, parent_id, trace_id, dataset, round_index,
                     attempt, kind):
    """One ``agent.plan`` / ``agent.decision`` span from a protocol frame."""
    request = _request(frame)
    usage = response_usage(frame)
    text = response_text(frame)
    reply = parsed_reply(frame)
    limit = request.get("max_tokens")
    output_tokens = usage.get("completion_tokens")
    system, user = prompt_parts(frame)
    end = call_timestamp_ms(frame) or BASE_MS
    attributes = {
        "contest.dataset": dataset,
        "contest.round": round_index,
        "gen_ai.operation.name": kind,
        "gen_ai.request.model": response_model(frame),
        "gen_ai.request.max_tokens": limit,
        "gen_ai.request.temperature": request.get("temperature"),
        "gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
        "gen_ai.usage.output_tokens": output_tokens,
        "gen_ai.response.id": response_id(frame),
        "contest.prompt.system": system,
        "contest.prompt.user": user,
        "contest.response.text": text,
    }
    if kind == "plan":
        valid = [job for job in reply.get("jobs", ()) if isinstance(job, dict)] \
            if isinstance(reply, dict) and isinstance(reply.get("jobs"), list) else []
        parsed = isinstance(reply, dict) and isinstance(reply.get("jobs"), list) and bool(valid)
        attributes.update({
            "contest.plan.attempt": attempt,
            "contest.plan.parse_status": _parse_status(parsed, output_tokens, limit),
            "contest.plan.jobs_requested": len(reply["jobs"])
            if isinstance(reply, dict) and isinstance(reply.get("jobs"), list) else None,
            "contest.plan.jobs_valid": len(valid) if parsed else 0,
        })
    else:
        parent_id_artifact, allowed = _decision_context([frame])
        selected = reply.get("artifact_id") if isinstance(reply, dict) else None
        reason = reply.get("reason") if isinstance(reply, dict) else None
        parsed = isinstance(selected, str) and isinstance(reason, str) and bool(reason.strip())
        if parsed and allowed and selected not in allowed:
            parsed = False
        attributes.update({
            "contest.decision.attempt": attempt,
            "contest.decision.allowed": allowed,
            "contest.decision.parse_status": _parse_status(parsed, output_tokens, limit),
            "contest.decision.selected": selected if parsed else None,
            "contest.decision.kept_parent": (selected == parent_id_artifact) if parsed else None,
            "contest.decision.next_plan": None,
            "contest.decision.reason": reason if parsed else None,
        })
    status = span_parse_status({"attributes": attributes}) or "ok"
    events = [{"name": status, "time_ms": int(end),
               "attributes": {"reason": "max_tokens" if status == "truncated" else "unparsable JSON"}}] \
        if status != "ok" else []
    return _span(ids, name, parent_id, trace_id, end, end, attributes, events,
                 duration_known=False)


def _parse_status(parsed, output_tokens, limit):
    if parsed:
        return "ok"
    if isinstance(output_tokens, int) and isinstance(limit, int) and limit > 0 and output_tokens >= limit:
        return "truncated"
    return "invalid"


def _round_span(ids, dataset, round_index, trace_id, run_span_id, *, plan_frames,
                decision_frames, record, summary_entry):
    """Build one round span plus all its children; returns ``(spans, round_start, round_end)``."""
    configuration = record.get("configuration") if isinstance(record, dict) else None
    configuration = configuration if isinstance(configuration, dict) else {}
    executed_jobs = [job for job in configuration.get("jobs") or () if isinstance(job, dict)]
    results = [item for item in configuration.get("results") or () if isinstance(item, dict)]
    metric = METRICS.get(dataset, "score")
    round_dir = record.get("_round_dir")
    reports = _training_reports(Path(round_dir)) if round_dir else {}

    _, attempts = _authoritative_jobs(plan_frames)
    plan_source = _plan_source(plan_frames, executed_jobs)
    parent_metric, parent_id = _round_parent(summary_entry, decision_frames, metric)

    round_id_placeholder = ids.next()
    children = []

    # -- plan attempts ----------------------------------------------------
    first_anchor = None
    for attempt, frame in enumerate(plan_frames, 1):
        span = _frame_call_span(ids, "agent.plan", frame, parent_id=round_id_placeholder,
                                trace_id=trace_id, dataset=dataset, round_index=round_index,
                                attempt=attempt, kind="plan")
        children.append(span)
        first_anchor = first_anchor or span["start_ms"]

    # -- training jobs ----------------------------------------------------
    training_ends = []
    result_by_name = {item.get("name"): item for item in results if isinstance(item.get("name"), str)}
    for name in sorted(reports):
        report, history = reports[name]
        seconds = report.get("training_seconds")
        end = _created_ms(report)
        if end is None:
            end = (first_anchor or BASE_MS) + 1000
        start = end - int(round(float(seconds or 0) * 1000))
        job = result_by_name.get(name, {}).get("job")
        if not isinstance(job, dict):
            job = (report.get("configuration") or {}).get("job")
        job = job if isinstance(job, dict) else {}
        result = result_by_name.get(name, {})
        attributes = {
            "contest.dataset": dataset,
            "contest.round": round_index,
            "contest.job.name": name,
            "contest.job.config_hash": job_config_hash(job),
            "contest.job.config": job,
            "contest.job.trained_epochs": report.get("trained_epochs"),
            "contest.job.kept_epoch": (report.get("final_epochs") - report.get("initial_epochs"))
            if isinstance(report.get("final_epochs"), int) and isinstance(report.get("initial_epochs"), int) else None,
            "contest.job.seconds": seconds,
            "contest.job.seed": report.get("seed"),
            "contest.job.checkpoint_sha256": report.get("checkpoint_sha256"),
            "contest.job.history": history,
            "contest.job.validation_before": report.get("validation_before"),
            "contest.job.validation_after": report.get("validation_after"),
            "contest.job.local": result.get("local"),
            "contest.job.measured": result.get("measured"),
        }
        children.append(_span(ids, "train.job", round_id_placeholder, trace_id, start, end, attributes))
        training_ends.append(end)

    # -- host measurements ------------------------------------------------
    measure_anchor = max(training_ends) if training_ends else (first_anchor or BASE_MS)
    for item in results:
        attributes = {
            "contest.dataset": dataset,
            "contest.round": round_index,
            "contest.measure.artifact_id": item.get("artifact_id"),
            "contest.measure.name": item.get("name"),
            "contest.measure.local": item.get("local"),
            "contest.measure.measured": item.get("measured"),
            "contest.measure.metric": metric,
        }
        children.append(_span(ids, "host.measure", round_id_placeholder, trace_id,
                              measure_anchor, measure_anchor, attributes, duration_known=False))

    # -- decision attempts ------------------------------------------------
    # The record only stores the whole decision phase (candidate collection + model
    # call), so a per-call latency is not recoverable; the span is marked unknown.
    for attempt, frame in enumerate(decision_frames, 1):
        span = _frame_call_span(ids, "agent.decision", frame, parent_id=round_id_placeholder,
                                trace_id=trace_id, dataset=dataset, round_index=round_index,
                                attempt=attempt, kind="decision")
        _fill_decision_fields(span, frame, configuration)
        children.append(span)

    # -- round summary ----------------------------------------------------
    inputs = sum(attr(span, "gen_ai.usage.input_tokens") or 0 for span in children
                 if span["name"] in ("agent.plan", "agent.decision"))
    outputs = sum(attr(span, "gen_ai.usage.output_tokens") or 0 for span in children
                  if span["name"] in ("agent.plan", "agent.decision"))
    starts = [span["start_ms"] for span in children] or [BASE_MS]
    ends = [span["end_ms"] for span in children] or [BASE_MS]
    round_start, round_end = min(starts), max(ends)
    summary_attributes = {
        "contest.dataset": dataset,
        "contest.round": round_index,
        "contest.selected": configuration.get("selected"),
        "contest.kept_parent": configuration.get("kept_parent"),
        "contest.parent_before": parent_metric,
        "contest.plan.source": plan_source,
        "contest.plan.attempts": attempts,
        "contest.plan.jobs": [job.get("name") for job in executed_jobs],
        "contest.submitted": len(results),
        "contest.decision.attempts": [span_parse_status(span) for span in children
                                      if span["name"] == "agent.decision"],
        "contest.tokens.input": inputs,
        "contest.tokens.output": outputs,
        "contest.seconds": round(((configuration.get("experiment_seconds") or 0)
                                  + (configuration.get("decision_seconds") or 0)), 3),
    }
    children.append(_span(ids, "round.summary", round_id_placeholder, trace_id,
                          round_end, round_end, summary_attributes))

    events = []
    if plan_source == "prior":
        events.append({
            "name": "fallback",
            "time_ms": int(round_end),
            "attributes": {"reason": f"model output unusable after {len(plan_frames)} plan attempts",
                           "attempts": len(plan_frames), "fallback": "prior",
                           "fallback_jobs": [job.get("name") for job in executed_jobs]},
        })
    round_attributes = {
        "contest.dataset": dataset,
        "contest.round": round_index,
        "contest.parent_metric": parent_metric,
        "contest.parent_artifact_id": parent_id,
        "contest.plan.source": plan_source,
        "contest.plan.attempts": attempts,
        "contest.max_output_tokens": max(
            (_request(frame).get("max_tokens") for frame in plan_frames
             if isinstance(_request(frame).get("max_tokens"), int)), default=None),
    }
    round_span = _span(ids, "round", run_span_id, trace_id, round_start, round_end,
                       round_attributes, events, span_id=round_id_placeholder)
    return [round_span, *children], round_start, round_end


def _fill_decision_fields(span, frame, configuration):
    """Attach the decision outcome of a parsed reply to its span."""
    reply = parsed_reply(frame)
    if not isinstance(reply, dict):
        return
    attributes = span["attributes"]
    if attributes.get("contest.decision.parse_status") != "ok":
        return
    selected = reply.get("artifact_id")
    allowed = attributes.get("contest.decision.allowed") or ()
    parent = allowed[0] if allowed else None
    next_plan = [job.get("name") for job in configuration.get("next_plan") or ()
                 if isinstance(job, dict)]
    if not next_plan:
        next_plan = [job.get("name") for job in reply.get("next_plan", {}).get("jobs", ())
                     if isinstance(job, dict)] if isinstance(reply.get("next_plan"), dict) else []
    attributes["contest.decision.selected"] = selected
    attributes["contest.decision.kept_parent"] = (selected == parent) if parent else None
    attributes["contest.decision.next_plan"] = next_plan
    attributes["contest.decision.reason"] = reply.get("reason")


def _round_parent(summary_entry, decision_frames, metric):
    """``(parent metric before the round, parent artifact id)``."""
    if isinstance(summary_entry, dict):
        parent = summary_entry.get("parent")
        if isinstance(parent, dict):
            value = parent.get(metric)
            if isinstance(value, (int, float)):
                parent_id, _ = _decision_context(decision_frames)
                return float(value), parent_id
    for frame in decision_frames:
        _, user = prompt_parts(frame)
        try:
            payload = json.loads(user)
        except (TypeError, ValueError):
            continue
        parent = payload.get("parent") if isinstance(payload, dict) and isinstance(payload.get("parent"), dict) else {}
        value = parent.get("value")
        return (float(value) if isinstance(value, (int, float)) else None,
                parent.get("id") if isinstance(parent.get("id"), str) else None)
    return None, None


def build_spans(dataset_dir):
    """Rebuild the spans of one dataset from ``protocol.json`` / ``record.json``."""
    dataset_dir = Path(dataset_dir)
    dataset = dataset_dir.name if dataset_dir.name in DATASETS else \
        (discover_datasets(dataset_dir) or [dataset_dir.name])[0]
    run_name = dataset_dir.parent.name
    trace_id = f"{run_name}-{dataset}"
    summary = read_json(dataset_dir / "summary.json", {}) or {}
    summary_rounds = {entry.get("round_index"): entry for entry in summary.get("rounds") or ()
                      if isinstance(entry, dict)}
    ids = _Ids()
    run_span_id = ids.next()
    spans = []
    model = None
    plan_limit = None
    round_start = None
    round_end = None
    for round_dir in round_dirs(dataset_dir):
        match = _ROUND_RE.fullmatch(round_dir.name)
        round_index = int(match.group(1))
        record = read_json(round_dir / "record.json", {}) or {}
        record["_round_dir"] = str(round_dir)
        plan_frames, decision_frames = classified_frames(round_dir)
        for frame in plan_frames:
            model = model or response_model(frame)
            limit = _request(frame).get("max_tokens")
            if plan_limit is None and isinstance(limit, int):
                plan_limit = limit
        for frame in decision_frames:
            model = model or response_model(frame)
        built, start, end = _round_span(
            ids, dataset, round_index, trace_id, run_span_id, plan_frames=plan_frames,
            decision_frames=decision_frames, record=record,
            summary_entry=summary_rounds.get(round_index))
        spans.extend(built)
        round_start = start if round_start is None else min(round_start, start)
        round_end = end if round_end is None else max(round_end, end)
    run_start = int(round_start if round_start is not None else BASE_MS)
    run_span = _span(ids, "run.start", None, trace_id, run_start, run_start, {
        "contest.dataset": dataset,
        "contest.datasets": [dataset],
        "contest.rounds": len(round_dirs(dataset_dir)),
        "contest.model": model,
        "contest.max_output_tokens": plan_limit,
        "contest.output": str(dataset_dir),
        "contest.backfill.source": "protocol.json+record.json",
    }, span_id=run_span_id)
    return [run_span, *spans]


# ---------------------------------------------------------------------------
# writing / CLI
# ---------------------------------------------------------------------------

def write_trace(spans, path):
    """Write spans as one JSON object per line (UTF-8, no indentation)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for span in spans:
            handle.write(json.dumps(span, ensure_ascii=False) + "\n")
    return path


def count_health(spans):
    """``{"spans", "truncated", "fallback"}`` for a backfilled / real trace."""
    truncated = sum(1 for span in spans if truncation_reasons(span))
    fallback_rounds = set()
    for span in spans:
        name = span.get("name")
        round_index = attr(span, "contest.round")
        if name == "round":
            source = attr(span, "contest.plan.source", attr(span, "contest.plan_source"))
            events = span.get("events") or ()
            if source == "prior" or any(isinstance(event, dict) and event.get("name") == "fallback"
                                        for event in events):
                fallback_rounds.add(round_index)
        elif name in ("plan.fallback", "decision.fallback"):
            # The writer emits fallbacks as their own zero-duration span.
            fallback_rounds.add(round_index if round_index is not None else span.get("span_id"))
    return {"spans": len(spans), "truncated": truncated, "fallback": len(fallback_rounds)}


def backfill_dataset(dataset_dir, output=None, force=False):
    """Backfill one dataset; returns a stats dict (``written`` False when skipped)."""
    dataset_dir = Path(dataset_dir)
    dataset = dataset_dir.name
    trace_path = Path(output) if output is not None else dataset_dir / "trace.jsonl"
    existed = trace_path.is_file()
    if existed and not force:
        spans = list(read_trace(trace_path))
        stats = count_health(spans)
        return {"dataset": dataset, "trace_path": str(trace_path), "written": False,
                "skipped": True, **stats}
    spans = build_spans(dataset_dir)
    write_trace(spans, trace_path)
    stats = count_health(spans)
    return {"dataset": dataset, "trace_path": str(trace_path), "written": True,
            "skipped": False, **stats}


def backfill_run(run_dir, output=None, force=False):
    """Backfill every dataset of a run (or a single dataset dir)."""
    run_dir = Path(run_dir)
    datasets = discover_datasets(run_dir)
    if not datasets:
        datasets = [run_dir.name]
    output = Path(output) if output is not None else None
    results = {}
    total = {"spans": 0, "truncated": 0, "fallback": 0, "written": 0, "skipped": 0}
    multiple = len(datasets) > 1
    for dataset in datasets:
        dataset_dir = resolve_dataset_dir(run_dir, dataset)
        if not dataset_dir.is_dir():
            continue
        if output is None:
            target = None
        elif multiple:
            target = output / dataset / "trace.jsonl"
        elif output.suffix:
            target = output
        else:
            target = output / "trace.jsonl"
        stats = backfill_dataset(dataset_dir, output=target, force=force)
        results[dataset] = stats
        total["spans"] += stats["spans"]
        total["truncated"] += stats["truncated"]
        total["fallback"] += stats["fallback"]
        total["written"] += int(stats["written"])
        total["skipped"] += int(stats["skipped"])
    return {"run": str(run_dir), "datasets": results, **total}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path,
                        help="Run root (contains A/B/C) or one dataset directory")
    parser.add_argument("--output", type=Path,
                        help="trace.jsonl path, or a directory for multi-dataset runs")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing trace.jsonl")
    args = parser.parse_args(argv)
    report = backfill_run(args.run, output=args.output, force=args.force)
    print(f"# 回填 {report['run']}")
    for dataset, stats in report["datasets"].items():
        state = "写入" if stats["written"] else "跳过（已存在）"
        print(f"- {dataset}: spans={stats['spans']} truncated={stats['truncated']} "
              f"fallback={stats['fallback']} {state} -> {stats['trace_path']}")
    print(f"合计: spans={report['spans']} truncated={report['truncated']} "
          f"fallback={report['fallback']} 写入={report['written']} 跳过={report['skipped']}")
    if not report["datasets"]:
        parser.error(f"no dataset directory found under {args.run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

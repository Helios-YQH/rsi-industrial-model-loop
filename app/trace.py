"""Local JSONL trace: one span per line, OpenTelemetry GenAI field names.

The contest container has no network, so traces are written to a local JSONL file
and read back by `tools/show_trace.py`, `tools/trace_audit.py` and
`tools/trace_from_protocol.py`.  Field names follow the OpenTelemetry GenAI
semantic conventions (`gen_ai.*`) so the same file can be exported to an OTLP
backend (MLflow / Phoenix / Langfuse) later without changing the instrumentation.

Trace is enabled when ``CONTEST_TRACE_PATH`` points at a file, or when
``CONTEST_TRACE=1`` is set (then it defaults to ``./trace.jsonl``).  Run ids are
passed in by the host through ``CONTEST_RUN_ID``; without one a timestamp is used.

Schema (see docs/trace-schema.md):

    {"trace_id", "span_id", "parent_span_id", "name", "kind",
     "start_ms", "end_ms", "status": {"code", "message"},
     "attributes": {...}, "events": [{"name", "time_ms", "attributes"}]}

Usage::

    from tools.trace import Trace
    trace = Trace.from_env(default_path=work / "trace.jsonl", run_id=run_id)
    with trace.span("agent.plan", **{"contest.dataset": "A"}) as span:
        span.set("gen_ai.usage.output_tokens", 900)
        span.add_event("truncated", reason="max_tokens")
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

TRACE_PATH_ENV = "CONTEST_TRACE_PATH"
TRACE_ON_ENV = "CONTEST_TRACE"
RUN_ID_ENV = "CONTEST_RUN_ID"

SPAN_KIND = "internal"
STATUS_OK = "OK"
STATUS_ERROR = "ERROR"


def new_run_id(prefix="run"):
    """Unique run id for a trace file; the host normally passes one explicitly."""
    return f"{prefix}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


class _Span:
    """Mutable span handed to the caller by :meth:`Trace.span`."""

    def __init__(self, record, trace):
        self._record = record
        self._trace = trace

    def set(self, key, value):
        if value is not None:
            self._record["attributes"][key] = value
        return self

    def update(self, mapping):
        self._record["attributes"].update({key: value for key, value in mapping.items() if value is not None})
        return self

    def add_event(self, name, **attributes):
        self._record["events"].append(
            {"name": name, "time_ms": _now_ms(), "attributes": dict(attributes)})
        return self

    def error(self, message):
        self._record["status"] = {"code": STATUS_ERROR, "message": str(message)}
        return self


class Trace:
    """Append-only JSONL trace writer.  A ``Trace(None)`` is a silent no-op."""

    def __init__(self, path=None, *, run_id=None, flush=True):
        self.path = Path(path) if path is not None else None
        self.run_id = run_id or new_run_id()
        self.flush = flush
        self._lock = threading.Lock()
        self._local = threading.local()
        self._counter = 0
        self._prefix = uuid.uuid4().hex[:6]
        self._closed = False
        self._usage = {"input_tokens": 0, "output_tokens": 0}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_env(cls, default_path=None, run_id=None, enabled=None):
        """Build a trace from ``CONTEST_TRACE_PATH`` / ``CONTEST_TRACE``.

        ``default_path`` is used when ``CONTEST_TRACE=1`` but no path is given, so a
        local harness can enable tracing without exporting two variables.  Without
        either variable the returned trace is a no-op.
        """
        path = os.environ.get(TRACE_PATH_ENV) or None
        if path is None and (enabled if enabled is not None else os.environ.get(TRACE_ON_ENV) == "1"):
            path = str(default_path) if default_path is not None else "trace.jsonl"
        return cls(path, run_id=run_id or os.environ.get(RUN_ID_ENV))

    @property
    def enabled(self):
        return self.path is not None and not self._closed

    # -- spans ------------------------------------------------------------
    @contextlib.contextmanager
    def span(self, name, *, kind=SPAN_KIND, **attributes):
        """Open a child span; closing it (or raising) writes exactly one JSON line."""
        if not self.enabled:
            yield _NoopSpan()
            return
        record = {
            "trace_id": self.run_id,
            "span_id": self._next_id(),
            "parent_span_id": self._parent_id(),
            "name": name,
            "kind": kind,
            "start_ms": _now_ms(),
            "end_ms": None,
            "status": {"code": STATUS_OK, "message": None},
            "attributes": {"contest.run_id": self.run_id},
            "events": [],
        }
        record["attributes"].update({key: value for key, value in attributes.items() if value is not None})
        span = _Span(record, self)
        stack = self._stack()
        stack.append(record["span_id"])
        try:
            yield span
        except BaseException as error:
            record["status"] = {"code": STATUS_ERROR, "message": f"{type(error).__name__}: {error}"}
            raise
        finally:
            stack.pop()
            record["end_ms"] = _now_ms()
            self._write(record)

    def event(self, name, **attributes):
        """Write a zero-duration span, handy for run-level markers."""
        with self.span(name, **attributes):
            pass

    def add_usage(self, usage):
        """Accumulate token usage from an OpenAI-compatible ``usage`` object."""
        if not isinstance(usage, dict):
            return
        self._usage["input_tokens"] += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        self._usage["output_tokens"] += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)

    @property
    def usage(self):
        return dict(self._usage)

    # -- helpers ----------------------------------------------------------
    def _stack(self):
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def _parent_id(self):
        stack = self._stack()
        return stack[-1] if stack else None

    def _next_id(self):
        with self._lock:
            self._counter += 1
            return f"span-{self._prefix}-{self._counter:06d}"

    def _write(self, record):
        if self.path is None:
            return
        line = json.dumps(record, ensure_ascii=False, allow_nan=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                if self.flush:
                    handle.flush()

    def close(self):
        self._closed = True


class _NoopSpan:
    def set(self, key, value):
        return self

    def update(self, mapping):
        return self

    def add_event(self, name, **attributes):
        return self

    def error(self, message):
        return self


def _now_ms():
    return int(time.time() * 1000)


# ---------------------------------------------------------------------------
# readers (shared by the viewer, the auditor and the backfill tool)
# ---------------------------------------------------------------------------

def read_trace(path):
    """Yield spans from a trace.jsonl file, skipping malformed lines."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                span = json.loads(line)
            except ValueError:
                continue
            if isinstance(span, dict) and "span_id" in span:
                yield span


def span_attr(span, key, default=None):
    return (span.get("attributes") or {}).get(key, default)


def truncation_flags(span):
    """Return why a model-call span looks truncated (empty list when it is fine)."""
    attributes = span.get("attributes") or {}
    flags = []
    output = attributes.get("gen_ai.usage.output_tokens")
    limit = attributes.get("gen_ai.request.max_tokens")
    if isinstance(output, int) and isinstance(limit, int) and limit > 0 and output >= limit:
        flags.append("output_tokens_at_max_tokens")
    if attributes.get("contest.plan.parse_status") == "truncated":
        flags.append("parse_status_truncated")
    return flags


def iter_spans(spans, name):
    return (span for span in spans if span.get("name") == name)

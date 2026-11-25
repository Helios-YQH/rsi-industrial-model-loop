"""Trace writer tests: JSONL round trip, parent links, no-op mode, truncation flags."""
import json
import os
import tempfile
from pathlib import Path
import unittest

from app.trace import Trace, read_trace, span_attr, truncation_flags


class TraceTest(unittest.TestCase):
    def test_disabled_trace_writes_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.jsonl"
            trace = Trace(None)
            with trace.span("agent.plan", **{"contest.dataset": "A"}) as span:
                span.set("gen_ai.usage.output_tokens", 900)
            self.assertFalse(path.exists())
            self.assertFalse(trace.enabled)

    def test_span_tree_and_attributes_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.jsonl"
            trace = Trace(path, run_id="run-test-A")
            with trace.span("round", **{"contest.round": 3}) as round_span:
                round_span.set("contest.parent_metric", 0.7355)
                with trace.span("agent.plan", **{"gen_ai.request.max_tokens": 900}) as plan:
                    plan.set("gen_ai.usage.output_tokens", 900)
                    plan.add_event("truncated", reason="max_tokens")
                with trace.span("agent.decision"):
                    pass
            spans = list(read_trace(path))
            # Spans are appended when they end, so children appear before their parent.
            by_name = {span["name"]: span for span in spans}
            self.assertEqual(set(by_name), {"round", "agent.plan", "agent.decision"})
            round_record, plan_record, decision_record = (by_name[name] for name in
                                                          ("round", "agent.plan", "agent.decision"))
            self.assertEqual(round_record["trace_id"], "run-test-A")
            self.assertIsNone(round_record["parent_span_id"])
            self.assertEqual(plan_record["parent_span_id"], round_record["span_id"])
            self.assertEqual(decision_record["parent_span_id"], round_record["span_id"])
            self.assertEqual(span_attr(plan_record, "gen_ai.usage.output_tokens"), 900)
            self.assertEqual(plan_record["events"][0]["name"], "truncated")
            self.assertEqual(plan_record["events"][0]["attributes"], {"reason": "max_tokens"})

    def test_error_span_is_recorded_and_reraised(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.jsonl"
            trace = Trace(path, run_id="run-err")
            with self.assertRaises(RuntimeError):
                with trace.span("agent.plan"):
                    raise RuntimeError("boom")
            spans = list(read_trace(path))
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0]["status"]["code"], "ERROR")
            self.assertIn("boom", spans[0]["status"]["message"])

    def test_truncation_flags(self):
        span = {"attributes": {"gen_ai.usage.output_tokens": 900, "gen_ai.request.max_tokens": 900,
                               "contest.plan.parse_status": "truncated"}}
        flags = truncation_flags(span)
        self.assertIn("output_tokens_at_max_tokens", flags)
        self.assertIn("parse_status_truncated", flags)
        self.assertEqual(truncation_flags({"attributes": {"gen_ai.usage.output_tokens": 12}}), [])

    def test_from_env(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.jsonl"
            old = os.environ.get("CONTEST_TRACE_PATH")
            os.environ["CONTEST_TRACE_PATH"] = str(path)
            try:
                trace = Trace.from_env(run_id="run-env")
                with trace.span("run"):
                    pass
                self.assertTrue(path.is_file())
                self.assertEqual(list(read_trace(path))[0]["trace_id"], "run-env")
            finally:
                if old is None:
                    os.environ.pop("CONTEST_TRACE_PATH", None)
                else:
                    os.environ["CONTEST_TRACE_PATH"] = old


if __name__ == "__main__":
    unittest.main()

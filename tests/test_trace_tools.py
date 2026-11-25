"""Tests for the trace tools: viewer, auditor and the old-run backfill."""
import contextlib
import io
import json
import statistics
import tempfile
from pathlib import Path
import unittest

from app.trace import Trace, read_trace
from tools import show_trace, trace_audit, trace_from_protocol

ROOT = Path(__file__).resolve().parents[1]
FINAL_RUN = ROOT / "results/final-qwen27b/run-01"


def write_synthetic_trace(root, dataset="A"):
    """Two rounds: round 1 agent plan, round 2 truncated fallback + duplicate config.

    Round 2 reuses round 1's config hash for one job (duplicate) and runs a second
    job with a different config that the host measures to exactly the same value
    (a no-op-field suspect).
    """
    path = Path(root) / dataset / "trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = Trace(path, run_id=f"run-synthetic-{dataset}")
    trace.event("run.start", **{"contest.dataset": dataset, "contest.rounds": 2,
                                "contest.model": "stub/model", "contest.max_output_tokens": 900})
    for round_index, truncated in ((1, False), (2, True)):
        with trace.span("round", **{
                "contest.dataset": dataset,
                "contest.round": round_index,
                "contest.parent_metric": 0.70 + round_index / 100,
                "contest.plan.source": "baseline-chain" if truncated else "agent",
                "contest.plan.attempts": 1,
        }) as round_span:
            if truncated:
                round_span.add_event("fallback", reason="model output unusable after 1 plan attempts")
            with trace.span("agent.plan", **{
                    "contest.dataset": dataset,
                    "contest.round": round_index,
                    "gen_ai.operation.name": "plan",
                    "gen_ai.request.model": "stub/model",
                    "gen_ai.request.max_tokens": 900,
                    "gen_ai.request.temperature": 0,
                    "gen_ai.usage.input_tokens": 1000 + round_index * 100,
                    "gen_ai.usage.output_tokens": 900 if truncated else 300,
                    "gen_ai.response.id": f"cmpl-synthetic-{round_index}",
                    "contest.plan.attempt": 1,
                    "contest.plan.parse_status": "truncated" if truncated else "ok",
                    "contest.plan.jobs_requested": 0 if truncated else 1,
                    "contest.plan.jobs_valid": 0 if truncated else 1,
                    "contest.prompt.system": f"SYNTHETIC SYSTEM PROMPT {round_index}",
                    "contest.prompt.user": f"SYNTHETIC USER PROMPT {round_index}",
                    "contest.response.text": '{"jobs": []}' if truncated else '{"jobs": [{"name": "job-a"}]}',
            }):
                pass
            jobs = (("job-a", "dup-hash", 0.72),) if round_index == 1 else \
                (("job-a2", "dup-hash", 0.72), ("job-b", "other-hash", 0.72))
            for name, config_hash, measured in jobs:
                with trace.span("train.job", **{
                        "contest.dataset": dataset,
                        "contest.round": round_index,
                        "contest.job.name": name,
                        "contest.job.config_hash": config_hash,
                        "contest.job.trained_epochs": 50,
                        "contest.job.kept_epoch": 5,
                        "contest.job.seconds": 1.5,
                        "contest.job.config": {"name": name, "epochs": 50},
                }):
                    pass
                with trace.span("host.measure", **{
                        "contest.dataset": dataset,
                        "contest.round": round_index,
                        "contest.measure.artifact_id": f"{dataset}-r0{round_index}-{name}",
                        "contest.measure.name": name,
                        "contest.measure.local": measured,
                        "contest.measure.measured": measured,
                        "contest.measure.metric": "macro_f1",
                }):
                    pass
            selected = f"{dataset}-r01-c1-job-a" if round_index == 1 else f"{dataset}-r02-c2-job-b"
            with trace.span("agent.decision", **{
                    "contest.dataset": dataset,
                    "contest.round": round_index,
                    "gen_ai.usage.input_tokens": 2000 + round_index * 100,
                    "gen_ai.usage.output_tokens": 200,
                    "contest.decision.attempt": 1,
                    "contest.decision.parse_status": "ok",
                    "contest.decision.allowed": [selected],
                    "contest.decision.selected": selected,
                    "contest.decision.kept_parent": round_index == 2,
                    "contest.decision.next_plan": ["job-a"],
                    "contest.decision.reason": "synthetic reason",
                    "contest.prompt.system": "SYNTHETIC DECISION SYSTEM",
                    "contest.prompt.user": "SYNTHETIC DECISION USER",
                    "contest.response.text": '{"artifact_id": "x"}',
            }):
                pass
            trace.event("round.summary", **{
                "contest.dataset": dataset,
                "contest.round": round_index,
                "contest.selected": selected,
                "contest.kept_parent": round_index == 2,
                "contest.plan.source": "baseline-chain" if truncated else "agent",
                "contest.tokens.input": 1000 + round_index * 100 + 2000 + round_index * 100,
                "contest.tokens.output": 300 + 200,
            })
    return path


def write_drift_trace(root, dataset="A"):
    """Three rounds of drift-loop spans (docs/trace-schema.md).

    Stage scores are 0.80 (b1), 0.60 (b2) and 0.75 (b3) so the dataset-level
    aggregate is checkable: mean=2.15/3, worst=0.60 at b2 (A is higher-better),
    std=pstdev([0.8, 0.6, 0.75]); three alarm checks of which two fire; two
    recovery actions; one rollback; two deploy checks; summed cost.
    """
    path = Path(root) / dataset / "trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = Trace(path, run_id=f"run-drift-{dataset}")
    trace.event("run.start", **{"contest.dataset": dataset, "contest.rounds": 3,
                                "contest.model": "stub/model", "contest.max_output_tokens": 900})
    rounds = [
        {"round": 1, "stage": "b1", "score": 0.80, "n": 600,
         "alarm": ("psi", 0.30, 0.25, False),
         "stream": ("b2", 600, "public"),
         "cost": (100, 600, 1000, 200, 12.5)},
        {"round": 2, "stage": "b2", "score": 0.60, "n": 600,
         "alarm": ("psi", 1.40, 1.00, True),
         "diagnose": ("covariate", "class-conditional centroid shift 1.2"),
         "recovery": (["replay"], "replay batch1 rows", 1),
         "deploy": ("A-r02-c1", 0.80, 0.60, 0.02, False, "rollback"),
         "rollback": (2, 1, "candidate worse than parent"),
         "stream": ("b3", 600, "public"),
         "cost": (100, 600, 1200, 250, 13.0)},
        {"round": 3, "stage": "b3", "score": 0.75, "n": 600,
         "alarm": ("confidence", 0.70, 0.85, True),
         "recovery": (["rollback"], "revert to stable parent", 2),
         "deploy": ("A-r03-c2", 0.75, 0.78, 0.02, True, "deploy"),
         "cost": (100, 600, 1100, 230, 12.0)},
    ]
    for spec in rounds:
        with trace.span("round", **{"contest.dataset": dataset, "contest.round": spec["round"],
                                    "contest.parent_metric": spec["score"]}):
            with trace.span("monitor.stage", **{
                    "contest.dataset": dataset, "contest.round": spec["round"],
                    "contest.stage.id": spec["stage"], "contest.stage.kind": "batch",
                    "contest.stage.score": spec["score"], "contest.stage.n": spec["n"]}):
                pass
            signal, value, threshold, alarm = spec["alarm"]
            with trace.span("drift.alarm", **{
                    "contest.dataset": dataset, "contest.round": spec["round"],
                    "contest.drift.signal": signal, "contest.drift.value": value,
                    "contest.drift.threshold": threshold, "contest.drift.alarm": alarm}):
                pass
            diagnose = spec.get("diagnose")
            if diagnose:
                kind, evidence = diagnose
                with trace.span("diagnose.attribution", **{
                        "contest.dataset": dataset, "contest.round": spec["round"],
                        "contest.diagnose.kind": kind, "contest.diagnose.evidence": evidence}):
                    pass
            recovery = spec.get("recovery")
            if recovery:
                actions, reason, from_round = recovery
                with trace.span("recovery.action", **{
                        "contest.dataset": dataset, "contest.round": spec["round"],
                        "contest.recovery.action": actions,
                        "contest.recovery.reason": reason,
                        "contest.recovery.from_round": from_round}):
                    pass
            deploy = spec.get("deploy")
            if deploy:
                candidate, parent, new, margin, passed, decision = deploy
                with trace.span("deploy.check", **{
                        "contest.dataset": dataset, "contest.round": spec["round"],
                        "contest.deploy.candidate": candidate,
                        "contest.deploy.parent_value": parent,
                        "contest.deploy.new_value": new,
                        "contest.deploy.margin": margin,
                        "contest.deploy.passed": passed,
                        "contest.deploy.decision": decision}):
                    pass
            rollback = spec.get("rollback")
            if rollback:
                from_round, to_round, reason = rollback
                with trace.span("rollback", **{
                        "contest.dataset": dataset, "contest.round": spec["round"],
                        "contest.rollback.from": from_round,
                        "contest.rollback.to": to_round,
                        "contest.rollback.reason": reason}):
                    pass
            stream = spec.get("stream")
            if stream:
                stage, rows, source = stream
                with trace.span("stage.stream", **{
                        "contest.dataset": dataset, "contest.round": spec["round"],
                        "contest.stream.stage": stage, "contest.stream.rows": rows,
                        "contest.stream.source": source}):
                    pass
            labels, train_rows, tokens_in, tokens_out, wall = spec["cost"]
            with trace.span("cost.summary", **{
                    "contest.dataset": dataset, "contest.round": spec["round"],
                    "contest.cost.labels": labels, "contest.cost.train_rows": train_rows,
                    "contest.cost.tokens_input": tokens_in,
                    "contest.cost.tokens_output": tokens_out,
                    "contest.cost.wall_seconds": wall}):
                pass
    return path


def write_aggregate_trace(root, dataset="A"):
    """Two monitor.stage spans whose last one carries explicit dataset aggregates."""
    path = Path(root) / dataset / "trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = Trace(path, run_id=f"run-aggregate-{dataset}")
    for round_index, (stage, score) in enumerate((("s1", 0.80), ("s2", 0.70)), start=1):
        with trace.span("round", **{"contest.dataset": dataset, "contest.round": round_index}):
            attributes = {
                "contest.dataset": dataset, "contest.round": round_index,
                "contest.stage.id": stage, "contest.stage.kind": "batch",
                "contest.stage.score": score, "contest.stage.n": 10,
            }
            if round_index == 2:
                attributes.update({
                    "contest.monitor.mean": 0.9, "contest.monitor.worst": 0.6,
                    "contest.monitor.std": 0.2, "contest.monitor.worst_stage": "sX",
                })
            with trace.span("monitor.stage", **attributes):
                pass
    return path


class SyntheticTraceTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name) / "run-synthetic"
        self.root.mkdir()
        self.trace_path = write_synthetic_trace(self.root)

    def test_show_trace_renders_prompts_selected_and_flags(self):
        text = show_trace.render_run(self.root, "A")
        self.assertIn("# Trace", text)
        self.assertIn("SYNTHETIC SYSTEM PROMPT 1", text)
        self.assertIn("SYNTHETIC USER PROMPT 1", text)
        self.assertIn("SYNTHETIC DECISION USER", text)
        self.assertIn("A-r01-c1-job-a", text)
        self.assertIn("truncated", text)
        self.assertIn("回退", text)
        self.assertIn("job-b", text)
        self.assertIn("### 时间线", text)

    def test_show_trace_round_filter(self):
        text = show_trace.render_run(self.root, "A", round_index=1)
        self.assertIn("## Round 1", text)
        self.assertNotIn("## Round 2", text)

    def test_show_trace_html(self):
        page = show_trace.to_html(show_trace.render_run(self.root, "A"))
        self.assertIn("<table>", page)
        self.assertIn("SYNTHETIC SYSTEM PROMPT 1", page)
        self.assertIn("<pre><code", page)
        self.assertTrue(page.startswith("<!doctype html>"))

    def test_show_trace_handles_missing_run(self):
        text = show_trace.render_run(self.root / "does-not-exist", "A")
        self.assertIn("没有 trace.jsonl", text)

    def test_audit_counts_truncation_fallback_and_suspects(self):
        health = trace_audit.audit_run(self.root, dataset="A",
                                       output=self.root / "health.json")
        stats = health["datasets"]["A"]
        self.assertEqual(stats["round_count"], 2)
        self.assertEqual(stats["planner_calls"], 2)
        self.assertEqual(stats["decision_calls"], 2)
        self.assertEqual(stats["truncated_calls"], 1)
        self.assertEqual(stats["invalid_parses"], 0)
        self.assertEqual(stats["fallback_count"], 1)
        self.assertEqual(stats["fallbacks"][0]["round"], 2)
        self.assertEqual(stats["plan_sources"], {"agent": 1, "baseline-chain": 1})
        self.assertEqual(len(stats["duplicate_configs"]), 1)
        self.assertEqual(stats["duplicate_configs"][0]["config_hash"], "dup-hash")
        self.assertEqual(len(stats["same_measured"]), 1)
        self.assertEqual(stats["same_measured"][0]["config_hashes"], ["dup-hash", "other-hash"])
        self.assertEqual(stats["input_tokens"][0], {"round": 1, "input_tokens": 3200, "delta": None})
        self.assertEqual(stats["input_tokens"][1]["delta"], 200)
        self.assertFalse(health["strict_ok"])
        health_file = self.root / "health.json"
        self.assertTrue(health_file.is_file())
        self.assertIn("truncated_calls", json.loads(health_file.read_text(encoding="utf-8"))["totals"])

    def test_audit_strict_exit_code(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as raised:
                trace_audit.main(["--run", str(self.root), "--dataset", "A", "--strict",
                                  "--output", str(self.root / "strict-health.json")])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("FAIL", output.getvalue())

    def test_audit_without_strict_returns_zero(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = trace_audit.main(["--run", str(self.root), "--dataset", "A",
                                     "--output", str(self.root / "relaxed-health.json")])
        self.assertEqual(code, 0)
        self.assertIn("回退轮", output.getvalue())

    def test_show_trace_old_trace_renders_empty_drift_section(self):
        text = show_trace.render_run(self.root, "A")
        self.assertIn("## 漂移闭环汇总", text)
        self.assertIn("无（该 trace 没有 monitor.stage", text)

    def test_audit_old_trace_has_empty_drift_fields(self):
        health = trace_audit.audit_run(self.root, dataset="A",
                                       output=self.root / "old-health.json")
        stats = health["datasets"]["A"]
        self.assertEqual(stats["stage_count"], 0)
        self.assertIsNone(stats["worst_stage"])
        self.assertIsNone(stats["worst_score"])
        self.assertIsNone(stats["mean_score"])
        self.assertIsNone(stats["std"])
        self.assertEqual(stats["drift_alarms"], 0)
        self.assertEqual(stats["recovery_actions"], 0)
        self.assertEqual(stats["rollbacks"], 0)
        self.assertEqual(stats["deploy_checks"], 0)
        self.assertEqual(stats["cost_totals"], {})
        self.assertFalse(health["monitor_present"])
        report = trace_audit.format_health(health)
        self.assertIn("## 阶段与最差阶段", report)
        self.assertIn("## 漂移告警与恢复", report)
        self.assertIn("## 成本", report)
        self.assertIn("无 monitor.stage span", report)

    def test_require_monitor_fails_on_old_trace(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as raised:
                trace_audit.main(["--run", str(self.root), "--dataset", "A",
                                  "--require-monitor",
                                  "--output", str(self.root / "monitor-health.json")])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("--require-monitor", output.getvalue())


class DriftTraceTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name) / "run-drift"
        self.root.mkdir()
        self.trace_path = write_drift_trace(self.root)

    def test_show_trace_renders_drift_spans(self):
        text = show_trace.render_run(self.root, "A")
        self.assertIn("## 漂移闭环汇总", text)
        for needle in ("### 阶段指标", "stage=b1", "kind=batch", "score=0.8", "n=600",
                       "| b1 |", "signal=psi", "value=0.3", "threshold=0.25",
                       "covariate", "replay", "decision=rollback", "tokens_input=1000",
                       "### 成本合计", "### 阶段流（stage.stream）",
                       "检查 3 次 · 告警 2 次", "worst_stage=b2", "方向=越高越好"):
            self.assertIn(needle, text, needle)

    def test_show_trace_html_contains_drift_summary(self):
        page = show_trace.to_html(show_trace.render_run(self.root, "A"))
        self.assertIn("漂移闭环汇总", page)
        self.assertIn("<table>", page)

    def test_audit_drift_fields(self):
        health = trace_audit.audit_run(self.root, dataset="A", output=self.root / "health.json")
        stats = health["datasets"]["A"]
        self.assertEqual(stats["stage_count"], 3)
        self.assertEqual(stats["worst_stage"], "b2")
        self.assertAlmostEqual(stats["worst_score"], 0.60)
        self.assertAlmostEqual(stats["mean_score"], 2.15 / 3)
        self.assertAlmostEqual(stats["std"], statistics.pstdev([0.8, 0.6, 0.75]))
        self.assertEqual(stats["drift_alarms"], 2)
        self.assertEqual(stats["recovery_actions"], 2)
        self.assertEqual(stats["rollbacks"], 1)
        self.assertEqual(stats["deploy_checks"], 2)
        expected_cost = {"labels": 300, "train_rows": 1800, "tokens_input": 3300,
                         "tokens_output": 680, "wall_seconds": 37.5}
        self.assertEqual(set(stats["cost_totals"]), set(expected_cost))
        for field, value in expected_cost.items():
            self.assertAlmostEqual(stats["cost_totals"][field], value)
        self.assertTrue(health["monitor_present"])
        self.assertEqual(health["totals"]["stage_count"], 3)
        self.assertEqual(health["totals"]["drift_alarms"], 2)
        drift = stats["drift"]
        self.assertEqual([stage["id"] for stage in drift["stages"]], ["b1", "b2", "b3"])
        self.assertEqual(len(drift["alarms"]), 3)
        self.assertEqual(len(drift["diagnoses"]), 1)
        self.assertEqual(len(drift["recoveries"]), 2)
        self.assertEqual(drift["stream_sources"], {"public": 2})
        self.assertEqual(stats["truncated_calls"], 0)  # the old checks still run
        health_file = json.loads((self.root / "health.json").read_text(encoding="utf-8"))
        self.assertEqual(health_file["datasets"]["A"]["worst_stage"], "b2")
        self.assertEqual(health_file["datasets"]["A"]["cost_totals"]["tokens_input"], 3300)

    def test_audit_markdown_has_drift_sections(self):
        health = trace_audit.audit_run(self.root, dataset="A",
                                       output=self.root / "health2.json")
        report = trace_audit.format_health(health)
        for needle in ("## 阶段与最差阶段", "## 漂移告警与恢复", "## 成本", "## monitor span",
                       "告警 2/3 次", "recovery 2 次", "rollback 1 次", "deploy 检查 2 次",
                       "worst_stage"):
            self.assertIn(needle, report, needle)

    def test_require_monitor_passes_on_drift_trace(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = trace_audit.main(["--run", str(self.root), "--dataset", "A",
                                     "--require-monitor",
                                     "--output", str(self.root / "require-health.json")])
        self.assertEqual(code, 0)
        self.assertIn("## monitor span", output.getvalue())

    def test_explicit_monitor_aggregates_win_over_computed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run-aggregate"
            root.mkdir()
            write_aggregate_trace(root)
            health = trace_audit.audit_run(root, dataset="A", output=root / "health.json")
            stats = health["datasets"]["A"]
            self.assertEqual(stats["stage_count"], 2)
            self.assertAlmostEqual(stats["mean_score"], 0.9)
            self.assertAlmostEqual(stats["worst_score"], 0.6)
            self.assertEqual(stats["worst_stage"], "sX")
            self.assertAlmostEqual(stats["std"], 0.2)
            text = show_trace.render_run(root, "A")
            self.assertIn("summary: mean=0.9 · worst=0.6 · std=0.2 · worst_stage=sX", text)

    def test_summarize_drift_lower_is_worse_and_ignores_aggregate_only_span(self):
        spans = [
            {"name": "monitor.stage", "attributes": {
                "contest.stage.id": "FD001", "contest.stage.score": 20.0, "contest.stage.n": 10}},
            {"name": "monitor.stage", "attributes": {
                "contest.stage.id": "FD002", "contest.stage.score": 30.0, "contest.stage.n": 10}},
            # Dataset-level aggregate carrier: no stage id/score, so it is not a stage row.
            {"name": "monitor.stage", "attributes": {
                "contest.monitor.direction": "lower", "contest.monitor.mean": 25.0,
                "contest.monitor.worst": 30.0, "contest.monitor.std": 5.0,
                "contest.monitor.worst_stage": "FD002"}},
        ]
        drift = show_trace.summarize_drift(spans, dataset="B")
        self.assertEqual(drift["stage_count"], 2)
        self.assertEqual(drift["monitor_spans"], 3)
        self.assertEqual(drift["worst_stage"], "FD002")
        self.assertAlmostEqual(drift["worst_score"], 30.0)
        self.assertAlmostEqual(drift["mean_score"], 25.0)
        self.assertAlmostEqual(drift["std"], 5.0)
        self.assertEqual(drift["direction"], "lower")


@unittest.skipUnless((FINAL_RUN / "A" / "round-01").is_dir(),
                     "archived results/final-qwen27b/run-01 is not available")
class OldRunBackfillTest(unittest.TestCase):
    def test_backfill_run01_from_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "backfilled"
            stats = trace_from_protocol.backfill_run(FINAL_RUN, output=output)
            # round-01 has 10 rounds x 3 datasets; >60 spans is the contract minimum.
            self.assertGreater(stats["spans"], 60)
            self.assertEqual(stats["truncated"], 40)
            self.assertEqual(stats["fallback"], 12)
            self.assertEqual({dataset: item["fallback"] for dataset, item in stats["datasets"].items()},
                             {"A": 6, "B": 1, "C": 5})
            for dataset in ("A", "B", "C"):
                trace_path = output / dataset / "trace.jsonl"
                self.assertTrue(trace_path.is_file())
                spans = list(read_trace(trace_path))
                self.assertEqual(len(spans), stats["datasets"][dataset]["spans"])
                self.assertTrue(all(span["attributes"].get("contest.backfilled") for span in spans))
                self.assertEqual({span["name"] for span in spans} >= {"run.start", "round", "agent.plan",
                                                                      "train.job", "host.measure",
                                                                      "agent.decision", "round.summary"},
                                 True)
            # Default behaviour must not overwrite an existing trace.jsonl.
            again = trace_from_protocol.backfill_run(FINAL_RUN, output=output)
            self.assertEqual(again["written"], 0)
            self.assertEqual(again["skipped"], 3)
            self.assertEqual(again["spans"], stats["spans"])

    def test_show_trace_reads_old_run_without_trace_jsonl(self):
        self.assertFalse((FINAL_RUN / "A" / "trace.jsonl").is_file())
        text = show_trace.render_run(FINAL_RUN, "A", round_index=3)
        self.assertIn("回填", text)
        self.assertIn("prior-a-safe", text)
        self.assertIn("model output unusable after 3 plan attempts", text)
        self.assertIn("### 模型调用", text)

    def test_audit_reads_old_run_via_backfill(self):
        with tempfile.TemporaryDirectory() as temporary:
            health = trace_audit.audit_run(FINAL_RUN, dataset="A",
                                           output=Path(temporary) / "health.json")
            stats = health["datasets"]["A"]
            self.assertEqual(stats["truncated_calls"], 18)
            self.assertEqual(stats["fallback_count"], 6)
            self.assertEqual(stats["plan_sources"], {"agent": 4, "prior": 6})
            self.assertEqual([item["round"] for item in stats["fallbacks"]], [3, 5, 6, 7, 8, 10])


if __name__ == "__main__":
    unittest.main()

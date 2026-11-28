"""Plan schema and spec-driven trainer tests."""
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from app.baseline_runtime import INPUTS
from app.contest_submission import verify_candidate
from app.plan import MAX_JOBS, default_jobs, dedupe_plan, ensure_floor, job_hash, validate_plan
from app.trainer import predict_scores, train_job


class PlanTest(unittest.TestCase):
    def test_validate_clamps_and_drops_unknown(self):
        jobs = validate_plan({"jobs": [{"name": "x", "epochs": 9999, "lr": 5, "prep": "weird",
                                        "loss": "focal", "batch_size": 1, "unknown": 1}]})
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["epochs"], 300)
        self.assertAlmostEqual(jobs[0]["lr"], 0.1)
        self.assertEqual(jobs[0]["prep"], "inherit")
        self.assertEqual(jobs[0]["loss"], "ce")
        self.assertEqual(jobs[0]["batch_size"], 8)
        self.assertNotIn("unknown", jobs[0])

    def test_invalid_plan_is_empty(self):
        self.assertEqual(validate_plan(None), [])
        self.assertEqual(validate_plan({"jobs": "nope"}), [])
        self.assertEqual(validate_plan({"jobs": []}), [])

    def test_default_jobs_shape(self):
        jobs = default_jobs("A")
        self.assertEqual(len(jobs), 3)
        self.assertTrue(all(job["epochs"] >= 100 for job in jobs))

    def test_plan_accepts_bare_list(self):
        plan = [{"name": "x", "epochs": 10}, {"name": "y", "epochs": 9999}]
        jobs = validate_plan(plan)
        self.assertEqual([job["name"] for job in jobs], ["x", "y"])
        self.assertEqual(jobs[1]["epochs"], 300)

    def test_job_names_are_safe_path_components(self):
        jobs = validate_plan({"jobs": [
            {"name": "../state/foo"},
            {"name": "/tmp/absolute"},
            {"name": ".."},
            {"name": "a/b\\c"},
        ]})
        names = [job["name"] for job in jobs]
        self.assertTrue(all("/" not in name and "\\" not in name for name in names))
        self.assertTrue(all(name not in (".", "..") and name for name in names))

    def test_job_hash_ignores_name(self):
        first = {"name": "a", "epochs": 10, "prep": "robust"}
        second = {"name": "b", "epochs": 10, "prep": "robust"}
        self.assertEqual(job_hash(first), job_hash(second))
        self.assertNotEqual(job_hash(first), job_hash({**first, "epochs": 11}))

    def test_dedupe_plan_drops_executed_configs(self):
        job = {"name": "a", "epochs": 10, "prep": "robust"}
        history = [{"configuration": {"results": [{"job": job}]}}]
        kept, dropped = dedupe_plan([job, {"name": "b", "epochs": 10, "prep": "log_robust"}], history)
        self.assertEqual([item["name"] for item in kept], ["b"])
        self.assertEqual(dropped[0]["reason"], "already_executed")
        kept2, dropped2 = dedupe_plan([{"name": "a", "epochs": 10, "prep": "robust"},
                                       {"name": "a2", "epochs": 10, "prep": "robust"}], [])
        self.assertEqual(len(kept2), 1)
        self.assertEqual(dropped2[0]["reason"], "duplicate_in_plan")

    def test_ensure_floor_reserves_a_slot(self):
        plan = [{"name": f"j{index}", "epochs": 10 + index} for index in range(4)]
        floor = [{"name": "floor", "epochs": 5}]
        merged, added = ensure_floor(plan, floor, limit=2)
        self.assertEqual(len(merged), 2)  # the per-round candidate budget
        self.assertEqual(added[0]["name"], "floor")
        self.assertIn("floor", [job["name"] for job in merged])
        # A floor job already present is not duplicated.
        merged_again, added_again = ensure_floor(merged, floor, limit=2)
        self.assertEqual(added_again, [])
        self.assertEqual(len(merged_again), 2)
        # The default limit is the global maximum.
        bigger, _ = ensure_floor(plan, floor)
        self.assertEqual(len(bigger), MAX_JOBS)

    def test_dedupe_is_scoped_to_the_training_projection(self):
        job = {"name": "a", "epochs": 10, "prep": "robust"}
        history = [{"configuration": {
            "data_fingerprint": {"train": {"sha256": "old"}},
            "results": [{"job": job}]}}]
        kept, dropped = dedupe_plan([job], history, fingerprint={"train": {"sha256": "new"}})
        self.assertEqual([item["name"] for item in kept], ["a"])
        self.assertEqual(dropped, [])
        same, _ = dedupe_plan([job], history, fingerprint={"train": {"sha256": "old"}})
        self.assertEqual(same, [])

    def test_dedupe_parent_jobs_only_repeat_after_the_parent_changes(self):
        job = {"name": "chain", "init": "parent", "epochs": 10}
        fingerprint = {"train": {"sha256": "same"}}
        history = [{"configuration": {
            "parent": "parent-1", "data_fingerprint": fingerprint,
            "results": [{"job": job}]}}]
        kept, _ = dedupe_plan([job], history, fingerprint=fingerprint, parent_id="parent-2")
        self.assertEqual([item["name"] for item in kept], ["chain"])
        same, _ = dedupe_plan([job], history, fingerprint=fingerprint, parent_id="parent-1")
        self.assertEqual(same, [])

    def test_dedupe_keeps_named_canaries(self):
        job = {"name": "canary", "epochs": 1}
        history = [{"configuration": {
            "data_fingerprint": {"train": {"sha256": "same"}},
            "results": [{"job": job}]}}]
        kept, _ = dedupe_plan([job], history, fingerprint={"train": {"sha256": "same"}},
                              keep_names={"canary"})
        self.assertEqual([item["name"] for item in kept], ["canary"])

    def test_trainer_executes_a_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "candidate"
            job = {"name": "t", "init": "baseline", "epochs": 3, "lr": 0.002, "prep": "robust",
                   "patience": 0, "min_epochs": 3, "lr_schedule": "cosine"}
            parent = INPUTS / "A/checkpoint.npz"
            # An equal validation score at each epoch makes the first epoch win.
            with patch("app.trainer.baseline_metrics", return_value={"macro_f1": 0.8}):
                report = train_job("A", INPUTS / "A/public/train.jsonl", INPUTS / "A/public/validation.jsonl",
                                   parent, output, job)
            self.assertGreater(report["final_steps"], report["initial_steps"])
            self.assertEqual(report["trained_epochs"], 3)
            self.assertEqual(report["final_epochs"] - report["initial_epochs"], 1)
            history = (output / "history.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(history), 3)
            verify_candidate(output, parent, "A", "macro_f1")
            self.assertTrue((output / "checkpoint.npz").is_file())
            rows = [json.loads(line) for line in
                    (INPUTS / "A/public/validation.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            scores = predict_scores(output, "A", "classification", rows)
            for key, value in scores.items():
                self.assertAlmostEqual(value, report["validation_after"][key], places=12)
            report.pop("history_scope")
            (output / "training.json").write_text(json.dumps(report), encoding="utf-8")
            (output / "history.jsonl").write_text(history[0] + "\n", encoding="utf-8")
            verify_candidate(output, parent, "A", "macro_f1")


if __name__ == "__main__":
    unittest.main()

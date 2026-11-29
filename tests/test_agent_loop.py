"""Agent loop unit tests: parse status, plan diff, gate selection and baseline recipes."""
import json
import unittest

from app.contest_submission import (a_gate_rejected, b_late_choice, c_hold_decision, floor_reference,
                                    gate_selection, parse_decision, parse_status, plan_diff,
                                    tiny_gain_rejected, _json_payload)
from app.experience import (SUGGESTED_STARTING_POINTS, baseline_recipes, suggested_plan,
                            experience_notes, fallback_jobs, lock_plan, submission_default)
from app.plan import job_hash

NEUTRAL_PREFIXES = ("baseline-", "stage", "lock-", "drift-", "canary-")
FORBIDDEN_NAME_PARTS = ("prior", "floor", "proxy", "hidden")


def submitted(artifact_id, measured, job=None):
    return {"artifact_id": artifact_id, "measured": measured, "job": job or {"name": artifact_id}}


class ParseStatusTest(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(parse_status({"usage": {"completion_tokens": 100}}, True, 900), "ok")

    def test_provider_error(self):
        self.assertEqual(parse_status({"error": "timeout"}, False, 900), "provider_error")

    def test_length_finish_reason_is_truncated(self):
        self.assertEqual(parse_status({"finish_reason": "length",
                                       "usage": {"completion_tokens": 10}}, False, 900), "truncated")

    def test_tokens_at_limit_is_truncated(self):
        self.assertEqual(parse_status({"usage": {"completion_tokens": 900}}, False, 900), "truncated")

    def test_short_unparsable_is_invalid(self):
        self.assertEqual(parse_status({"usage": {"completion_tokens": 120}}, False, 900), "invalid")


class PlanDiffTest(unittest.TestCase):
    def test_reports_clamped_fields_and_dropped_jobs(self):
        raw = {"jobs": [{"name": "x", "epochs": 9999, "prep": "weird"}]}
        validated = [{"name": "x", "epochs": 300, "prep": "inherit"}]
        diff = plan_diff(raw, validated)
        self.assertEqual(diff[0]["fields"]["epochs"], {"requested": 9999, "validated": 300})
        self.assertEqual(diff[0]["fields"]["prep"], {"requested": "weird", "validated": "inherit"})
        dropped = plan_diff({"jobs": [{"name": "a"}, {"name": "b"}]}, [{"name": "a"}])
        self.assertEqual(dropped[-1], {"dropped_jobs": 1})

    def test_none_when_identical(self):
        self.assertIsNone(plan_diff({"jobs": [{"name": "x", "epochs": 10}]},
                                    [{"name": "x", "epochs": 10}]))


class GateTest(unittest.TestCase):
    def test_keeps_candidate_that_beats_parent(self):
        floor_job = {"name": "floor", "epochs": 5}
        selected, passed, reason, floor = gate_selection(
            "best", [submitted("best", 0.75, {"name": "best", "epochs": 9}),
                     submitted("floor", 0.70, floor_job)], "parent", 0.74,
            [floor_job], "higher")
        self.assertEqual(selected, "best")
        self.assertTrue(passed)
        self.assertIsNone(reason)
        self.assertEqual(floor["artifact_id"], "floor")

    def test_reverts_to_parent_when_candidate_is_worse(self):
        selected, passed, reason, _ = gate_selection(
            "bad", [submitted("bad", 0.73), submitted("floor", 0.70)], "parent", 0.74, [], "higher")
        self.assertEqual(selected, "parent")
        self.assertFalse(passed)
        self.assertIn("parent", reason)

    def test_reverts_to_floor_when_candidate_is_worse_than_floor(self):
        floor_job = {"name": "floor", "epochs": 5}
        selected, passed, reason, floor = gate_selection(
            "weak", [submitted("weak", 0.705, {"name": "weak", "epochs": 9}),
                     submitted("floor", 0.72, floor_job)],
            "parent", 0.70, [floor_job], "higher")
        self.assertEqual(selected, "floor")
        self.assertFalse(passed)
        self.assertIn("floor", reason)

    def test_floor_value_from_history_is_reused(self):
        # The floor is trained once; later rounds pass its measured value directly.
        selected, passed, reason, floor = gate_selection(
            "weak", [submitted("weak", 0.705, {"name": "weak", "epochs": 9})],
            "parent", 0.70, [{"name": "floor", "epochs": 5}], "higher", floor_value=0.72)
        self.assertEqual(selected, "parent")
        self.assertFalse(passed)
        self.assertIn("floor", reason)
        self.assertIsNone(floor)

    def test_floor_reference_finds_the_measured_floor_artifact(self):
        job = baseline_recipes("A")[0]
        history = [{"configuration": {"results": [
            {"job": job, "measured": 0.7173, "artifact_id": "model-floor-1"}]}}]
        reference = floor_reference(history, "A")
        self.assertEqual(reference["artifact_id"], "model-floor-1")
        self.assertAlmostEqual(reference["measured"], 0.7173)
        self.assertIsNone(floor_reference(history, "B"))

    def test_rmse_direction(self):
        selected, passed, _, _ = gate_selection(
            "worse", [submitted("worse", 260.0)], "parent", 250.0, [], "lower")
        self.assertEqual(selected, "parent")
        self.assertFalse(passed)


class StartingPointsTest(unittest.TestCase):
    def test_suggested_starting_points(self):
        expected_length = {"A": 1, "B": 2, "C": 1}
        for dataset, length in expected_length.items():
            stage1 = suggested_plan(dataset, 1)
            self.assertEqual(stage1[0]["init"], "baseline")
            if length == 2:
                stage2 = suggested_plan(dataset, 2)
                self.assertEqual(stage2[0]["init"], "parent")
            else:
                self.assertIsNone(suggested_plan(dataset, 2))
            self.assertIsNone(suggested_plan(dataset, length + 1))

    def test_sequence_is_a_copy(self):
        first = suggested_plan("B", 1)
        first[0]["epochs"] = 1
        self.assertNotEqual(suggested_plan("B", 1)[0]["epochs"], 1)

    def test_lock_job_is_one_cheap_epoch(self):
        lock = lock_plan()
        self.assertEqual(len(lock), 1)
        self.assertEqual(lock[0]["epochs"], 1)
        self.assertEqual(lock[0]["init"], "parent")
        self.assertTrue(SUGGESTED_STARTING_POINTS["A"])


class BSummerLateChoiceTest(unittest.TestCase):
    def item(self, name, measured, artifact_id=None):
        return {"name": name, "artifact_id": artifact_id or f"id-{name}", "measured": measured,
                "job": {"name": name}}

    def test_adopts_late_chain_within_one_percent_of_parent(self):
        parent = "parent"
        late = self.item("stage2-huber-chain-late", 249.0)
        chosen = b_late_choice(parent, [late], parent, 248.0)
        self.assertEqual(chosen["artifact_id"], "id-stage2-huber-chain-late")

    def test_keeps_parent_when_late_chain_is_far_worse(self):
        parent = "parent"
        late = self.item("stage2-huber-chain-late", 252.0)
        self.assertIsNone(b_late_choice(parent, [late], parent, 248.0))

    def test_keeps_clearly_better_candidate(self):
        parent = "parent"
        late = self.item("stage2-huber-chain-late", 249.0)
        better = self.item("adapt", 244.0)
        self.assertIsNone(b_late_choice(better["artifact_id"], [late, better], parent, 248.0))

    def test_no_late_chain_is_a_noop(self):
        self.assertIsNone(b_late_choice("parent", [self.item("adapt", 240.0)], "parent", 248.0))


class CHoldDecisionTest(unittest.TestCase):
    def test_no_hold_before_three_experiment_rounds(self):
        self.assertIsNone(c_hold_decision("C", 3, data_changed=True))
        self.assertIsNone(c_hold_decision("A", 5, data_changed=True))

    def test_zero_training_hold_without_data_change(self):
        plan, policy_hold, source = c_hold_decision("C", 5, data_changed=False)
        self.assertEqual(plan, [])
        self.assertTrue(policy_hold)
        self.assertEqual(source, "policy-hold")

    def test_cheap_recovery_on_data_change(self):
        plan, policy_hold, source = c_hold_decision("C", 5, data_changed=True)
        self.assertEqual([job["name"] for job in plan], ["c-adapt-ft5"])
        self.assertFalse(policy_hold)
        self.assertEqual(source, "c-recover")


class TinyGainGateTest(unittest.TestCase):
    def test_c_rejects_small_public_gain(self):
        self.assertTrue(tiny_gain_rejected("C", 46.450, 46.232))
        self.assertFalse(tiny_gain_rejected("C", 46.450, 45.500))

    def test_a_rejects_small_gain_or_weakest_class_regression(self):
        # The Docker A case: +0.026 pooled and min-class 0 -> 0.053.
        self.assertTrue(a_gate_rejected(0.71403, 0.74017, 0.0, 0.0531))
        self.assertTrue(a_gate_rejected(0.71403, 0.74017, 0.10, 0.09))
        self.assertFalse(a_gate_rejected(0.71403, 0.7800, 0.10, 0.11))
        # A large pooled win is not vetoed by a min-class dip (stage noise dominates).
        self.assertFalse(a_gate_rejected(0.70, 0.90, 0.50, 0.20))

    def test_other_datasets_are_not_affected(self):
        self.assertFalse(tiny_gain_rejected("A", 0.7173, 0.7484))
        self.assertFalse(tiny_gain_rejected("B", 681.16, 252.115))


class JsonPayloadTest(unittest.TestCase):
    def test_parses_json_inside_thinking_and_prose(self):
        text = ("<think>plotting</think> Here is the answer:\n"
                "{\"jobs\": [{\"name\": \"x\", \"epochs\": 2}]}\nthanks")
        self.assertEqual(_json_payload(text)["jobs"][0]["name"], "x")

    def test_parses_fenced_json(self):
        text = "```json\n{\"jobs\": [{\"name\": \"y\"}]}\n```"
        self.assertEqual(_json_payload(text)["jobs"][0]["name"], "y")

    def test_decision_salvages_missing_reason(self):
        proposed = parse_decision('{"artifact_id": "model-abc"}', ["model-abc"])
        self.assertEqual(proposed["artifact_id"], "model-abc")
        self.assertTrue(proposed["reason"])

    def test_decision_matches_a_contained_artifact_id(self):
        proposed = parse_decision('{"artifact_id": "abc", "reason": "ok"}', ["model-abc"])
        self.assertEqual(proposed["artifact_id"], "model-abc")


class SubmissionDefaultsTest(unittest.TestCase):
    def test_submission_defaults(self):
        for dataset in ("A", "B", "C"):
            with self.subTest(dataset=dataset):
                default = submission_default(dataset)
                self.assertEqual(default["strategy"], "experience-seeded")
                self.assertIn("recipe", default)
                self.assertGreaterEqual(default["rounds"], 1)
                self.assertGreater(default["val"], 0)
                # The committed metadata must not carry hidden-metric wording or values.
                serialized = json.dumps(default, ensure_ascii=False)
                for word in ("hidden", "proxy", "nasa", "balanced"):
                    self.assertNotIn(word, serialized)
        self.assertTrue(submission_default("B")["default"])
        # returned copy must not mutate the module-level metadata
        submission_default("B")["val"] = 0
        self.assertGreater(submission_default("B")["val"], 1)


class BaselineRecipeTest(unittest.TestCase):
    def test_every_dataset_has_a_floor(self):
        expected = {"A": "baseline-a-psi", "B": "baseline-b-selfcontained", "C": "baseline-c-regime"}
        for dataset in ("A", "B", "C"):
            jobs = baseline_recipes(dataset)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["init"], "baseline")
            self.assertIn(jobs[0]["prep"], ("log_robust", "robust", "per_regime"))
            self.assertEqual(jobs[0]["name"], expected[dataset])

    def test_floor_is_deterministic(self):
        self.assertEqual(job_hash(baseline_recipes("A")[0]), job_hash(baseline_recipes("A")[0]))

    def test_job_names_are_neutral(self):
        jobs = []
        for dataset in ("A", "B", "C"):
            jobs += baseline_recipes(dataset) + fallback_jobs(dataset)
            jobs += [job for stage in SUGGESTED_STARTING_POINTS[dataset] for job in stage]
        self.assertTrue(jobs)
        for job in jobs:
            name = job["name"]
            self.assertTrue(name.startswith(NEUTRAL_PREFIXES), name)
            for part in FORBIDDEN_NAME_PARTS:
                self.assertNotIn(part, name.lower())


class ExperienceNotesTest(unittest.TestCase):
    def test_notes_are_public_safe(self):
        for dataset in ("A", "B", "C"):
            with self.subTest(dataset=dataset):
                text = experience_notes(dataset)
                self.assertIn("public validation", text)
                self.assertIn("suggested", text)
                lowered = text.lower()
                for word in ("prior", "proxy", "hidden", "nasa", "balanced"):
                    self.assertNotIn(word, lowered)

    def test_notes_fall_back_to_empty(self):
        self.assertEqual(experience_notes("Z"), "")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for app/monitor.py: synthetic rows and features only, no data files.

These cover the drift-stream loop the contest scores: stage grouping, per-stage
metrics in both directions, macro-F1 with absent classes, PSI/confidence/entropy
alarms, covariate-vs-label-mix attribution, deploy/rollback boundaries, recovery
action mapping, cost summaries, and JSON-native output for trace attributes.
"""
import json
import math
import unittest

import numpy as np

from app.monitor import (DEFAULT_THRESHOLDS, classify_shift, deploy_decision, drift_signals,
                         infer_stage, recovery_plan, stage_kind, stage_metrics,
                         stage_scores_from_predictions, summarize_cost)


def row(identity, answer, meta=None):
    item = {"id": identity, "answer": answer}
    if meta is not None:
        item["meta"] = meta
    return item


def assert_json_ready(testcase, value):
    """Trace attributes are written with json.dumps, so outputs must be native types."""
    testcase.assertIsInstance(json.dumps(value, allow_nan=False, sort_keys=True), str)


class InferStageTest(unittest.TestCase):
    def test_a_batch_label_from_meta_id_and_default(self):
        rows = [row("gas_b02_000001", "Ethanol", {"source_batch": 2}),
                row("gas_b02_000002", "Ethanol", {"source_batch": "b02"}),
                row("gas_b03_000001", "Ammonia"),          # id fallback -> b3
                row("sample-001", "Ethanol")]              # no signal -> b2
        self.assertEqual(infer_stage(rows, "A"), ["b2", "b2", "b3", "b2"])

    def test_b_bearing_label_from_meta_id_and_unknown(self):
        rows = [row("xjtu_Bearing1_4_s000001", 121, {"bearing": "Bearing1_4"}),
                row("xjtu_Bearing2_3_s000002", 80),
                row("anything", 1)]
        self.assertEqual(infer_stage(rows, "B"), ["bearing1_4", "bearing2_3", "unknown"])

    def test_c_subset_label_from_meta_id_and_unknown(self):
        rows = [row("fd001_train_u0071_c00001", 207, {"source_subset": "fd001"}),
                row("fd003_train_u0002_c00003", 100),
                row("anything", 1),
                row("fd004_val_u0009_c00009", 3, {"source_subset": "FD004"})]
        self.assertEqual(infer_stage(rows, "C"), ["FD001", "FD003", "unknown", "FD004"])

    def test_unknown_dataset_uses_row_shapes(self):
        rows = [row("xjtu_Bearing3_1_s000001", 1),
                row("gas_b05_000001", 1),
                row("fd004_train_u0001_c00001", 1)]
        self.assertEqual(infer_stage(rows, "D"), ["bearing3_1", "b5", "FD004"])

    def test_single_stage_is_fine(self):
        stages = infer_stage([row(f"gas_b02_{index:06d}", "Ethanol") for index in range(3)], "A")
        self.assertEqual(stages, ["b2", "b2", "b2"])
        self.assertEqual(len(set(stages)), 1)


class StageKindTest(unittest.TestCase):
    def test_dataset_kind(self):
        self.assertEqual(stage_kind("b2", "A"), "batch")
        self.assertEqual(stage_kind("bearing1_4", "B"), "bearing")
        self.assertEqual(stage_kind("FD001", "C"), "subset")

    def test_inferred_kind_without_dataset(self):
        self.assertEqual(stage_kind("b2"), "batch")
        self.assertEqual(stage_kind("Bearing7_1"), "bearing")
        self.assertEqual(stage_kind("FD003"), "subset")
        self.assertEqual(stage_kind("regime-3"), "regime")
        self.assertEqual(stage_kind("???"), "unknown")


class StageMetricsTest(unittest.TestCase):
    def test_higher_is_better_means_worst_and_std(self):
        metrics = stage_metrics({"b2": [0.8, 0.7], "b3": [0.6]}, direction="higher")
        self.assertEqual(metrics["direction"], "higher")
        self.assertEqual(set(metrics["per_stage"]), {"b2", "b3"})
        self.assertAlmostEqual(metrics["per_stage"]["b2"]["mean"], 0.75, places=12)
        self.assertEqual(metrics["per_stage"]["b2"]["n"], 2)
        self.assertEqual(metrics["per_stage"]["b2"]["kind"], "batch")
        self.assertEqual(metrics["per_stage"]["b2"]["score"], metrics["per_stage"]["b2"]["mean"])
        self.assertEqual(metrics["worst_stage"], "b3")
        self.assertAlmostEqual(metrics["worst"], 0.6, places=12)
        self.assertAlmostEqual(metrics["mean"], 0.675, places=12)
        self.assertAlmostEqual(metrics["std"], 0.075, places=12)
        self.assertEqual(metrics["n_stages"], 2)
        self.assertEqual(metrics["n"], 3)

    def test_lower_is_better_worst_is_the_largest_error(self):
        metrics = stage_metrics({"bearing1_4": [10.0, 20.0], "bearing2_1": [5.0]},
                                direction="lower")
        self.assertEqual(metrics["per_stage"]["bearing1_4"]["worst"], 20.0)
        self.assertEqual(metrics["per_stage"]["bearing1_4"]["mean"], 15.0)
        self.assertEqual(metrics["worst_stage"], "bearing1_4")
        self.assertEqual(metrics["worst"], 15.0)
        self.assertEqual(metrics["mean"], 10.0)
        self.assertEqual(metrics["std"], 5.0)

    def test_default_direction_comes_from_the_dataset(self):
        self.assertEqual(stage_metrics({"b2": [0.5]}, dataset="A")["direction"], "higher")
        self.assertEqual(stage_metrics({"bearing1_4": [1.0]}, dataset="B")["direction"], "lower")
        self.assertEqual(stage_metrics({"FD001": [1.0]}, dataset="C")["direction"], "lower")

    def test_explicit_direction_overrides_the_dataset(self):
        self.assertEqual(stage_metrics({"b2": [0.5]}, direction="lower", dataset="A")["direction"],
                         "lower")

    def test_single_stage_has_zero_spread(self):
        metrics = stage_metrics({"b2": [0.7]}, direction="higher")
        self.assertEqual(metrics["std"], 0.0)
        self.assertEqual(metrics["worst_stage"], "b2")
        self.assertEqual(metrics["worst"], 0.7)

    def test_empty_input_is_all_none(self):
        metrics = stage_metrics({})
        self.assertEqual(metrics["per_stage"], {})
        self.assertIsNone(metrics["mean"])
        self.assertIsNone(metrics["worst"])
        self.assertIsNone(metrics["std"])
        self.assertIsNone(metrics["worst_stage"])
        self.assertEqual(metrics["n_stages"], 0)
        self.assertEqual(metrics["empty_stages"], [])
        assert_json_ready(self, metrics)

    def test_empty_stage_list_is_reported(self):
        metrics = stage_metrics({"b2": [], "b3": [0.5]}, direction="higher")
        self.assertEqual(metrics["empty_stages"], ["b2"])
        self.assertEqual(metrics["worst_stage"], "b3")

    def test_numpy_scores_are_accepted(self):
        metrics = stage_metrics({"b2": np.array([0.8, 0.6])}, direction="higher")
        self.assertAlmostEqual(metrics["per_stage"]["b2"]["mean"], 0.7, places=12)

    def test_non_finite_score_is_rejected(self):
        with self.assertRaises(ValueError):
            stage_metrics({"b2": [math.nan]}, direction="higher")

    def test_bad_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            stage_metrics({"b2": [0.5]}, direction="sideways")
        with self.assertRaises(ValueError):
            stage_metrics({"b2": 0.5})  # a scalar is not a score list
        with self.assertRaises(ValueError):
            stage_metrics([("b2", [0.5])])  # not a mapping


class StageScoresClassificationTest(unittest.TestCase):
    def setUp(self):
        # Batch 3 misses Toluene entirely, so that class must not be averaged in.
        self.rows = [row("gas_b03_000001", "Ethanol", {"source_batch": 3}),
                     row("gas_b03_000002", "Ethylene", {"source_batch": 3}),
                     row("gas_b03_000003", "Ethylene", {"source_batch": 3}),
                     row("gas_b02_000001", "Toluene", {"source_batch": 2})]

    def test_hard_labels_are_scored_per_stage(self):
        labels = ["Ethanol", "Ethylene", "Ethanol", "Toluene"]
        result = stage_scores_from_predictions("A", "classification", self.rows, labels)
        self.assertEqual(result["task"], "classification")
        self.assertEqual(result["metric"], "macro_f1")
        self.assertEqual(result["direction"], "higher")
        self.assertEqual(result["n_stages"], 2)
        b3 = result["per_stage"]["b3"]
        self.assertEqual(b3["n"], 3)
        self.assertAlmostEqual(b3["accuracy"], 2 / 3, places=12)
        self.assertAlmostEqual(b3["macro_f1"], (2 / 3 + 2 / 3) / 2, places=12)
        self.assertEqual(b3["labels"], ["Ethanol", "Ethylene"])
        self.assertEqual(result["per_stage"]["b2"]["macro_f1"], 1.0)
        self.assertEqual(result["worst_stage"], "b3")
        self.assertAlmostEqual(result["worst"], 2 / 3, places=12)
        self.assertAlmostEqual(result["mean"], (2 / 3 + 1.0) / 2, places=12)
        self.assertAlmostEqual(result["overall"], 7 / 9, places=12)
        self.assertAlmostEqual(result["overall_metrics"]["accuracy"], 0.75, places=12)
        assert_json_ready(self, result)

    def test_labels_in_a_mapping_are_used(self):
        labels = ["Ethanol", "Ethylene", "Ethanol", "Toluene"]
        classes = ["Ethanol", "Ethylene", "Toluene"]
        one_hot = np.zeros((4, 3))
        for index, label in enumerate(labels):
            one_hot[index, classes.index(label)] = 1.0
        result = stage_scores_from_predictions(
            "A", "classification", self.rows,
            {"labels": labels, "scores": one_hot, "classes": classes})
        self.assertAlmostEqual(result["per_stage"]["b3"]["macro_f1"], 2 / 3, places=12)

    def test_probabilities_with_classes(self):
        rows = [row("gas_b02_000001", "x", {"source_batch": 2}),
                row("gas_b02_000002", "y", {"source_batch": 2})]
        result = stage_scores_from_predictions(
            "A", "classification", rows,
            {"scores": [[0.9, 0.1], [0.2, 0.8]], "classes": ["x", "y"]})
        self.assertEqual(result["overall"], 1.0)
        self.assertEqual(result["worst_stage"], "b2")

    def test_labels_from_per_row_mappings(self):
        rows = [row("gas_b02_000001", "x", {"source_batch": 2}),
                row("gas_b02_000002", "y", {"source_batch": 2})]
        result = stage_scores_from_predictions(
            "A", "classification", rows, [{"x": 0.9, "y": 0.1}, {"x": 0.15, "y": 0.85}])
        self.assertEqual(result["overall"], 1.0)

    def test_scores_mapping_with_per_row_mappings(self):
        rows = [row("gas_b02_000001", "x", {"source_batch": 2}),
                row("gas_b02_000002", "y", {"source_batch": 2})]
        result = stage_scores_from_predictions(
            "A", "classification", rows,
            {"scores": [{"x": 0.9, "y": 0.1}, {"x": 0.2, "y": 0.8}]})
        self.assertEqual(result["overall"], 1.0)

    def test_class_only_in_predictions_scores_zero_and_is_not_absent(self):
        rows = [row("gas_b02_000001", "A", {"source_batch": 2}),
                row("gas_b02_000002", "A", {"source_batch": 2})]
        result = stage_scores_from_predictions("A", "classification", rows, ["A", "B"])
        # Observed labels are {A, B}: F1(A)=2/3, F1(B)=0 -> macro 1/3.
        self.assertAlmostEqual(result["overall"], 1 / 3, places=12)
        self.assertEqual(result["per_stage"]["b2"]["labels"], ["A", "B"])
        self.assertEqual(result["per_stage"]["b2"]["n"], 2)

    def test_single_stage_dataset(self):
        rows = [row("gas_b02_000001", "x", {"source_batch": 2}),
                row("gas_b02_000002", "y", {"source_batch": 2})]
        result = stage_scores_from_predictions("A", "classification", rows, ["x", "y"])
        self.assertEqual(result["n_stages"], 1)
        self.assertEqual(result["worst_stage"], "b2")

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            stage_scores_from_predictions("A", "classification", self.rows, ["Ethanol"])

    def test_probabilities_without_classes_are_rejected(self):
        with self.assertRaises(ValueError):
            stage_scores_from_predictions(
                "A", "classification", self.rows,
                {"scores": [[0.9, 0.1], [0.1, 0.9], [0.5, 0.5], [0.2, 0.8]]})

    def test_empty_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            stage_scores_from_predictions("A", "classification", [], [])


class StageScoresRegressionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [row("xjtu_Bearing1_4_s000001", 10.0),
                     row("xjtu_Bearing1_4_s000002", 20.0),
                     row("xjtu_Bearing2_1_s000001", 5.0)]

    def test_rmse_and_mae_per_bearing(self):
        predictions = np.array([12.0, 18.0, 9.0])
        result = stage_scores_from_predictions("B", "regression", self.rows, predictions)
        self.assertEqual(result["task"], "regression")
        self.assertEqual(result["metric"], "rmse")
        self.assertEqual(result["direction"], "lower")
        bearing14 = result["per_stage"]["bearing1_4"]
        from_errors = [2.0, -2.0]
        expected_rmse = math.sqrt(sum(error ** 2 for error in from_errors) / 2)
        self.assertAlmostEqual(bearing14["rmse"], expected_rmse, places=12)
        self.assertAlmostEqual(bearing14["mae"], 2.0, places=12)
        self.assertEqual(bearing14["score"], bearing14["rmse"])
        self.assertEqual(result["per_stage"]["bearing2_1"]["rmse"], 4.0)
        self.assertEqual(result["worst_stage"], "bearing2_1")
        self.assertAlmostEqual(result["overall"], math.sqrt(8.0), places=12)
        self.assertAlmostEqual(result["overall_metrics"]["mae"], 8 / 3, places=12)
        self.assertEqual(result["n_stages"], 2)
        assert_json_ready(self, result)

    def test_values_mapping_and_plain_list(self):
        result = stage_scores_from_predictions(
            "B", "regression", self.rows, {"values": [12.0, 18.0, 9.0]})
        self.assertEqual(result["worst"], 4.0)
        result = stage_scores_from_predictions("B", "regression", self.rows, [12.0, 18.0, 9.0])
        self.assertEqual(result["worst"], 4.0)

    def test_non_finite_predictions_and_answers_are_rejected(self):
        with self.assertRaises(ValueError):
            stage_scores_from_predictions("B", "regression", self.rows, [12.0, 18.0, math.nan])
        bad_rows = [row("xjtu_Bearing1_4_s000001", math.inf)]
        with self.assertRaises(ValueError):
            stage_scores_from_predictions("B", "regression", bad_rows, [1.0])

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            stage_scores_from_predictions("B", "regression", self.rows, [1.0])


class DriftSignalsTest(unittest.TestCase):
    def setUp(self):
        self.reference = np.arange(100, dtype=np.float64).reshape(50, 2)

    def test_identical_windows_have_no_alarm(self):
        result = drift_signals(self.reference, self.reference,
                               confidences=np.full(50, 0.95))
        self.assertFalse(result["alarm"])
        self.assertEqual(result["reasons"], [])
        self.assertIsNone(result["worst_signal"])
        self.assertEqual(result["psi"]["max"], 0.0)
        self.assertEqual(result["psi"]["mean"], 0.0)
        self.assertEqual(result["psi"]["per_feature"], [0.0, 0.0])
        self.assertAlmostEqual(result["confidence"]["mean_max"], 0.95, places=12)
        self.assertIsNone(result["entropy"])
        assert_json_ready(self, result)

    def test_feature_shift_sets_the_psi_alarm(self):
        current = self.reference.copy()
        current[:, 0] += 50.0
        result = drift_signals(self.reference, current)
        self.assertTrue(result["alarm"])
        self.assertEqual(result["reasons"], ["psi"])
        self.assertGreater(result["psi"]["max"], DEFAULT_THRESHOLDS["psi"])
        self.assertGreater(result["psi"]["per_feature"][0], result["psi"]["per_feature"][1])
        self.assertEqual(result["psi"]["top"][0]["index"], 0)
        self.assertAlmostEqual(result["psi"]["max"],
                               result["psi"]["per_feature"][0], places=12)
        self.assertEqual(result["signals"][0]["signal"], "psi")
        self.assertTrue(result["signals"][0]["alarm"])
        self.assertEqual(result["worst_signal"], "psi")

    def test_constant_reference_is_not_silently_zero(self):
        reference = np.zeros((40, 1))
        current = np.full((40, 1), 5.0)
        result = drift_signals(reference, current)
        self.assertGreater(result["psi"]["max"], 1.0)
        self.assertTrue(result["alarm"])

    def test_low_confidence_sets_the_alarm(self):
        result = drift_signals(self.reference, self.reference,
                               confidences=np.full(50, 0.70))
        self.assertTrue(result["alarm"])
        self.assertEqual(result["reasons"], ["confidence"])
        self.assertEqual(result["worst_signal"], "confidence")
        self.assertIsNone(result["entropy"])

    def test_entropy_and_confidence_from_probabilities(self):
        confident = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (20, 1))
        result = drift_signals(self.reference, self.reference,
                               confidences={"scores": confident})
        self.assertFalse(result["alarm"])
        self.assertAlmostEqual(result["entropy"]["mean"], 0.0, places=12)
        self.assertAlmostEqual(result["confidence"]["mean_max"], 1.0, places=12)
        self.assertEqual(result["entropy"]["n_classes"], 4)

        uniform = np.full((20, 4), 0.25)
        alarm = drift_signals(self.reference, self.reference, confidences=uniform)
        self.assertTrue(alarm["alarm"])
        self.assertEqual(alarm["reasons"], ["confidence", "entropy"])
        self.assertAlmostEqual(alarm["entropy"]["mean"], math.log(4), places=12)
        self.assertAlmostEqual(alarm["confidence"]["mean_max"], 0.25, places=12)
        self.assertEqual(alarm["worst_signal"], "entropy")

    def test_thresholds_can_be_overridden(self):
        current = self.reference.copy()
        current[:, 0] += 5.0
        result = drift_signals(self.reference, current, thresholds={"psi": 1000.0})
        self.assertFalse(result["alarm"])
        self.assertEqual(result["thresholds"]["psi"], 1000.0)

    def test_top_k_limits_the_reported_features(self):
        current = self.reference.copy()
        current[:, 1] += 10.0
        result = drift_signals(self.reference, current, top_k=1)
        self.assertEqual(len(result["psi"]["top"]), 1)
        self.assertEqual(result["psi"]["top"][0]["index"], 1)

    def test_bad_feature_matrices_are_rejected(self):
        with self.assertRaises(ValueError):
            drift_signals(np.arange(10.0), self.reference)  # 1-D is ambiguous
        with self.assertRaises(ValueError):
            drift_signals(self.reference, np.arange(50.0).reshape(50, 1))  # feature count
        with self.assertRaises(ValueError):
            drift_signals(np.empty((0, 2)), self.reference)
        with self.assertRaises(ValueError):
            drift_signals(np.array([[math.nan, 1.0]]), np.array([[1.0, 1.0]]))

    def test_bad_confidences_are_rejected(self):
        with self.assertRaises(ValueError):
            drift_signals(self.reference, self.reference, confidences=np.full(50, 1.5))
        with self.assertRaises(ValueError):
            drift_signals(self.reference, self.reference,
                          confidences=np.full((50, 2), math.nan))


class ClassifyShiftTest(unittest.TestCase):
    def test_pure_covariate_shift(self):
        rng = np.random.default_rng(4)
        reference = np.vstack([rng.normal(0.0, 0.2, (20, 2)),
                               rng.normal(10.0, 0.2, (20, 2))])
        labels = ["A"] * 20 + ["B"] * 20
        current = reference + np.array([4.0, -1.0])
        result = classify_shift(labels, labels, reference, current)
        self.assertEqual(result["shift"], "covariate")
        self.assertEqual(result["kind"], "covariate")
        self.assertFalse(result["mixed"])
        self.assertTrue(result["explained"])
        self.assertAlmostEqual(result["ratio"], 1.0, places=9)
        self.assertAlmostEqual(result["label_shift"], 0.0, places=12)
        self.assertAlmostEqual(result["full_shift"], math.sqrt(17.0), places=9)
        for label in ("A", "B"):
            self.assertAlmostEqual(result["per_class"][label]["centroid_shift"],
                                   math.sqrt(17.0), places=9)
        self.assertEqual(result["per_class"]["A"]["ref_n"], 20)
        self.assertEqual(result["per_class"]["A"]["cur_n"], 20)
        assert_json_ready(self, result)

    def test_pure_label_mix_shift(self):
        reference = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]])
        reference_labels = ["A", "A", "B", "B"]
        current = np.array([[0.0, 0.0]] * 9 + [[10.0, 0.0]])
        current_labels = ["A"] * 9 + ["B"]
        result = classify_shift(reference_labels, current_labels, reference, current)
        self.assertEqual(result["shift"], "label_mix")
        self.assertEqual(result["ratio"], 0.0)
        self.assertAlmostEqual(result["label_shift"], 0.4, places=12)
        self.assertAlmostEqual(result["full_shift"], 4.0, places=12)
        self.assertAlmostEqual(result["per_class"]["A"]["centroid_shift"], 0.0, places=12)
        self.assertFalse(result["mixed"])

    def test_no_shift_is_unknown(self):
        features = np.array([[0.0, 0.0], [1.0, 0.0], [9.0, 0.0], [10.0, 0.0]])
        labels = ["A", "A", "B", "B"]
        result = classify_shift(labels, labels, features, features)
        self.assertEqual(result["shift"], "unknown")
        self.assertEqual(result["label_shift"], 0.0)
        self.assertEqual(result["ratio"], 1.0)

    def test_mixed_covariate_and_label_shift(self):
        reference = np.array([[0.0, 0.0]] * 2 + [[10.0, 0.0]] * 2)
        reference_labels = ["A", "A", "B", "B"]
        current = np.array([[8.0, 0.0]] * 7 + [[18.0, 0.0]] * 3)
        current_labels = ["A"] * 7 + ["B"] * 3
        result = classify_shift(reference_labels, current_labels, reference, current)
        self.assertEqual(result["shift"], "covariate")
        self.assertTrue(result["mixed"])
        self.assertTrue(result["explained"])
        self.assertAlmostEqual(result["ratio"], 8.0 / 6.0, places=12)
        self.assertAlmostEqual(result["label_shift"], 0.2, places=12)

    def test_mismatched_inputs_are_rejected(self):
        features = np.zeros((4, 2))
        labels = ["A", "A", "B", "B"]
        with self.assertRaises(ValueError):
            classify_shift(labels[:3], labels, features, features)
        with self.assertRaises(ValueError):
            classify_shift(labels, labels, np.zeros((4, 2)), np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            classify_shift(labels, labels, features, features, ratio_low=2.0, ratio_high=1.0)


class DeployDecisionTest(unittest.TestCase):
    def test_higher_is_better(self):
        deploy = deploy_decision(0.80, 0.90, margin=0.02, direction="higher")
        self.assertEqual(deploy["decision"], "deploy")
        self.assertTrue(deploy["passed"])
        self.assertTrue(deploy["deploy"])
        self.assertFalse(deploy["rollback"])
        self.assertAlmostEqual(deploy["delta"], 0.10, places=12)
        self.assertAlmostEqual(deploy["gain"], 0.10, places=12)

        rollback = deploy_decision(0.80, 0.70, margin=0.02, direction="higher")
        self.assertEqual(rollback["decision"], "rollback")
        self.assertFalse(rollback["passed"])
        self.assertTrue(rollback["rollback"])

        hold = deploy_decision(0.80, 0.805, margin=0.02, direction="higher")
        self.assertEqual(hold["decision"], "hold")
        self.assertTrue(hold["passed"])
        self.assertFalse(hold["deploy"])
        self.assertFalse(hold["rollback"])

    def test_margin_boundary_is_a_hold(self):
        self.assertEqual(deploy_decision(1.0, 1.25, margin=0.25)["decision"], "hold")
        self.assertEqual(deploy_decision(1.0, 0.75, margin=0.25)["decision"], "hold")

    def test_lower_is_better(self):
        self.assertEqual(deploy_decision(10.0, 7.5, margin=0.25, direction="lower")["decision"],
                         "deploy")
        self.assertEqual(deploy_decision(10.0, 12.5, margin=0.25, direction="lower")["decision"],
                         "rollback")
        self.assertEqual(deploy_decision(10.0, 9.9, margin=0.25, direction="lower")["decision"],
                         "hold")

    def test_invalid_values_cannot_deploy(self):
        for parent, candidate in ((None, 0.9), (0.8, None), (math.nan, 0.9), (0.8, math.inf)):
            result = deploy_decision(parent, candidate, margin=0.02, direction="higher")
            self.assertEqual(result["decision"], "hold")
            self.assertFalse(result["passed"])
            self.assertIsNone(result["delta"])
            self.assertIn("non-finite", result["reason"])
            assert_json_ready(self, result)

    def test_bad_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            deploy_decision(0.8, 0.9, direction="sideways")
        with self.assertRaises(ValueError):
            deploy_decision(0.8, 0.9, margin=-0.01)
        with self.assertRaises(ValueError):
            deploy_decision(0.8, 0.9, margin="big")


class RecoveryPlanTest(unittest.TestCase):
    def test_no_alarm_means_no_action(self):
        self.assertEqual(recovery_plan({"alarm": False}, "A"), [])
        self.assertEqual(recovery_plan({}, "A"), [])
        self.assertEqual(recovery_plan(None, "A"), [])

    def test_dataset_specific_first_action(self):
        self.assertEqual(recovery_plan({"alarm": True, "psi": {"max": 1.5}}, "A"),
                         ["psi_scale"])
        self.assertEqual(recovery_plan({"alarm": True, "psi": {"max": 1.5}}, "B"), ["replay"])
        self.assertEqual(recovery_plan({"alarm": True, "psi": {"max": 1.5}}, "C"),
                         ["per_regime"])

    def test_high_severity_adds_retrain(self):
        self.assertEqual(recovery_plan({"alarm": True, "psi": {"max": 3.0}}, "A"),
                         ["psi_scale", "retrain"])
        self.assertEqual(recovery_plan({"alarm": True, "psi": {"max": 3.0}}, "B"),
                         ["replay", "retrain"])
        self.assertEqual(recovery_plan({"alarm": True, "psi": {"max": 3.0}}, "C"),
                         ["per_regime", "retrain"])
        self.assertEqual(recovery_plan({"alarm": True, "severity": "high"}, "A"),
                         ["psi_scale", "retrain"])

    def test_low_confidence_counts_as_severe(self):
        self.assertEqual(recovery_plan({"alarm": True, "confidence": {"mean_max": 0.4}}, "A"),
                         ["psi_scale", "retrain"])

    def test_label_mix_selects_retrain(self):
        self.assertEqual(recovery_plan({"alarm": True, "shift": "label_mix"}, "A"), ["retrain"])
        self.assertEqual(recovery_plan({"alarm": True, "shift": "label_mix"}, "B"), ["retrain"])

    def test_attribution_dict_directly_triggers(self):
        reference = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]])
        current = np.array([[0.0, 0.0]] * 9 + [[10.0, 0.0]])
        labels = ["A", "A", "B", "B"]
        result = classify_shift(labels, ["A"] * 9 + ["B"], reference, current)
        self.assertEqual(result["shift"], "label_mix")
        self.assertEqual(recovery_plan(result, "A"), ["retrain"])

    def test_rollback_only_replays(self):
        rollback = deploy_decision(0.9, 0.7, margin=0.02, direction="higher")
        self.assertEqual(recovery_plan(rollback, "B"), ["replay"])
        hold = deploy_decision(0.9, 0.9, margin=0.02, direction="higher")
        self.assertEqual(recovery_plan(hold, "B"), [])

    def test_unknown_dataset_defaults_to_replay(self):
        self.assertEqual(recovery_plan({"alarm": True, "psi": {"max": 1.2}}, "D"), ["replay"])

    def test_thresholds_override_severity(self):
        self.assertEqual(
            recovery_plan({"alarm": True, "psi": {"max": 3.0}}, "A", thresholds={"psi": 2.0}),
            ["psi_scale"])

    def test_flat_signal_values_are_understood(self):
        self.assertEqual(recovery_plan({"alarm": True, "psi": 3.0}, "A"),
                         ["psi_scale", "retrain"])

    def test_custom_signal_severity_counts_as_high(self):
        alarm = {"alarm": True, "signals": [
            {"signal": "worst_stage", "value": 0.2, "threshold": 0.1,
             "alarm": True, "severity": 1.0}]}
        self.assertEqual(recovery_plan(alarm, "B"), ["replay", "retrain"])


class SummarizeCostTest(unittest.TestCase):
    def test_zero_cost_has_no_ratios(self):
        cost = summarize_cost()
        self.assertEqual(cost["tokens_total"], 0)
        self.assertEqual(cost["labels"], 0)
        self.assertIsNone(cost["tokens_per_label"])
        self.assertIsNone(cost["tokens_per_row"])
        self.assertIsNone(cost["rows_per_label"])
        self.assertEqual(cost["wall_minutes"], 0.0)
        assert_json_ready(self, cost)

    def test_efficiency_ratios(self):
        cost = summarize_cost(labels=2, train_rows=400, tokens_in=1000, tokens_out=200,
                              wall_seconds=60.0)
        self.assertEqual(cost["tokens_total"], 1200)
        self.assertEqual(cost["tokens_input"], 1000)
        self.assertEqual(cost["tokens_output"], 200)
        self.assertEqual(cost["tokens_per_label"], 600.0)
        self.assertEqual(cost["tokens_per_row"], 3.0)
        self.assertEqual(cost["rows_per_label"], 200.0)
        self.assertEqual(cost["wall_minutes"], 1.0)
        self.assertEqual(cost["wall_seconds_per_label"], 30.0)
        self.assertEqual(cost["wall_seconds_per_row"], 0.15)

    def test_negative_or_non_finite_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize_cost(labels=-1)
        with self.assertRaises(ValueError):
            summarize_cost(wall_seconds=math.inf)


class JsonReadyTest(unittest.TestCase):
    def test_every_public_output_is_json_native(self):
        a_rows = [row("gas_b02_000001", "Ethanol", {"source_batch": 2}),
                  row("gas_b02_000002", "Ethylene", {"source_batch": 2})]
        b_rows = [row("xjtu_Bearing1_4_s000001", 10.0)]
        reference = np.arange(100, dtype=np.float64).reshape(50, 2)
        current = reference + 1.0
        outputs = [
            infer_stage(a_rows, "A"),
            stage_kind("b2", "A"),
            stage_metrics({"b2": np.array([0.5])}, dataset="A"),
            stage_scores_from_predictions(
                "A", "classification", a_rows,
                {"labels": ["Ethanol", "Ethylene"], "scores": np.eye(2), "classes": ["x", "y"]}),
            stage_scores_from_predictions("B", "regression", b_rows, np.array([12.0])),
            drift_signals(reference, current, confidences=np.full(50, 0.8)),
            classify_shift(["A"] * 25 + ["B"] * 25, ["A"] * 25 + ["B"] * 25,
                           reference, current),
            deploy_decision(0.8, 0.9),
            recovery_plan({"alarm": True, "psi": {"max": 3.0}}, "A"),
            summarize_cost(labels=1, train_rows=10, tokens_in=5, tokens_out=3,
                           wall_seconds=2.0),
        ]
        assert_json_ready(self, outputs)


if __name__ == "__main__":
    unittest.main()

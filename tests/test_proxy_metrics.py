"""Unit tests for the pure A-proxy metric helpers in tools/proxy_eval.py.

Synthetic labels and predictions only: no model checkpoints and no data files are
touched, so these tests run anywhere.
"""
import json
import unittest

from tools.proxy_eval import (CLASS_NAMES, accuracy, group_pairs, macro_f1,
                              per_batch_metrics, per_class_metrics, pooled_metrics,
                              split_summary)


class MacroF1Test(unittest.TestCase):
    def test_perfect_predictions(self):
        pairs = [("A", "A"), ("B", "B")]
        self.assertEqual(accuracy(pairs), 1.0)
        self.assertEqual(macro_f1(pairs), 1.0)

    def test_known_mixture(self):
        # A: actual 2 / predicted 1 / correct 1 -> 2/3
        # B: actual 2 / predicted 3 / correct 2 -> 4/5
        pairs = [("A", "A"), ("A", "B"), ("B", "B"), ("B", "B")]
        self.assertAlmostEqual(accuracy(pairs), 0.75, places=12)
        self.assertAlmostEqual(macro_f1(pairs), (2 / 3 + 4 / 5) / 2, places=12)

    def test_class_only_in_predictions_scores_zero(self):
        # F1(A)=2/3, F1(C)=0 (C is never a true label) -> macro 1/3.
        pairs = [("A", "A"), ("A", "C")]
        self.assertAlmostEqual(macro_f1(pairs), (2 / 3 + 0.0) / 2, places=12)

    def test_empty_pairs_rejected(self):
        with self.assertRaises(ValueError):
            macro_f1([])
        with self.assertRaises(ValueError):
            accuracy([])


class PerBatchTest(unittest.TestCase):
    def test_missing_class_is_not_averaged(self):
        # Like the real batch3/4/5/8: Toluene (cls6) never occurs in this batch.
        rows = [{"batch": 3, "answer": name} for name in
                ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone")]
        predictions = ["Ethylene", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone"]
        metrics = per_batch_metrics(rows, predictions)
        self.assertEqual(set(metrics), {"3"})
        entry = metrics["3"]
        self.assertEqual(set(entry), {"accuracy", "macro_f1", "n"})
        self.assertEqual(entry["n"], 5)
        self.assertAlmostEqual(entry["accuracy"], 4 / 5, places=12)
        # Ethanol 0, Ethylene 2/3, the other three 1.0: mean over the 5 present classes.
        expected = (0.0 + 2 / 3 + 1.0 + 1.0 + 1.0) / 5
        self.assertAlmostEqual(entry["macro_f1"], expected, places=12)
        # Averaging over the fixed six classes (6th = 0/0) would give 5/6 of this.
        self.assertNotAlmostEqual(entry["macro_f1"], expected * 5 / 6, places=6)

    def test_batches_are_scored_independently(self):
        rows = [{"batch": 3, "answer": "A"}, {"batch": 3, "answer": "A"},
                {"batch": 10, "answer": "B"}, {"batch": 10, "answer": "B"}]
        metrics = per_batch_metrics(rows, ["A", "A", "A", "B"])
        self.assertEqual(set(metrics), {"3", "10"})
        self.assertEqual(metrics["3"], {"accuracy": 1.0, "macro_f1": 1.0, "n": 2})
        # batch 10: one B kept, one B predicted A -> accuracy 0.5; A gets F1 0, B 2/3.
        self.assertAlmostEqual(metrics["10"]["accuracy"], 0.5, places=12)
        self.assertAlmostEqual(metrics["10"]["macro_f1"], (0.0 + 2 / 3) / 2, places=12)
        # Batch keys are strings, so the dict is the JSON shape already.
        self.assertEqual(json.loads(json.dumps(metrics))["10"]["n"], 2)

    def test_groups_override_and_length_checks(self):
        rows = [{"answer": "A"}, {"answer": "B"}]
        metrics = per_batch_metrics(rows, ["A", "B"], groups=[7, 7])
        self.assertEqual(set(metrics), {"7"})
        self.assertEqual(metrics["7"]["n"], 2)
        with self.assertRaises(ValueError):
            per_batch_metrics(rows, ["A"], groups=[7, 7])
        with self.assertRaises(ValueError):
            per_batch_metrics(rows, ["A", "B"])  # no batch field and no groups
        with self.assertRaises(ValueError):
            per_batch_metrics(rows, ["A", "B"], groups=[7])

    def test_group_pairs_matches_batch_metrics(self):
        rows = [{"batch": 3, "answer": "A"}, {"batch": 4, "answer": "B"}]
        grouped = group_pairs(rows, ["B", "B"])
        self.assertEqual(set(grouped), {3, 4})
        self.assertEqual(grouped[3], [("A", "B")])
        self.assertEqual(grouped[4], [("B", "B")])


class PerClassTest(unittest.TestCase):
    def test_f1_matches_known_values(self):
        rows = [{"answer": "Ethanol"}, {"answer": "Ethanol"}, {"answer": "Ethylene"}]
        predictions = ["Ethanol", "Ethylene", "Ethylene"]
        metrics = per_class_metrics(rows, predictions)
        self.assertEqual(list(metrics), ["Ethanol", "Ethylene"])  # CLASS_NAMES order
        self.assertAlmostEqual(metrics["Ethanol"], 2 / 3, places=12)
        self.assertAlmostEqual(metrics["Ethylene"], 2 / 3, places=12)

    def test_missing_classes_are_omitted_not_divided_by_zero(self):
        rows = [{"answer": "Ethanol"}, {"answer": "Ethylene"}]
        metrics = per_class_metrics(rows, ["Ethanol", "Ethylene"])
        self.assertEqual(set(metrics), {"Ethanol", "Ethylene"})
        for name in CLASS_NAMES:
            if name not in ("Ethanol", "Ethylene"):
                self.assertNotIn(name, metrics)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            per_class_metrics([], [])


class PooledTest(unittest.TestCase):
    def test_accuracy_and_macro(self):
        rows = [{"answer": "A"}, {"answer": "A"}, {"answer": "B"}]
        metrics = pooled_metrics(rows, ["A", "B", "B"])
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3, places=12)
        # F1(A)=2/3, F1(B)=2/3 -> mean 2/3.
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3, places=12)
        self.assertEqual(set(metrics), {"accuracy", "macro_f1"})

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            pooled_metrics([{"answer": "A"}], ["A", "A"])


class SplitSummaryTest(unittest.TestCase):
    def setUp(self):
        # tune b3-b6: b3 has one error, b5/b6 are perfect in truth but b6 is missed;
        # holdout b7-b10 is perfect.  Batches are scored on their own labels only.
        self.rows = [
            {"batch": 3, "answer": "A"}, {"batch": 3, "answer": "B"},
            {"batch": 4, "answer": "A"},
            {"batch": 5, "answer": "B"},
            {"batch": 6, "answer": "A"},
            {"batch": 7, "answer": "B"},
            {"batch": 8, "answer": "A"},
            {"batch": 10, "answer": "B"},
        ]
        self.predictions = ["A", "A", "A", "B", "B", "B", "A", "B"]

    def test_split_boundaries_and_scores(self):
        per_batch = per_batch_metrics(self.rows, self.predictions)
        pairs_by_batch = group_pairs(self.rows, self.predictions)
        summary = split_summary(per_batch, pairs_by_batch)
        self.assertEqual(set(summary), {"tune_b3_6", "holdout_b7_10"})
        tune, holdout = summary["tune_b3_6"], summary["holdout_b7_10"]
        self.assertEqual(set(tune), {"accuracy", "macro_f1", "n"})
        # tune = b3,b4,b5,b6 = 5 rows (b6 misclassified, b3 one error).
        self.assertEqual(tune["n"], 5)
        self.assertAlmostEqual(tune["accuracy"], 3 / 5, places=12)
        # F1(A)=2/3, F1(B)=1/2 -> macro 7/12; b7-b10 is not part of this split.
        self.assertAlmostEqual(tune["macro_f1"], (2 / 3 + 1 / 2) / 2, places=12)
        # holdout = b7,b8,b10 = 3 perfect rows.
        self.assertEqual(holdout["n"], 3)
        self.assertEqual(holdout["accuracy"], 1.0)
        self.assertEqual(holdout["macro_f1"], 1.0)

    def test_metric_only_aggregation_is_n_weighted(self):
        # Without per-row pairs the accuracy is still exact; macro-F1 is n-weighted.
        per_batch = {"3": {"accuracy": 0.5, "macro_f1": 0.5, "n": 1},
                     "4": {"accuracy": 1.0, "macro_f1": 1.0, "n": 1},
                     "5": {"accuracy": 1.0, "macro_f1": 1.0, "n": 1},
                     "6": {"accuracy": 0.0, "macro_f1": 0.0, "n": 1},
                     "7": {"accuracy": 1.0, "macro_f1": 1.0, "n": 2}}
        summary = split_summary(per_batch)
        self.assertAlmostEqual(summary["tune_b3_6"]["accuracy"], 2.5 / 4, places=12)
        self.assertAlmostEqual(summary["tune_b3_6"]["macro_f1"], 2.5 / 4, places=12)
        self.assertAlmostEqual(summary["holdout_b7_10"]["accuracy"], 1.0, places=12)
        self.assertAlmostEqual(summary["holdout_b7_10"]["macro_f1"], 1.0, places=12)

    def test_batches_outside_the_split_are_ignored(self):
        per_batch = {"2": {"accuracy": 0.0, "macro_f1": 0.0, "n": 3},
                     "3": {"accuracy": 1.0, "macro_f1": 1.0, "n": 1},
                     "7": {"accuracy": 0.0, "macro_f1": 0.0, "n": 1}}
        summary = split_summary(per_batch)
        self.assertEqual(summary["tune_b3_6"]["n"], 1)
        self.assertEqual(summary["tune_b3_6"]["macro_f1"], 1.0)
        self.assertEqual(summary["holdout_b7_10"]["n"], 1)
        self.assertEqual(summary["holdout_b7_10"]["macro_f1"], 0.0)
        self.assertEqual(summary["tune_b3_6"]["accuracy"], 1.0)

    def test_empty_split_reports_none(self):
        summary = split_summary({})
        for key in ("tune_b3_6", "holdout_b7_10"):
            self.assertEqual(summary[key], {"accuracy": None, "macro_f1": None, "n": 0})

    def test_tolerates_json_round_tripped_keys(self):
        per_batch = json.loads(json.dumps(
            {"3": {"accuracy": 1.0, "macro_f1": 1.0, "n": 2},
             "7": {"accuracy": 0.0, "macro_f1": 0.0, "n": 2}}))
        pairs_by_batch = json.loads(json.dumps(
            {"3": [["A", "A"], ["B", "B"]], "7": [["A", "B"], ["B", "A"]]}))
        summary = split_summary(per_batch, pairs_by_batch)
        self.assertEqual(summary["tune_b3_6"]["n"], 2)
        self.assertEqual(summary["tune_b3_6"]["macro_f1"], 1.0)
        self.assertAlmostEqual(summary["holdout_b7_10"]["macro_f1"], 0.0, places=12)


if __name__ == "__main__":
    unittest.main()

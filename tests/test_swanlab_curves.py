"""Check that the exporters preserve distinct, measured curve points."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.log_experiments import session_curve_points
from tools.log_final_curves import candidates
from tools.log_swanlab import epoch_points, history_curves, round_curve_runs


class SwanLabCurvesTest(unittest.TestCase):
    def test_epoch_curves_keep_candidate_metrics_distinct(self):
        curves = {
            "larger-rmse": [{"epoch": 5, "loss": 0.8, "lr": 0.01, "validation": {"rmse": 80}}],
            "smaller-rmse": [{"epoch": 5, "loss": 0.2, "lr": 0.02, "validation": {"rmse": 20}}],
        }
        config = {"selected": "parent", "measured": {"larger-rmse": {"rmse": 80}, "smaller-rmse": {"rmse": 20}}}
        self.assertEqual(epoch_points(curves, config, "rmse"), [(5, {
            "exp/larger-rmse/train/loss": 0.8, "exp/larger-rmse/train/lr": 0.01,
            "exp/larger-rmse/validation/rmse": 80,
            "train/loss": 0.2, "train/lr": 0.02, "validation/rmse": 20,
        })])

    def test_session_curve_picks_one_candidate_per_round(self):
        weaker = {"round": 2, "val": 12, "val_before": 15, "proxy": 8}
        better = {"round": 2, "val": 9, "val_before": 12, "proxy": 20}
        rows = [weaker, {"round": 1, "val": 16}, better]
        points = dict(session_curve_points("B", rows))
        self.assertEqual(list(points), [1, 2])
        self.assertEqual(points[2], {"validation/rmse": 9, "validation/delta": -3, "proxy/rmse": 20})
        self.assertEqual(dict(session_curve_points("A", [weaker, better]))[2]["proxy/macro_f1"], 8)

    def test_direct_run_with_uploaded_history_and_retained_parent(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "A" / "round-01" / "uploaded-u0"
            directory.mkdir(parents=True)
            row = {"epoch": 21, "loss": 0.5, "validation": {"macro_f1": 0.8}}
            (directory / "history.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            rounds = [
                {"round_index": 1, "parent_id": "baseline", "parent": {"macro_f1": 0.7},
                 "record": {"selected_artifact_id": "new", "configuration": {
                     "results": [{"artifact_id": "new", "name": "job"}]}},
                 "candidates": [{"id": "new", "recipe": "job", "scores": {"macro_f1": 0.8}}]},
                {"round_index": 2, "parent_id": "new", "parent": {"macro_f1": 0.8},
                 "record": {"selected_artifact_id": "new"}, "candidates": []},
            ]
            (root / "A" / "summary.json").write_text(json.dumps({"rounds": rounds, "final": {"macro_f1": 0.8}}),
                                                    encoding="utf-8")
            [found] = candidates(root)
            self.assertEqual(found["history_path"], directory / "history.jsonl")
            self.assertEqual(history_curves(directory.parent, {"job": {"macro_f1": 0.8}}), {"job": [row]})
            [(_, _, steps)] = round_curve_runs(root)
            self.assertEqual([(step, values["round/selected/macro_f1"]) for step, values in steps],
                             [(0, 0.7), (1, 0.8), (2, 0.8)])
            self.assertNotIn("round/best_candidate/macro_f1", steps[-1][1])


if __name__ == "__main__":
    unittest.main()

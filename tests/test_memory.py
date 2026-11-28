"""Bounded memory tests: recent/summary split, facts, deterministic rebuild, size cap."""
import json
import unittest

from app.memory import compact_history, compact_history_v2, select_facts


def record(round_index, selected, results):
    return {"round_index": round_index,
            "configuration": {"selected": selected, "kept_parent": False, "results": results}}


def result(name, measured, job=None, artifact_id=None):
    return {"name": name, "measured": measured, "artifact_id": artifact_id or f"A-r01-c1-{name}",
            "job": job or {"name": name, "init": "baseline", "prep": "robust", "epochs": 10, "lr": 0.003}}


class MemoryTest(unittest.TestCase):
    def history(self):
        return [
            record(1, "j1", [result("j1", 0.72), result("j2", 0.70)]),
            record(2, "j3", [result("j3", 0.73, {"name": "j3", "init": "baseline", "prep": "log_robust",
                                                "epochs": 10, "lr": 0.003})]),
            record(3, "j4", [result("j4", 0.71)]),
            record(4, "j5", [result("j5", 0.74)]),
        ]

    def test_recent_and_summary_split(self):
        memory = compact_history(self.history(), "macro_f1", recent=2, max_rows=8)
        self.assertEqual([row["round"] for row in memory["recent"]], [3, 4])
        self.assertEqual([row["round"] for row in memory["summary"]], [1, 2])
        self.assertEqual(memory["rounds"], 4)
        self.assertEqual(memory["memory"]["mode"], "compact")

    def test_facts_include_best_round_and_config(self):
        memory = compact_history(self.history(), "macro_f1")
        best = next(fact for fact in memory["facts"] if fact["kind"] == "best")
        self.assertEqual(best["round"], 4)
        self.assertAlmostEqual(best["value"], 0.74)
        self.assertEqual(best["job"]["name"], "j5")

    def test_noop_and_repeat_facts(self):
        history = [
            record(1, "a", [result("a", 0.70, {"name": "a", "prep": "robust", "epochs": 10}),
                            result("b", 0.70, {"name": "b", "prep": "robust", "epochs": 20})]),
            record(2, "a", [result("a", 0.70, {"name": "a", "prep": "robust", "epochs": 10})]),
        ]
        facts = select_facts(history, "macro_f1")
        kinds = {fact["kind"] for fact in facts}
        self.assertIn("noop_candidates", kinds)
        self.assertIn("repeated_configs", kinds)

    def test_deterministic_and_bounded(self):
        history = [record(index, f"j{index}", [result(f"j{index}-{n}", 0.70 + n / 1000)
                                               for n in range(20)]) for index in range(1, 6)]
        first = compact_history(history, "macro_f1", max_chars=4000)
        second = compact_history(history, "macro_f1", max_chars=4000)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertLessEqual(len(json.dumps(first, ensure_ascii=False)), 4000 + 200)
        self.assertLess(len(first["summary"]), 5)

    def test_rmse_direction(self):
        history = [record(1, "a", [result("a", 300.0)]), record(2, "b", [result("b", 250.0)])]
        best = next(fact for fact in compact_history(history, "rmse")["facts"] if fact["kind"] == "best")
        self.assertEqual(best["round"], 2)


class MemoryV2Test(unittest.TestCase):
    def record(self, round_index, sha, rows, measured, changed=False):
        artifact_id = f"A-r{round_index:02d}"
        return {
            "id": f"r{round_index}", "round_index": round_index,
            "reason": f"round {round_index} reason",
            "configuration": {
                "selected": artifact_id, "action": "explore", "data_changed": changed,
                "data_fingerprint": {"train": {"rows": rows, "sha256": sha},
                                     "validation": {"rows": rows + 500, "sha256": f"v{sha}"}},
                "results": [{"name": "job", "artifact_id": artifact_id, "measured": measured,
                             "job": {"name": "job", "epochs": 1}}],
            },
        }

    def setUp(self):
        self.history = [self.record(1, "aa", 445, 0.70), self.record(2, "aa", 445, 0.72),
                        self.record(3, "bb", 952, 0.80, changed=True),
                        self.record(4, "bb", 952, 0.82)]

    def test_stage_journal_groups_by_data_fingerprint(self):
        memory = compact_history_v2(self.history, "macro_f1")
        self.assertEqual(len(memory["stages"]), 2)
        first, second = memory["stages"]
        self.assertEqual(first["rounds"], [1, 2])
        self.assertEqual(second["rounds"], [3, 4])
        self.assertEqual(second["selected"], "A-r04")
        self.assertAlmostEqual(second["measured"], 0.82)
        self.assertEqual(second["data_changed_rounds"], [3])

    def test_decision_log_and_drift_timeline(self):
        memory = compact_history_v2(self.history, "macro_f1")
        self.assertEqual([row["round"] for row in memory["decisions"]], [2, 3, 4])
        self.assertEqual(memory["decisions"][-1]["selected"], "A-r04")
        self.assertEqual(memory["drift"][-1]["train_sha"], "bb")
        self.assertEqual(memory["memory"]["mode"], "compact-v2")

    def test_v2_is_bounded(self):
        memory = compact_history_v2(self.history, "macro_f1", max_chars=1200)
        self.assertLessEqual(len(json.dumps(memory, ensure_ascii=False)), 1200)
        self.assertEqual(compact_history(self.history, "macro_f1")["memory"]["mode"], "compact")


if __name__ == "__main__":
    unittest.main()

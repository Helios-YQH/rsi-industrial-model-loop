"""Integration test: run_abc_tests attaches manifest/index/published subset to a run dir."""
import json
import os
import tempfile
from pathlib import Path
import unittest

from tools import registry, run_abc_tests


def make_run(root, job="job-x"):
    run = root / "run-01"
    dataset = run / "A"
    candidate = dataset / "round-01" / "work" / "experiments" / job / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "checkpoint.npz").write_bytes(b"checkpoint")
    summary = {
        "dataset": "A",
        "final": {"accuracy": 0.8, "macro_f1": 0.7},
        "rounds": [{
            "round_index": 1,
            "parent": {"accuracy": 0.7, "macro_f1": 0.6},
            "record": {"selected_artifact_id": f"A-r01-c1-{job}",
                       "configuration": {"jobs": [{"name": job}],
                                         "results": [{"name": job, "local": 0.7, "measured": 0.7,
                                                      "artifact_id": f"A-r01-c1-{job}",
                                                      "job": {"name": job}}]}},
            "candidates": [],
        }],
    }
    (dataset / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (dataset / "proxy_gate.json").write_text(json.dumps(
        {"dataset": "A", "metric": "macro_f1", "higher_is_better": True,
         "floor": {"score": 0.6412}, "best": {"score": 0.64, "final_recommendation": "floor"}}),
        encoding="utf-8")
    return run


class RunRegistryIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.results_root = self.root / "results"
        self.previous_root = os.environ.get("CONTEST_RESULTS_ROOT")
        os.environ["CONTEST_RESULTS_ROOT"] = str(self.results_root)
        self.run_dir = make_run(self.root)

    def tearDown(self):
        if self.previous_root is None:
            os.environ.pop("CONTEST_RESULTS_ROOT", None)
        else:
            os.environ["CONTEST_RESULTS_ROOT"] = self.previous_root
        self.temporary.cleanup()

    def test_register_run_writes_manifest_index_and_published_subset(self):
        record, published = run_abc_tests.register_run(self.run_dir, model="m", command="cmd")
        self.assertTrue((self.run_dir / "manifest.json").is_file())
        self.assertEqual(record["run_id"], "run-01")
        self.assertEqual(record["datasets"]["A"]["final"], 0.7)
        self.assertAlmostEqual(record["datasets"]["A"]["proxy"], 0.64)
        self.assertEqual(len(record["datasets"]["A"]["artifact_sha256"]), 64)
        files = published["files"]
        self.assertIn("A/summary.json", files)
        self.assertIn("A/proxy_gate.json", files)
        self.assertFalse(any(str(name).endswith(".npz") for name in files))

    def test_register_is_idempotent(self):
        run_abc_tests.register_run(self.run_dir, model="m", command="cmd")
        run_abc_tests.register_run(self.run_dir, model="m", command="cmd")
        self.assertEqual(len(registry.read_index()), 1)
        self.assertEqual(len(list((self.results_root / "published").glob("run-01"))), 1)

    def test_write_manifest_keeps_created_timestamp(self):
        first = registry.write_manifest(self.run_dir, tag="run-01", model="m")
        second = registry.write_manifest(self.run_dir, tag="run-01", model="m", status="finished")
        self.assertEqual(first["created"], second["created"])
        self.assertEqual(second["status"], "finished")


if __name__ == "__main__":
    unittest.main()

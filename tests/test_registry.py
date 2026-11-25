"""Run registry and SwanLab dedupe tests.

Everything runs under a temporary directory and passes explicit paths, so the
real ``runs/`` and ``results/`` trees are never touched.
"""
import json
from pathlib import Path
import os
import tempfile
import unittest
from unittest import mock

from tools import log_experiments, log_final_curves, log_final_runs, registry

#: gitignored scratch space; the system temp dir may be unwritable in sandboxes
SCRATCH = Path(__file__).resolve().parents[1] / "_tmp"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_bytes(path, payload=b"x"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


class RegistryTest(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.tmp = Path(self._temporary.name).resolve()
        self.runs = self.tmp / "runs"
        self.index = self.tmp / "results" / "index.jsonl"

    def tearDown(self):
        self._temporary.cleanup()

    # -- run directories / manifest -------------------------------------

    def test_manifest_fields(self):
        with mock.patch.dict(os.environ, {"CONTEST_MAX_OUTPUT_TOKENS": "321",
                                          "PYTRIO_MODEL": "Qwen/Qwen3.8-27B"}):
            run_dir = registry.new_run_dir("unit test/ü", self.runs,
                                           datasets=["A", "B"],
                                           command="python -m tools.run_local_harness --datasets A B")
        self.assertTrue(run_dir.is_dir())
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        for key in ("schema", "run_id", "tag", "path", "status", "started", "finished",
                    "git_sha", "dirty", "command", "model", "max_output_tokens",
                    "datasets", "python_version"):
            self.assertIn(key, manifest)
        self.assertEqual(manifest["run_id"], run_dir.name)
        self.assertEqual(manifest["tag"], "unit-test")
        self.assertRegex(run_dir.name, r"^\d{8}T\d{6}Z-unit-test-[A-Za-z0-9._-]+$")
        self.assertTrue(run_dir.name.endswith("-" + manifest["git_short"]))
        self.assertEqual(manifest["datasets"], ["A", "B"])
        self.assertEqual(manifest["max_output_tokens"], 321)
        self.assertEqual(manifest["model"], "Qwen/Qwen3.8-27B")
        self.assertEqual(manifest["command"], "python -m tools.run_local_harness --datasets A B")
        self.assertEqual(manifest["finished"], None)
        self.assertEqual(manifest["status"], "running")
        self.assertTrue(manifest["python_version"])
        self.assertIsInstance(manifest["dirty"], (bool, type(None)))
        # run ids are unique even within the same UTC second
        other = registry.new_run_dir("unit test/ü", self.runs)
        self.assertNotEqual(other.name, run_dir.name)
        self.assertNotEqual(manifest["path"], "")
        self.assertNotIn(" ", run_dir.name)

    def test_finish_run_index_is_idempotent(self):
        first = registry.new_run_dir("idx", self.runs)
        second = registry.new_run_dir("idx", self.runs)
        registry.finish_run(first, {"A": {"final": 0.7382, "proxy": 0.6176,
                                          "artifact_sha256": "a" * 64}},
                           index_file=self.index)
        registry.finish_run(second, {"B": {"final": 250.7673}}, index_file=self.index)
        self.assertEqual(len(registry.read_index(self.index)), 2)

        # finishing the same run again updates its single line instead of appending
        record = registry.finish_run(
            first,
            {"A": {"final": 0.7426, "balanced": 0.71, "artifact_sha256": "b" * 64},
             "C": {"final": 46.0984}},
            index_file=self.index,
            swanlab={"experiment": "A-run-01", "url": "https://swanlab.cn/example"},
        )
        records = registry.read_index(self.index)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["run_id"], first.name)  # order preserved
        self.assertEqual(records[1]["run_id"], second.name)
        self.assertEqual(len(read_jsonl(self.index)), 2)

        for key in ("run_id", "path", "tag", "git_sha", "dirty", "model", "started",
                    "finished", "datasets", "swanlab"):
            self.assertIn(key, record)
        self.assertEqual(record["datasets"]["A"]["final"], 0.7426)
        self.assertEqual(record["datasets"]["A"]["balanced"], 0.71)
        self.assertEqual(record["datasets"]["A"]["artifact_sha256"], "b" * 64)
        self.assertIsNone(record["datasets"]["C"]["proxy"])
        self.assertEqual(record["swanlab"]["experiment"], "A-run-01")
        self.assertGreaterEqual(record["finished"], record["started"])

        manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "finished")
        self.assertEqual(manifest["finished"], record["finished"])

        found = registry.find_run(first.name, index_file=self.index)
        self.assertEqual(found["datasets"]["A"]["final"], 0.7426)
        self.assertIsNone(registry.find_run("missing-run", index_file=self.index))

    def test_finish_run_requires_manifest(self):
        empty = self.tmp / "not-a-run"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            registry.finish_run(empty, {"A": 1.0}, index_file=self.index)

    def test_index_preserves_unparsable_lines(self):
        self.index.parent.mkdir(parents=True, exist_ok=True)
        self.index.write_text("not json\n", encoding="utf-8")
        run_dir = registry.new_run_dir("broken", self.runs)
        registry.finish_run(run_dir, {"A": 1.0}, index_file=self.index)
        lines = [line for line in self.index.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], "not json")
        self.assertEqual(len(registry.read_index(self.index)), 1)

    # -- best artifact pointer ------------------------------------------

    def test_update_best_stores_pointer_only(self):
        artifact = self.tmp / "checkpoints" / "A-r09" / "checkpoint.npz"
        write_bytes(artifact, b"checkpoint-bytes")
        best = self.tmp / "best"
        meta = registry.update_best("A", artifact, {"macro_f1": 0.7382, "balanced": 0.6176},
                                    "c" * 64, run_id="20261124T000000Z-a-abc1234", root=best)
        stored = json.loads((best / "A" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(stored, meta)
        self.assertEqual(stored["dataset"], "A")
        self.assertEqual(stored["run_id"], "20261124T000000Z-a-abc1234")
        self.assertTrue(stored["artifact_path"].endswith("A-r09/checkpoint.npz"))
        self.assertEqual(stored["artifact_sha256"], "c" * 64)
        self.assertEqual(stored["metrics"]["macro_f1"], 0.7382)
        # pointer only: no checkpoint and no other file is written into best/
        self.assertEqual([path.name for path in best.rglob("*") if path.is_file()], ["meta.json"])

    # -- publishing -----------------------------------------------------

    def test_publish_copies_summaries_not_checkpoints(self):
        run_dir = registry.new_run_dir("publish", self.runs)
        write_json(run_dir / "A" / "summary.json", {"rounds": []})
        write_json(run_dir / "summaries" / "run-01-A.json", {"value": 0.7382})
        (run_dir / "trajectory-run-01.md").write_text("# trace\n", encoding="utf-8")
        write_json(run_dir / "health.json", {"ok": True})
        write_bytes(run_dir / "checkpoint.npz", b"big")
        write_bytes(run_dir / "A" / "round-01" / "work" / "experiments" / "cand" / "candidate" / "checkpoint.npz")
        (run_dir / "A" / "round-01" / "work" / "experiments" / "cand" / "candidate" / "history.jsonl").write_text(
            "{}\n", encoding="utf-8")
        write_json(run_dir / "A" / "round-01" / "protocol.json", {"protocol": "x"})
        (run_dir / "A" / "round-01" / "record.json").write_text("{}\n", encoding="utf-8")
        (run_dir / "A" / "trajectory-notes.md").write_text("not published\n", encoding="utf-8")

        published = registry.publish_run(run_dir, published_root=self.tmp / "published")
        destination = self.tmp / "published" / run_dir.name
        self.assertEqual(Path(published["dest"]).resolve(), destination.resolve())
        self.assertEqual(published["run_id"], run_dir.name)
        expected = {
            "manifest.json",
            "A/summary.json",
            "summaries/run-01-A.json",
            "trajectory-run-01.md",
            "A/trajectory-notes.md",
            "health.json",
        }
        self.assertEqual(set(published["files"]), expected)
        self.assertEqual({path.relative_to(destination).as_posix()
                          for path in destination.rglob("*") if path.is_file()}, expected)
        for relative in published["files"]:
            lowered = relative.lower()
            self.assertFalse(lowered.endswith((".npz", ".pt", ".pth", ".ckpt", ".bin")))
            self.assertNotIn("checkpoint", lowered)
            self.assertNotIn("protocol", lowered)
            self.assertFalse(lowered.endswith("history.jsonl"))

        # publishing twice overwrites, it does not duplicate or add files
        again = registry.publish_run(run_dir, published_root=self.tmp / "published")
        self.assertEqual(again["files"], published["files"])

    # -- dedupe keys ----------------------------------------------------

    def test_dedupe_keys_are_stable(self):
        job_a = {"name": "j", "lr": 0.003, "epochs": 150, "prep": "robust",
                 "nested": {"b": 1, "a": 2}}
        job_b = {"nested": {"a": 2, "b": 1}, "prep": "robust", "epochs": 150,
                 "lr": 0.003, "name": "j"}
        key = registry.dedupe_key("experiments", {"dataset": "A", "job": job_a})
        self.assertEqual(key, registry.dedupe_key("experiments", {"job": job_b, "dataset": "A"}))
        self.assertRegex(key, r"^[0-9a-f]{16}$")
        self.assertNotEqual(key, registry.dedupe_key("experiments", {"dataset": "A", "job": {**job_a, "lr": 0.004}}))
        self.assertNotEqual(key, registry.dedupe_key("other-tool", {"dataset": "A", "job": job_a}))

        record_a = {"dataset": "A", "session": 1, "round": 1, "name": "j", "job": job_a, "val": 0.7}
        record_b = {"job": job_b, "name": "j", "round": 1, "session": 1, "dataset": "A", "val": 0.7}
        self.assertEqual(log_experiments.experiment_key(record_a), log_experiments.experiment_key(record_b))
        self.assertNotEqual(log_experiments.experiment_key(record_a),
                            log_experiments.experiment_key({**record_a, "job": {**job_a, "lr": 0.004}}))
        self.assertEqual(log_experiments.record_key(record_a), log_experiments.record_key(record_b))

        self.assertEqual(log_final_curves.curve_key("run-01", "A", 3, job_a),
                         log_final_curves.curve_key("run-01", "A", 3, job_b))
        self.assertNotEqual(log_final_curves.curve_key("run-01", "A", 3, job_a),
                            log_final_curves.curve_key("run-01", "A", 4, job_a))
        self.assertEqual(log_final_runs.final_run_key("run-01", "A", "A-r01-c1"),
                         log_final_runs.final_run_key("run-01", "A", "A-r01-c1"))
        self.assertNotEqual(log_final_runs.final_run_key("run-01", "A", "A-r01-c1"),
                            log_final_runs.final_run_key("run-02", "A", "A-r01-c1"))
        self.assertNotEqual(log_final_runs.final_run_key("run-01", "A", "A-r01-c1"),
                            log_final_runs.final_run_key("run-01", "B", "A-r01-c1"))

    # -- shared SwanLab dedupe ledger -----------------------------------

    def test_import_ledger_is_append_only_and_idempotent(self):
        ledger = self.tmp / "swanlab-import" / "index.jsonl"
        self.assertFalse(ledger.exists())
        self.assertEqual(registry.load_import_index(ledger), {})
        first = registry.mark_imported("k1", "A-s01-r01-x", path=ledger,
                                       url="https://swanlab.cn/@u/p/runs/1")
        second = registry.mark_imported("k1", "A-s01-r01-x", path=ledger)
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"key", "run_name", "logged_at", "url"})
        self.assertEqual(len(read_jsonl(ledger)), 1)
        registry.mark_imported("k2", "A-s01-r02-y", path=ledger)
        entries = registry.load_import_index(ledger)
        self.assertEqual(set(entries), {"k1", "k2"})
        self.assertEqual(len(read_jsonl(ledger)), 2)
        self.assertTrue(registry.is_imported("k1", path=ledger))
        self.assertFalse(registry.is_imported("missing", path=ledger))
        # read-only compatibility with the old JSON-object index files
        legacy = self.tmp / "legacy-final-A.json"
        legacy.write_text(json.dumps({"2e60042e32825e4f": {"url": "u", "name": "A-s01-r01-x"}}),
                          encoding="utf-8")
        self.assertIn("2e60042e32825e4f", registry.load_import_index(legacy))

    def test_results_root_can_be_redirected(self):
        alternate = self.tmp / "alt-results"
        with mock.patch.dict(os.environ, {"CONTEST_RESULTS_ROOT": str(alternate)}):
            self.assertEqual(registry.results_root(), alternate)
            self.assertEqual(registry.index_path(), alternate / "index.jsonl")
            self.assertEqual(registry.import_index_path(),
                             alternate / "swanlab-import" / "index.jsonl")


if __name__ == "__main__":
    unittest.main()

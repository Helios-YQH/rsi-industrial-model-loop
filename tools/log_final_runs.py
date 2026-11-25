"""Log final ABC Qwen27B test runs to SwanLab (one run per round candidate).

    python -m tools.log_final_runs --root results/final-qwen27b

Reads results/<root>/run-XX/<dataset>/summary.json (the local host format) and logs
every measured candidate, so the final tests are auditable next to the optimizer runs.

Idempotence: a candidate is skipped (with a printed reason) when its legacy
per-dataset index already has it or when the shared ledger
``results/swanlab-import/index.jsonl`` already records its stable
``run_id + dataset + artifact_id`` key.  Re-running the tool therefore never
creates duplicate SwanLab runs, and an all-skipped run does not need an API key.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import log_experiments, registry  # noqa: E402  (after the sys.path fix above)

METRIC = {"A": "macro_f1", "B": "rmse", "C": "rmse"}


def build_entries(run_root):
    """Return ``[(record, {"run_id", "artifact_id"})]`` for every measured candidate.

    ``record`` keeps exactly the legacy payload (what used to be written to
    ``trajectory.jsonl``); the run/artifact ids live beside it for dedupe keys.
    """
    entries = []
    for run_dir in sorted(Path(run_root).glob("run-*")):
        try:
            run_number = int(run_dir.name.split("-")[1])
        except (IndexError, ValueError):
            run_number = 0
        for dataset in ("A", "B", "C"):
            summary = run_dir / dataset / "summary.json"
            if not summary.is_file():
                continue
            data = json.loads(summary.read_text(encoding="utf-8"))
            rounds = data.get("rounds", [])
            for entry in rounds:
                record = entry.get("record") or {}
                configuration = record.get("configuration") or {}
                jobs = {job.get("name"): job for job in configuration.get("jobs") or []}
                parent = (configuration.get("parent") or {}).get("metric") or entry.get("parent")
                if isinstance(parent, dict):
                    parent = parent.get(METRIC[dataset])
                for candidate in entry.get("candidates") or []:
                    scores = candidate.get("scores") or {}
                    entries.append((
                        {
                            "dataset": dataset, "session": run_number,
                            "round": entry.get("round_index"), "name": candidate.get("recipe") or candidate.get("id"),
                            "job": jobs.get(candidate.get("recipe")) or {"id": candidate.get("id")},
                            "val": scores.get(METRIC[dataset]),
                            "val_before": parent,
                            "parent": configuration.get("parent", {}).get("artifact_id") if isinstance(configuration.get("parent"), dict) else None,
                        },
                        {"run_id": run_dir.name, "artifact_id": candidate.get("id") or candidate.get("artifact_id")},
                    ))
    return [(record, meta) for record, meta in entries if record["val"] is not None]


def build_records(run_root):
    """Legacy API: the raw records (also what is written to trajectory.jsonl)."""
    return [record for record, _meta in build_entries(run_root)]


def final_run_key(run_id, dataset, artifact_id):
    """Stable shared-ledger key: one final-run candidate is one SwanLab run."""
    return registry.dedupe_key("final-runs", str(run_id), str(dataset), artifact_id)


def _legacy_index(dataset):
    return ROOT / "results/swanlab-import" / f"final-{dataset}.json"


def _legacy_keys(dataset):
    path = _legacy_index(dataset)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _swanlab_name(record):
    return (f"{record['dataset']}-s{int(record.get('session', 0)):02d}-"
            f"r{int(record.get('round', 0)):02d}-{record['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=["A", "B", "C"])
    args = parser.parse_args()
    root = (ROOT / args.root).resolve() if not args.root.is_absolute() else args.root
    entries = build_entries(root)
    records = [record for record, _meta in entries]
    root.mkdir(parents=True, exist_ok=True)
    path = root / "trajectory.jsonl"
    path.write_text("".join(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records),
                    encoding="utf-8")

    imported = registry.load_import_index()
    per_dataset = {}
    pending_total = 0
    for dataset in args.datasets:
        subset = [(record, meta) for record, meta in entries if record["dataset"] == dataset]
        if not subset:
            continue
        shard = root / f"trajectory-{dataset}.jsonl"
        shard.write_text("".join(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                                 for record, _meta in subset), encoding="utf-8")
        legacy = _legacy_keys(dataset)
        legacy_path = _legacy_index(dataset)
        pending = []
        for record, meta in subset:
            shared_key = final_run_key(meta["run_id"], dataset, meta["artifact_id"])
            legacy_key = log_experiments.record_key(record)
            if legacy_key in legacy:
                print(f"skip {_swanlab_name(record)}: already logged ({legacy_key} in {legacy_path.name})",
                      flush=True)
                continue
            if shared_key in imported:
                print(f"skip {_swanlab_name(record)}: already logged ({shared_key} in swanlab-import/index.jsonl)",
                      flush=True)
                continue
            pending.append((record, meta, shared_key))
        per_dataset[dataset] = pending
        pending_total += len(pending)

    if not pending_total:
        print(f"records={len(records)} new=0 root={root}")
        return
    if not os.environ.get("SWANLAB_API_KEY"):
        parser.error("SWANLAB_API_KEY is required")
    for dataset in args.datasets:
        pending = per_dataset.get(dataset) or []
        if not pending:
            continue
        env = dict(os.environ, CONTEST_SWANLAB_INDEX=str(ROOT / "results/swanlab-import" / f"final-{dataset}.json"))
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "tools.log_experiments",
                        "--records", str(root / f"trajectory-{dataset}.jsonl"), "--workspace", "Helios-YQH",
                        "--project", "Beijing_AI_contest"], cwd=ROOT, env=env, check=True)
        for record, _meta, shared_key in pending:
            registry.mark_imported(shared_key, _swanlab_name(record), url=None)
    print(f"records={len(records)} new={pending_total} root={root}")


if __name__ == "__main__":
    main()

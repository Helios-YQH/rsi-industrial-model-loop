"""Log per-epoch training curves of the final Qwen27B runs to SwanLab.

Each newly selected candidate is logged with its recorded epoch-level validation
metric and training loss. The root can be a single Harness run or a campaign:

    python -m tools.log_final_curves --root results/final-qwen27b

A selected candidate is logged once: the legacy ``final-curves.json`` index and the
shared ``results/swanlab-import/index.jsonl`` ledger are both checked, the latter
keyed by a stable hash of ``run_id + dataset + round + job``.  Repeated invocations
skip already logged curves and print why; swanlab is imported lazily and the API key
is only required when a curve actually needs logging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import registry  # noqa: E402  (after the sys.path fix above)
from tools.swanlab_history import METRIC, candidate_history, read_history  # noqa: E402

INDEX = ROOT / "results/swanlab-import/final-curves.json"
LEGACY_ROOT = ROOT / "results/final-qwen27b"
_SWANLAB = None


def _swanlab():
    """Import swanlab on first real logging attempt (dedupe-only runs need it not)."""
    global _SWANLAB
    if _SWANLAB is None:
        try:
            import swanlab
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise SystemExit(
                "swanlab is not installed; install it to log curves "
                "(curves already in the index are skipped without it)"
            ) from exc
        _SWANLAB = swanlab
    return _SWANLAB


def key_of(run, dataset, round_index, name):
    """Legacy per-curve key (kept so the old final-curves.json index stays valid)."""
    payload = f"{run}|{dataset}|{round_index}|{name}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def curve_key(run, dataset, round_index, job):
    """Shared-ledger key: stable hash of run + dataset + round + job configuration."""
    return registry.dedupe_key("final-curves", str(run), str(dataset), round_index, job)


def candidates(root):
    """Selected candidates with epoch history, without reading the history files yet."""
    run_dirs = ([root] if any((root / dataset / "summary.json").is_file() for dataset in METRIC)
                else sorted(path for path in root.glob("run-*") if path.is_dir()))
    for run_dir in run_dirs:
        run_name = run_dir.name
        for dataset in ("A", "B", "C"):
            summary_path = run_dir / dataset / "summary.json"
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for entry in summary.get("rounds", []):
                round_index = entry.get("round_index")
                record = entry.get("record") or {}
                configuration = record.get("configuration") or {}
                selected = record.get("selected_artifact_id") or ""
                results = configuration.get("results") or []
                jobs = {job.get("name"): job for job in configuration.get("jobs") or []}
                upload = next((index for index, item in enumerate(results) if item.get("artifact_id") == selected), None)
                if upload is None:
                    continue
                matched = results[upload]
                name = matched.get("name") or ""
                round_dir = run_dir / dataset / f"round-{round_index:02d}"
                history_path = candidate_history(round_dir, name, upload)
                if history_path is None:
                    print(f"Missing history for {run_name}/{dataset}/round-{round_index:02d}/{name}", file=sys.stderr)
                    continue
                yield {
                    "run": run_name,
                    "source": run_dir,
                    "dataset": dataset,
                    "round": round_index,
                    "name": name,
                    "job": matched.get("job") or jobs.get(name) or {},
                    "matched": matched,
                    "history_path": history_path,
                    "training_path": history_path.with_name("training.json"),
                    "experiment_name": f"{dataset}-{run_name}-r{round_index:02d}-{name}"[:120],
                    "legacy_key": key_of(run_name, dataset, round_index, name),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results/final-qwen27b", type=Path)
    parser.add_argument("--workspace", default="Helios-YQH")
    parser.add_argument("--project", default="Beijing_AI_contest_driftloop")
    parser.add_argument("--group", default=None)
    parser.add_argument("--tags", nargs="*", default=None)
    parser.add_argument("--description", default=None)
    parser.add_argument("--job-type", default="harness-curve")
    parser.add_argument("--include-lock", action="store_true",
                        help="also log lock/baseline artifacts (1-epoch lock runs are normally skipped)")
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    args = parser.parse_args()
    for probe in ("HARDWARE", "RUNTIME", "REQUIREMENTS", "CONDA", "GIT", "SWANLAB", "MONITOR"):
        os.environ[f"SWANLAB_PROBE_{probe}"] = "false"
    os.environ["SWANLAB_TERMINAL_PROXY_TYPE"] = "none"
    os.environ.pop("SWANLAB_WORKSPACE", None)
    os.environ.pop("SWANLAB_PROJECT", None)

    root = (ROOT / args.root).resolve()
    use_legacy = args.mode == "online" and root.is_relative_to(LEGACY_ROOT)
    logged = json.loads(INDEX.read_text(encoding="utf-8")) if use_legacy and INDEX.is_file() else {}
    imported = registry.load_import_index()
    pending = []
    found = list(candidates(root))
    if not found:
        parser.error(f"No selected candidate histories in {root}")
    for candidate in found:
        job_name = str((candidate.get("job") or {}).get("name") or "")
        candidate["job_kind"] = ("lock" if job_name.startswith("lock-")
                                 else "baseline" if job_name.startswith("baseline-")
                                 else "candidate")
        if candidate["job_kind"] != "candidate" and not args.include_lock:
            print(f"skip {candidate['experiment_name']}: {candidate['job_kind']} artifact "
                  f"(use --include-lock to record)", flush=True)
            continue
        shared_key = curve_key(candidate["run"], candidate["dataset"],
                               candidate["round"], candidate["job"])
        if not use_legacy:
            source = candidate["source"]
            source = source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
            shared_key = registry.dedupe_key("swanlab-final-curves-v3", args.mode, args.project,
                                             args.group, str(args.include_lock), source.as_posix(),
                                             shared_key)
        candidate["shared_key"] = shared_key
        if candidate["legacy_key"] in logged:
            print(f"skip {candidate['experiment_name']}: already logged "
                  f"({candidate['legacy_key']} in {INDEX.name})", flush=True)
            continue
        if shared_key in imported:
            print(f"skip {candidate['experiment_name']}: already logged "
                  f"({shared_key} in swanlab-import/index.jsonl)", flush=True)
            continue
        pending.append(candidate)
    if not pending:
        print("total logged: 0")
        return
    if args.mode == "online" and not os.environ.get("SWANLAB_API_KEY"):
        parser.error("SWANLAB_API_KEY is required")
    total = 0
    for candidate in pending:
        rows = read_history(candidate["history_path"])
        if not rows:
            print(f"Empty history: {candidate['history_path']}", file=sys.stderr)
            continue
        metric = METRIC[candidate["dataset"]]
        report = (json.loads(candidate["training_path"].read_text(encoding="utf-8"))
                  if candidate["training_path"].is_file() else {})
        config = {"dataset": candidate["dataset"], "run": candidate["run"], "round": candidate["round"],
                  "job": candidate["job"], "selected": True,
                  "measured": candidate["matched"].get("measured"),
                  "selection": report.get("selection"), "selected_epoch": report.get("final_epochs"),
                  "trained_epochs": report.get("trained_epochs"), "logged_epochs": len(rows),
                  "campaign": args.group, "tags": args.tags, "description": args.description,
                  "job_kind": candidate.get("job_kind")}
        swanlab = _swanlab()
        run = swanlab.init(workspace=args.workspace, project=args.project,
                           name=candidate["experiment_name"], config=config, mode=args.mode,
                           on_online_error="raise", group=args.group, tags=args.tags,
                           description=args.description, job_type=args.job_type)
        for row in rows:
            metrics = {"train/loss": row.get("loss"), "train/lr": row.get("lr")}
            value = (row.get("validation") or {}).get(metric)
            if value is not None:
                metrics[f"validation/{metric}"] = value
            metrics = {key: value for key, value in metrics.items() if value is not None}
            run.log(metrics, step=int(row.get("epoch") or 0))
        run.finish()
        url = run.url if args.mode == "online" else None
        registry.mark_imported(candidate["shared_key"], candidate["experiment_name"],
                               url=url)
        imported[candidate["shared_key"]] = {"key": candidate["shared_key"],
                                             "run_name": candidate["experiment_name"]}
        total += 1
        print(f"logged {candidate['experiment_name']} ({len(rows)} epochs)", flush=True)
    print(f"total logged: {total}")


if __name__ == "__main__":
    main()

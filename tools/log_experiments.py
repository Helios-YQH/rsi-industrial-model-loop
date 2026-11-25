"""Log every autonomous experiment record to SwanLab (batch, idempotent).

Record schema (one JSON object per line, produced by experiments/lab.py):
  {"dataset": "A", "session": 1, "round": 1, "name": "job-x", "job": {...},
   "val": 0.7388, "val_before": 0.7140, "proxy": 0.4704,
   "trained_epochs": 80, "kept_epoch": 5, "seconds": 0.52, "parent": "...",
   "extra": {...}}

Two idempotence layers keep repeated invocations (and overlapping tools) from
creating duplicate SwanLab runs:

* the legacy per-tool index (``results/swanlab-import/*.json``, unchanged);
* the shared ledger ``results/swanlab-import/index.jsonl`` keyed by a stable
  hash of the record's job configuration.

Already logged records are skipped and the skip reason is printed.  swanlab is
imported lazily, so ``--help`` and all-skipped runs work without it installed.

    python -m tools.log_experiments --records experiments/A/trajectory.jsonl
"""
from __future__ import annotations

import argparse
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import registry  # noqa: E402  (after the sys.path fix above)
from tools.swanlab_history import METRIC  # noqa: E402

INDEX = Path(os.environ.get("CONTEST_SWANLAB_INDEX", str(ROOT / "results/swanlab-import/experiments.json")))
_SWANLAB = None


def _swanlab():
    """Import swanlab on first real logging attempt (dedupe-only runs need it not)."""
    global _SWANLAB
    if _SWANLAB is None:
        try:
            import swanlab
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise SystemExit(
                "swanlab is not installed; install it to log runs "
                "(records already in the index are skipped without it)"
            ) from exc
        _SWANLAB = swanlab
    return _SWANLAB


def read_records(paths):
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def record_key(record):
    """Legacy per-experiment key (kept so old index files stay valid)."""
    payload = {key: record.get(key) for key in ("dataset", "session", "round", "name", "job")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def experiment_key(record):
    """Shared-ledger key: stable hash of the job configuration of this record."""
    payload = {key: record.get(key) for key in ("dataset", "session", "round", "name", "job")}
    return registry.dedupe_key("experiments", payload)


def session_curve_points(dataset, records):
    """Pick the best measured candidate in each round, with all fields from that row."""
    winners = {}
    for record in records:
        score = record.get("val")
        if score is None:
            continue
        step = int(record.get("round", 0))
        previous = winners.get(step)
        improves = previous is None or (score > previous["val"] if dataset == "A" else score < previous["val"])
        if improves:
            winners[step] = record
    metric = METRIC[dataset]
    for step, record in sorted(winners.items()):
        before = record.get("val_before")
        values = {
            f"validation/{metric}": record["val"],
            "validation/delta": record["val"] - before if before is not None else None,
            f"proxy/{metric}": record.get("proxy"),
            f"balanced/{metric}": record.get("balanced"),
            "train/epochs": record.get("kept_epoch"),
            "train/trained_epochs": record.get("trained_epochs"),
            "train/seconds": record.get("seconds"),
        }
        yield step, {key: value for key, value in values.items() if value is not None}


def _skip_legacy(name, key, index):
    print(f"skip {name}: already logged ({key} in {index.name})", flush=True)


def _skip_shared(name, key):
    print(f"skip {name}: already logged ({key} in swanlab-import/index.jsonl)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--workspace", default="Helios-YQH")
    parser.add_argument("--project", default="Beijing_AI_contest")
    parser.add_argument("--mode", choices=("offline", "online"), default="online")
    parser.add_argument("--prompt-key", action="store_true")
    parser.add_argument("--session-curves", action="store_true",
                        help="log one step-wise curve run per dataset session (rounds on the x axis) instead of one run per experiment")
    args = parser.parse_args()
    if args.prompt_key:
        key = getpass("SwanLab API Key (input hidden): ").strip()
        if not key:
            parser.error("An API Key is needed for online logging")
        os.environ["SWANLAB_API_KEY"] = key
    # pydantic-settings in swanlab rejects these two env names; pass them as flags only.
    os.environ.pop("SWANLAB_WORKSPACE", None)
    os.environ.pop("SWANLAB_PROJECT", None)
    for probe in ("HARDWARE", "RUNTIME", "REQUIREMENTS", "CONDA", "GIT", "SWANLAB", "MONITOR"):
        os.environ[f"SWANLAB_PROBE_{probe}"] = "false"
    os.environ["SWANLAB_TERMINAL_PROXY_TYPE"] = "none"

    index = INDEX if args.mode == "online" else INDEX.with_name(f"{INDEX.stem}-offline.json")
    logged = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}
    imported = registry.load_import_index()
    records = list(read_records(args.records))
    if args.session_curves:
        groups = {}
        for record in records:
            groups.setdefault((record["dataset"], int(record.get("session", 0))), []).append(record)
        for (dataset, session), rows in sorted(groups.items()):
            points = list(session_curve_points(dataset, rows))
            name = f"{dataset}-session{session:02d}-best-by-round"
            if not points:
                print(f"skip {name}: no measured validation scores", flush=True)
                continue
            shared_key = registry.dedupe_key("experiments-session-curve-v2", args.workspace, args.project,
                                             args.mode, dataset, session, points)
            if shared_key in imported:
                _skip_shared(name, shared_key)
                continue
            swanlab = _swanlab()
            run = swanlab.init(workspace=args.workspace, project=args.project,
                               name=name, config={"dataset": dataset, "session": session,
                                                  "selection": "best_public_validation_per_round"},
                               mode=args.mode, on_online_error="raise")
            for step, values in points:
                run.log(values, step=step)
            run.finish()
            url = run.url if args.mode == "online" else None
            registry.mark_imported(shared_key, name, url=url)
            imported[shared_key] = {"key": shared_key, "run_name": name}
            print(f"logged curve {name} ({len(points)} rounds)", flush=True)
        return
    for record in records:
        key = record_key(record)
        shared_key = experiment_key(record)
        if args.mode == "offline":
            shared_key = registry.dedupe_key("experiments-offline", args.workspace, args.project, shared_key)
        dataset = record["dataset"]
        metric = METRIC[dataset]
        name = f"{dataset}-s{int(record.get('session', 0)):02d}-r{int(record.get('round', 0)):02d}-{record['name']}"
        if key in logged:
            _skip_legacy(name, key, index)
            continue
        if shared_key in imported:
            _skip_shared(name, shared_key)
            continue
        config = {"dataset": dataset, "session": record.get("session"), "round": record.get("round"),
                  "job": record.get("job"), "parent": record.get("parent")}
        if record.get("extra"):
            config["extra"] = record["extra"]
        swanlab = _swanlab()
        run = swanlab.init(workspace=args.workspace, project=args.project,
                           name=name, config=config, mode=args.mode, on_online_error="raise")
        metrics = {
            f"validation/{metric}": record.get("val"),
            f"validation_before/{metric}": record.get("val_before"),
            "train/seconds": record.get("seconds"),
            "train/epochs": record.get("kept_epoch"),
            "train/trained_epochs": record.get("trained_epochs"),
        }
        if record.get("proxy") is not None:
            metrics[f"proxy/{metric}"] = record["proxy"]
        if record.get("balanced") is not None:
            metrics[f"balanced/{metric}"] = record["balanced"]
        if record.get("val") is not None and record.get("val_before") is not None:
            metrics["validation/delta"] = record["val"] - record["val_before"]
        metrics = {key: value for key, value in metrics.items() if value is not None}
        run.log(metrics, step=int(record.get("round", 0)))
        run.finish()
        url = run.url if args.mode == "online" else None
        logged[key] = {"url": url or "", "name": name}
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(logged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        registry.mark_imported(shared_key, name, url=url)
        imported[shared_key] = {"key": shared_key, "run_name": name}
        print(f"logged {name} {url or ''}", flush=True)


if __name__ == "__main__":
    main()

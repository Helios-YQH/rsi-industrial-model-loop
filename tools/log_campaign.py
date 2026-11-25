"""Log one Harness run to SwanLab as a grouped campaign (round curves + epoch curves).

Example (online):
    python -m tools.log_campaign --run _tmp/real4-c10v2 \
        --project Beijing_AI_contest_driftloop \
        --group drift-loop-2026-11-25 --tags drift-loop C 4B ablation \
        --description "C 4B 10-round experience-seeded ablation (public validation)"

It runs ``log_swanlab --round-curves`` and then ``log_final_curves`` with the same
project/group/tags/description so both kinds of records land in one SwanLab group.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--workspace", default="Helios-YQH")
    parser.add_argument("--project", default="Beijing_AI_contest_driftloop")
    parser.add_argument("--group", default=None)
    parser.add_argument("--tags", nargs="*", default=None)
    parser.add_argument("--description", default=None)
    parser.add_argument("--job-type", default="harness-campaign")
    parser.add_argument("--include-lock", action="store_true",
                        help="also log lock/baseline 1-epoch artifacts")
    parser.add_argument("--mode", choices=("offline", "online"), default="online")
    args = parser.parse_args()
    run = (ROOT / args.run).resolve() if not args.run.is_absolute() else args.run.resolve()
    if not run.is_dir():
        parser.error(f"run directory not found: {run}")
    if args.mode == "online" and not os.environ.get("SWANLAB_API_KEY"):
        parser.error("SWANLAB_API_KEY is required for online logging")
    common = [sys.executable, "-B", "-X", "utf8"]
    meta = ["--workspace", args.workspace, "--project", args.project, "--mode", args.mode]
    if args.group:
        meta += ["--group", args.group]
    if args.tags:
        meta += ["--tags", *args.tags]
    if args.description:
        meta += ["--description", args.description]
    commands = [
        [*common, "-m", "tools.log_swanlab", "--round-curves", "--results", str(run), *meta],
        [*common, "-m", "tools.log_final_curves", "--root", str(run), *meta],
    ]
    if args.include_lock:
        commands[1].append("--include-lock")
    for command in commands:
        print("+", " ".join(command[:4]), "...", flush=True)
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)
    print(f"campaign logged: {run.name} -> {args.workspace}/{args.project} "
          f"group={args.group}", flush=True)


if __name__ == "__main__":
    main()

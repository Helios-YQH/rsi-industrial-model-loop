"""Finalise a campaign directory: trace audit, offline proxy gate, then the summary.

    python -m tools.finish_campaign --root results/final-qwen27b-v2

For every ``run-XX`` under ``--root`` this runs:
1. ``tools.trace_audit``   -> ``health.json`` + truncation/fallback report
2. ``tools.proxy_gate``    -> ``<dataset>/proxy_gate.json`` (A/C hidden proxy vs floor)
3. ``tools.summarize_final --root`` -> campaign README + summary.json + per-dataset summaries
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_module(*arguments):
    command = [sys.executable, "-B", "-X", "utf8", "-m", *arguments]
    print("$", " ".join(command[3:]), flush=True)
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if completed.returncode not in (0, 1):  # trace_audit --strict exits 1 when it finds issues
        print(completed.stdout[-2000:], completed.stderr[-2000:], sep="\n")
        raise SystemExit(f"command failed: {' '.join(arguments)}")
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=None, help="only the first N run-* directories")
    parser.add_argument("--no-proxy", action="store_true", help="skip the offline proxy gate")
    parser.add_argument("--strict", action="store_true", help="fail the trace audit on truncation/fallback")
    args = parser.parse_args()
    root = args.root if args.root.is_absolute() else ROOT / args.root
    runs = sorted(path for path in root.glob("run-*") if path.is_dir())
    if args.runs:
        runs = runs[:args.runs]
    if not runs:
        raise SystemExit(f"no run-* directories under {root}")
    for run_dir in runs:
        print(f"\n== {run_dir.name} ==", flush=True)
        arguments = ["tools.trace_audit", "--run", str(run_dir)]
        if args.strict:
            arguments.append("--strict")
        run_module(*arguments)
        if not args.no_proxy:
            run_module("tools.proxy_gate", "--run", str(run_dir))
    run_module("tools.summarize_final", "--root", str(root))
    print(f"\nfinished campaign summary: {root / 'README.md'}")


if __name__ == "__main__":
    main()

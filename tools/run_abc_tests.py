"""Run the final ABC protocol several times with the real Qwen3.8-27B controller.

    $env:PYTRIO_API_KEY='...'
    python -m tools.run_abc_tests --runs 3 --output results/final-qwen27b

Each run is the full local host protocol: 10 rounds per dataset, agent-written
plans, every candidate measured, the agent picks the artifact and next plan.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

from . import registry

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("A", "B", "C")


def dataset_metrics(run_dir):
    """Final / proxy / artifact sha per dataset, in the registry's input shape."""
    metrics = {}
    for dataset in DATASETS:
        path = run_dir / dataset / "summary.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        metric = "macro_f1" if dataset == "A" else "rmse"
        rounds = data.get("rounds") or []
        selected = (rounds[-1].get("record") or {}).get("selected_artifact_id") if rounds else None
        sha = None
        for entry in reversed(rounds):
            configuration = (entry.get("record") or {}).get("configuration") or {}
            matched = next((item for item in configuration.get("results") or []
                            if item.get("artifact_id") == selected), None)
            if matched:
                checkpoint = (run_dir / dataset / f"round-{entry['round_index']:02d}" /
                              "work" / "experiments" / str(matched.get("name")) / "candidate" / "checkpoint.npz")
                if checkpoint.is_file():
                    sha = registry.sha256_file(checkpoint)
                break
        proxy = None
        gate_path = run_dir / dataset / "proxy_gate.json"
        if gate_path.is_file():
            try:
                proxy = json.loads(gate_path.read_text(encoding="utf-8")).get("best", {}).get("score")
            except (OSError, ValueError):
                proxy = None
        metrics[dataset] = {"final": data.get("final", {}).get(metric), "proxy": proxy,
                            "balanced": None, "artifact_sha256": sha}
    return metrics


def register_run(run_dir, *, model, command=None, run_id=None):
    """Attach a manifest, index entry and published subset to a finished run dir."""
    registry.write_manifest(run_dir, tag=run_dir.name, datasets=DATASETS, model=model,
                            command=command, status="finished", run_id=run_id)
    record = registry.finish_run(run_dir, dataset_metrics(run_dir))
    published = registry.publish_run(run_dir)
    return record, published


def summarize(run_dir):
    summary = {}
    for dataset in ("A", "B", "C"):
        path = run_dir / dataset / "summary.json"
        if not path.is_file():
            summary[dataset] = {"error": "no summary"}
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rounds = data.get("rounds", [])
        last = rounds[-1] if rounds else {}
        summary[dataset] = {
            "final": data.get("final"),
            "selected": (last.get("record") or {}).get("selected_artifact_id"),
            "rounds": len(rounds),
            "jobs_last_round": [item.get("recipe") or item.get("name") or item.get("id") for item in last.get("candidates", [])],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("A", "B", "C"), default=None,
                        help="datasets to run (default: all three)")
    parser.add_argument("--strategy", choices=("explore", "baseline-chain", "experience-seeded"),
                        default=os.environ.get("CONTEST_STRATEGY", "explore"),
                        help="explore: the agent plans every round; baseline-chain: fixed suggested chain "
                             "then coast; experience-seeded: few-shot suggestions -> exploration -> recovery -> hold")
    parser.add_argument("--model", default=os.environ.get("PYTRIO_MODEL", "Qwen/Qwen3.8-27B"))
    parser.add_argument("--run-prefix", default="",
                        help="prefix for the registry run_id / published dir (avoid collisions between campaigns)")
    parser.add_argument("--fast-measure", action="store_true",
                        help="local only: score candidates with the batched matrix forward")
    parser.add_argument("--log-swanlab", action="store_true")
    parser.add_argument("--summarize-only", action="store_true",
                        help="only summarise existing run-XX directories")
    args = parser.parse_args()
    key = os.environ.get("PYTRIO_API_KEY", "")
    if not key and not args.summarize_only and args.strategy != "baseline-chain":
        parser.error("PYTRIO_API_KEY is required (except for --summarize-only / --strategy "
                     "baseline-chain)")
    datasets = args.datasets or ["A", "B", "C"]
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT), PYTRIO_MODEL=args.model,
               PYTRIO_API_KEY=key)
    results = {}
    for index in range(1, args.runs + 1):
        if args.summarize_only:
            run_dir = output / f"run-{index:02d}"
            results[f"run-{index:02d}"] = {"returncode": 0, "seconds": 0,
                                           "datasets": summarize(run_dir)}
            if run_dir.is_dir():
                try:
                    record, published = register_run(
                        run_dir, model=args.model, command=" ".join(sys.argv),
                        run_id=(args.run_prefix + run_dir.name) if args.run_prefix else None)
                    print(f"run {index}: registered {record['run_id']} -> {published['dest']}", flush=True)
                except (OSError, ValueError, KeyError) as error:
                    print(f"run {index}: registry skipped ({type(error).__name__}: {error})", flush=True)
            print(f"run {index}: summary only", flush=True)
            continue
        run_dir = output / f"run-{index:02d}"
        if run_dir.exists():
            import shutil
            shutil.rmtree(run_dir)
        started = time()
        command = [sys.executable, "-B", "-X", "utf8", "-m", "tools.run_local_harness",
                   "--datasets", *datasets, "--rounds", str(args.rounds),
                   "--strategy", args.strategy, "--output", str(run_dir)]
        if args.fast_measure:
            command.append("--fast-measure")
        if key and args.strategy != "baseline-chain":
            command.append("--pytrio")
        completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                   encoding="utf-8", text=True)
        elapsed = time() - started
        (output / f"run-{index:02d}.log").write_text(
            (completed.stdout or "") + "\n--- stderr ---\n" + (completed.stderr or ""), encoding="utf-8")
        try:
            record, published = register_run(
                run_dir, model=args.model, command=" ".join(sys.argv),
                run_id=(args.run_prefix + run_dir.name) if args.run_prefix else None)
            print(f"run {index}: registered {record['run_id']} -> {published['dest']}", flush=True)
        except (OSError, ValueError, KeyError) as error:
            print(f"run {index}: registry skipped ({type(error).__name__}: {error})", flush=True)
        results[f"run-{index:02d}"] = {"returncode": completed.returncode, "seconds": round(elapsed, 1),
                                       "datasets": summarize(run_dir)}
        print(f"run {index}: rc={completed.returncode} {elapsed:.0f}s", flush=True)
        for dataset, data in results[f"run-{index:02d}"]["datasets"].items():
            print(f"  {dataset}: {data}", flush=True)
    (output / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    if args.log_swanlab:
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "tools.log_swanlab", "--round-curves",
                        "--mode", "online", "--workspace", "Helios-YQH",
                        "--project", "Beijing_AI_contest",
                        "--results", *[str(output / f"run-{index:02d}") for index in range(1, args.runs + 1)]],
                       cwd=ROOT, env=env)


if __name__ == "__main__":
    main()

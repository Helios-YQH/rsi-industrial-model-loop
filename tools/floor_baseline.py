"""Reproduce the measured baseline (floor) recipe on each dataset and register the run.

This is the offline half of P0: it proves the baseline recipes in ``app/experience.py``
still reproduce the measured public validation values (A val 0.7173 / B 266.75 / C 46.45),
records them with ``tools/registry.py`` and can attach the offline proxy metrics for A/C.
It needs no model key, so it also works as a pre-flight check before a real 27B run.

    python -m tools.floor_baseline --proxy
    python -m tools.floor_baseline --output results/floor-baseline --datasets A C --proxy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.baseline_runtime import INPUTS  # noqa: E402
from app.experience import baseline_recipes  # noqa: E402
from app.trainer import train_job  # noqa: E402
from tools import registry  # noqa: E402

METRIC = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
#: measured public validation values the baseline must reproduce (README)
EXPECTED = {"A": 0.7173206, "B": 266.7491, "C": 46.4499996}
TOLERANCE = {"A": 0.002, "B": 0.5, "C": 0.05}


def proxy_rows(dataset):
    from tools.proxy_eval import load_cmapss, load_gas_batches
    if dataset == "A":
        batches = load_gas_batches()
        return [row for batch in batches.values() for row in batch], \
               [batch for batch, items in batches.items() for _ in items]
    return load_cmapss()


def run_dataset(run_dir, dataset, proxy=False):
    job = baseline_recipes(dataset)[0]
    output = run_dir / dataset / "candidate"
    started = perf_counter()
    report = train_job(dataset, INPUTS / dataset / "public/train.jsonl",
                       INPUTS / dataset / "public/validation.jsonl",
                       INPUTS / dataset / "checkpoint.npz", output, job)
    metric = METRIC[dataset]
    value = float(report["validation_after"][metric])
    summary = {"dataset": dataset, "metric": metric, "final": value,
               "expected": EXPECTED[dataset],
               "reproduced": abs(value - EXPECTED[dataset]) <= TOLERANCE[dataset],
               "job": job, "trained_epochs": report.get("trained_epochs"),
               "kept_epoch": report["final_epochs"] - report["initial_epochs"],
               "seconds": round(perf_counter() - started, 2),
               "validated_without_model": True}
    if proxy and dataset in ("A", "C"):
        from tools.proxy_eval import evaluate
        rows, groups = proxy_rows(dataset)
        summary["proxy"] = evaluate(dataset, output, rows, groups)
    (run_dir / dataset).mkdir(parents=True, exist_ok=True)
    (run_dir / dataset / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None,
                        help="run directory (default: runs/<UTC>-floor-<git7>)")
    parser.add_argument("--datasets", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"])
    parser.add_argument("--proxy", action="store_true", help="also measure the hidden proxy for A/C")
    args = parser.parse_args()
    if args.output is not None:
        run_dir = args.output if args.output.is_absolute() else ROOT / args.output
        registry.write_manifest(run_dir, tag=run_dir.name, datasets=args.datasets,
                                model="floor-baseline", status="finished",
                                command=" ".join(sys.argv))
    else:
        run_dir = registry.new_run_dir("floor", datasets=args.datasets, model="floor-baseline",
                                        command=" ".join(sys.argv))
    metrics = {}
    reproduced_all = True
    for dataset in args.datasets:
        summary = run_dataset(run_dir, dataset, proxy=args.proxy)
        reproduced_all = reproduced_all and summary["reproduced"]
        metric = METRIC[dataset]
        proxy_score = None
        if isinstance(summary.get("proxy"), dict):
            proxy_score = (summary["proxy"].get("pooled") or {}).get(metric)
        metrics[dataset] = {"final": summary["final"], "proxy": proxy_score,
                            "balanced": None,
                            "artifact_sha256": registry.sha256_file(
                                run_dir / dataset / "candidate" / "checkpoint.npz")}
        status = "OK" if summary["reproduced"] else "MISMATCH"
        proxy_text = f" proxy={proxy_score:.4f}" if isinstance(proxy_score, (int, float)) else ""
        print(f"{dataset} floor {metric}={summary['final']:.4f} (expected {EXPECTED[dataset]:.4f}, "
              f"{status}){proxy_text} {summary['seconds']:.1f}s", flush=True)
    record = registry.finish_run(run_dir, metrics)
    published = registry.publish_run(run_dir)
    print(f"registered {record['run_id']} -> {published['dest']} ({len(published['files'])} files)")
    return 0 if reproduced_all else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline recipe sweep on public validation (and optional raw-data proxies).

    python -m tools.sweep_recipes --datasets A B C --output results/sweeps/<time>

Each recipe is trained from the official package checkpoint with app.training and
scored through the same prediction entry the host uses.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import time

from app.baseline_runtime import INPUTS, ROOT
from app.training import RECIPES, predict_scores, train_recipe


def sweep(dataset, output, recipes, keep=False):
    source = INPUTS / dataset
    train = source / "public/train.jsonl"
    validation = source / "public/validation.jsonl"
    parent = source / "checkpoint.npz"
    rows = [json.loads(line) for line in validation.read_text(encoding="utf-8").splitlines() if line.strip()]
    task = "classification" if dataset == "A" else "regression"
    metric = "macro_f1" if task == "classification" else "rmse"
    better = (lambda value: value) if task == "classification" else (lambda value: -value)

    baseline = predict_scores(parent, dataset, task, rows)[metric]
    results = []
    for recipe in recipes:
        target = output / dataset / recipe
        if target.exists():
            shutil.rmtree(target)
        started = time.monotonic()
        report = train_recipe(dataset, train, validation, parent, target, recipe, stage=f"sweep-{recipe}")
        seconds = time.monotonic() - started
        score = report["validation_after"][metric]
        results.append({
            "recipe": recipe, "score": score, "delta": score - baseline,
            "relative": (score - baseline) / abs(baseline),
            "epochs": report["final_epochs"] - report["initial_epochs"],
            "seconds": seconds, "config": report["configuration"]["recipe"],
        })
        print(f"{dataset} {recipe:12s} {metric}={score:.6f} delta={score - baseline:+.6f} "
              f"({(score - baseline) / abs(baseline) * 100:+.2f}%) epochs={report['final_epochs'] - report['initial_epochs']} "
              f"{seconds:.2f}s", flush=True)
        if not keep:
            shutil.rmtree(target)
    results.sort(key=lambda item: better(item["score"]), reverse=True)
    return {"dataset": dataset, "metric": metric, "baseline": baseline, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["A", "B", "C"], choices=("A", "B", "C"))
    parser.add_argument("--recipes", nargs="+", default=list(RECIPES), choices=tuple(RECIPES))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--keep", action="store_true", help="Keep candidate directories")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = {"created": args.output.as_posix(), "datasets": {}}
    for dataset in args.datasets:
        summary["datasets"][dataset] = sweep(dataset, output, args.recipes, args.keep)
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print("\n=== best per dataset ===")
    for dataset, data in summary["datasets"].items():
        best = data["results"][0]
        print(f"{dataset}: {best['recipe']} {data['metric']}={best['score']:.6f} "
              f"({best['relative'] * 100:+.2f}%) baseline={data['baseline']:.6f}")


if __name__ == "__main__":
    main()

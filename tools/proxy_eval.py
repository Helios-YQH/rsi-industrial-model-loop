"""Proxy evaluation on raw public datasets (not part of the official packages).

A: UCI Gas batches 3-10 (cross-batch drift). Scores pooled accuracy/macro-F1, the
   per-batch and per-class macro-F1 breakdown, plus the tune (b3-b6) / holdout
   (b7-b10) split, so a model can be picked on the tune batches and reported on
   held-out ones instead of fitting the pooled proxy (see analysis/gas-drift.md §5).
   Per-batch macro-F1 averages only over the labels observed in that batch, so a
   batch without some class (e.g. no Toluene in b3/b4/b5) never divides by zero.
C: NASA C-MAPSS test sequences truncated before failure, last-cycle target from
   RUL_FD00x.txt, RMSE/MAE and the asymmetric NASA score (pooled + per-subset).

    python -m tools.proxy_eval --dataset A --candidate continue=results/... \
        --candidate robust=results/... --baseline inputs/A/checkpoint.npz
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.baseline_runtime import INPUTS  # noqa: E402
from app.trainer import _submission_predict, predict_scores  # noqa: E402

RAW = ROOT / "data/raw"
GAS = RAW / "gas+sensor+array+drift+dataset/Dataset"
CMAPSS = RAW / "CMAPSSData"
CLASS_NAMES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
TUNE_BATCHES = (3, 4, 5, 6)
HOLDOUT_BATCHES = (7, 8, 9, 10)


# --- pure metric helpers: no file system, no model; unit tested -----------------

def _pairs(rows, predictions):
    """Zip labelled rows with their predictions into (expected, predicted) pairs."""
    if len(rows) != len(predictions):
        raise ValueError(f"got {len(rows)} rows but {len(predictions)} predictions")
    return [(row["answer"], prediction) for row, prediction in zip(rows, predictions)]


def _counts(pairs):
    """Per-label actual/predicted/correct counts, mirroring the official scorer."""
    actual, predicted, correct = {}, {}, {}
    for expected, prediction in pairs:
        actual[expected] = actual.get(expected, 0) + 1
        predicted[prediction] = predicted.get(prediction, 0) + 1
        if expected == prediction:
            correct[expected] = correct.get(expected, 0) + 1
    return actual, predicted, correct


def _f1(label, actual, predicted, correct):
    support = actual.get(label, 0) + predicted.get(label, 0)
    return 2 * correct.get(label, 0) / support if support else 0.0


def accuracy(pairs):
    """Share of (expected, predicted) pairs that agree."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("accuracy needs at least one (expected, predicted) pair")
    return sum(expected == prediction for expected, prediction in pairs) / len(pairs)


def macro_f1(pairs):
    """Macro-F1 over (expected, predicted) pairs.

    Labels are the classes observed in either column (the trainer's official
    macro-F1), so classes absent from a batch are never averaged in and an absent
    class cannot yield a 0/0 division. F1 is 0 for a class that appears only in
    one column (e.g. a class that is never predicted).
    """
    pairs = list(pairs)
    if not pairs:
        raise ValueError("macro_f1 needs at least one (expected, predicted) pair")
    actual, predicted, correct = _counts(pairs)
    labels = sorted(set(actual) | set(predicted))
    return sum(_f1(label, actual, predicted, correct) for label in labels) / len(labels)


def _pair_metrics(pairs):
    pairs = list(pairs)
    return {"accuracy": accuracy(pairs), "macro_f1": macro_f1(pairs), "n": len(pairs)}


def _batch_number(key):
    """Batch keys arrive as ints from the loader and as strings after a JSON round trip."""
    try:
        return int(key)
    except (TypeError, ValueError):
        return None


def group_pairs(rows, predictions, groups=None):
    """{batch: [(expected, predicted), ...]}; batch comes from `groups` or row['batch']."""
    pairs = _pairs(rows, predictions)
    if groups is None:
        groups = [row.get("batch") if isinstance(row, dict) else None for row in rows]
    groups = list(groups)
    if len(groups) != len(pairs):
        raise ValueError(f"got {len(pairs)} rows but {len(groups)} group labels")
    if any(group is None for group in groups):
        raise ValueError("per-batch metrics need a 'batch' field on rows or an explicit groups list")
    grouped = {}
    for pair, group in zip(pairs, groups):
        grouped.setdefault(group, []).append(pair)
    return grouped


def per_batch_metrics(rows, predictions, groups=None):
    """{"3": {accuracy, macro_f1, n}, ...}; each batch is scored on its own labels only.

    Batch keys are strings so the result is the JSON shape directly (json.dumps would
    stringify int keys anyway, and after a JSON round trip the keys are strings).
    """
    return {str(batch): _pair_metrics(pairs)
            for batch, pairs in group_pairs(rows, predictions, groups).items()}


def per_class_metrics(rows, predictions):
    """{class name: F1} over the classes observed in truth or prediction.

    Classes missing from the evaluated rows are omitted (not 0/0); known class names
    keep CLASS_NAMES order, unknown labels follow alphabetically.
    """
    pairs = _pairs(rows, predictions)
    if not pairs:
        raise ValueError("per-class metrics need at least one (expected, predicted) pair")
    actual, predicted, correct = _counts(pairs)
    observed = set(actual) | set(predicted)
    names = [name for name in CLASS_NAMES if name in observed]
    names += sorted(observed - set(CLASS_NAMES))
    return {name: _f1(name, actual, predicted, correct) for name in names}


def pooled_metrics(rows, predictions):
    """Accuracy and macro-F1 over all rows together (the old A 'pooled' figures)."""
    pairs = _pairs(rows, predictions)
    return {"accuracy": accuracy(pairs), "macro_f1": macro_f1(pairs)}


def _split_metrics(per_batch, pairs_by_batch, batches):
    selected = [(key, value) for key, value in per_batch.items()
                if _batch_number(key) in batches]
    rows = sum(value["n"] for _, value in selected)
    if not rows:
        return {"accuracy": None, "macro_f1": None, "n": 0}
    split_accuracy = sum(value["n"] * value["accuracy"] for _, value in selected) / rows
    if pairs_by_batch is None:
        # No per-row pairs: n-weighted approximation (exact for accuracy, not F1).
        split_macro = sum(value["n"] * value["macro_f1"] for _, value in selected) / rows
    else:
        pairs = [pair for key, chunk in pairs_by_batch.items()
                 if _batch_number(key) in batches for pair in chunk]
        split_macro = macro_f1(pairs) if pairs else None
    return {"accuracy": split_accuracy, "macro_f1": split_macro, "n": rows}


def split_summary(per_batch, pairs_by_batch=None):
    """tune (b3-b6) / holdout (b7-b10) macro-F1 for the A hidden proxy.

    With `pairs_by_batch` ({batch: [(expected, predicted), ...]}) the split macro-F1 is
    computed over the split's concatenated rows, the 口径 used in
    experiments/A/final_metrics.json; without it the per-batch values are n-weighted
    (exact for accuracy, an approximation for macro-F1). Accuracy is always the exact
    n-weighted mean because accuracy is linear in the row counts. Split batches that
    are absent from `per_batch` are ignored; an empty split reports None scores.
    """
    return {
        "tune_b3_6": _split_metrics(per_batch, pairs_by_batch, TUNE_BATCHES),
        "holdout_b7_10": _split_metrics(per_batch, pairs_by_batch, HOLDOUT_BATCHES),
    }


# --- data loading ---------------------------------------------------------------

def load_gas_batches(batches=range(3, 11)):
    out = {}
    for batch in batches:
        rows = []
        for line in (GAS / f"batch{batch}.dat").read_text(encoding="utf-8", errors="strict").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            label = int(parts[0])
            values = [0.0] * 128
            for pair in parts[1:]:
                index, value = pair.split(":")
                values[int(index) - 1] = float(value)
            rows.append({"batch": batch, "inputs": {"features": values},
                         "answer": CLASS_NAMES[label - 1]})
        out[batch] = rows
    return out


def load_cmapss(subsets=("FD001", "FD002", "FD003", "FD004")):
    rows, groups = [], []
    for subset in subsets:
        test = [[float(value) for value in line.split()] for line in
                (CMAPSS / f"test_{subset}.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        rul = [float(line) for line in (CMAPSS / f"RUL_{subset}.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        last = {}
        for values in test:
            last[int(values[0]) - 1] = values
        for unit, values in sorted(last.items()):
            rows.append({"inputs": {"settings": values[2:5], "sensors": values[5:26]}, "answer": rul[unit]})
            groups.append(subset)
    return rows, groups


def nasa_score(predictions, targets):
    score = 0.0
    for prediction, target in zip(predictions, targets):
        delta = prediction - target
        score += math.exp(-delta / 13.0) - 1 if delta < 0 else math.exp(delta / 10.0) - 1
    return score


# --- evaluation -----------------------------------------------------------------

def predict_labels(directory, dataset, task, rows):
    """Class labels from the same host prediction entry the official scorer uses."""
    labels = []
    for row in rows:
        output = _submission_predict(directory, dataset, task, row["inputs"])
        labels.append(max(output, key=lambda item: item["score"])["label"])
    return labels


def evaluate(dataset, directory, rows, groups=None):
    task = "classification" if dataset == "A" else "regression"
    if dataset == "A":
        predictions = predict_labels(directory, dataset, task, rows)
        per_batch = per_batch_metrics(rows, predictions, groups)
        result = {
            "pooled": pooled_metrics(rows, predictions),
            "per_batch": per_batch,
            "per_class": per_class_metrics(rows, predictions),
        }
        result.update(split_summary(per_batch, group_pairs(rows, predictions, groups)))
        result["rows"] = len(rows)
        return result
    outputs = predict_scores(directory, dataset, task, rows)
    predictions = []
    for row in rows:
        from app.training import _submission_predict
        predictions.append(_submission_predict(directory, dataset, task, row["inputs"])["value"])
    targets = [row["answer"] for row in rows]
    result = {"pooled": {**outputs, "nasa": nasa_score(predictions, targets), "rows": len(rows)}}
    for subset in sorted(set(groups or [])):
        index = [i for i, group in enumerate(groups) if group == subset]
        errors = [predictions[i] - targets[i] for i in index]
        result[subset] = {
            "rmse": math.sqrt(sum(error ** 2 for error in errors) / len(index)),
            "mae": sum(abs(error) for error in errors) / len(index),
            "nasa": nasa_score([predictions[i] for i in index], [targets[i] for i in index]),
            "rows": len(index),
        }
    return result


def _fmt(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("A", "C"))
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", action="append", default=[], help="label=directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.dataset == "A":
        batches = load_gas_batches()
        rows = [row for batch in batches.values() for row in batch]
        groups = [batch for batch, items in batches.items() for _ in items]
    else:
        rows, groups = load_cmapss()
    entries = [("baseline", args.baseline)] + [tuple(item.split("=", 1)) for item in args.candidate]
    summary = {}
    for label, directory in entries:
        result = evaluate(args.dataset, Path(directory).resolve(), rows, groups)
        summary[label] = result
        if args.dataset == "A":
            pooled = result["pooled"]
            print(f"{args.dataset} {label:14s} pooled macro_f1={pooled['macro_f1']:.4f} accuracy={pooled['accuracy']:.4f}",
                  flush=True)
            tune, holdout = result["tune_b3_6"], result["holdout_b7_10"]
            print(f"  {label:14s} tune_b3_6 macro_f1={_fmt(tune['macro_f1'])} accuracy={_fmt(tune['accuracy'])} "
                  f"n={tune['n']} | holdout_b7_10 macro_f1={_fmt(holdout['macro_f1'])} "
                  f"accuracy={_fmt(holdout['accuracy'])} n={holdout['n']}", flush=True)
        else:
            pooled = result["pooled"]
            print(f"{args.dataset} {label:14s} RMSE={pooled['rmse']:.3f} MAE={pooled['mae']:.3f} NASA={pooled['nasa']:.0f}",
                  flush=True)
    if args.dataset == "A":
        baseline_f1 = summary["baseline"]["pooled"]["macro_f1"]
        for label, result in summary.items():
            gain = result["pooled"]["macro_f1"] - baseline_f1
            print(f"  {label:14s} pooled {result['pooled']['macro_f1']:.4f} ({gain:+.4f}, "
                  f"{gain / baseline_f1 * 100:+.1f}%)")
    else:
        baseline_rmse = summary["baseline"]["pooled"]["rmse"]
        for label, result in summary.items():
            gain = result["pooled"]["rmse"] - baseline_rmse
            print(f"  {label:14s} pooled {result['pooled']['rmse']:.2f} ({gain:+.2f}, "
                  f"{gain / baseline_rmse * 100:+.1f}%) NASA={result['pooled']['nasa']:.0f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

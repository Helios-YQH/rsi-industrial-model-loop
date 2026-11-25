"""Drift-stream monitoring: stage scoring, drift alarm, attribution, rollback and cost.

The contest scores the worst stage, recovery speed, stability and resource efficiency
on top of the pooled validation metric, so one validation number is not enough.  This
module turns per-stage scores, feature drift, label-mix drift, deploy/rollback
decisions and run cost into small JSON-ready dicts that the trace spans
(``monitor.stage`` / ``drift.alarm`` / ``diagnose.attribution`` / ``recovery.action`` /
``deploy.check`` / ``rollback`` / ``cost.summary``) can carry.

Everything here is a pure computation over plain rows and numpy arrays: no file is
opened, no model is loaded and no hidden label is read, so every function is
unit-testable with synthetic data and can run inside the submission container.

Conventions used by the whole module
------------------------------------
* Stage labels: ``b2`` (A batch), ``bearing1_4`` (B bearing), ``FD001`` (C subset).
* Classification is ``higher``-is-better (Macro-F1 over the classes that occur);
  regression is ``lower``-is-better (RMSE/MAE).
* Returned dicts contain only ``int`` / ``float`` / ``bool`` / ``str`` / ``None`` /
  lists / dicts, never numpy scalars, so they can go straight into a trace attribute.
* Aggregate stage statistics give every stage the same weight (the worst stage is
  what the contest penalises); pooled row metrics are available next to them.
"""
from __future__ import annotations

import math
import re

import numpy as np

__all__ = [
    "DATASETS",
    "DEFAULT_THRESHOLDS",
    "PSI_BINS",
    "STAGE_KINDS",
    "classify_shift",
    "deploy_decision",
    "drift_signals",
    "infer_stage",
    "recovery_plan",
    "stage_kind",
    "stage_metrics",
    "stage_scores_from_predictions",
    "summarize_cost",
]


#: Task contract per dataset, mirroring the official scorer.
DATASETS = {
    "A": {"task": "classification", "metric": "macro_f1", "direction": "higher"},
    "B": {"task": "regression", "metric": "rmse", "direction": "lower"},
    "C": {"task": "regression", "metric": "rmse", "direction": "lower"},
}

#: What one stage of each dataset is (written to ``contest.stage.kind``).
STAGE_KINDS = {"A": "batch", "B": "bearing", "C": "subset"}

#: Default drift alarm thresholds; override per call or per dataset in tests.
DEFAULT_THRESHOLDS = {"psi": 1.0, "confidence": 0.85, "entropy": 0.30}

#: Population Stability Index uses deciles of the reference distribution.
PSI_BINS = 10

#: Smoothing for empty bins / log(0) and the smallest distance treated as drift.
_EPS = 1e-6
_MIN_DISTANCE = 1e-9

_BEARING_RE = re.compile(r"bearing\s*_?\s*(\d+)\s*[_\-\s]\s*(\d+)", re.IGNORECASE)
_FD_RE = re.compile(r"fd0*(\d+)", re.IGNORECASE)
_GAS_RE = re.compile(r"gas_b(?:atch)?0*(\d+)", re.IGNORECASE)


# --- stage inference ---------------------------------------------------------

def _dataset_key(dataset):
    """Upper-case and validate a dataset name; unknown names return ``None``."""
    if dataset is None:
        return None
    key = str(dataset).strip().upper()
    return key if key in DATASETS else None


def _batch_stage(value):
    """``"b2"``-style label from an A ``source_batch`` value (``2``, ``"b02"``, ``"batch 2"``)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return f"b{int(value)}"
    match = re.search(r"(\d+)", str(value).strip())
    return f"b{int(match.group(1))}" if match else None


def _batch_from_id(identity):
    """A batch label from the ``gas_b02_*`` id shape (other ids do not invent stages)."""
    if identity is None or isinstance(identity, bool):
        return None
    match = _GAS_RE.search(str(identity))
    return f"b{int(match.group(1))}" if match else None


def _bearing_stage(value):
    """``"bearing1_4"`` from ``"Bearing1_4"``, ``"xjtu_Bearing1_4_s000001"``, ``"1_4"``..."""
    if value is None or isinstance(value, bool):
        return None
    match = _BEARING_RE.search(str(value))
    return f"bearing{int(match.group(1))}_{int(match.group(2))}" if match else None


def _subset_stage(value):
    """``"FD001"`` from ``"FD001"`` / ``"fd001_train_u0071_c00001"``."""
    if value is None or isinstance(value, bool):
        return None
    match = _FD_RE.search(str(value))
    return f"FD{int(match.group(1)):03d}" if match else None


def _stage_for_row(row, dataset):
    meta = row.get("meta") if isinstance(row, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    identity = row.get("id") if isinstance(row, dict) else None
    if dataset == "A":
        # The A validation stream is a single batch today; fall back to "b2" rather
        # than inventing a stage when neither meta nor id says anything.
        return _batch_stage(meta.get("source_batch")) or _batch_from_id(identity) or "b2"
    if dataset == "B":
        return _bearing_stage(meta.get("bearing")) or _bearing_stage(identity) or "unknown"
    if dataset == "C":
        return _subset_stage(meta.get("source_subset")) or _subset_stage(identity) or "unknown"
    # Unknown dataset: still try the known metadata keys / id shapes.
    for key, parser in (("bearing", _bearing_stage), ("source_subset", _subset_stage),
                        ("source_batch", _batch_stage)):
        stage = parser(meta.get(key))
        if stage:
            return stage
    for parser in (_bearing_stage, _subset_stage, _batch_from_id):
        stage = parser(identity)
        if stage:
            return stage
    return "unknown"


def infer_stage(rows, dataset):
    """Return one stage label per row, in row order.

    A: ``meta.source_batch`` (``2`` -> ``"b2"``), then the ``gas_b02_*`` id prefix,
    then ``"b2"``.  B: ``meta.bearing`` / the ``xjtu_BearingX_Y_*`` id prefix ->
    ``"bearingX_Y"``.  C: ``meta.source_subset`` / the ``fd00x_*`` id prefix ->
    ``"FD00x"``.  Unrecognised rows become ``"unknown"`` (A: ``"b2"``), so a single
    stage (e.g. only ``b2``) never breaks the grouping.
    """
    key = _dataset_key(dataset)
    return [_stage_for_row(row, key) for row in rows]


def stage_kind(stage, dataset=None):
    """Kind of a stage label: ``batch`` / ``bearing`` / ``subset`` / ``regime`` / ``unknown``."""
    key = _dataset_key(dataset)
    if key is not None:
        return STAGE_KINDS[key]
    text = str(stage).strip()
    if re.fullmatch(r"b\d+", text, re.IGNORECASE):
        return "batch"
    if text.lower().startswith("bearing"):
        return "bearing"
    if re.fullmatch(r"FD\d+", text, re.IGNORECASE):
        return "subset"
    if text.lower().startswith("regime"):
        return "regime"
    return "unknown"


# --- stage metrics -----------------------------------------------------------

def _direction(direction, dataset=None):
    if direction is None:
        key = _dataset_key(dataset)
        if key is not None:
            return DATASETS[key]["direction"]
        return "higher"
    text = str(direction).strip().lower()
    if text not in ("higher", "lower"):
        raise ValueError("direction must be 'higher' or 'lower'")
    return text


def _numeric_list(values):
    """Flatten a sequence / numpy array into native Python floats."""
    if isinstance(values, np.ndarray):
        sequence = values.reshape(-1).tolist() if values.ndim else [values.item()]
    elif isinstance(values, (str, bytes, dict)) or values is None:
        raise ValueError("expected a sequence of numbers, not a scalar/string/mapping")
    else:
        try:
            sequence = list(values)
        except TypeError:
            raise ValueError("expected a sequence of numbers") from None
    try:
        return [float(value) for value in sequence]
    except (TypeError, ValueError) as error:
        raise ValueError(f"non-numeric value in score sequence: {error}") from None


def stage_metrics(scores_by_stage, direction=None, dataset=None):
    """Aggregate per-stage scores: mean / worst / spread and the worst stage.

    ``scores_by_stage`` is ``{stage: [score, ...]}`` (errors also work: with
    ``direction="lower"`` the highest mean is the worst stage).  Stages are weighted
    equally, which is what "worst stage" scoring needs; ``empty_stages`` reports
    stages that were supplied without any score.

    Returns::

        {"direction", "per_stage": {stage: {"stage", "kind", "score", "mean", "n",
                                            "min", "max", "worst"}},
         "mean", "worst", "std", "worst_stage", "n_stages", "n", "empty_stages"}

    ``mean`` is the mean of the stage means and ``std`` their population standard
    deviation (0.0 with a single stage); ``worst`` is the worst stage mean.  An empty
    input returns the same keys with ``None`` aggregates.
    """
    direction = _direction(direction, dataset)
    higher = direction == "higher"
    if scores_by_stage is None:
        scores_by_stage = {}
    if not hasattr(scores_by_stage, "items"):
        raise ValueError("scores_by_stage must be a mapping of stage -> scores")
    per_stage, empty = {}, []
    for stage, values in scores_by_stage.items():
        scores = _numeric_list(values)
        if not scores:
            empty.append(str(stage))
            continue
        if not all(math.isfinite(score) for score in scores):
            raise ValueError(f"non-finite score for stage {stage!r}")
        mean = sum(scores) / len(scores)
        per_stage[str(stage)] = {
            "stage": str(stage),
            "kind": stage_kind(stage, dataset),
            "score": mean,
            "mean": mean,
            "n": len(scores),
            "min": min(scores),
            "max": max(scores),
            "worst": min(scores) if higher else max(scores),
        }
    summary = {
        "direction": direction,
        "per_stage": per_stage,
        "mean": None,
        "worst": None,
        "std": None,
        "worst_stage": None,
        "n_stages": len(per_stage),
        "n": sum(entry["n"] for entry in per_stage.values()),
        "empty_stages": empty,
    }
    if not per_stage:
        return summary
    means = [entry["mean"] for entry in per_stage.values()]
    mean = sum(means) / len(means)
    std = math.sqrt(sum((value - mean) ** 2 for value in means) / len(means))
    worst = (min if higher else max)(per_stage.values(), key=lambda entry: entry["mean"])
    summary.update(mean=mean, worst=worst["mean"], std=std, worst_stage=worst["stage"])
    return summary


# --- stage scores from predictions ------------------------------------------

def _answer_of(row):
    if not isinstance(row, dict) or "answer" not in row:
        raise ValueError("every row needs an 'answer' field")
    return row["answer"]


def _prediction_labels(predictions):
    """Hard labels from the shapes ``app.training.predict_outputs`` / the host produce."""
    if isinstance(predictions, dict):
        labels = predictions.get("labels")
        if labels is None:
            labels = predictions.get("predictions")
        if labels is not None:
            return _numericless_list(labels, "labels")
        probabilities = predictions.get("scores")
        if probabilities is None:
            probabilities = predictions.get("probs")
        if probabilities is None:
            raise ValueError("classification predictions need 'labels' or 'scores'/'probs'")
        if (isinstance(probabilities, (list, tuple)) and probabilities
                and all(isinstance(item, dict) for item in probabilities)):
            # Host predict() output: one {label: score} mapping per row.
            return [_label_from_mapping(item) for item in probabilities]
        return _labels_from_probabilities(probabilities, predictions.get("classes"))
    sequence = _numericless_list(predictions, "predictions")
    if sequence and all(isinstance(item, dict) for item in sequence):
        return [_label_from_mapping(item) for item in sequence]
    return sequence


def _numericless_list(values, what):
    """Flatten a sequence / numpy array into a Python list without forcing floats."""
    if isinstance(values, np.ndarray):
        return values.reshape(-1).tolist() if values.ndim else [values.item()]
    if isinstance(values, (str, bytes, dict)) or values is None:
        raise ValueError(f"expected a sequence of {what}")
    return list(values)


def _labels_from_probabilities(probabilities, classes):
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("classification probabilities must be a 2-D matrix")
    if classes is None:
        raise ValueError("probability predictions need 'classes' (or pass hard 'labels')")
    classes = list(classes)
    if len(classes) != matrix.shape[1]:
        raise ValueError(f"got {len(classes)} classes for {matrix.shape[1]} probability columns")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("classification probabilities contain non-finite values")
    return [classes[int(index)] for index in np.argmax(matrix, axis=1)]


def _label_from_mapping(mapping):
    if isinstance(mapping.get("label"), str):
        return mapping["label"]
    scored = {key: value for key, value in mapping.items()
              if isinstance(value, (int, float)) and not isinstance(value, bool)}
    if not scored:
        raise ValueError("per-row prediction mapping needs a 'label' or numeric scores")
    return max(scored, key=scored.get)


def _accuracy(pairs):
    return sum(expected == predicted for expected, predicted in pairs) / len(pairs)


def _macro_f1(pairs):
    """Macro-F1 over the classes observed in either column (absent classes skipped)."""
    actual, predicted, correct = {}, {}, {}
    for expected, prediction in pairs:
        actual[expected] = actual.get(expected, 0) + 1
        predicted[prediction] = predicted.get(prediction, 0) + 1
        if expected == prediction:
            correct[expected] = correct.get(expected, 0) + 1
    observed = sorted(set(actual) | set(predicted), key=str)
    scores = [2 * correct.get(label, 0) / (actual.get(label, 0) + predicted.get(label, 0))
              for label in observed]
    return sum(scores) / len(scores) if scores else 0.0


def _regression_values(predictions):
    if isinstance(predictions, dict):
        values = predictions.get("values")
        if values is None:
            values = predictions.get("predictions")
    else:
        values = predictions
    if values is None:
        raise ValueError("regression predictions need 'values'")
    return _numeric_list(values)


def stage_scores_from_predictions(dataset, task, rows, predictions):
    """Score rows per stage, pooling only within each stage.

    ``predictions`` accepts the shapes the harness already produces:

    * classification: ``{"labels": [...], "scores": probs, "classes": [...]}``,
      a plain sequence of labels, a probability matrix plus ``classes``, or
      ``{label: score}`` per row;
    * regression: ``{"values": [...]}`` or a plain sequence of numbers.

    Per stage it reports ``score`` (the dataset metric: Macro-F1 or RMSE), the raw
    metric key (``macro_f1`` / ``rmse`` + ``accuracy`` / ``mae``), ``n`` and
    ``kind``.  Macro-F1 averages only the classes that occur in that stage.
    ``stage_metrics`` adds the worst stage; ``overall`` is the pooled metric over
    all rows.  Rows are grouped with :func:`infer_stage`, so A with a single ``b2``
    stage works.
    """
    key = _dataset_key(dataset)
    contract = DATASETS.get(key, {})
    if task is None:
        task = contract.get("task")
    task = str(task).strip().lower() if task is not None else None
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'")
    rows = list(rows)
    if not rows:
        raise ValueError("rows must not be empty")
    stages = infer_stage(rows, key if key is not None else dataset)
    direction = contract.get("direction") or ("higher" if task == "classification" else "lower")

    if task == "classification":
        labels = _prediction_labels(predictions)
        if len(labels) != len(rows):
            raise ValueError(f"got {len(rows)} rows but {len(labels)} predictions")
        pairs = [(_answer_of(row), label) for row, label in zip(rows, labels)]
        grouped = {}
        for pair, stage in zip(pairs, stages):
            grouped.setdefault(stage, []).append(pair)
        per_stage, scores_by_stage = {}, {}
        for stage, stage_pairs in grouped.items():
            accuracy = _accuracy(stage_pairs)
            macro_f1 = _macro_f1(stage_pairs)
            per_stage[stage] = {
                "stage": stage,
                "kind": stage_kind(stage, key),
                "n": len(stage_pairs),
                "score": macro_f1,
                "macro_f1": macro_f1,
                "accuracy": accuracy,
                "labels": sorted({str(expected) for expected, _ in stage_pairs}
                                 | {str(predicted) for _, predicted in stage_pairs}),
            }
            scores_by_stage[stage] = [macro_f1]
        overall = {"accuracy": _accuracy(pairs), "macro_f1": _macro_f1(pairs), "n": len(rows)}
        metric = "macro_f1"
    else:
        values = _regression_values(predictions)
        if len(values) != len(rows):
            raise ValueError(f"got {len(rows)} rows but {len(values)} predictions")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("regression predictions contain non-finite values")
        errors_by_stage, all_errors = {}, []
        for row, value, stage in zip(rows, values, stages):
            target = float(_answer_of(row))
            if not math.isfinite(target):
                raise ValueError("regression answers contain non-finite values")
            error = value - target
            errors_by_stage.setdefault(stage, []).append(error)
            all_errors.append(error)
        per_stage, scores_by_stage = {}, {}
        for stage, errors in errors_by_stage.items():
            rmse = math.sqrt(sum(error ** 2 for error in errors) / len(errors))
            mae = sum(abs(error) for error in errors) / len(errors)
            per_stage[stage] = {"stage": stage, "kind": stage_kind(stage, key), "n": len(errors),
                                "score": rmse, "rmse": rmse, "mae": mae}
            scores_by_stage[stage] = [rmse]
        overall = {"rmse": math.sqrt(sum(error ** 2 for error in all_errors) / len(all_errors)),
                   "mae": sum(abs(error) for error in all_errors) / len(all_errors),
                   "n": len(rows)}
        metric = "rmse"

    summary = stage_metrics(scores_by_stage, direction=direction,
                            dataset=key if key is not None else None)
    return {
        "dataset": key if key is not None else str(dataset),
        "task": task,
        "metric": metric,
        "direction": direction,
        "per_stage": per_stage,
        "scores_by_stage": scores_by_stage,
        "overall": overall[metric],
        "overall_metrics": overall,
        "mean": summary["mean"],
        "worst": summary["worst"],
        "std": summary["std"],
        "worst_stage": summary["worst_stage"],
        "n_stages": summary["n_stages"],
        "n": len(rows),
        "stage_metrics": summary,
    }


# --- drift signals -----------------------------------------------------------

def _feature_matrix(features, label):
    try:
        matrix = np.asarray(features, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} features must be a numeric 2-D matrix: {error}") from None
    if matrix.ndim != 2:
        raise ValueError(f"{label} features must be a 2-D matrix (rows x features)")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{label} features are empty")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} features contain non-finite values")
    return matrix


def _psi(reference, current, bins=PSI_BINS):
    """PSI over reference deciles, with an equality split when the reference is constant."""
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if np.unique(reference).size < 2:
        # A constant reference cannot be deciled: measure how much of the current
        # sample leaves that single value instead of silently reporting zero.
        equal = float(np.mean(current == reference[0]))
        reference_share = np.array([1.0, 0.0])
        current_share = np.array([equal, 1.0 - equal])
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)[1:-1]))
        if edges.size == 0:
            edges = np.array([float(reference.min())])
        count = edges.size + 1
        reference_share = np.bincount(
            np.searchsorted(edges, reference, side="right"), minlength=count) / reference.size
        current_share = np.bincount(
            np.searchsorted(edges, current, side="right"), minlength=count) / current.size
    reference_share = np.clip(reference_share, _EPS, None)
    current_share = np.clip(current_share, _EPS, None)
    reference_share /= reference_share.sum()
    current_share /= current_share.sum()
    return float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))


def _confidence_stats(confidences):
    """Confidence/entropy statistics from 1-D max-confidence or 2-D probabilities."""
    if confidences is None:
        return None
    if isinstance(confidences, dict):
        matrix = confidences.get("scores")
        if matrix is None:
            matrix = confidences.get("probs")
        if matrix is None:
            raise ValueError("confidences mapping needs 'scores'/'probs'")
        confidences = matrix
    if (isinstance(confidences, (list, tuple)) and confidences
            and all(isinstance(row, dict) for row in confidences)):
        if all(isinstance(row.get("score"), (int, float)) and not isinstance(row.get("score"), bool)
               for row in confidences):
            # Host predict() output: one {"label", "score"} dict per row -> max confidence only.
            confidences = [float(row["score"]) for row in confidences]
        else:
            keys = sorted({key for row in confidences for key, value in row.items()
                           if isinstance(value, (int, float)) and not isinstance(value, bool)})
            if not keys:
                raise ValueError("per-row prediction mappings need numeric scores")
            confidences = np.asarray([[float(row.get(key, 0.0)) for key in keys]
                                      for row in confidences], dtype=np.float64)
    array = np.asarray(confidences, dtype=np.float64)
    if array.ndim == 2:
        probabilities = array
        if probabilities.shape[0] == 0 or probabilities.shape[1] == 0:
            raise ValueError("probabilities are empty")
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("probabilities contain non-finite values")
        if np.any(probabilities < 0.0):
            raise ValueError("probabilities must be non-negative")
        totals = probabilities.sum(axis=1)
        if np.any(totals <= 0.0):
            raise ValueError("probability rows must have a positive sum")
        probabilities = probabilities / totals[:, None]
        confidence = probabilities.max(axis=1)
        entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, _EPS)), axis=1)
        stats = {
            "n": int(confidence.size),
            "mean_max": float(confidence.mean()),
            "min_max": float(confidence.min()),
            "max_max": float(confidence.max()),
            "entropy_mean": float(entropy.mean()),
            "entropy_max": float(entropy.max()),
            "n_classes": int(probabilities.shape[1]),
            "entropy_normalized_mean": (float(entropy.mean() / math.log(probabilities.shape[1]))
                                        if probabilities.shape[1] > 1 else 0.0),
        }
        return stats
    if array.ndim == 1:
        if array.size == 0:
            raise ValueError("confidences are empty")
        if not np.all(np.isfinite(array)):
            raise ValueError("confidences contain non-finite values")
        if np.any((array < -1e-9) | (array > 1.0 + 1e-9)):
            raise ValueError("confidences must be within [0, 1]")
        confidence = np.clip(array, 0.0, 1.0)
        return {"n": int(confidence.size),
                "mean_max": float(confidence.mean()),
                "min_max": float(confidence.min()),
                "max_max": float(confidence.max())}
    raise ValueError("confidences must be a 1-D max-confidence vector or a 2-D probability matrix")


def _severity_ratio(value, threshold, higher_is_worse):
    if value is None or threshold is None or threshold <= 0.0:
        return 0.0
    ratio = (value - threshold) / threshold if higher_is_worse else (threshold - value) / threshold
    return float(max(0.0, ratio))


def drift_signals(reference_features, current_features, confidences=None, thresholds=None,
                  psi_bins=PSI_BINS, top_k=3):
    """Compare current features with a reference window.

    Features are ``rows x features`` matrices; PSI is computed per feature over
    ``psi_bins`` reference deciles and reported as mean/max (with the top features).
    ``confidences`` is either a 1-D vector of per-row max confidence or a 2-D
    probability matrix (then prediction entropy is reported too, in nats).

    Default alarms (all can be overridden with ``thresholds``): PSI max > 1.0,
    mean max confidence < 0.85, mean entropy > 0.30.  The returned ``signals`` list
    is already shaped for one ``drift.alarm`` span per entry::

        {"signal": "psi", "value": 1.8, "threshold": 1.0, "alarm": True, "severity": 0.8}

    ``psi`` / ``confidence`` / ``entropy`` blocks hold the details, and the flat
    ``psi_mean`` / ``psi_max`` / ``confidence_mean`` / ``entropy_mean`` keys make
    the awkward values easy to put on a span.
    """
    if int(psi_bins) < 2:
        raise ValueError("psi_bins must be at least 2")
    reference = _feature_matrix(reference_features, "reference")
    current = _feature_matrix(current_features, "current")
    if reference.shape[1] != current.shape[1]:
        raise ValueError(f"feature count differs: {reference.shape[1]} vs {current.shape[1]}")
    bins = int(psi_bins)
    per_feature = [_psi(reference[:, index], current[:, index], bins)
                   for index in range(reference.shape[1])]
    psi_mean = float(np.mean(per_feature))
    psi_max = float(np.max(per_feature))
    order = sorted(range(len(per_feature)), key=lambda index: per_feature[index], reverse=True)
    top = [{"index": int(index), "psi": float(per_feature[index])}
           for index in order[:max(int(top_k), 0)]]

    merged = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        merged.update({key: float(value) for key, value in thresholds.items()})
    conf_stats = _confidence_stats(confidences)
    psi_alarm = psi_max > merged["psi"]
    confidence_alarm = bool(conf_stats is not None
                            and conf_stats["mean_max"] < merged["confidence"])
    entropy_mean = conf_stats.get("entropy_mean") if conf_stats is not None else None
    entropy_alarm = bool(entropy_mean is not None and entropy_mean > merged["entropy"])

    psi_block = {"mean": psi_mean, "max": psi_max, "per_feature": per_feature, "top": top,
                 "bins": bins, "threshold": merged["psi"], "alarm": psi_alarm}
    confidence_block = None
    entropy_block = None
    if conf_stats is not None:
        confidence_block = {"mean_max": conf_stats["mean_max"], "min_max": conf_stats["min_max"],
                            "max_max": conf_stats["max_max"], "n": conf_stats["n"],
                            "threshold": merged["confidence"], "alarm": confidence_alarm}
        if "entropy_mean" in conf_stats:
            entropy_block = {"mean": conf_stats["entropy_mean"],
                             "max": conf_stats["entropy_max"],
                             "normalized_mean": conf_stats["entropy_normalized_mean"],
                             "n_classes": conf_stats["n_classes"], "n": conf_stats["n"],
                             "threshold": merged["entropy"], "alarm": entropy_alarm}

    signals = [{"signal": "psi", "value": psi_max, "threshold": merged["psi"],
                "alarm": psi_alarm,
                "severity": _severity_ratio(psi_max, merged["psi"], higher_is_worse=True)}]
    if conf_stats is not None:
        signals.append({"signal": "confidence", "value": conf_stats["mean_max"],
                        "threshold": merged["confidence"], "alarm": confidence_alarm,
                        "severity": _severity_ratio(conf_stats["mean_max"], merged["confidence"],
                                                    higher_is_worse=False)})
    if entropy_block is not None:
        signals.append({"signal": "entropy", "value": entropy_mean,
                        "threshold": merged["entropy"], "alarm": entropy_alarm,
                        "severity": _severity_ratio(entropy_mean, merged["entropy"],
                                                    higher_is_worse=True)})
    reasons = [signal["signal"] for signal in signals if signal["alarm"]]
    highest = max(signals, key=lambda signal: signal["severity"])
    return {
        "alarm": bool(reasons),
        "reasons": reasons,
        "signals": signals,
        "worst_signal": highest["signal"] if reasons else None,
        "thresholds": merged,
        "psi": psi_block,
        "confidence": confidence_block,
        "entropy": entropy_block,
        "psi_mean": psi_mean,
        "psi_max": psi_max,
        "confidence_mean": conf_stats["mean_max"] if conf_stats is not None else None,
        "entropy_mean": entropy_mean,
        "n_reference": int(reference.shape[0]),
        "n_current": int(current.shape[0]),
        "n_features": int(reference.shape[1]),
    }


# --- shift attribution -------------------------------------------------------

def _centroids(labels, features):
    centroids, counts = {}, {}
    for label, vector in zip(labels, features):
        counts[label] = counts.get(label, 0) + 1
        if label in centroids:
            centroids[label] = centroids[label] + vector
        else:
            centroids[label] = vector.copy()
    for label in centroids:
        centroids[label] = centroids[label] / counts[label]
    return centroids, counts


def classify_shift(reference_labels, current_labels, reference_features, current_features,
                   ratio_low=0.8, ratio_high=1.8, label_tv=0.15, min_shift=_MIN_DISTANCE):
    """Attribute a drift to a covariate shift, a label-mix shift, or nothing.

    The feature-centroid displacement of the whole current window is compared with
    the (support-weighted) displacement of the class-conditional centroids:

    * ``ratio = class_conditional_shift / full_shift``;
    * ``ratio`` in ``[ratio_low, ratio_high]`` (0.8-1.8 by default) means the overall
      movement is explained by class-conditional movement -> ``covariate``;
    * a significant label-distribution change (total variation > ``label_tv``) with
      ``ratio < ratio_low`` means the movement comes from the class mix -> ``label_mix``;
    * no movement and no label change -> ``unknown``;
    * both signals present -> ``covariate`` with ``mixed=True``.

    Returns ``shift``/``kind``, the numeric evidence, per-class counts/displacements
    and the thresholds, which is what the ``diagnose.attribution`` span records.
    For regression datasets pass discretised labels (e.g. RUL bins) when the
    ``label_mix`` branch matters; exact continuous targets are treated as classes
    with one sample each.
    """
    reference = _feature_matrix(reference_features, "reference")
    current = _feature_matrix(current_features, "current")
    if reference.shape[1] != current.shape[1]:
        raise ValueError(f"feature count differs: {reference.shape[1]} vs {current.shape[1]}")
    reference_labels = list(reference_labels)
    current_labels = list(current_labels)
    if len(reference_labels) != reference.shape[0] or len(current_labels) != current.shape[0]:
        raise ValueError("labels and features must have the same length")
    ratio_low = float(ratio_low)
    ratio_high = float(ratio_high)
    label_tv = float(label_tv)
    min_shift = float(min_shift)
    if ratio_low < 0.0 or ratio_high < ratio_low:
        raise ValueError("need 0 <= ratio_low <= ratio_high")
    if not 0.0 <= label_tv <= 1.0:
        raise ValueError("label_tv must be within [0, 1]")

    reference_centroid = reference.mean(axis=0)
    current_centroid = current.mean(axis=0)
    full_shift = float(np.linalg.norm(current_centroid - reference_centroid))
    reference_classes, reference_counts = _centroids(reference_labels, reference)
    current_classes, current_counts = _centroids(current_labels, current)
    shared = [label for label in reference_classes if label in current_classes]
    per_class = {}
    displacements = []
    for label in sorted(set(reference_counts) | set(current_counts), key=str):
        shift = None
        if label in reference_classes and label in current_classes:
            shift = float(np.linalg.norm(current_classes[label] - reference_classes[label]))
            displacements.append((min(reference_counts[label], current_counts[label]), shift))
        per_class[str(label)] = {"ref_n": int(reference_counts.get(label, 0)),
                                 "cur_n": int(current_counts.get(label, 0)),
                                 "centroid_shift": shift}
    weight_sum = sum(weight for weight, _ in displacements)
    covariate_shift = (sum(weight * shift for weight, shift in displacements) / weight_sum
                       if weight_sum else 0.0)
    ratio = covariate_shift / full_shift if full_shift > min_shift else 1.0

    union = set(reference_counts) | set(current_counts)
    label_mix_shift = 0.5 * sum(
        abs(reference_counts.get(label, 0) / len(reference_labels)
            - current_counts.get(label, 0) / len(current_labels))
        for label in union)

    if full_shift <= min_shift:
        kind = "label_mix" if label_mix_shift > label_tv else "unknown"
    elif label_mix_shift > label_tv and ratio < ratio_low:
        kind = "label_mix"
    else:
        kind = "covariate"
    explained = bool(ratio_low <= ratio <= ratio_high)
    mixed = bool(label_mix_shift > label_tv and explained)
    evidence = {"full_shift": full_shift, "covariate_shift": covariate_shift, "ratio": ratio,
                "label_shift": label_mix_shift, "explained": explained, "mixed": mixed,
                "shared_classes": [str(label) for label in shared]}
    return {
        "shift": kind,
        "kind": kind,
        "mixed": mixed,
        "explained": explained,
        "ratio": ratio,
        "covariate_shift": covariate_shift,
        "full_shift": full_shift,
        "label_shift": label_mix_shift,
        "label_tv": label_mix_shift,
        "per_class": per_class,
        "n_reference": int(reference.shape[0]),
        "n_current": int(current.shape[0]),
        "thresholds": {"ratio_low": ratio_low, "ratio_high": ratio_high,
                       "label_tv": label_tv, "min_shift": min_shift},
        "evidence": evidence,
    }


# --- deploy / rollback -------------------------------------------------------

def deploy_decision(parent_value, candidate_value, margin=0.02, direction="higher"):
    """Compare a candidate with its parent under ``margin``; deploy only if better.

    ``gain`` is the improvement in the metric direction (positive = better).  The
    candidate deploys only when ``gain > margin`` (strict), rolls back when
    ``gain < -margin`` and holds the parent in the undecided band, so a noisy
    improvement never displaces the parent.  ``passed`` means "not worse than the
    parent by more than ``margin``" (``hold`` passes).  Non-finite/missing values
    return ``hold`` with ``passed=False`` instead of raising, so a broken candidate
    can never be deployed.
    """
    direction = _direction(direction)
    try:
        margin = float(margin)
    except (TypeError, ValueError):
        raise ValueError("margin must be a number") from None
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("margin must be a finite non-negative number")
    try:
        parent, candidate = float(parent_value), float(candidate_value)
        valid = math.isfinite(parent) and math.isfinite(candidate)
    except (TypeError, ValueError):
        parent = candidate = None
        valid = False
    if not valid:
        return {"direction": direction, "margin": margin, "parent_value": None,
                "candidate_value": None, "delta": None, "gain": None, "decision": "hold",
                "passed": False, "deploy": False, "rollback": False, "hold": True,
                "reason": "missing or non-finite metric value"}
    delta = candidate - parent
    gain = delta if direction == "higher" else -delta
    if gain > margin:
        decision, passed = "deploy", True
        reason = f"candidate gains {gain:.6g} > margin {margin:.6g}"
    elif gain < -margin:
        decision, passed = "rollback", False
        reason = f"candidate loses {-gain:.6g} > margin {margin:.6g}"
    else:
        decision, passed = "hold", True
        reason = f"candidate within margin {margin:.6g} (gain {gain:.6g})"
    return {"direction": direction, "margin": margin, "parent_value": parent,
            "candidate_value": candidate, "delta": delta, "gain": gain,
            "decision": decision, "passed": passed, "deploy": decision == "deploy",
            "rollback": decision == "rollback", "hold": decision == "hold", "reason": reason}


# --- recovery plan -----------------------------------------------------------

def _nested(mapping, block, key):
    value = mapping.get(block)
    return value.get(key) if isinstance(value, dict) else None


def _signal_value(alarm, signal):
    signals = alarm.get("signals")
    if isinstance(signals, list):
        for entry in signals:
            if isinstance(entry, dict) and entry.get("signal") == signal:
                return _number(entry.get("value"))
    return None


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _alarm_value(alarm, block, key, *flat):
    value = _nested(alarm, block, key)
    if value is None:
        scalar = alarm.get(block)
        if isinstance(scalar, (int, float)) and not isinstance(scalar, bool):
            value = scalar
    if value is None:
        for candidate in flat:
            if alarm.get(candidate) is not None:
                value = alarm[candidate]
                break
    if value is None:
        value = _signal_value(alarm, block)
    return _number(value)


def _shift_name(alarm):
    for key in ("shift", "kind", "attribution", "diagnose", "shift_class"):
        value = alarm.get(key)
        if isinstance(value, str):
            candidates = [value]
        elif isinstance(value, dict):
            candidates = [value.get(nested) for nested in ("shift", "kind", "attribution", "diagnose")]
        else:
            candidates = []
        for candidate in candidates:
            if not isinstance(candidate, str):
                continue
            text = candidate.strip().lower().replace("-", "_")
            if text == "labelmix":
                return "label_mix"
            if text in ("covariate", "label_mix", "mixed", "unknown", "none"):
                return text
    return "unknown"


def _drift_alarm(alarm):
    if alarm.get("alarm") is True:
        return True
    for block in ("psi", "confidence", "entropy"):
        value = alarm.get(block)
        if isinstance(value, dict) and value.get("alarm") is True:
            return True
    signals = alarm.get("signals")
    return bool(isinstance(signals, list) and any(
        isinstance(entry, dict) and entry.get("alarm") is True for entry in signals))


def _rollback_requested(alarm):
    if alarm.get("rollback") is True:
        return True
    decision = alarm.get("decision")
    return bool(isinstance(decision, str) and decision.strip().lower() == "rollback")


def _triggered(alarm):
    return _drift_alarm(alarm) or _rollback_requested(alarm) or _shift_name(alarm) in (
        "covariate", "label_mix", "mixed")


def _severity(alarm, thresholds):
    explicit = alarm.get("severity")
    if isinstance(explicit, str) and explicit.strip().lower() in ("low", "medium", "high"):
        return explicit.strip().lower()
    psi = _alarm_value(alarm, "psi", "max", "psi_max")
    confidence = _alarm_value(alarm, "confidence", "mean_max", "confidence_mean")
    entropy = _alarm_value(alarm, "entropy", "mean", "entropy_mean")
    high = ((psi is not None and psi >= 2.0 * thresholds["psi"])
            or (confidence is not None and confidence <= 0.5)
            or (entropy is not None and entropy >= 2.0 * thresholds["entropy"]))
    signals = alarm.get("signals")
    if isinstance(signals, list):
        # A caller can supply its own alarm (e.g. worst_stage regression) with a
        # normalised severity; >= 1.0 is treated like a two-times-threshold drift.
        high = high or any(
            isinstance(entry, dict) and entry.get("alarm") is True
            and (_number(entry.get("severity")) or 0.0) >= 1.0
            for entry in signals)
    return "high" if high else "medium"


def recovery_plan(alarm, dataset=None, thresholds=None):
    """Map a drift alarm / rollback to recovery actions the host can turn into jobs.

    ``alarm`` may be a :func:`drift_signals` result, a :func:`deploy_decision`
    result (a rollback), a :func:`classify_shift` result, or any of them merged into
    one dict.  Returns a list of action names, most specific first::

        A + covariate shift -> ["psi_scale"]        (high severity: + "retrain")
        C + covariate shift -> ["per_regime"]       (high severity: + "retrain")
        B + covariate shift -> ["replay"]           (high severity: + "retrain")
        label-mix shift     -> ["retrain"]
        rollback only       -> ["replay"]
        no alarm / no rollback -> []

    ``thresholds`` defaults to :data:`DEFAULT_THRESHOLDS`; thresholds carried on the
    alarm itself take precedence unless given explicitly here.
    """
    if not isinstance(alarm, dict) or not _triggered(alarm):
        return []
    merged = dict(DEFAULT_THRESHOLDS)
    if isinstance(alarm.get("thresholds"), dict):
        merged.update({key: float(value) for key, value in alarm["thresholds"].items()
                       if key in merged})
    if thresholds:
        merged.update({key: float(value) for key, value in thresholds.items() if key in merged})
    if _rollback_requested(alarm) and not _drift_alarm(alarm) and _shift_name(alarm) == "unknown":
        return ["replay"]
    key = _dataset_key(dataset)
    severity = _severity(alarm, merged)
    if _shift_name(alarm) == "label_mix":
        return ["retrain"]
    if key == "A":
        actions = ["psi_scale", "retrain"] if severity == "high" else ["psi_scale"]
    elif key == "C":
        actions = ["per_regime", "retrain"] if severity == "high" else ["per_regime"]
    elif key == "B":
        actions = ["replay", "retrain"] if severity == "high" else ["replay"]
    else:
        actions = ["retrain"] if severity == "high" else ["replay"]
    return list(dict.fromkeys(actions))


# --- cost summary ------------------------------------------------------------

def _count(value, name):
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be an integer count")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    number = int(round(number))
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _seconds(value, name):
    if value is None:
        return 0.0
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number of seconds")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize_cost(labels=0, train_rows=0, tokens_in=0, tokens_out=0, wall_seconds=0.0):
    """Summarise run cost and the resource-efficiency ratios the score looks at.

    ``tokens_input`` / ``tokens_output`` are aliases of ``tokens_in`` / ``tokens_out``
    for the trace attribute names.  Efficiency ratios are ``None`` instead of
    dividing by zero (a run without labels/train rows still summarises cleanly).
    Negative or non-finite inputs raise ``ValueError``.
    """
    counts = {"labels": _count(labels, "labels"), "train_rows": _count(train_rows, "train_rows"),
              "tokens_in": _count(tokens_in, "tokens_in"),
              "tokens_out": _count(tokens_out, "tokens_out")}
    wall = _seconds(wall_seconds, "wall_seconds")
    tokens_total = counts["tokens_in"] + counts["tokens_out"]
    return {
        **counts,
        "tokens_input": counts["tokens_in"],
        "tokens_output": counts["tokens_out"],
        "tokens_total": tokens_total,
        "wall_seconds": wall,
        "wall_minutes": wall / 60.0,
        "rows_per_label": _ratio(counts["train_rows"], counts["labels"]),
        "tokens_per_label": _ratio(tokens_total, counts["labels"]),
        "tokens_per_row": _ratio(tokens_total, counts["train_rows"]),
        "wall_seconds_per_label": _ratio(wall, counts["labels"]),
        "wall_seconds_per_row": _ratio(wall, counts["train_rows"]),
    }

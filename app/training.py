"""Recipe-based continuation training on top of the official baseline model.

Adds weight decay (AdamW-style), EMA, learning-rate schedules, early stopping,
Adam-moment reset, robust preprocessing and post-hoc output calibration, while
keeping the official checkpoint format, report schema and lineage checks intact.

Used as an experiment subprocess by app/experiments.py:

    python -m app.training --dataset B --train ... --validation ... \
        --parent ... --output DIR --recipe wd --stage round-01-wd
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np

from inputs.A.baselines.data import read_dataset
from inputs.A.baselines.model import Model, checkpoint_digest
from inputs.A.baselines.train import metrics as baseline_metrics

from .baseline_runtime import read_json, sha256


FILES = ("checkpoint.npz", "training.json", "history.jsonl")

# Recipe parameters
#   lr_mult       multiplier on the parent learning rate
#   epochs        maximum epochs (early stopping may stop sooner)
#   weight_decay  decoupled weight decay (AdamW); 0 = official Adam
#   adam_reset    zero inherited Adam moments and restart the bias-correction clock
#   ema           Polyak averaging decay (0 = off); averaged weights are saved
#   patience      early-stop patience in epochs (0 = off)
#   prep          official | robust (median/IQR scaling fitted on train only)
#   shrink        regression output shrink towards the training target mean
#   lr_schedule   constant | cosine
RECIPES = {
    # Every recipe trains for several epochs and keeps the best validation epoch
    # (early stopping), so a round never submits a noisy single-epoch model.
    "continue": {"lr_mult": 1.0, "epochs": 10, "patience": 3},
    "half-rate": {"lr_mult": 0.5, "epochs": 10, "patience": 3},
    "e4": {"lr_mult": 1.0, "epochs": 10, "patience": 3},
    "wd": {"lr_mult": 0.5, "epochs": 10, "weight_decay": 1e-2, "patience": 3},
    "wd-reset": {"lr_mult": 0.3, "epochs": 10, "weight_decay": 1e-2, "adam_reset": True, "patience": 3},
    "ema": {"lr_mult": 0.5, "epochs": 10, "ema": 0.9, "patience": 3},
    "ema-cosine": {"lr_mult": 0.5, "epochs": 10, "ema": 0.95, "patience": 3, "lr_schedule": "cosine"},
    "robust": {"lr_mult": 0.5, "epochs": 10, "prep": "robust", "patience": 3},
    "robust-wd": {"lr_mult": 0.3, "epochs": 10, "prep": "robust", "weight_decay": 1e-2,
                  "adam_reset": True, "patience": 3},
    "full": {"lr_mult": 0.3, "epochs": 10, "weight_decay": 1e-2, "adam_reset": True,
             "ema": 0.9, "patience": 3, "prep": "robust"},
    "robust-full": {"lr_mult": 0.3, "epochs": 10, "prep": "robust", "weight_decay": 1e-2,
                    "adam_reset": True, "ema": 0.9, "patience": 3},
    # Longer runs for the recipe that already looks best (save-best keeps them safe).
    "full-cw": {"lr_mult": 0.3, "epochs": 10, "prep": "robust", "weight_decay": 1e-2, "adam_reset": True,
                "ema": 0.9, "patience": 3, "class_weight": {"Acetaldehyde": 2}},
    "full-long": {"lr_mult": 0.2, "epochs": 25, "weight_decay": 1e-2, "adam_reset": True,
                  "ema": 0.95, "patience": 5, "prep": "robust"},
    "robust-long": {"lr_mult": 0.2, "epochs": 25, "prep": "robust", "patience": 5},
    "ema-long": {"lr_mult": 0.2, "epochs": 25, "ema": 0.95, "patience": 5, "lr_schedule": "cosine"},
    # Warm-start variants: continue the selected parent for much longer without
    # touching its normalization or Adam moments. Repeating these across rounds is
    # meaningful because the parent changes after every accepted candidate.
    "polish-lr010": {"lr_mult": 0.1, "epochs": 40, "patience": 10, "min_epochs": 20},
    "polish-lr020": {"lr_mult": 0.2, "epochs": 40, "patience": 10, "min_epochs": 20},
    "polish-lr030": {"lr_mult": 0.3, "epochs": 40, "patience": 10, "min_epochs": 20},
    "polish-ema-lr010": {"lr_mult": 0.1, "epochs": 40, "patience": 10, "min_epochs": 10, "ema": 0.95},
    "polish-ema-lr020": {"lr_mult": 0.2, "epochs": 40, "patience": 10, "min_epochs": 10, "ema": 0.95},
    "polish-cw-lr020": {"lr_mult": 0.2, "epochs": 40, "patience": 10, "min_epochs": 10,
                        "class_weight": {"Acetaldehyde": 2}},
    "polish-long-lr010": {"lr_mult": 0.1, "epochs": 80, "patience": 16, "min_epochs": 30},
    "polish-long-lr020": {"lr_mult": 0.2, "epochs": 80, "patience": 16, "min_epochs": 30, "ema": 0.95},
    "robust-wd-long": {"lr_mult": 0.15, "epochs": 25, "prep": "robust", "weight_decay": 1e-2,
                       "adam_reset": True, "patience": 5},
    "robust-full-long": {"lr_mult": 0.15, "epochs": 25, "prep": "robust", "weight_decay": 1e-2,
                         "adam_reset": True, "ema": 0.95, "patience": 5},
}




# Every recipe must be able to converge: the old 10-epoch cap plus a 3-epoch patience
# stopped training while validation still improved.
for _recipe in RECIPES.values():
    _recipe["patience"] = max(int(_recipe.get("patience", 10)), 10)
    _recipe["epochs"] = max(int(_recipe.get("epochs", 10)), 40)
    _recipe["min_epochs"] = max(10, int(_recipe["epochs"]) // 4)


def robust_scaling(x):
    median = np.median(x, axis=0)
    q75, q25 = np.percentile(x, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    fallback = np.std(x, axis=0)
    scale = np.where(scale < 1e-12, fallback, scale)
    scale = np.where(scale < 1e-12, 1.0, scale)
    return median, scale


def _fit_epoch(model, x, y, *, weight_decay, lr, schedule, ema, shadow, clock, class_weights=None):
    x = model.normalized(x)
    if model.meta["task"] == "regression":
        target = (y - model.meta["target_mean"]) / model.meta["target_scale"]
    else:
        target = y
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
    order = rng.permutation(len(x))
    loss_sum = 0.0
    effective_lr = lr * schedule
    for start in range(0, len(order), model.meta["batch_size"]):
        indices = order[start:start + model.meta["batch_size"]]
        batch, expected = x[indices], target[indices]
        hidden, logits = model.forward(batch)
        if model.meta["task"] == "classification":
            logits = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            sample_weight = (np.array([class_weights.get(model.meta["classes"][index], 1.0)
                                       for index in expected]) if class_weights else np.ones(len(indices)))
            loss_sum -= float(np.sum(sample_weight * np.log(
                np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300))))
            delta = probabilities
            delta[np.arange(len(indices)), expected] -= 1
            delta *= sample_weight[:, None]
            delta /= len(indices)
        else:
            error = logits[:, 0] - expected
            loss_sum += float(np.sum(error ** 2))
            delta = (2 * error / len(indices))[:, None]
        gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
        hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
        gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
        if not math.isfinite(norm):
            raise ValueError("nonfinite gradient")
        model.meta["steps"] += 1
        clock[0] += 1
        for name, gradient in gradients.items():
            gradient = gradient * min(1.0, 5.0 / max(norm, 1e-12))
            model.first[name] = .9 * model.first[name] + .1 * gradient
            model.second[name] = .999 * model.second[name] + .001 * gradient ** 2
            first = model.first[name] / (1 - .9 ** clock[0])
            second = model.second[name] / (1 - .999 ** clock[0])
            model.params[name] -= effective_lr * first / (np.sqrt(second) + 1e-8)
            if weight_decay and name in ("w1", "w2"):
                model.params[name] -= effective_lr * weight_decay * model.params[name]
        if ema and shadow is not None:
            for name, value in model.params.items():
                shadow[name] = ema * shadow[name] + (1 - ema) * value
        if not all(np.all(np.isfinite(p)) for p in model.params.values()):
            raise ValueError("nonfinite model state")
    model.meta["epochs"] += 1
    return loss_sum / len(x)


def _submission_predict(directory, dataset, task, inputs):
    """Call the same prediction entry the host uses, so scores agree bit for bit."""
    from .contest_submission import predict as submission_predict
    source = Path(directory).resolve()
    if source.is_file():
        directory, checkpoint = source.parent, source
    else:
        directory, checkpoint = source, source / "checkpoint.npz"
    saved = {name: os.environ.get(name) for name in ("CONTEST_LOCAL_MODEL_DIR", "CONTEST_ARTIFACT_PATH")}
    os.environ["CONTEST_LOCAL_MODEL_DIR"] = str(directory)
    os.environ["CONTEST_ARTIFACT_PATH"] = str(checkpoint)
    try:
        sample = SimpleNamespace(task=task, inputs=inputs, dataset_key=dataset)
        return submission_predict(sample, directory)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _load_for_eval(directory):
    source = Path(directory).resolve()
    checkpoint = source if source.is_file() else source / "checkpoint.npz"
    model = Model.load(checkpoint)
    from inputs.A.baselines.data import flatten
    from .trainer import transform_inputs
    return model, flatten, transform_inputs


def _batched_outputs(directory, task, rows):
    """One matrix forward for the whole row set; returns per-row labels/values."""
    model, flatten, transform_inputs = _load_for_eval(directory)
    features = np.asarray([transform_inputs(model, flatten(row["inputs"])[1]) for row in rows],
                          dtype=np.float64)
    expected = [row["answer"] for row in rows]
    if task == "classification":
        probabilities = model.predict(features)
        classes = list(model.meta["classes"])
        labels = [classes[int(index)] for index in np.argmax(probabilities, axis=1)]
        return {"task": "classification", "labels": labels, "scores": probabilities,
                "expected": expected, "features": features}
    values = model.predict(features)
    calibration = model.meta.get("calibration") or {}
    if calibration.get("kind") == "shrink":
        center = float(calibration["center"])
        factor = float(calibration["factor"])
        values = np.maximum(0.0, center + factor * (values - center))
    return {"task": "regression", "values": values,
            "expected": np.asarray(expected, dtype=np.float64), "features": features}


def predict_outputs(directory, dataset, task, rows):
    """Per-row outputs used by stage/monitor code (batched whenever possible)."""
    if len(rows) > 200:
        return _batched_outputs(directory, task, rows)
    outputs = [_submission_predict(directory, dataset, task, row["inputs"]) for row in rows]
    expected = [row["answer"] for row in rows]
    if task == "classification":
        labels = [max(output, key=lambda item: item["score"])["label"] for output in outputs]
        return {"task": "classification", "labels": labels,
                "scores": np.asarray([[item["score"] for item in output] for output in outputs]),
                "expected": expected, "features": None}
    return {"task": "regression",
            "values": np.asarray([output["value"] for output in outputs], dtype=np.float64),
            "expected": np.asarray(expected, dtype=np.float64), "features": None}


def _batched_predict_scores(directory, task, rows):
    """Vectorised scoring for both tasks: one matrix forward instead of one call per row."""
    outputs = _batched_outputs(directory, task, rows)
    if outputs["task"] == "classification":
        labels = outputs["labels"]
        expected = outputs["expected"]
        predicted, actual, correct = {}, {}, {}
        for label, target in zip(labels, expected):
            predicted[label] = predicted.get(label, 0) + 1
            actual[target] = actual.get(target, 0) + 1
            if label == target:
                correct[label] = correct.get(label, 0) + 1
        observed = set(actual) | set(predicted)
        f1 = [2 * correct.get(label, 0) / (actual.get(label, 0) + predicted.get(label, 0))
              for label in observed]
        return {"accuracy": sum(a == b for a, b in zip(labels, expected)) / len(rows),
                "macro_f1": sum(f1) / len(observed)}
    values = outputs["values"]
    errors = values - outputs["expected"]
    return {"mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors ** 2)))}


def predict_scores(directory, dataset, task, rows):
    if len(rows) > 200:
        # Batched path: numerically equivalent to the row-wise host entry, but fast
        # enough for the 23k-row C validation set (and for B/A above the threshold).
        return _batched_predict_scores(directory, task, rows)
    outputs = [_submission_predict(directory, dataset, task, row["inputs"]) for row in rows]
    expected = [row["answer"] for row in rows]
    if task == "classification":
        labels = [max(output, key=lambda item: item["score"])["label"] for output in outputs]
        actual, predicted, correct = {}, {}, {}
        for label, target in zip(labels, expected):
            predicted[label] = predicted.get(label, 0) + 1
            actual[target] = actual.get(target, 0) + 1
            if label == target:
                correct[label] = correct.get(label, 0) + 1
        observed = set(actual) | set(predicted)
        f1 = [2 * correct.get(label, 0) / (actual.get(label, 0) + predicted.get(label, 0)) for label in observed]
        return {"accuracy": sum(a == b for a, b in zip(labels, expected)) / len(rows),
                "macro_f1": sum(f1) / len(observed)}
    errors = [output["value"] - target for output, target in zip(outputs, expected)]
    return {"mae": sum(abs(error) for error in errors) / len(rows),
            "rmse": math.sqrt(sum(error ** 2 for error in errors) / len(rows))}


def train_recipe(dataset, train_path, validation_path, parent, output, recipe_id, recipe=None, stage="recipe"):
    config_path = Path(train_path).resolve().parents[1] / "baselines" / "configs" / f"{dataset}.json"
    config = read_json(config_path)
    classes = config.get("classes", [])
    task = config["task"]
    params = dict(RECIPES[recipe_id] if recipe is None else recipe)
    train = read_dataset(train_path, task, classes)
    validation = read_dataset(validation_path, task, classes, train["paths"])
    rows = [json.loads(line) for line in Path(validation_path).read_text(encoding="utf-8").splitlines() if line.strip()]

    output = Path(output).resolve()
    if output.exists():
        raise ValueError("output must be a new directory")
    model = Model.load(parent)
    if model.meta["task"] != task or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes:
        raise ValueError("checkpoint schema does not match the dataset")
    model.meta["profile"] = dataset
    model.meta["target_unit"] = {"B": "minutes", "C": "cycles"}.get(dataset, "class")

    parent_prep = model.meta.get("prep", "official")
    if params.get("prep") == "robust" and parent_prep != "robust":
        model.mean, model.scale = robust_scaling(train["x"])
        model.meta["prep"] = "robust"
    elif params.get("prep") != "robust" and parent_prep == "robust":
        model.meta["prep"] = "robust"
    else:
        model.meta["prep"] = parent_prep
    prep_changed = parent_prep != model.meta.get("prep", parent_prep)
    if params.get("adam_reset") and prep_changed:
        for name in model.first:
            model.first[name] = np.zeros_like(model.first[name])
            model.second[name] = np.zeros_like(model.second[name])
    calibration = None
    if task == "regression" and params.get("shrink"):
        calibration = {"kind": "shrink", "factor": float(params["shrink"]),
                       "center": float(train["y"].mean())}
        model.meta["calibration"] = calibration

    initial_steps, initial_epochs = int(model.meta["steps"]), int(model.meta["epochs"])
    lr = float(model.meta["learning_rate"]) * float(params.get("lr_mult", 1.0))
    epochs = int(params.get("epochs", 1))
    patience = int(params.get("patience", 0))
    min_epochs = min(int(params.get("min_epochs", 3)), epochs)
    ema = float(params.get("ema", 0.0))
    shadow = {name: value.copy() for name, value in model.params.items()} if ema else None
    # Reproduce official Adam bias correction when moments are inherited; a reset
    # starts a fresh clock so the first steps are not over-normalised.
    clock = [0 if params.get("adam_reset") else initial_steps]
    validation_before = predict_scores(parent, dataset, task, rows)

    started = time.monotonic()
    history, best = [], None
    regression = task == "regression"
    for epoch_index in range(1, epochs + 1):
        schedule = 1.0
        if params.get("lr_schedule") == "cosine":
            schedule = 0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * (epoch_index - 1) / max(epochs, 1)))
        loss = _fit_epoch(model, train["x"], train["y"], weight_decay=float(params.get("weight_decay", 0.0)),
                          lr=lr, schedule=schedule, ema=ema, shadow=shadow, clock=clock,
                          class_weights=params.get("class_weight"))
        in_process = baseline_metrics(model, validation)
        history.append({"epoch": int(model.meta["epochs"]), "step": int(model.meta["steps"]),
                        "loss": loss, "validation": in_process, "lr": lr * schedule})
        key = in_process["rmse"] if regression else in_process["macro_f1"]
        if best is None or (key < best["key"] if regression else key > best["key"]):
            best = {"key": key, "params": {name: value.copy() for name, value in model.params.items()},
                    "epochs": int(model.meta["epochs"]), "steps": int(model.meta["steps"]), "index": epoch_index - 1}
        if patience and epoch_index >= min_epochs and (epoch_index - 1) - best["index"] >= patience:
            break
    duration = time.monotonic() - started
    trained_epochs = len(history)

    selected_mode = "best_epoch"
    if ema and shadow is not None:
        steps = model.meta["steps"] - initial_steps
        correction = 1 - ema ** max(steps, 1)
        model.params = {name: value / correction for name, value in shadow.items()}
        ema_metrics = baseline_metrics(model, validation)
        ema_key = ema_metrics["rmse"] if regression else ema_metrics["macro_f1"]
        ema_better = best is None or (ema_key < best["key"] if regression else ema_key > best["key"])
        if not ema_better:
            model.params = best["params"]
            model.meta["epochs"], model.meta["steps"] = best["epochs"], best["steps"]
        else:
            selected_mode = "ema"
    else:
        model.params = best["params"]
        model.meta["epochs"], model.meta["steps"] = best["epochs"], best["steps"]
    model.meta["selection"] = selected_mode
    model.meta["recipe"] = {"id": recipe_id, **params}
    model.validate()
    output.mkdir(parents=True)
    model.save(output / "checkpoint.npz")

    validation_after = predict_scores(output, dataset, task, rows)
    report = {
        "format": "contest.cpu-baseline-report.v1", "profile": dataset, "task": task,
        "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu",
        "cpu_threads_requested": 1, "numpy_version": np.__version__,
        "python_version": ".".join(str(part) for part in sys.version_info[:3]),
        "machine": platform.machine(), "stage_id": stage, "seed": int(model.meta["seed"]),
        "parameter_count": int(model.meta["parameter_count"]), "input_features": len(model.meta["paths"]),
        "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
        "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
        "profile_sha256": sha256(config_path), "parent_checkpoint_sha256": sha256(Path(parent)),
        "checkpoint_sha256": checkpoint_digest(output / "checkpoint.npz"),
        "initial_steps": initial_steps, "initial_epochs": initial_epochs,
        "final_steps": int(model.meta["steps"]), "final_epochs": int(model.meta["epochs"]),
        "trained_epochs": trained_epochs, "history_scope": "all_trained_epochs",
        "training_seconds": duration, "learning_rate": lr, "batch_size": int(model.meta["batch_size"]),
        "validation_before": validation_before, "validation_after": validation_after,
        "configuration": {"hidden": int(model.meta["hidden"]), "activation": "tanh", "optimizer": "Adam",
                          "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                          "feature_clip": [-10.0, 10.0],
                          "normalization": "robust_median_iqr" if model.meta.get("prep") == "robust"
                          else "initial_training_mean_std",
                          "learning_rate": lr, "batch_size": int(model.meta["batch_size"]),
                          "requested_epochs": epochs, "trained_epochs": trained_epochs,
                          "classes": list(model.meta["classes"]),
                          "recipe": {"id": recipe_id, **params}, "calibration": calibration},
        "source_sha256": {}, "label_provenance": None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
    }
    if dataset == "B":
        report.update(target_unit="minutes", target_origin="remaining_time_from_lifecycle",
                      target_definition="(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0")
    (output / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                          encoding="utf-8")
    with (output / "history.jsonl").open("w", encoding="utf-8") as stream:
        for record in history:
            stream.write(json.dumps({"stage_id": stage, "seed": int(model.meta["seed"]), **record},
                                    allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("A", "B", "C"))
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--recipe", required=True, choices=tuple(RECIPES))
    parser.add_argument("--stage", default="recipe")
    args = parser.parse_args()
    report = train_recipe(args.dataset, args.train, args.validation, args.parent, args.output,
                          args.recipe, stage=args.stage)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

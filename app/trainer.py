"""Spec-driven continuation trainer: the agent's JSON job is the training plan.

Unlike app/training.py (named recipes used for offline sweeps), this module executes
an arbitrary validated job spec: initialization source, absolute learning rate, epoch
budget, weight decay, EMA, schedule, preprocessing (including per-sample scaling),
augmentation, class weights and loss. The checkpoint/report format stays official.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np

from inputs.A.baselines.data import flatten, read_dataset
from inputs.A.baselines.model import Model, checkpoint_digest
from inputs.A.baselines.train import metrics as baseline_metrics

from .baseline_runtime import INPUTS, read_json, sha256


FILE_NAMES = ("checkpoint.npz", "training.json", "history.jsonl")



REGIME_CENTROIDS = [
    (0.002, 0.000, 100.0), (10.003, 0.250, 100.0), (20.003, 0.701, 100.0),
    (25.003, 0.621, 60.0), (35.003, 0.841, 100.0), (42.003, 0.840, 100.0),
]


def _regime_of_vector(vector):
    settings = vector[-3:]
    scaled = [settings[0] / 42.0, settings[1] / 0.84, settings[2] / 100.0]
    best, label = 1e9, 0
    for index, centroid in enumerate(REGIME_CENTROIDS):
        distance = sum((a - b / scale) ** 2 for a, b, scale in
                       zip(scaled, centroid, (42.0, 0.84, 100.0)))
        if distance < best:
            best, label = distance, index
    return label


def _fit_regime_table(x):
    regimes = np.asarray([_regime_of_vector(row) for row in x])
    table = {}
    for regime in range(6):
        subset = x[regimes == regime]
        if not len(subset):
            continue
        mean = subset.mean(axis=0)
        scale = subset.std(axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        table[str(regime)] = {"mean": mean.tolist(), "scale": scale.tolist()}
    return table


def _apply_regime_table(x, table):
    out = np.empty_like(x)
    for index, row in enumerate(x):
        entry = table.get(str(_regime_of_vector(row)))
        if entry is None:
            entry = next(iter(table.values()))
        out[index] = (row - np.asarray(entry["mean"])) / np.asarray(entry["scale"])
    return out


def _psi(reference, current, bins=10):
    """Population stability index per feature (feature distributions only, no labels)."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1], axis=0)
    total_ref = len(reference)
    total_cur = len(current)
    psi = np.zeros(reference.shape[1])
    for index in range(reference.shape[1]):
        cuts = np.unique(edges[:, index])
        ref_counts = np.histogram(reference[:, index], bins=np.r_[-np.inf, cuts, np.inf])[0] / total_ref
        cur_counts = np.histogram(current[:, index], bins=np.r_[-np.inf, cuts, np.inf])[0] / total_cur
        ref_counts = np.where(ref_counts == 0, 1e-6, ref_counts)
        cur_counts = np.where(cur_counts == 0, 1e-6, cur_counts)
        psi[index] = float(np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts)))
    return psi


def _apply_psi_scale(model, train_x, spec):
    top = float(spec.get("top", 0.4))
    factor = float(spec.get("factor", 1.5))
    global_factor = float(spec.get("global", 1.0))
    if len(train_x) < 2:
        raise ValueError("PSI scaling requires at least two public training rows")
    order = np.random.default_rng(model.meta["seed"]).permutation(len(train_x))
    mid = len(order) // 2
    psi = _psi(train_x[order[:mid]], train_x[order[mid:]])
    count = max(1, int(round(len(psi) * top)))
    indices = np.argsort(psi)[-count:]
    model.scale = model.scale.copy()
    model.scale[indices] *= factor
    model.scale *= global_factor
    model.meta["psi_scale"] = {"top": top, "factor": factor, "global": global_factor,
                               "count": int(count), "indices": indices.tolist(),
                               "psi_mean": float(psi.mean()), "source": "public_train_split"}


def _robust(x):
    median = np.median(x, axis=0)
    q75, q25 = np.percentile(x, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    fallback = np.std(x, axis=0)
    scale = np.where(scale < 1e-12, fallback, scale)
    return median, np.where(scale < 1e-12, 1.0, scale)


def _per_sample(x):
    mean = x.mean(axis=1, keepdims=True)
    scale = x.std(axis=1, keepdims=True)
    return (x - mean) / np.where(scale < 1e-12, 1.0, scale)


def _per_sensor(x, blocks=16, slots=8):
    shaped = x.reshape(len(x), blocks, slots)
    mean = shaped.mean(axis=1, keepdims=True)
    scale = shaped.std(axis=1, keepdims=True)
    return ((shaped - mean) / np.where(scale < 1e-12, 1.0, scale)).reshape(len(x), blocks * slots)


def _log_robust(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _transform(model, x):
    prep = model.meta.get("prep")
    kind = prep.get("kind") if isinstance(prep, dict) else prep
    if kind == "per_sample":
        return _per_sample(x)
    if kind == "per_sensor" and x.shape[1] == 128:
        return _per_sensor(x)
    if kind == "log_robust":
        return _log_robust(x)
    if kind == "sqrt_robust":
        return np.sign(x) * np.sqrt(np.abs(x))
    if kind == "power25_robust":
        return np.sign(x) * np.abs(x) ** 0.25
    return x


def transform_inputs(model, values):
    """Prediction-side transform; keeps the checkpoint's preprocessing contract."""
    prep = model.meta.get("prep")
    kind = prep.get("kind") if isinstance(prep, dict) else prep
    array = np.asarray(values, dtype=np.float64)
    if kind == "per_sample":
        mean, scale = float(array.mean()), float(array.std())
        return ((array - mean) / (scale if scale > 1e-12 else 1.0)).tolist()
    if kind == "per_sensor" and array.size == 128:
        shaped = array.reshape(16, 8)
        mean = shaped.mean(axis=0, keepdims=True)
        scale = shaped.std(axis=0, keepdims=True)
        return ((shaped - mean) / np.where(scale < 1e-12, 1.0, scale)).reshape(-1).tolist()
    if kind == "log_robust":
        return (np.sign(array) * np.log1p(np.abs(array))).tolist()
    if kind == "sqrt_robust":
        return (np.sign(array) * np.sqrt(np.abs(array))).tolist()
    if kind == "power25_robust":
        return (np.sign(array) * np.abs(array) ** 0.25).tolist()
    if kind == "per_regime":
        prep = model.meta.get("prep") or {}
        table = prep.get("table") or {}
        entry = table.get(str(_regime_of_vector(array)))
        if entry is None and table:
            entry = next(iter(table.values()))
        if entry is not None:
            return ((array - np.asarray(entry["mean"])) / np.asarray(entry["scale"])).tolist()
    return values


def _fit_epoch(model, x, y, *, lr, schedule, weight_decay, ema, shadow, clock,
               class_weight, noise_sigma, scale_jitter, loss_kind, huber_delta):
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
        batch, expected = x[indices].copy(), target[indices]
        if noise_sigma:
            batch += rng.normal(0.0, noise_sigma, batch.shape)
        if scale_jitter:
            batch *= 1.0 + rng.normal(0.0, scale_jitter, (len(batch), 1))
        hidden, logits = model.forward(batch)
        if model.meta["task"] == "classification":
            logits = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            weights = np.array([class_weight.get(model.meta["classes"][index], 1.0)
                                for index in expected]) if class_weight else np.ones(len(indices))
            loss_sum -= float(np.sum(weights * np.log(
                np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300))))
            delta = probabilities
            delta[np.arange(len(indices)), expected] -= 1
            delta *= weights[:, None]
            delta /= len(indices)
        else:
            error = logits[:, 0] - expected
            if loss_kind == "huber":
                gradient = np.clip(error, -huber_delta, huber_delta)
                loss_sum += float(np.where(np.abs(error) <= huber_delta,
                                           0.5 * error ** 2,
                                           huber_delta * (np.abs(error) - 0.5 * huber_delta)).sum())
            else:
                gradient = error
                loss_sum += float(np.sum(error ** 2))
            delta = (2 * gradient / len(indices))[:, None]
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
    from types import SimpleNamespace
    from .contest_submission import predict_artifact

    source = Path(directory)
    directory, checkpoint = (source.parent, source) if source.is_file() else (source, None)
    return predict_artifact(SimpleNamespace(task=task, inputs=inputs, dataset_key=dataset), directory, checkpoint)


def predict_scores(directory, dataset, task, rows):
    """Fast scoring: delegates to the batched implementation above the row threshold.

    The batched path is numerically identical to the row-wise host entry (same
    features/predict/calibration), and cuts the 23k-row C validation from tens of
    seconds to well under a second.
    """
    from .training import predict_scores as fast_predict_scores
    return fast_predict_scores(directory, dataset, task, rows)


def train_job(dataset, train_path, validation_path, parent, output, job, stage="job"):
    config_candidates = [
        Path(train_path).resolve().parents[1] / "baselines" / "configs" / f"{dataset}.json",
        Path("/app/inputs") / dataset / "baselines" / "configs" / f"{dataset}.json",
        Path(__file__).resolve().parents[1] / "inputs" / dataset / "baselines" / "configs" / f"{dataset}.json",
    ]
    config_path = next((path for path in config_candidates if path.is_file()), config_candidates[0])
    config = read_json(config_path)
    task, classes = config["task"], config.get("classes", [])
    train = read_dataset(train_path, task, classes)
    validation = read_dataset(validation_path, task, classes, train["paths"])
    rows = [json.loads(line) for line in Path(validation_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("output must be a new directory")

    baseline_hint = __import__("os").environ.get("CONTEST_BASELINE_CHECKPOINT") or str(INPUTS / dataset / "checkpoint.npz")
    init_kind = job.get("init", "parent")
    init_path = Path(baseline_hint) if init_kind == "baseline" and Path(baseline_hint).is_file() else Path(parent)
    model = Model.load(init_path)
    if model.meta["task"] != task or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes:
        raise ValueError("checkpoint schema does not match the dataset")
    if job.get("seed"):
        model.meta["seed"] = int(job["seed"])
    if job.get("batch_size"):
        model.meta["batch_size"] = int(job["batch_size"])

    prep = job.get("prep", "inherit")
    parent_prep = model.meta.get("prep")
    parent_kind = parent_prep.get("kind") if isinstance(parent_prep, dict) else parent_prep
    if prep == "per_regime" and train["x"].shape[1] == 24:
        table = _fit_regime_table(train["x"])
        train["x"] = _apply_regime_table(train["x"], table)
        validation["x"] = _apply_regime_table(validation["x"], table)
        model.mean = np.zeros(train["x"].shape[1])
        model.scale = np.ones(train["x"].shape[1])
        model.meta["prep"] = {"kind": "per_regime", "centroids": REGIME_CENTROIDS, "table": table}
    elif prep == "per_sensor" and train["x"].shape[1] == 128:
        model.meta["prep"] = {"kind": "per_sensor"}
        transformed = _per_sensor(train["x"])
        model.mean, model.scale = transformed.mean(axis=0), transformed.std(axis=0)
    elif prep == "log_robust":
        model.meta["prep"] = {"kind": "log_robust"}
        model.mean, model.scale = _robust(_log_robust(train["x"]))
    elif prep in ("sqrt_robust", "power25_robust"):
        model.meta["prep"] = {"kind": prep}
        base = np.sign(train["x"]) * (np.sqrt(np.abs(train["x"])) if prep == "sqrt_robust"
                                         else np.abs(train["x"]) ** 0.25)
        model.mean, model.scale = _robust(base)
    elif prep == "per_sample":
        model.meta["prep"] = {"kind": "per_sample"}
        transformed = _per_sample(train["x"])
        model.mean = transformed.mean(axis=0)
        model.scale = transformed.std(axis=0)
    elif prep == "robust" and parent_kind != "robust":
        model.mean, model.scale = _robust(train["x"])
        model.meta["prep"] = {"kind": "robust"}
    elif prep == "official":
        model.mean, model.scale = train["x"].mean(axis=0), train["x"].std(axis=0)
        model.scale[model.scale < 1e-12] = 1.0
        model.meta["prep"] = {"kind": "official"}
    elif parent_kind is None:
        model.meta["prep"] = {"kind": "official"}
    if job.get("psi_scale"):
        _apply_psi_scale(model, train["x"], job["psi_scale"])
    prep_changed = parent_kind != (model.meta.get("prep") or {}).get("kind")
    if job.get("adam_reset") and prep_changed:
        for name in model.first:
            model.first[name] = np.zeros_like(model.first[name])
            model.second[name] = np.zeros_like(model.second[name])

    initial_steps, initial_epochs = int(model.meta["steps"]), int(model.meta["epochs"])
    lr = float(job["lr"]) if job.get("lr") else float(model.meta["learning_rate"])
    epochs = int(job.get("epochs", 120))
    patience = int(job.get("patience", 15))
    min_epochs = min(int(job.get("min_epochs", 20)), epochs)
    ema = float(job.get("ema", 0.0))
    shadow = {name: value.copy() for name, value in model.params.items()} if ema else None
    clock = [0 if job.get("adam_reset") and prep_changed else initial_steps]
    class_weight = job.get("class_weight") if task == "classification" else None
    epoch_options = {
        "weight_decay": float(job.get("weight_decay", 0.0)), "ema": ema,
        "class_weight": class_weight, "noise_sigma": float(job.get("noise_sigma", 0.0)),
        "scale_jitter": float(job.get("scale_jitter", 0.0)),
        "loss_kind": job.get("loss", "ce"), "huber_delta": float(job.get("huber_delta", 1.0)),
    }
    validation_before = predict_scores(parent, dataset, task, rows)

    started = time.monotonic()
    history, best = [], None
    regression = task == "regression"
    for epoch_index in range(1, epochs + 1):
        schedule = 1.0
        if job.get("lr_schedule") == "cosine":
            schedule = 0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * (epoch_index - 1) / max(epochs, 1)))
        loss = _fit_epoch(model, _transform(model, train["x"]), train["y"], lr=lr, schedule=schedule,
                          shadow=shadow, clock=clock, **epoch_options)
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
        ema_key = (baseline_metrics(model, validation)["rmse"] if regression
                   else baseline_metrics(model, validation)["macro_f1"])
        ema_better = best is None or (ema_key < best["key"] if regression else ema_key > best["key"])
        if not ema_better:
            model.params = best["params"]
            model.meta["epochs"], model.meta["steps"] = best["epochs"], best["steps"]
        else:
            selected_mode = "ema"
    else:
        model.params = best["params"]
        model.meta["epochs"], model.meta["steps"] = best["epochs"], best["steps"]
    model.meta["job"] = job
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
        "initialization": {"source": init_kind, "checkpoint_path": str(init_path),
                           "checkpoint_sha256": checkpoint_digest(init_path)},
        "checkpoint_sha256": checkpoint_digest(output / "checkpoint.npz"),
        "initial_steps": initial_steps, "initial_epochs": initial_epochs,
        "final_steps": int(model.meta["steps"]), "final_epochs": int(model.meta["epochs"]),
        "trained_epochs": trained_epochs, "history_scope": "all_trained_epochs", "selection": selected_mode,
        "training_seconds": duration, "learning_rate": lr, "batch_size": int(model.meta["batch_size"]),
        "validation_before": validation_before, "validation_after": validation_after,
        "configuration": {"hidden": int(model.meta["hidden"]), "activation": "tanh", "optimizer": "Adam",
                          "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8,
                          "gradient_clip_norm": 5.0, "feature_clip": [-10.0, 10.0],
                          "normalization": (model.meta.get("prep") or {}).get("kind", "official"),
                          "learning_rate": lr, "batch_size": int(model.meta["batch_size"]),
                          "requested_epochs": epochs, "trained_epochs": trained_epochs,
                          "selection": selected_mode, "job": job, "classes": list(model.meta["classes"])},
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
    parser.add_argument("--job-json", required=True)
    parser.add_argument("--stage", default="job")
    args = parser.parse_args()
    job = json.loads(args.job_json)
    report = train_job(args.dataset, args.train, args.validation, args.parent, args.output, job, stage=args.stage)
    print(json.dumps({"validation_after": report["validation_after"],
                      "validation_before": report["validation_before"],
                      "trained_epochs": report["trained_epochs"],
                      "final_epochs": report["final_epochs"],
                      "checkpoint_sha256": report["checkpoint_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

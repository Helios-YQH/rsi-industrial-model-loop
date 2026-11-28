"""Training-plan schema: the agent writes the jobs, code only validates and executes.

A plan is a list of training jobs. Every job is a parameter spec; unknown keys are
dropped, out-of-range values are clamped, and the number of jobs is capped. Nothing
here decides *what* to try: the agent does that.
"""
from __future__ import annotations

import hashlib
import json
import re

MAX_JOBS = 3
JOBS_PER_DATASET = {"A": 3, "B": 3, "C": 2}


def job_limit(dataset):
    """Candidate budget per dataset: A is cheapest, C is the resource hog."""
    return JOBS_PER_DATASET.get(str(dataset or "").upper(), 2)
ALLOWED_PREP = ("inherit", "official", "robust", "per_sample", "per_sensor", "log_robust", "sqrt_robust", "power25_robust", "per_regime")
ALLOWED_INIT = ("parent", "baseline")
ALLOWED_SCHEDULE = ("constant", "cosine")
ALLOWED_LOSS = ("ce", "cw_ce", "mse", "huber")

JOB_KEYS = {
    "init", "epochs", "lr", "weight_decay", "ema", "adam_reset", "lr_schedule",
    "prep", "class_weight", "noise_sigma", "scale_jitter", "batch_size", "seed",
    "patience", "min_epochs", "loss", "huber_delta", "name", "psi_scale",
}


def _number(value, low, high, default):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if value != value:  # NaN
        return default
    return min(max(value, low), high)


def _integer(value, low, high, default):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return min(max(value, low), high)


def validate_job(raw, index):
    if not isinstance(raw, dict):
        return None
    job = {key: raw[key] for key in raw if key in JOB_KEYS}
    job.setdefault("init", "parent")
    if job["init"] not in ALLOWED_INIT:
        job["init"] = "parent"
    job["epochs"] = _integer(job.get("epochs"), 1, 300, 120)
    if job.get("lr") is not None:
        job["lr"] = _number(job.get("lr"), 1e-5, 1e-1, 0.001)
    job["weight_decay"] = _number(job.get("weight_decay"), 0.0, 1.0, 0.0)
    job["ema"] = _number(job.get("ema"), 0.0, 0.999, 0.0)
    job["adam_reset"] = bool(job.get("adam_reset", False))
    job["lr_schedule"] = job.get("lr_schedule") if job.get("lr_schedule") in ALLOWED_SCHEDULE else "cosine"
    job["prep"] = job.get("prep") if job.get("prep") in ALLOWED_PREP else "inherit"
    job["noise_sigma"] = _number(job.get("noise_sigma"), 0.0, 0.2, 0.0)
    job["scale_jitter"] = _number(job.get("scale_jitter"), 0.0, 0.3, 0.0)
    job["batch_size"] = _integer(job.get("batch_size"), 8, 1024, 8) if job.get("batch_size") is not None else None
    job["seed"] = _integer(job.get("seed"), 0, 2 ** 32 - 1, 0) or None
    job["patience"] = _integer(job.get("patience"), 0, 100, 15)
    job["min_epochs"] = _integer(job.get("min_epochs"), 1, 300, min(20, job["epochs"]))
    job["min_epochs"] = min(job["min_epochs"], job["epochs"])
    job["loss"] = job.get("loss") if job.get("loss") in ALLOWED_LOSS else "ce"
    job["huber_delta"] = _number(job.get("huber_delta"), 0.1, 100.0, 1.0)
    weights = job.get("class_weight")
    if isinstance(weights, dict):
        job["class_weight"] = {str(name): _number(value, 1.0, 10.0, 1.0) for name, value in weights.items()}
    else:
        job.pop("class_weight", None)
    scale_spec = job.get("psi_scale")
    if isinstance(scale_spec, dict):
        job["psi_scale"] = {"top": _number(scale_spec.get("top"), 0.0, 1.0, 0.4),
                            "factor": _number(scale_spec.get("factor"), 0.1, 5.0, 1.5),
                            "global": _number(scale_spec.get("global"), 0.05, 2.0, 1.0)}
    else:
        job.pop("psi_scale", None)
    job["name"] = _job_name(job.get("name"), index)
    return job


_NAME_BAD = re.compile(r"[^0-9A-Za-z._-]+")


def _job_name(value, index):
    """Keep model-provided names as safe single path components."""
    name = _NAME_BAD.sub("-", str(value or f"job-{index:02d}")).strip(".-")[:40]
    if not name or name in {".", ".."}:
        name = f"job-{index:02d}"
    return name


def validate_plan(plan, limit=MAX_JOBS):
    """Return a safe job list; an empty list means the caller must use the default.

    Accepts both the ``{"jobs": [...]}`` reply shape and a bare list, because the
    host stores the next round's plan as a list inside the round record.
    """
    if isinstance(plan, dict):
        jobs = plan.get("jobs")
    elif isinstance(plan, list):
        jobs = plan
    else:
        return []
    if not isinstance(jobs, list):
        return []
    validated, seen = [], set()
    for index, raw in enumerate(jobs[:limit], 1):
        job = validate_job(raw, index)
        if job is None:
            continue
        if job["name"] in seen:
            job["name"] = f"{job['name']}-{index}"
        seen.add(job["name"])
        validated.append(job)
    return validated


def job_hash(job):
    """Stable fingerprint of a job's configuration (the display name is not part of it)."""
    payload = {key: value for key, value in job.items() if key != "name"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _train_fingerprint(record):
    """Training-projection fingerprint of a round (None for records from older images)."""
    data = ((record.get("configuration") or {}).get("data_fingerprint") or {}).get("train") or {}
    value = data.get("sha256") if isinstance(data, dict) else None
    return value or None


def _history_keys(record):
    """Keys used to decide whether a job was already executed."""
    configuration = record.get("configuration") or {}
    train_id = _train_fingerprint(record)
    parent_id = configuration.get("parent")
    keys = set()
    for result in configuration.get("results") or ():
        job = result.get("job") or {}
        if not job:
            continue
        base = job_hash(job)
        if job.get("init") == "parent":
            keys.add((base, train_id, parent_id))
        else:
            keys.add((base, train_id, None))
    return keys


def dedupe_plan(plan, history, fingerprint=None, parent_id=None, keep_names=()):
    """Drop jobs already executed on the same data/parent, or duplicated in the plan.

    ``init=baseline`` jobs always start from the official baseline, so the training
    projection is their continuity boundary.  ``init=parent`` jobs also depend on the
    parent, so they may run again after the parent changes.  ``keep_names`` marks
    canaries that must be re-measured even when they repeat.
    """
    seen = set()
    for record in history or ():
        seen |= _history_keys(record)
    train_id = (((fingerprint or {}).get("train") or {}).get("sha256"))
    keep = set(keep_names or ())
    kept, dropped, kept_hashes = [], [], set()
    for job in plan:
        base = job_hash(job)
        if job.get("name") in keep:
            kept.append(job)
            kept_hashes.add(base)
            continue
        key = (base, train_id, parent_id if job.get("init") == "parent" else None)
        if key in seen:
            dropped.append({"name": job.get("name"), "hash": base, "reason": "already_executed"})
            continue
        if base in kept_hashes:
            dropped.append({"name": job.get("name"), "hash": base, "reason": "duplicate_in_plan"})
            continue
        kept.append(job)
        kept_hashes.add(base)
    return kept, dropped


def ensure_floor(plan, baseline_recipes, limit=MAX_JOBS):
    """Guarantee one floor (known-best baseline recipe) job per round, without duplicating it.

    Baseline recipes are reserved a slot first so a full agent plan cannot push them out.
    """
    floor = list(baseline_recipes or [])
    if not floor:
        return plan, []
    fingerprints = {job_hash(job) for job in plan}
    added = []
    for job in floor:
        if job_hash(job) not in fingerprints:
            added.append(job)
            fingerprints.add(job_hash(job))
    budget = max(0, limit - len(added))
    return (list(plan)[:budget] + floor)[:limit], added


def default_jobs(dataset):
    """Safety fallback only: a small diverse seed when the agent is unavailable."""
    return [
        {"name": "seed-continue", "init": "parent", "epochs": 120, "lr": 0.0009,
         "weight_decay": 0.01, "ema": 0.95, "lr_schedule": "cosine", "patience": 20, "min_epochs": 40},
        {"name": "seed-baseline-robust", "init": "baseline", "epochs": 120, "lr": 0.002,
         "prep": "robust", "weight_decay": 0.01, "lr_schedule": "cosine", "patience": 20,
         "min_epochs": 40},
        {"name": "seed-per-sample", "init": "baseline", "epochs": 120, "lr": 0.002,
         "prep": "per_sample", "lr_schedule": "cosine", "patience": 20, "min_epochs": 40},
    ]

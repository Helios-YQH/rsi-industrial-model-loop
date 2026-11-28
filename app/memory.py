"""Bounded, deterministic memory for the planner and decision prompts.

The platform context window is not documented, and replaying the full round history
grew the decision prompt from ~3k to ~44k tokens in ten rounds.  Instead of appending
every record verbatim, every round rebuilds a compact state from the round records:

- the last ``recent`` rounds in detail (job config, measured value, selected),
- one summary row per earlier round (job names + hashes, selected, delta),
- a few deterministic facts (best round, best job config, no-ops, repeats).

Rebuilding instead of appending is the "memory restart": the prompt stays bounded and
failed or pruned rounds do not accumulate.  The result is pure JSON so it can be
traced and diffed between rounds.
"""
from __future__ import annotations

import json

from .plan import job_hash

MAX_RECENT = 2
MAX_ROWS = 6
MAX_CHARS = 16000
MAX_CHARS_V2 = 14000
KEY_PARAMS = ("prep", "init", "lr", "epochs", "loss", "huber_delta", "weight_decay",
              "noise_sigma", "scale_jitter", "batch_size", "seed", "psi_scale")


def _round_id(record, index):
    return record.get("round_index") or record.get("id") or index


def _results(record):
    return ((record.get("configuration") or {}).get("results") or [])


def _measured_map(record):
    return {item.get("name"): item.get("measured") for item in _results(record)
            if isinstance(item.get("measured"), (int, float))}


def _direction(metric):
    return "higher" if metric in ("macro_f1", "accuracy") else "lower"


def _better(value, reference, metric):
    if value is None or reference is None:
        return False
    return value > reference if _direction(metric) == "higher" else value < reference


def _key_params(job):
    return {key: job[key] for key in KEY_PARAMS if job.get(key) not in (None, 0, 0.0, False)}


def select_facts(history, metric):
    """Deterministic facts a planner can reuse (best config, no-op knobs, repeats)."""
    facts = []
    best = None
    for index, record in enumerate(history, 1):
        selected = (record.get("configuration") or {}).get("selected")
        for item in _results(record):
            if item.get("artifact_id") == selected or item.get("name") == selected:
                value = item.get("measured")
                if isinstance(value, (int, float)) and (best is None or _better(value, best["value"], metric)):
                    best = {"round": _round_id(record, index), "name": item.get("name"),
                            "value": value, "job": item.get("job") or {}}
    if best:
        facts.append({"kind": "best", "round": best["round"], "name": best["name"],
                      "value": best["value"],
                      "job": {"name": best["job"].get("name") or best["name"],
                              **_key_params(best["job"])}})
    hashes = {}
    values = {}
    for index, record in enumerate(history, 1):
        for item in _results(record):
            job = item.get("job") or {}
            if not job:
                continue
            fingerprint = job_hash(job)
            hashes.setdefault(fingerprint, []).append(_round_id(record, index))
            value = item.get("measured")
            if isinstance(value, (int, float)):
                values.setdefault(round(value, 12), set()).add(fingerprint)
    repeats = {fingerprint: rounds for fingerprint, rounds in hashes.items() if len(rounds) > 1}
    if repeats:
        facts.append({"kind": "repeated_configs",
                      "hashes": sorted(repeats)[:5],
                      "note": "these configs were executed more than once; do not plan them again"})
    noops = {value: sorted(fingerprints) for value, fingerprints in values.items()
             if len(fingerprints) > 1}
    if noops:
        facts.append({"kind": "noop_candidates", "count": len(noops),
                      "note": "different configs produced identical measured values; those knobs did not matter"})
    return facts


def _measured_for(record, selected):
    """Measured value of the artifact selected in this record (name or artifact id)."""
    for item in _results(record):
        if item.get("artifact_id") == selected or item.get("name") == selected:
            return item.get("measured")
    return None


def _data_view(configuration):
    """Compact data-projection view (the platform's stage fingerprint)."""
    fingerprint = configuration.get("data_fingerprint") or {}
    train = fingerprint.get("train") or {}
    validation = fingerprint.get("validation") or {}
    return {"train_rows": train.get("rows"), "train_sha": (train.get("sha256") or "")[:12],
            "val_rows": validation.get("rows"), "val_sha": (validation.get("sha256") or "")[:12]}


def stage_journal(history, metric):
    """Group rounds into stages by data-fingerprint change and summarise each.

    This is the "drift log" the planner can reason about: the platform may put several
    rounds into one stage, and only the artifact selected at the end of a stage is used
    for the hidden stage gain, so recording the end-of-stage selection matters.
    """
    stages = []
    current = None
    for index, record in enumerate(history, 1):
        configuration = record.get("configuration") or {}
        data = _data_view(configuration)
        sha = data["train_sha"] or data["val_sha"]
        round_id = _round_id(record, index)
        if current is None or (sha and current["_sha"] and sha != current["_sha"]):
            current = {"stage": len(stages) + 1, "rounds": [round_id, round_id], "_sha": sha,
                       "data_changed_rounds": [], "selected": None, "action": None,
                       "measured": None, "best": None, "alarm": False,
                       **{key: data[key] for key in ("train_rows", "train_sha", "val_rows", "val_sha")}}
            stages.append(current)
        else:
            current["rounds"][1] = round_id
            for key in ("train_rows", "train_sha", "val_rows", "val_sha"):
                if data.get(key) is not None:
                    current[key] = data[key]
        if configuration.get("data_changed"):
            current["data_changed_rounds"].append(round_id)
        current["selected"] = configuration.get("selected") or current["selected"]
        current["action"] = configuration.get("action") or current["action"]
        if configuration.get("recovery_needed"):
            current["alarm"] = True
        measured = _measured_map(record)
        selected_value = _measured_for(record, current["selected"])
        if isinstance(selected_value, (int, float)):
            current["measured"] = selected_value
        candidates = [(value, name) for name, value in measured.items() if isinstance(value, (int, float))]
        if candidates:
            best = max(candidates) if _direction(metric) == "higher" else min(candidates)
            if current["best"] is None or _better(best[0], current["best"]["value"], metric):
                current["best"] = {"name": best[1], "value": best[0]}
    for stage in stages:
        stage.pop("_sha", None)
    return stages


def decision_log(history, metric, limit=3):
    """The last few decisions and their outcomes (for the decision prompt)."""
    rows = []
    for index, record in enumerate(history, 1):
        configuration = record.get("configuration") or {}
        if not configuration.get("selected"):
            continue
        measured = _measured_map(record)
        selected = configuration.get("selected")
        rows.append({
            "round": _round_id(record, index),
            "selected": selected,
            "action": configuration.get("action"),
            "measured": _measured_for(record, selected),
            "kept_parent": configuration.get("kept_parent"),
            "data_changed": configuration.get("data_changed"),
            "recovery_needed": configuration.get("recovery_needed"),
            "reason": str(record.get("reason") or "")[:180] or None,
        })
    return rows[-limit:]


def data_timeline(history, limit=8):
    """Rounds where the public train projection changed (drift evidence)."""
    changes = []
    previous = None
    for index, record in enumerate(history, 1):
        configuration = record.get("configuration") or {}
        data = _data_view(configuration)
        sha = data["train_sha"]
        if sha and sha != previous:
            changes.append({"round": _round_id(record, index), "train_rows": data["train_rows"],
                            "train_sha": sha, "val_rows": data["val_rows"]})
            previous = sha
    return changes[-limit:]


def compact_history_v2(history, metric, recent=MAX_RECENT, max_rows=MAX_ROWS, max_chars=MAX_CHARS_V2):
    """Memory v2: episodic rows plus an explicit stage journal, decision log and drift timeline."""
    base = compact_history(history, metric, recent=recent, max_rows=max_rows, max_chars=max_chars)
    base["stages"] = stage_journal(history, metric)
    base["decisions"] = decision_log(history, metric)
    base["drift"] = data_timeline(history)
    base["memory"] = {"mode": "compact-v2", "source_rounds": len(history), "chars": 0}
    while base["summary"] and len(json.dumps(base, ensure_ascii=False)) > max_chars:
        base["summary"].pop(0)
    while len(base["decisions"]) > 1 and len(json.dumps(base, ensure_ascii=False)) > max_chars:
        base["decisions"].pop(0)
    while len(base["drift"]) > 1 and len(json.dumps(base, ensure_ascii=False)) > max_chars:
        base["drift"].pop(0)
    while len(base["recent"]) > 1 and len(json.dumps(base, ensure_ascii=False)) > max_chars:
        base["recent"].pop(0)
    while len(base["stages"]) > 1 and len(json.dumps(base, ensure_ascii=False)) > max_chars:
        base["stages"].pop(0)
    base["memory"]["chars"] = len(json.dumps(base, ensure_ascii=False))
    return base


def compact_history(history, metric, recent=MAX_RECENT, max_rows=MAX_ROWS, max_chars=MAX_CHARS):
    """Return a bounded JSON-serialisable view of the round history."""
    history = list(history or ())
    rows = []
    for index, record in enumerate(history, 1):
        configuration = record.get("configuration") or {}
        results = _results(record)
        selected = configuration.get("selected")
        rows.append({
            "round": _round_id(record, index),
            "selected": selected,
            "kept_parent": configuration.get("kept_parent"),
            "jobs": [{"name": item.get("name"), "hash": job_hash(item.get("job") or {})}
                     for item in results if item.get("job")],
            "measured": {item.get("name"): item.get("measured") for item in results
                         if isinstance(item.get("measured"), (int, float))},
        })
    recent_rows = rows[-recent:]
    old_rows = rows[:-recent][-max_rows:]
    state = {"metric": metric, "rounds": len(rows), "recent": recent_rows,
             "summary": old_rows, "facts": select_facts(history, metric),
             "memory": {"mode": "compact", "source_rounds": len(rows), "chars": 0}}
    while len(state["summary"]) > 0 and len(json.dumps(state, ensure_ascii=False)) > max_chars:
        state["summary"].pop(0)
    while len(state["recent"]) > 1 and len(json.dumps(state, ensure_ascii=False)) > max_chars:
        state["recent"].pop(0)
    state["memory"]["chars"] = len(json.dumps(state, ensure_ascii=False))
    return state

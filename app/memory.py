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
MAX_ROWS = 8
MAX_CHARS = 24000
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

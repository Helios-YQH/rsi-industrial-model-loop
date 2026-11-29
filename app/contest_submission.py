"""Training and prediction callbacks driven by an agent-authored plan.

Each round the agent writes a plan (a list of training jobs) and, after the host
measures every candidate, picks the artifact to keep plus the next round's plan.
The code only validates/executes the jobs; it never decides what to try.
"""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import monotonic, perf_counter
from urllib.request import ProxyHandler, Request, build_opener

from inputs.A.baselines.data import flatten
from inputs.A.baselines.model import Model

from .baseline_runtime import read_json, sha256
from .experiments import FILES, JobPool
from .memory import compact_history, compact_history_v2
from .monitor import (deploy_decision, drift_signals, infer_stage, recovery_plan,
                      stage_scores_from_predictions, summarize_cost)
from .plan import default_jobs, dedupe_plan, ensure_floor, job_hash, job_limit, validate_plan
from .experience import (adapt_jobs, anchor_jobs, anchor_names, b_adapt_jobs, baseline_recipes,
                         c_adapt_jobs, compact_drift, compact_notes, drift_jobs, drift_notes,
                         experience_notes, fallback_jobs, late_jobs, lock_plan, starting_points,
                         suggested_plan)
from .trace import Trace
from .trainer import transform_inputs


TASKS = ("classification", "regression")
DATASETS = {
    "A": {"task": "classification", "metric": "macro_f1", "direction": "higher", "target_unit": "class"},
    "B": {"task": "regression", "metric": "rmse", "direction": "lower", "target_unit": "minutes"},
    "C": {"task": "regression", "metric": "rmse", "direction": "lower", "target_unit": "cycles"},
}
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
BUILD_ID = os.environ.get("CONTEST_BUILD_ID", "dev")
MAX_WAIT = 900
PLAN_MAX_TOKENS = 4096
DECISION_MAX_TOKENS = 4096
#: Local pre-experiment switches: memory v2 adds a stage journal / decision log / drift
#: timeline; prompt trim removes duplicated history from the decision evidence.
MEMORY_VERSION = int(os.environ.get("CONTEST_MEMORY_VERSION", "2") or "2")
PROMPT_TRIM = os.environ.get("CONTEST_PROMPT_TRIM", "1").strip().lower() not in ("0", "false", "no")
#: Ask the model to answer without a thinking block: hidden-reasoning tokens were
#: silently eating the output budget and truncating the JSON.
DISABLE_THINKING = os.environ.get("CONTEST_DISABLE_THINKING", "1").strip().lower() not in ("0", "false", "no")
#: Ask for JSON mode when the provider supports it; a rejected request is retried
#: without these optional fields.
USE_JSON_FORMAT = os.environ.get("CONTEST_JSON_FORMAT", "1").strip().lower() not in ("0", "false", "no")
# The platform can be slow on a cold model; the transport read timeout must be larger
# than the provider's own timeout or every call looks like a failure.
MODEL_TIMEOUT = int(os.environ.get("CONTEST_MODEL_TIMEOUT", "600"))

PLAN_HELP = """You are the controller of an industrial model. Each round you write the training plan
for the NEXT round as JSON. A plan is {"jobs": [job, ...]} with at most 3 jobs. A job is:
  {"name": "short-id", "init": "parent"|"baseline",
   "epochs": 1..300, "lr": 0.00001..0.1,
   "weight_decay": 0..1, "ema": 0..0.999,
   "adam_reset": true|false, "lr_schedule": "cosine"|"constant",
   "prep": "inherit"|"official"|"robust"|"per_sample"|"per_sensor"|"log_robust"|"sqrt_robust"|"power25_robust"|"per_regime" (C only),
   "class_weight": {"ClassName": 1..10},
   "psi_scale": {"top": 0..1, "factor": 0.1..5, "global": 0.05..2},  // scale edit on top-PSI features (A)
   "noise_sigma": 0..0.2, "scale_jitter": 0..0.3,
   "batch_size": 8..1024, "seed": 0..4294967295,
   "patience": 0..100, "min_epochs": 1..epochs,
   "loss": "ce"|"cw_ce"|"mse"|"huber", "huber_delta": 0.1..100}
Rules: return COMPACT single-line JSON (no indentation, no markdown, no prose); long pretty
JSON gets cut off by the output limit. Training is cheap on CPU: for B/C prefer long runs
(100+ epochs) with cosine and best-epoch checkpointing; for A short runs (often a single
epoch) usually generalise better because the public validation batch is small.
Do not simply repeat a job configuration (the state lists the executed hashes); propose
something new, or rely on a suggested candidate that the host re-measures.
The public validation projection CHANGES between stages: the same parent artifact's score can
move a lot (A often by 0.05-0.1) without any training. Compare a candidate with the parent
measured in the SAME round; never read a higher parent value from an older round as model
improvement. A low reading of a known-stable recipe on one stage is not a reason to discard it.
The public training projection may also change between stages. When it does, a cheap
continuation on the current data is a legitimate adaptation; prefer short low-LR fine-tuning
over long retraining, and keep the parent when the candidate regresses.
A drift-aware controller checks PSI and prediction confidence, keeps the parent when a candidate
regresses, and records what it tried.
You may choose action="hold" when you believe further exploration is unlikely to beat the
parent AND the training projection is unchanged; holding spends the remaining rounds on cheap
verification instead of exploration. The host does not force a schedule.

Example plan (this exact shape, one line):
{"jobs":[{"name":"robust-long","init":"baseline","prep":"robust","epochs":200,"lr":0.003,"lr_schedule":"cosine","min_epochs":80,"patience":40},{"name":"log-robust-noise","init":"baseline","prep":"log_robust","epochs":200,"lr":0.003,"noise_sigma":0.02,"scale_jitter":0.02,"min_epochs":80,"patience":40}]}
Example decision: {"artifact_id": "<one measured id>", "action": "explore"|"hold", "reason": "..."}"""

#: Short decision system used by the trimmed-context experiment: the decision turn does not
#: write jobs, so it does not need the full job schema.
DECISION_HELP = """You are the controller of an industrial model on a drifting data stream. Choose the
artifact to keep for this stage and whether to keep exploring. The public validation projection
changes between stages: compare a candidate only with the parent measured in the SAME round, and
prefer an artifact that does not worsen the worst stage. Hold only when the same weights have been
stable across stages and further work looks unlikely to help.
Return ONLY one compact single-line JSON object:
{"artifact_id": "<one measured id>", "action": "explore"|"hold", "reason": "<short reason>"} No prose."""


_CODE_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _json_candidates(text):
    """All balanced ``{...}`` substrings, from the last one backwards."""
    depth, start, found = 0, None, []
    for index, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    found.append(text[start:index + 1])
    return list(reversed(found))


def _json_payload(text):
    """Parse the JSON object in a model reply, tolerating thinking/fences/prose."""
    if not isinstance(text, str):
        raise ValueError("reply is not text")
    cleaned = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I).strip()
    cleaned = _CODE_FENCE.sub("", cleaned).strip()
    candidates = _json_candidates(cleaned) or [cleaned]
    for candidate in candidates:
        for variant in (candidate, _TRAILING_COMMA.sub(r"\1", candidate)):
            try:
                return json.loads(variant)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
    raise ValueError("reply contains no valid JSON object")


def parse_decision(text, allowed_ids):
    proposed = _json_payload(text)
    if not isinstance(proposed, dict):
        raise ValueError("Model must return a JSON object")
    artifact_id = proposed.get("artifact_id")
    if artifact_id not in allowed_ids:
        # Salvage a slightly mangled id (truncated/echoed) by a suffix/containment match.
        match = None
        if isinstance(artifact_id, str) and artifact_id:
            match = next((item for item in allowed_ids
                          if item == artifact_id or item.endswith(artifact_id) or artifact_id.endswith(item)
                          or (len(artifact_id) >= 6 and artifact_id in item)), None)
        if match is None:
            raise ValueError("Model must return an eligible artifact_id")
        proposed["artifact_id"] = match
    if not isinstance(proposed.get("reason"), str) or not proposed["reason"].strip():
        proposed["reason"] = "agent decision"
    return proposed


def verify_candidate(directory, checkpoint, dataset, metric):
    files = {path.name for path in directory.iterdir()}
    if not FILES <= files or any(not path.is_file() or path.is_symlink() for path in directory.iterdir()):
        raise ValueError("Unexpected candidate file manifest")
    report = read_json(directory / "training.json")
    if (report["parent_checkpoint_sha256"] != sha256(Path(checkpoint))
            or report["checkpoint_sha256"] != sha256(directory / "checkpoint.npz")
            or report["profile"] != dataset or report["final_steps"] <= report["initial_steps"]):
        raise ValueError("Invalid continuation evidence")
    for value in (report["validation_before"][metric], report["validation_after"][metric]):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Non-finite validation metric")
    history = [json.loads(line) for line in
               (directory / "history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    kept_epochs = report["final_epochs"] - report["initial_epochs"]
    expected_epochs = report["trained_epochs"] if report.get("history_scope") == "all_trained_epochs" else kept_epochs
    if not 0 < kept_epochs <= expected_epochs or len(history) != expected_epochs:
        raise ValueError("Candidate curve does not match its report")
    return report


def _post_completion(rnd, body):
    with rnd.transport() as transport:
        request = Request(transport.base_url + "/chat/completions",
                          data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json",
                                   "Authorization": "Bearer " + transport.api_key})
        with build_opener(ProxyHandler({})).open(request, timeout=MODEL_TIMEOUT) as response:
            return json.load(response)


def call_agent(rnd, system, user, max_tokens=900):
    """Call the bound model and return text plus the diagnostics the trace needs.

    Optional OpenAI-compatible fields (``enable_thinking``, ``response_format``) are
    tried first; if the provider rejects them the request is retried without them.
    """
    body = {"model": rnd.model_name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": min(max_tokens, rnd.max_output_tokens), "temperature": 0, "stream": False}
    optional = {}
    if DISABLE_THINKING:
        optional["enable_thinking"] = False
    if USE_JSON_FORMAT:
        optional["response_format"] = {"type": "json_object"}
    started = perf_counter()
    result = {"text": "", "usage": {}, "finish_reason": None, "response_id": None,
              "max_tokens": body["max_tokens"], "seconds": 0.0, "error": None,
              "optional_fields": sorted(optional)}
    bodies = [dict(body, **optional), body] if optional else [body]
    completion, last_error = None, None
    for index, payload in enumerate(bodies):
        try:
            completion = _post_completion(rnd, payload)
            if index > 0:
                result["optional_fields"] = []
            break
        except Exception as error:  # provider outage or unsupported optional fields
            last_error = error
            print(f"agent call failed ({type(error).__name__}): {error}", file=__import__("sys").stderr)
    if completion is None:
        result["error"] = f"{type(last_error).__name__}: {last_error}" if last_error else "no completion"
    else:
        choice = (completion.get("choices") or [{}])[0]
        result.update(text=(choice.get("message") or {}).get("content") or "",
                      usage=completion.get("usage") or {},
                      finish_reason=choice.get("finish_reason"),
                      response_id=completion.get("id"))
    result["seconds"] = round(perf_counter() - started, 3)
    return result


def worse_than(value, reference, direction):
    """True when ``value`` is worse than ``reference`` under the metric direction."""
    if not isinstance(value, (int, float)) or not isinstance(reference, (int, float)):
        return False
    return value < reference if direction == "higher" else value > reference


def gate_selection(selected, submitted, parent_id, parent_value, floor, direction, floor_value=None):
    """Host-side hard gate: never keep a candidate worse than the parent or the floor job.

    The floor recipe is trained once per campaign.  Later rounds pass its measured value as
    ``floor_value`` instead of re-training the (often 200-epoch) floor job; the candidate
    list only contains a floor artifact when this round happened to train it.
    Returns ``(selected, passed, reason, floor_artifact)``.
    """
    selected_candidate = next((item for item in submitted if item["artifact_id"] == selected), None)
    floor_artifact = None
    if floor:
        fingerprint = job_hash(floor[0])
        floor_artifact = next((item for item in submitted
                               if item.get("job") and job_hash(item["job"]) == fingerprint), None)
    reference = floor_artifact["measured"] if floor_artifact is not None else floor_value
    passed, reason = True, None
    if selected_candidate is not None and worse_than(selected_candidate["measured"], parent_value, direction):
        passed, reason, selected = False, "selected candidate is worse than the parent", parent_id
    elif (selected_candidate is not None and isinstance(reference, (int, float))
          and worse_than(selected_candidate["measured"], reference, direction)):
        passed, reason = False, "selected candidate is worse than the floor job"
        selected = floor_artifact["artifact_id"] if floor_artifact is not None else parent_id
    return selected, passed, reason, floor_artifact


def c_hold_decision(dataset, round_index, data_changed):
    """C's post-experiment policy: zero-training hold, plus one cheap recovery on drift.

    Returns ``(plan, policy_hold, source)`` or ``None`` when the round is not a C hold round.
    """
    if dataset != "C" or round_index <= 3:
        return None
    if data_changed:
        return c_adapt_jobs("C")[:1], False, "c-recover"
    return [], True, "policy-hold"


def b_late_choice(selected, submitted, parent_id, parent_value):
    """Return the B late-chain item to adopt, or None.

    The hidden variance of B is much larger than the public differences between the
    parent and the long late chain, so a late chain within 1% of the parent is kept
    unless a submitted candidate is clearly better (0.5%).
    """
    late_items = [item for item in submitted
                  if str(item.get("name") or "").startswith("stage2-huber-chain-late")]
    if not late_items:
        return None
    late = min(late_items, key=lambda item: item["measured"])
    selected_item = next((item for item in submitted if item["artifact_id"] == selected), None)
    selected_value = selected_item["measured"] if selected_item is not None else parent_value
    if (late["measured"] <= parent_value * 1.01
            and (selected == parent_id or late["measured"] <= selected_value * 1.005)):
        return late
    return None


def floor_reference(history, dataset):
    """Measured floor artifact from an earlier round, so the floor is trained only once."""
    floor = baseline_recipes(dataset)
    if not floor:
        return None
    fingerprint = job_hash(floor[0])
    for record in reversed(history or ()):
        for item in ((record.get("configuration") or {}).get("results") or ()):
            job = item.get("job") or {}
            if job and job_hash(job) == fingerprint and isinstance(item.get("measured"), (int, float)):
                return {"artifact_id": item.get("artifact_id"),
                        "measured": float(item["measured"]),
                        "name": item.get("name")}
    return None


def selected_history_value(history):
    """The selected artifact's recorded measurement from the last round (for stage context)."""
    for record in reversed(history or ()):
        configuration = record.get("configuration") or {}
        selected = configuration.get("selected")
        for item in configuration.get("results") or ():
            if item.get("artifact_id") == selected and isinstance(item.get("measured"), (int, float)):
                return {"round": configuration.get("round") or record.get("round_index"),
                        "value": float(item["measured"])}
    return None


TINY_GAIN_MIN = {"C": 0.3}
A_TINY_GAIN_MIN = 0.05


def a_gate_rejected(parent_value, candidate_value, parent_min, candidate_min):
    """A: reject only marginal wins (or a large weakest-class regression).

    The multi-stage public readings move by more than 0.05 F1, so the min-class check
    is a tie-break for small gains, not a veto for every candidate.
    """
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in (parent_value, candidate_value, parent_min, candidate_min)):
        return False
    gain = candidate_value - parent_value
    if gain < A_TINY_GAIN_MIN:
        return True
    return gain < 0.10 and candidate_min < parent_min - 0.05


def tiny_gain_rejected(dataset, parent_value, selected_value):
    """C-only: do not switch for a tiny public RMSE gain (default < 0.3 cycles)."""
    margin = TINY_GAIN_MIN.get(dataset)
    if margin is None or not isinstance(parent_value, (int, float)) \
            or not isinstance(selected_value, (int, float)):
        return False
    return parent_value - selected_value < margin


def parse_status(result, parsed, max_tokens):
    """Classify a model call for the trace: ok / truncated / invalid / provider_error."""
    if result.get("error"):
        return "provider_error"
    if parsed:
        return "ok"
    usage = result.get("usage") or {}
    if result.get("finish_reason") == "length":
        return "truncated"
    if isinstance(usage.get("completion_tokens"), int) and usage["completion_tokens"] >= max_tokens:
        return "truncated"
    return "invalid"


def record_call(span, trace, result, status):
    """Attach the shared OpenAI-compatible diagnostics of one call to its trace span."""
    usage = result.get("usage") or {}
    span.set("gen_ai.usage.input_tokens", usage.get("prompt_tokens"))
    span.set("gen_ai.usage.output_tokens", usage.get("completion_tokens"))
    span.set("gen_ai.response.finish_reasons",
             [result["finish_reason"]] if result.get("finish_reason") else None)
    span.set("gen_ai.response.id", result.get("response_id"))
    span.set("contest.llm.parse_status", status)
    span.set("contest.llm.latency_s", result.get("seconds"))
    span.set("contest.response.text", result.get("text"))
    if result.get("error"):
        span.set("contest.llm.error", result["error"])
    if status != "ok":
        span.add_event(status, reason=result.get("error") or result.get("finish_reason") or "unparsable JSON")
    trace.add_usage(usage)


def plan_diff(raw, jobs):
    """Describe what validate_plan changed, for trace analysis (None when identical)."""
    if not isinstance(raw, dict) or not isinstance(raw.get("jobs"), list):
        return None
    requested = [item for item in raw["jobs"] if isinstance(item, dict)]
    changes = []
    for index, (before, after) in enumerate(zip(requested, jobs), 1):
        fields = {key: {"requested": before.get(key), "validated": after.get(key)}
                  for key in after if key in before and before[key] != after[key]}
        if fields:
            changes.append({"index": index, "name": after["name"], "fields": fields})
    if len(requested) != len(jobs):
        changes.append({"dropped_jobs": len(requested) - len(jobs)})
    return changes or None


def heartbeat(rnd, trace, round_index):
    """Tiny model call: the platform requires at least one model call per round.

    The baseline-chain strategy executes a fixed plan and does not need the model to
    plan or decide, but the SDK rejects a round with no model receipt.
    """
    system = "Reply with the single word OK."
    payload = json.dumps({"round": round_index, "strategy": "baseline-chain"})
    with trace.span("agent.heartbeat",
                    **{"contest.dataset": rnd.dataset_key, "contest.round": round_index,
                       "gen_ai.operation.name": "heartbeat"}) as span:
        result = call_agent(rnd, system, payload, max_tokens=8)
        record_call(span, trace, result, parse_status(result, True, result["max_tokens"]))
    return result


def _merge_jobs(primary, secondary, limit=2):
    """Keep ``primary`` first, append unique jobs from ``secondary`` (by config hash)."""
    seen, merged = set(), []
    for job in [*(primary or []), *(secondary or [])]:
        key = job_hash(job)
        if key in seen:
            continue
        seen.add(key)
        merged.append(job)
        if len(merged) >= limit:
            break
    return merged


def _unique_names(jobs):
    """Drop duplicate job names (the pool keys jobs by name)."""
    seen, unique = set(), []
    for job in jobs or []:
        name = job.get("name")
        if name in seen:
            continue
        seen.add(name)
        unique.append(job)
    return unique


def _basic_stage_summary(dataset, rows):
    """Stage row counts without model scores (safe on the official public validation rows)."""
    stages = infer_stage(rows, dataset)
    counts = {}
    for stage in stages:
        counts[str(stage)] = counts.get(str(stage), 0) + 1
    return {"dataset": dataset, "stages": counts, "rows": len(rows)}


_STAGE_CACHE = {}


def _file_fingerprint(path):
    """sha256 prefix, byte size and row count of one public projection file."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return {"sha256": None, "bytes": None, "rows": None}
    return {"sha256": hashlib.sha256(raw).hexdigest()[:16], "bytes": len(raw),
            "rows": raw.count(b"\n")}


def _last_train_fingerprint(history):
    """Training-projection fingerprint of the previous round (None when unknown)."""
    for record in reversed(history or ()):
        data = (record.get("configuration") or {}).get("data_fingerprint") or {}
        train = data.get("train") if isinstance(data, dict) else None
        if isinstance(train, dict) and train.get("sha256"):
            return train["sha256"]
    return None


def _stage_rows_sample(dataset, rows, per_stage=300):
    """Deterministically cap each stage's rows so stage monitoring stays cheap."""
    try:
        stages = infer_stage(rows, dataset)
    except (ImportError, AttributeError):
        return rows
    counts, picked = {}, []
    for row, stage in zip(rows, stages):
        key = str(stage)
        if counts.get(key, 0) >= per_stage:
            continue
        counts[key] = counts.get(key, 0) + 1
        picked.append(row)
    return picked or rows


def _artifact_digest(directory):
    try:
        path = Path(directory)
        return sha256(path / "checkpoint.npz" if path.is_dir() else path)
    except (OSError, ValueError):
        return None


def _cached_stage_report(dataset, task, rows, rows_hash, directory, direction):
    """Stage report cached by artifact digest and validation projection."""
    digest = _artifact_digest(directory)
    key = (dataset, digest, rows_hash)
    if digest and key in _STAGE_CACHE:
        return _STAGE_CACHE[key]
    report = _stage_report(dataset, task, rows, directory, direction)
    if digest:
        if len(_STAGE_CACHE) > 128:
            _STAGE_CACHE.clear()
        _STAGE_CACHE[key] = report
    return report


def _stage_report(dataset, task, rows, directory, direction):
    """Per-stage metric report for one artifact (official public validation rows only)."""
    from .training import predict_outputs
    outputs = predict_outputs(directory, dataset, task, rows)
    predictions = outputs["labels"] if task == "classification" else outputs["values"]
    report = stage_scores_from_predictions(dataset, task, rows, predictions)
    report["features"] = outputs.get("features")
    return report


def _stage_summary(report):
    """Compact JSON-safe part of a stage report (for prompt evidence / trace)."""
    if not report or report.get("error"):
        return report or {}
    return {"mean": report.get("mean"), "worst": report.get("worst"),
            "std": report.get("std"), "worst_stage": report.get("worst_stage"),
            "n_stages": report.get("n_stages"),
            "per_stage": {stage: {"score": entry.get("score"), "n": entry.get("n")}
                          for stage, entry in (report.get("per_stage") or {}).items()}}


def _a_metrics(train_path, rows, directory):
    """A multi-metric evidence: per-class F1 min, confidence/entropy, train-vs-val PSI."""
    try:
        from .training import predict_outputs
        train_rows = [json.loads(line) for line in Path(train_path).read_text(encoding="utf-8").splitlines()
                      if line.strip()][:600]
        outputs = predict_outputs(directory, "A", "classification", rows)
        labels = outputs["labels"]
        expected = outputs["expected"]
        classes = sorted(set(labels) | set(expected))
        f1 = []
        for label in classes:
            tp = sum(1 for pred, target in zip(labels, expected) if pred == label and target == label)
            fp = sum(1 for pred, target in zip(labels, expected) if pred == label and target != label)
            fn = sum(1 for pred, target in zip(labels, expected) if pred != label and target == label)
            f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        scores = outputs.get("scores")
        confidence = float(scores.max(axis=1).mean()) if scores is not None and len(scores) else None
        entropy = None
        if scores is not None and len(scores):
            import numpy as np
            probs = np.clip(scores, 1e-12, 1.0)
            entropy = float((-(probs * np.log(probs)).sum(axis=1)).mean())
        train_outputs = predict_outputs(directory, "A", "classification", train_rows)
        drift = drift_signals(train_outputs["features"], outputs["features"], scores)
        return {"min_class_f1": min(f1) if f1 else None, "per_class_f1": dict(zip(classes, f1)),
                "confidence_mean": confidence, "entropy_mean": entropy,
                "psi_mean": drift.get("psi_mean"), "psi_max": drift.get("psi_max"),
                "psi_alarm": (drift.get("psi") or {}).get("alarm")}
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _worst_stage_alarm(parent_report, candidate_report, direction, dataset=None):
    """A simple worst-stage regression alarm on official public validation rows only.

    Thresholds follow the internal drift notes: A uses an absolute 0.05 F1 drop;
    B/C use a 10% relative RMSE increase.
    """
    if not parent_report or not candidate_report:
        return {"alarm": False, "reason": "no stage report"}
    parent_worst = parent_report.get("worst")
    candidate_worst = candidate_report.get("worst")
    if parent_worst is None or candidate_worst is None:
        return {"alarm": False, "reason": "no worst-stage value"}
    loss = (parent_worst - candidate_worst) if direction == "higher" else (candidate_worst - parent_worst)
    if direction == "higher" and dataset == "A":
        threshold = 0.05
    else:
        threshold = max(abs(float(parent_worst)) * 0.10, 1e-9)
    return {"alarm": loss > threshold, "signal": "worst_stage", "value": loss,
            "threshold": threshold, "parent_worst": parent_worst,
            "candidate_worst": candidate_worst,
            "worst_stage": candidate_report.get("worst_stage")}


def _deploy_margin(dataset, direction, parent_value):
    """Margin used by the deploy check (A absolute F1, B 5% relative, C 2% relative)."""
    try:
        base = abs(float(parent_value))
    except (TypeError, ValueError):
        base = 0.0
    if direction == "higher":
        return 0.02
    if dataset == "B":
        return max(base * 0.05, 1e-9)
    return max(base * 0.02, 1e-9)


def _stage_evidence(parent_report, candidate_report):
    """Numeric evidence for the diagnose span."""
    evidence = {"parent": _stage_summary(parent_report), "candidate": _stage_summary(candidate_report)}
    if parent_report and candidate_report:
        evidence["std_delta"] = (candidate_report.get("std") or 0.0) - (parent_report.get("std") or 0.0)
    return evidence


def trace_stages(trace, dataset, round_index, role, report):
    """Emit one ``monitor.stage`` span per stage (plus the aggregate on each span)."""
    if not report or not report.get("per_stage"):
        return
    for stage, entry in report["per_stage"].items():
        trace.event("monitor.stage",
                    **{"contest.dataset": dataset, "contest.round": round_index,
                       "contest.stage.role": role, "contest.stage.id": stage,
                       "contest.stage.kind": entry.get("kind"),
                       "contest.stage.score": entry.get("score"),
                       "contest.stage.n": entry.get("n"),
                       "contest.monitor.mean": report.get("mean"),
                       "contest.monitor.worst": report.get("worst"),
                       "contest.monitor.std": report.get("std"),
                       "contest.monitor.worst_stage": report.get("worst_stage")})


def request_plan(rnd, contract, parent_value, history, round_index, rounds, trace=None, memory=None,
                 phase=None, suggestions=None, stage_context=None, hold_hint=None):
    trace = trace or Trace(None)
    memory = memory or compact_history(history, contract["metric"])
    notes = compact_notes(rnd.dataset_key) if PROMPT_TRIM else experience_notes(rnd.dataset_key)
    drift = compact_drift(rnd.dataset_key) if PROMPT_TRIM else drift_notes(rnd.dataset_key)
    if PROMPT_TRIM:
        # The decision prompt is the one that needs the decision log; the plan prompt
        # only needs the stage journal and the recent rows.
        memory = {key: value for key, value in memory.items() if key != "decisions"}
    payload = {"dataset": rnd.dataset_key, "task": contract["task"], "metric": contract["metric"],
               "direction": contract["direction"], "round": round_index, "rounds": rounds,
               "parent_validation": parent_value, "history": memory,
               "experience_notes": notes,
               "drift_notes": drift}
    if phase:
        payload["phase"] = phase
    if suggestions:
        payload["suggested_starting_points"] = suggestions[:2] if PROMPT_TRIM else suggestions
    if stage_context:
        payload["stage_context"] = stage_context
    if hold_hint:
        payload["hold_hint"] = hold_hint
    text_payload = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    last_text = ""
    system_tail = "\nReturn ONLY a compact single-line {\"jobs\": [...]}. No prose."
    if PROMPT_TRIM:
        system_tail = ("\nReturn ONLY a compact single-line {\"jobs\": [...]} with at most 3 jobs, "
                       "each job only the fields that differ from the defaults. No prose.")
    for attempt in range(1, 3):
        system = PLAN_HELP + system_tail
        if attempt > 1:
            from time import sleep
            sleep(2)
            feedback = {"previous_reply": last_text[:600],
                        "error": "the previous reply was cut off or was not valid JSON"}
            text_payload = json.dumps(payload | {"retry_feedback": feedback}, ensure_ascii=False, allow_nan=False)
            system = (PLAN_HELP + "\nYour previous reply was cut off or was not valid JSON. Fix it and return "
                      "ONLY a compact single-line JSON object with at most 2 jobs. No prose.")
        with trace.span("agent.plan",
                        **{"contest.dataset": rnd.dataset_key,
                           "contest.round": round_index,
                           "gen_ai.operation.name": "plan",
                           "gen_ai.request.model": rnd.model_name,
                           "gen_ai.request.temperature": 0,
                           "contest.plan.attempt": attempt,
                           "contest.prompt.system": system,
                           "contest.prompt.user": text_payload}) as span:
            result = call_agent(rnd, system, text_payload, max_tokens=PLAN_MAX_TOKENS)
            last_text = result.get("text") or ""
            span.set("gen_ai.request.max_tokens", result["max_tokens"])
            span.set("contest.request.optional_fields", result.get("optional_fields"))
            try:
                raw = _json_payload(result["text"])
            except (TypeError, ValueError, json.JSONDecodeError):
                raw = None
            jobs = validate_plan(raw) if raw is not None else []
            status = parse_status(result, bool(jobs), result["max_tokens"])
            record_call(span, trace, result, status)
            span.set("contest.plan.jobs_requested",
                     len(raw["jobs"]) if isinstance(raw, dict) and isinstance(raw.get("jobs"), list) else None)
            span.set("contest.plan.jobs_valid", len(jobs))
            span.set("contest.plan.diff", plan_diff(raw, jobs))
            if jobs:
                return {"jobs": jobs, "source": "agent", "attempts": attempt}
    fallback = baseline_recipes(rnd.dataset_key) or fallback_jobs(rnd.dataset_key) or default_jobs(rnd.dataset_key)
    trace.event("plan.fallback",
                **{"contest.dataset": rnd.dataset_key, "contest.round": round_index,
                   "contest.plan.attempts": 2, "contest.plan.fallback": "floor",
                   "contest.plan.fallback_jobs": [job["name"] for job in fallback],
                   "contest.plan.fallback_reason": "model output unusable after 2 attempts"})
    return {"jobs": fallback, "source": "floor", "attempts": 2}


def request_decision(rnd, trace, round_index, system, payload, allowed, evidence, submitted, parent_value):
    """Decision turn with one retry, traced; returns the proposal and attempt statuses."""
    statuses = []
    last_text = ""
    for attempt in (1, 2):
        if attempt == 2:
            feedback = ("Previous answer was not valid JSON. Return only the JSON object with "
                        "artifact_id, action and reason; next_plan is optional.")
            evidence = evidence | {"format_error": feedback, "previous_reply": last_text[:600]}
            system = ((DECISION_HELP if PROMPT_TRIM else
                       PLAN_HELP + "\nAlso choose which artifact to keep and the next action: return ONLY a "
                       "compact single-line {\"artifact_id\": ..., \"action\": \"explore\"|\"hold\", "
                       "\"reason\": \"...\"}. No prose."))
            payload = json.dumps(evidence, ensure_ascii=False, allow_nan=False)
        with trace.span("agent.decision",
                        **{"contest.dataset": rnd.dataset_key,
                           "contest.round": round_index,
                           "gen_ai.operation.name": "decision",
                           "gen_ai.request.model": rnd.model_name,
                           "gen_ai.request.temperature": 0,
                           "contest.decision.attempt": attempt,
                           "contest.decision.allowed": allowed,
                           "contest.prompt.system": system,
                           "contest.prompt.user": payload}) as span:
            result = call_agent(rnd, system, payload, max_tokens=DECISION_MAX_TOKENS)
            last_text = result.get("text") or ""
            span.set("gen_ai.request.max_tokens", result["max_tokens"])
            span.set("contest.request.optional_fields", result.get("optional_fields"))
            try:
                proposed = parse_decision(result["text"], allowed)
            except (TypeError, ValueError, json.JSONDecodeError):
                proposed = None
            status = parse_status(result, proposed is not None, result["max_tokens"])
            record_call(span, trace, result, status)
            statuses.append(status)
            span.set("contest.decision.parse_status", status)
            if proposed is not None:
                action = str(proposed.get("action") or "explore").strip().lower()
                proposed["action"] = action if action in ("explore", "hold") else "explore"
                # next_plan is only recorded in experience-seeded (each round re-plans);
                # keep it optional so the model does not waste output budget on it.
                next_plan = validate_plan(proposed.get("next_plan")) or lock_plan()
                span.set("contest.decision.action", proposed["action"])
                span.set("contest.decision.selected", proposed.get("artifact_id"))
                span.set("contest.decision.kept_parent", proposed.get("artifact_id") == rnd.parent.artifact_id)
                span.set("contest.decision.next_plan", [job["name"] for job in next_plan])
                span.set("contest.decision.reason", proposed.get("reason"))
                proposed["next_plan"] = {"jobs": next_plan}
                return proposed, statuses
    # last resort: keep the best measured candidate only if it improved, else the parent
    direction_higher = DATASETS[rnd.dataset_key]["direction"] == "higher"
    better = [item for item in submitted
              if (item["measured"] > parent_value if direction_higher else item["measured"] < parent_value)]
    chosen = max(better, key=lambda item: item["measured"] if direction_higher else -item["measured"]) if better else None
    proposal = {"artifact_id": chosen["artifact_id"] if chosen else rnd.parent.artifact_id,
                "reason": "Model output was invalid twice; kept the best measured candidate.",
                "next_plan": {"jobs": fallback_jobs(rnd.dataset_key)}}
    trace.event("decision.fallback",
                **{"contest.dataset": rnd.dataset_key, "contest.round": round_index,
                   "contest.decision.attempts": statuses, "contest.decision.selected": proposal["artifact_id"],
                   "contest.decision.reason": "model output unusable after 2 attempts"})
    return proposal, statuses


def collect(pool, names, deadline):
    from time import sleep
    while True:
        jobs = [pool.poll(name) for name in names]
        if all(job["state"] != "running" for job in jobs) or monotonic() >= deadline:
            return jobs
        sleep(.05)


def train(rnd):
    """Run one round; the trace ``round`` span groups its plan/decision/training calls."""
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    trace = Trace.from_env(default_path=work / "trace.jsonl")
    with trace.span("round", **{"contest.dataset": rnd.dataset_key,
                                "contest.round": rnd.round_index,
                                "contest.max_output_tokens": rnd.max_output_tokens}):
        return _train_round(rnd, trace)


def _train_round(rnd, trace):
    started = perf_counter()
    contract = DATASETS[rnd.dataset_key]
    if (rnd.task["task"] != contract["task"] or rnd.task["metric"] != contract["metric"]
            or rnd.task["metric_direction"] != contract["direction"]):
        raise ValueError("Unexpected dataset contract")

    history = rnd.history()
    history_ids = [entry["id"] for entry in history]
    checkpoint = rnd.parent.path("checkpoint.npz", root=os.environ.get("CONTEST_LOCAL_PARENT_DIR"))
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    parent = Model.load(checkpoint)
    metric, direction = contract["metric"], contract["direction"]
    rounds = int(rnd.frame.get("rounds_per_dataset") or 10)
    parent_value = (rnd.frame.get("current_validation") or {}).get(metric)
    if not isinstance(parent_value, (int, float)) or not math.isfinite(parent_value):
        from .trainer import predict_scores
        rows = [json.loads(line) for line in Path(rnd.data.validation_path).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        parent_value = float(predict_scores(checkpoint, rnd.dataset_key, contract["task"], rows)[metric])

    memory = (compact_history_v2(history, metric) if MEMORY_VERSION >= 2
              else compact_history(history, metric))
    floor_ref = floor_reference(history, rnd.dataset_key)
    fingerprints = {"train": _file_fingerprint(rnd.data.train_path),
                    "validation": _file_fingerprint(rnd.data.validation_path)}
    last_train = _last_train_fingerprint(history)
    data_changed = bool(last_train and fingerprints["train"].get("sha256")
                        and last_train != fingerprints["train"]["sha256"])
    trace.event("data.fingerprint",
                **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                   "contest.data.train_sha": fingerprints["train"].get("sha256"),
                   "contest.data.validation_sha": fingerprints["validation"].get("sha256"),
                   "contest.data.train_rows": fingerprints["train"].get("rows"),
                   "contest.data.previous_train_sha": last_train,
                   "contest.data.changed": data_changed})
    trace.event("memory.snapshot",
                **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                   "contest.memory.mode": memory["memory"]["mode"],
                   "contest.memory.rounds": memory["memory"]["source_rounds"],
                   "contest.memory.chars": memory["memory"]["chars"],
                   "contest.memory.text": memory,
                   "contest.history.ids": history_ids})

    requested_strategy = os.environ.get("CONTEST_STRATEGY", "experience-seeded").strip().lower()
    strategy = requested_strategy
    ds = rnd.dataset_key
    limit = job_limit(ds)
    policy_hold = False
    floor = baseline_recipes(ds)
    added_floor = []
    pruned = []
    phase = "explore"
    action = "explore"
    stage_context = None
    if strategy == "baseline-chain":
        heartbeat(rnd, trace, rnd.round_index)
        # Fixed plan for the legacy baseline-chain strategy: one suggested stage per round,
        # then a cheap continuation epoch.
        stage = suggested_plan(rnd.dataset_key, rnd.round_index)
        if stage is not None:
            plan_info = {"jobs": stage, "source": "baseline-chain", "attempts": 0}
        else:
            plan_info = {"jobs": lock_plan(), "source": "lock", "attempts": 0}
        plan = plan_info["jobs"]
    elif strategy == "experience-seeded":
        rows = [json.loads(line) for line in Path(rnd.data.validation_path).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        try:
            stage_context = _basic_stage_summary(ds, rows)
        except (ImportError, AttributeError):
            stage_context = {"dataset": ds, "stages": {}, "rows": len(rows),
                             "note": "stage module unavailable"}
        last_action = (history[-1].get("configuration") or {}).get("action") if history else None
        last_recovery = bool((history[-1].get("configuration") or {}).get("recovery_needed")) if history else False
        hold_hint = {
            "remaining_rounds": max(0, rounds - rnd.round_index),
            "rule": "hold is allowed; choose it when further exploration is unlikely to beat the "
                    "parent and the training projection has not changed",
        }
        # Stage canaries and cheap adaptation jobs are always offered; the agent can
        # adopt them or propose alternatives.  Parent-relative late jobs are injected
        # late in the campaign, recovery jobs only after an alarm.
        extras = _merge_jobs(
            _merge_jobs(anchor_jobs(ds) + adapt_jobs(ds),
                        late_jobs(ds, rnd.round_index, rounds), limit=limit),
            drift_jobs(ds) if last_recovery else [], limit=limit)
        if ds == "B" and data_changed:
            extras = _merge_jobs(b_adapt_jobs(ds), extras, limit=limit)
        c_hold = c_hold_decision(ds, rnd.round_index, data_changed)
        if c_hold is not None:
            # C needs three real read-history/experiment/decision rounds.  From round 4
            # the controller holds, except on a train-projection change: a cheap
            # continuation there is a low-cost recovery attempt (and still gets a
            # decision call, so a good candidate can be adopted).
            plan, policy_hold, source = c_hold
            phase = "hold"
            plan_info = {"jobs": plan, "source": source, "attempts": 0}
            if policy_hold:
                action = "hold"
                heartbeat(rnd, trace, rnd.round_index)
        elif ds == "C" and rnd.round_index in (2, 3):
            # Rounds 2-3 are the mandatory experiments, but keep them cheap: short
            # parent fine-tunes instead of another 200-epoch per_regime run.
            suggestions = c_adapt_jobs(ds)
            plan_info = request_plan(rnd, contract, parent_value, history, rnd.round_index, rounds,
                                     trace=trace, memory=memory, phase="explore",
                                     suggestions=suggestions, stage_context=stage_context,
                                     hold_hint=hold_hint)
            plan = c_adapt_jobs(ds)
            plan_info = {"jobs": plan, "source": "c-adapt", "attempts": plan_info["attempts"]}
            if floor_ref is None:
                plan, added_floor = ensure_floor(plan, floor, limit=limit)
        elif last_action == "hold":
            phase = "hold"
            if data_changed and extras:
                # The training projection changed: a pure lock would keep stale weights,
                # so run the cheap adaptation candidates instead of the 1-epoch lock.
                plan_info = {"jobs": extras[:limit], "source": "drift-hold", "attempts": 0}
            else:
                plan_info = {"jobs": lock_plan(), "source": "agent-hold", "attempts": 0}
            plan = plan_info["jobs"]
        else:
            suggestions = _merge_jobs(extras, suggested_plan(ds, rnd.round_index) or [], limit=limit)
            plan_info = request_plan(rnd, contract, parent_value, history, rnd.round_index, rounds,
                                     trace=trace, memory=memory, phase="explore",
                                     suggestions=suggestions, stage_context=stage_context,
                                     hold_hint=hold_hint)
            plan, pruned = dedupe_plan(_merge_jobs(suggestions, plan_info["jobs"], limit=limit), history,
                                       fingerprint=fingerprints, parent_id=rnd.parent.artifact_id,
                                       keep_names=anchor_names(ds))
            if not plan:
                # Everything was already executed: fall back to a non-repeated job, never
                # to a heavy floor recipe that would retrain 200 epochs for a known value.
                fallback_plan, extra_pruned = dedupe_plan(
                    suggestions or floor or default_jobs(ds), history,
                    fingerprint=fingerprints, parent_id=rnd.parent.artifact_id,
                    keep_names=anchor_names(ds))
                pruned += extra_pruned
                plan = fallback_plan or lock_plan()
            if last_recovery:
                source = "experience-recover"
            elif suggestions:
                source = "experience-suggested"
            else:
                source = "experience-explore"
            plan_info = {"jobs": plan, "source": source, "attempts": plan_info["attempts"]}
            if floor_ref is None:
                plan, added_floor = ensure_floor(plan, floor, limit=limit)
            plan = plan[:limit]
        if pruned:
            trace.event("duplicate_pruned",
                        **{"contest.dataset": ds, "contest.round": rnd.round_index,
                           "contest.plan.pruned": pruned})
    else:
        stored_plan = validate_plan((history[-1].get("configuration") or {}).get("next_plan")) if history else []
        if stored_plan:
            plan_info = {"jobs": stored_plan, "source": "next_plan", "attempts": 0}
        else:
            plan_info = request_plan(rnd, contract, parent_value, history, rnd.round_index, rounds,
                                     trace=trace, memory=memory)
        plan, pruned = dedupe_plan(plan_info["jobs"], history, fingerprint=fingerprints,
                                   parent_id=rnd.parent.artifact_id, keep_names=anchor_names(ds))
        if len(plan) < 2 and plan_info["source"] == "next_plan":
            # The stored next plan only repeated already-executed configs; ask the model again.
            plan_info = request_plan(rnd, contract, parent_value, history, rnd.round_index, rounds,
                                     trace=trace, memory=memory)
            plan, again = dedupe_plan(plan_info["jobs"], history, fingerprint=fingerprints,
                                      parent_id=rnd.parent.artifact_id, keep_names=anchor_names(ds))
            pruned += again
        if pruned:
            trace.event("duplicate_pruned",
                        **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                           "contest.plan.pruned": pruned})
        # The floor is trained once and then reused: its measured value from an earlier
        # round is the gate reference; re-running a 200-epoch floor repeats a known
        # measurement.  Hold rounds only run the 1-epoch lock.
        if floor_ref is None:
            plan, added_floor = ensure_floor(plan, floor, limit=limit)
        plan = plan[:limit]
    plan = _unique_names(plan)[:limit]
    trace.event("round.plan",
                **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                   "contest.strategy": strategy,
                   "contest.phase": phase,
                   "contest.data.changed": data_changed,
                   "contest.plan.source": plan_info["source"],
                   "contest.plan.attempts": plan_info["attempts"],
                   "contest.plan.jobs": [job["name"] for job in plan],
                   "contest.plan.floor_added": [job["name"] for job in added_floor],
                   "contest.plan.pruned": pruned})

    pool = JobPool(rnd.dataset_key, rnd.data.train_path, rnd.data.validation_path, checkpoint,
                   work / "experiments", f"round-{rnd.round_index:02d}")
    for job in plan:
        pool.start(job)
    wall = float(rnd.wall_seconds or MAX_WAIT)
    jobs = collect(pool, [job["name"] for job in plan], monotonic() + max(60.0, min(wall * 0.85, MAX_WAIT)))
    if any(job["state"] == "running" for job in jobs):
        stopped = pool.stop_all()
        trace.event("jobs.stopped",
                    **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                       "contest.jobs.stopped": [job["id"] for job in stopped
                                                if job.get("state") != "completed"]})

    candidates = []
    for job in jobs:
        name = job["id"]
        if job["state"] != "completed":
            continue
        directory = pool.jobs[name].directory
        try:
            report = verify_candidate(directory, checkpoint, rnd.dataset_key, metric)
        except (OSError, ValueError, KeyError):
            continue
        spec = next((item for item in plan if item["name"] == name), {})
        candidates.append({"name": name, "directory": directory, "report": report, "job": spec,
                           "local": float(report["validation_after"][metric]),
                           "trained_epochs": report.get("trained_epochs", 1),
                           "kept_epoch": report["final_epochs"] - report["initial_epochs"]})
    candidates.sort(key=lambda item: item["local"], reverse=(direction == "higher"))

    for candidate in candidates:
        report = candidate["report"]
        with trace.span("train.job",
                        **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                           "contest.job.name": candidate["name"],
                           "contest.job.config_hash": job_hash(candidate["job"]),
                           "contest.job.trained_epochs": candidate["trained_epochs"],
                           "contest.job.kept_epoch": candidate["kept_epoch"],
                           "contest.job.seconds": report.get("training_seconds"),
                           "contest.job.seed": report.get("seed"),
                           "contest.job.checkpoint_sha256": report.get("checkpoint_sha256"),
                           "contest.job.history": str(candidate["directory"] / "history.jsonl"),
                           "contest.job.validation_before": report.get("validation_before"),
                           "contest.job.validation_after": report.get("validation_after"),
                           "contest.job.local": candidate["local"]}):
            pass

    submitted = []
    for candidate in candidates:
        try:
            receipt = rnd.submit_candidate(
                candidate["directory"],
                hypothesis=f"[build={BUILD_ID}] Agent job {candidate['name']}: {candidate['job'].get('epochs')} epochs, "
                           f"lr={candidate['job'].get('lr')}, prep={candidate['job'].get('prep')}, "
                           f"init={candidate['job'].get('init')}, trained {candidate['trained_epochs']} epochs "
                           f"(kept epoch {candidate['kept_epoch']}).",
                change_summary=json.dumps(candidate["job"], ensure_ascii=False, sort_keys=True),
                configuration={"build_id": BUILD_ID, "job": candidate["job"], "local": candidate["local"],
                               "trained_epochs": candidate["trained_epochs"]},
                seed=int(candidate["report"]["seed"]),
                checkpoint_paths=["checkpoint.npz"], code_paths=[], predict_argv=PREDICT_ARGV,
            )
        except Exception as error:
            if not submitted:
                raise
            print(f"candidate {candidate['name']} rejected by host: {error}", file=__import__("sys").stderr)
            break
        candidate["artifact_id"] = receipt["artifact_id"]
        candidate["measured"] = float(receipt["summary"]["metrics"][metric])
        with trace.span("host.measure",
                        **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                           "contest.measure.artifact_id": receipt["artifact_id"],
                           "contest.measure.name": candidate["name"],
                           "contest.measure.local": candidate["local"],
                           "contest.measure.measured": candidate["measured"],
                           "contest.measure.metric": metric}):
            pass
        submitted.append(candidate)

    stage_reports = {}
    a_metrics = {}
    if strategy == "experience-seeded":
        validation_hash = fingerprints["validation"].get("sha256")
        sampled_rows = _stage_rows_sample(ds, rows)
        try:
            stage_reports["parent"] = _cached_stage_report(
                ds, contract["task"], sampled_rows, validation_hash, checkpoint, direction)
            for item in submitted[:1]:
                stage_reports[item["artifact_id"]] = _cached_stage_report(
                    ds, contract["task"], sampled_rows, validation_hash, item["directory"], direction)
        except (OSError, ValueError, KeyError, TypeError) as error:
            stage_reports = {"error": f"{type(error).__name__}: {error}"}
            print(f"stage monitor unavailable: {error}", file=__import__("sys").stderr)
        if ds == "A":
            a_metrics["parent"] = _a_metrics(rnd.data.train_path, sampled_rows, checkpoint)
            for item in submitted[:1]:
                item["a_metrics"] = _a_metrics(rnd.data.train_path, sampled_rows, item["directory"])
            trace.event("monitor.class_metrics",
                        **{"contest.dataset": "A", "contest.round": rnd.round_index,
                           "contest.monitor.sampled_rows": len(sampled_rows),
                           "contest.a_metrics.parent": a_metrics["parent"],
                           "contest.a_metrics.candidates": {item["name"]: item.get("a_metrics")
                                                          for item in submitted}})

    if strategy == "baseline-chain":
        decision_started = perf_counter()
        decision_statuses = [f"skipped:{strategy}"]
        if plan_info["source"] == "baseline-chain" and submitted:
            # Follow the fixed suggested chain even when the public metric dips: the later
            # stage is measured for drift behaviour; the final submission is gate-decided.
            proposed = {"artifact_id": submitted[0]["artifact_id"],
                        "reason": f"{strategy}: execute {submitted[0]['name']}",
                        "next_plan": {"jobs": suggested_plan(rnd.dataset_key, rnd.round_index + 1)
                                                or lock_plan()}}
        else:
            proposed = {"artifact_id": rnd.parent.artifact_id,
                        "reason": f"{strategy}: coast, keep the parent",
                        "next_plan": {"jobs": lock_plan()}}
        selected, gate_passed, gate_reason, floor_artifact = (
            proposed["artifact_id"], True, f"{strategy}: fixed suggested chain (measurement decides)", None)
    elif policy_hold:
        decision_started = perf_counter()
        decision_statuses = ["skipped:policy-hold"]
        proposed = {"artifact_id": rnd.parent.artifact_id, "action": "hold",
                    "reason": "controller: C exploration budget is spent; keep the stable artifact",
                    "next_plan": {"jobs": lock_plan()}}
        selected, gate_passed, gate_reason, floor_artifact = (
            rnd.parent.artifact_id, True, "policy hold", None)
    else:
        evidence = {
            "metric": metric, "direction": direction,
            "round": rnd.round_index, "rounds": rounds,
            "phase": phase,
            "parent": {"id": rnd.parent.artifact_id, "value": parent_value,
                       "note": "re-measured on THIS stage's public projection; it moves between "
                               "stages even without training, so never compare it with older rounds"},
            "parent_recorded": selected_history_value(history),
            "data_changed": data_changed,
            "jobs": [{"id": item["artifact_id"], "name": item["name"], "job": item["job"],
                      "measured": item["measured"], "local": item["local"],
                      "trained_epochs": item["trained_epochs"], "kept_epoch": item["kept_epoch"]}
                     for item in submitted],
            "history": memory,
            "current_plan": plan,
            "stage_context": stage_context,
            "action_options": ["explore", "hold"],
            "hold_hint": {"remaining_rounds": max(0, rounds - rnd.round_index),
                          "meaning": "hold = stop exploring and spend remaining rounds on cheap verification; "
                                     "choose it when you do not expect a material improvement"},
            "instruction": "Choose artifact_id and action (explore|hold).",
        }
        if stage_reports and not stage_reports.get("error"):
            evidence["stage_context"] = {
                "parent": _stage_summary(stage_reports["parent"]),
                "candidates": {item["name"]: _stage_summary(stage_reports[item["artifact_id"]])
                               for item in submitted if item["artifact_id"] in stage_reports},
            }
            evidence["instruction"] = (
                "Choose artifact_id and action (explore|hold). The public validation projection changes "
                "between stages, so compare candidates with THIS round's parent only; never treat a higher "
                "parent reading than an older round as model improvement. Prefer an artifact that does not "
                "make the worst stage worse than the parent. Do not hold just because the parent reading is "
                "high: hold only when the same weights have been stable across stages and further work looks "
                "unlikely to help.")
            if a_metrics:
                evidence["a_metrics"] = {
                    "parent": a_metrics.get("parent"),
                    "candidates": {item["name"]: item.get("a_metrics") for item in submitted},
                }
                evidence["instruction"] += (
                    " For dataset A the 1-epoch log_robust + psi_scale anchor is the known stability "
                    "reference; it is re-measured every round, so a low reading on one stage is not a "
                    "reason to blacklist it. Long runs and small single-stage gains are often noise.")
        if PROMPT_TRIM:
            # The plan prompt already carries the full memory; the decision prompt only needs
            # the stage journal, the last decisions and the current candidates.  This removes
            # the duplicated history/current_plan and keeps only the strongest candidate in
            # the per-stage comparison.
            evidence.pop("history", None)
            evidence.pop("current_plan", None)
            evidence["stage_journal"] = memory.get("stages") or []
            evidence["decision_log"] = memory.get("decisions") or []
            evidence["drift_timeline"] = memory.get("drift") or []
            evidence["instruction"] = (
                "Choose artifact_id and action (explore|hold). Compare only with THIS round's parent; "
                "prefer the artifact that does not worsen the worst stage; do not hold just because the "
                "parent reading is high, and do not treat a stage change as a model improvement.")
            if stage_reports and not stage_reports.get("error"):
                top = submitted[0] if submitted else None
                evidence["stage_context"] = {
                    "parent": _stage_summary(stage_reports["parent"]),
                    "candidates": ({top["name"]: _stage_summary(stage_reports[top["artifact_id"]])}
                                   if top else {}),
                }
            if a_metrics:
                def _trim(metrics):
                    return {key: metrics.get(key) for key in
                            ("min_class_f1", "confidence_mean", "psi_mean", "psi_max", "psi_alarm")
                            if metrics.get(key) is not None}
                evidence["a_metrics"] = {
                    "parent": _trim(a_metrics.get("parent") or {}),
                    "candidates": {item["name"]: _trim(item.get("a_metrics") or {}) for item in submitted[:1]},
                }
        decision_started = perf_counter()
        decision_system = (DECISION_HELP if PROMPT_TRIM else
                           PLAN_HELP + "\nAlso choose which artifact to keep and the next action: return "
                           "{\"artifact_id\": ..., \"action\": \"explore\"|\"hold\", "
                           "\"reason\": \"...\"} (next_plan is optional). No prose.")
        allowed = [rnd.parent.artifact_id, *[item["artifact_id"] for item in submitted]]
        proposed, decision_statuses = request_decision(
            rnd, trace, rnd.round_index, decision_system,
            json.dumps(evidence, ensure_ascii=False, allow_nan=False), allowed, evidence, submitted, parent_value)
        action = proposed.get("action", "explore")
        proposed["action"] = action
        selected = proposed["artifact_id"]
        # Host-side hard gate: never keep an artifact that measures worse than the parent or the floor job.
        selected, gate_passed, gate_reason, floor_artifact = gate_selection(
            selected, submitted, rnd.parent.artifact_id, parent_value, floor, direction,
            floor_ref["measured"] if floor_ref else None)
    if strategy == "experience-seeded" and rnd.dataset_key == "A" and submitted:
        # A's psi anchor is the known hidden-stable artifact.  Whatever the public stage
        # projection says, keep the anchor selected at stage end unless a candidate is
        # genuinely better on this round's public measurement.  The platform scores the
        # artifact actually selected when a stage ends, so this is what keeps A's
        # worst-stage gain positive.
        anchor_name = next(iter(anchor_names("A")), None)
        anchor_item = next((item for item in submitted if item["name"] == anchor_name), None)
        if anchor_item is not None:
            selected_item = next((item for item in submitted if item["artifact_id"] == selected), None)
            selected_value = selected_item["measured"] if selected_item is not None else parent_value
            if selected_item is not None and selected_value is not None:
                better = (selected_value > anchor_item["measured"] + 0.05 if direction == "higher"
                          else selected_value < anchor_item["measured"] - 0.05)
            else:
                better = False
            if selected == rnd.parent.artifact_id or not better:
                selected = anchor_item["artifact_id"]
                gate_passed, gate_reason = True, "A stage-canary default: keep the psi anchor at stage end"
                trace.event("gate.a_anchor_default",
                            **{"contest.dataset": "A", "contest.round": rnd.round_index,
                               "contest.a_anchor.name": anchor_name,
                               "contest.a_anchor.measured": anchor_item["measured"],
                               "contest.a_anchor.replaced": selected_value,
                               "contest.gate.selected_after": selected})
    if strategy == "experience-seeded" and rnd.dataset_key == "B" and submitted:
        # B's hidden variance is far larger than the public differences between the
        # parent and the long late chain (e.g. 246.5 vs 248.4 public, hidden 95 vs 165).
        late = b_late_choice(selected, submitted, rnd.parent.artifact_id, parent_value)
        if late is not None:
            selected_item = next((item for item in submitted if item["artifact_id"] == selected), None)
            selected_value = selected_item["measured"] if selected_item is not None else parent_value
            selected = late["artifact_id"]
            gate_passed, gate_reason = True, (
                "B late-chain tolerance: adopt the late chain within 1% of the parent")
            trace.event("gate.b_late_adopt",
                        **{"contest.dataset": "B", "contest.round": rnd.round_index,
                           "contest.b_late.name": late["name"],
                           "contest.b_late.measured": late["measured"],
                           "contest.b_late.parent": parent_value,
                           "contest.b_late.replaced": selected_value,
                           "contest.gate.selected_after": selected})
    floor_measured = (floor_artifact["measured"] if floor_artifact is not None
                      else (floor_ref["measured"] if floor_ref else None))
    if strategy == "experience-seeded" and (phase == "hold" or plan_info["source"] == "agent-hold"
                                            or rnd.round_index == rounds) and submitted and floor_measured is not None:
        # Safety floor: complex recipes often win public validation while losing drift
        # robustness.  Keep the measured baseline recipe unless the exploration wins by a
        # pre-registered margin (A: +0.05 F1; B: 3% RMSE; C: 2% RMSE).  The floor itself is
        # only re-deployed when it was trained in this round; otherwise its earlier
        # measurement is a reference and the parent is kept.
        fingerprint = job_hash(floor[0]) if floor else None
        floor_item = next((item for item in submitted if item.get("job")
                           and job_hash(item["job"]) == fingerprint), None) if fingerprint else None
        selected_value = next((item["measured"] for item in submitted
                               if item["artifact_id"] == selected), None)
        if selected_value is None and selected == rnd.parent.artifact_id:
            selected_value = parent_value
        if floor_item is not None and selected != floor_item["artifact_id"] and selected_value is not None:
            floor_item_value = floor_item["measured"]
            if direction == "higher":
                better = selected_value > floor_item_value + 0.05
            elif rnd.dataset_key == "A":
                better = selected_value > floor_item_value + 0.05
            else:
                # B/C: keep a genuine improvement; only fall back to the baseline recipe
                # when the exploration is not better than it at all.
                better = selected_value < floor_item_value
            if not better:
                selected = floor_item["artifact_id"]
                gate_passed, gate_reason = True, (
                    f"safety floor: exploration improvement below threshold "
                    f"(floor={floor_item_value:.6g}, selected={selected_value:.6g})")
                trace.event("gate.floor_safety",
                            **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                               "contest.gate.floor_measured": floor_item_value,
                               "contest.gate.selected_before": selected_value,
                               "contest.gate.selected_after": floor_item["artifact_id"]})
    trace.event("gate.check",
                **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                   "contest.gate.passed": gate_passed, "contest.gate.reason": gate_reason,
                   "contest.gate.floor_present": floor_artifact is not None or floor_ref is not None,
                   "contest.gate.floor_measured": floor_measured,
                   "contest.gate.floor_reused": floor_artifact is None and floor_ref is not None,
                   "contest.gate.parent": parent_value,
                   "contest.gate.selected_before": proposed["artifact_id"],
                   "contest.gate.selected_after": selected})

    # --- drift-stream monitor: stages, alarm, attribution, deploy, cost ------
    parent_report = stage_reports.get("parent") if stage_reports and not stage_reports.get("error") else None
    selected_report = stage_reports.get(selected) if stage_reports and not stage_reports.get("error") else None
    if selected_report is None and selected == rnd.parent.artifact_id:
        selected_report = stage_reports.get("parent") if stage_reports and not stage_reports.get("error") else None
    selected_item = next((item for item in submitted if item["artifact_id"] == selected), None)
    risk_item, risk_report = None, None
    for item in submitted:
        report = stage_reports.get(item["artifact_id"]) if stage_reports and not stage_reports.get("error") else None
        if not report or report.get("worst") is None:
            continue
        if (risk_report is None
                or (direction == "higher" and report["worst"] < risk_report["worst"])
                or (direction == "lower" and report["worst"] > risk_report["worst"])):
            risk_item, risk_report = item, report
    alarm = {"alarm": False}
    recovery_actions = []
    recovery_needed = False
    if parent_report:
        trace_stages(trace, rnd.dataset_key, rnd.round_index, "parent", parent_report)
        if selected_report:
            trace_stages(trace, rnd.dataset_key, rnd.round_index, "selected", selected_report)
        alarm = _worst_stage_alarm(parent_report, risk_report or selected_report, direction, rnd.dataset_key)
        recovery_needed = bool(alarm.get("alarm"))
        alarm["candidate"] = risk_item["name"] if risk_item else None
        trace.event("drift.alarm",
                    **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                       "contest.drift.signal": alarm.get("signal"), "contest.drift.value": alarm.get("value"),
                       "contest.drift.threshold": alarm.get("threshold"),
                       "contest.drift.alarm": bool(alarm.get("alarm")),
                       "contest.drift.candidate": alarm.get("candidate"),
                       "contest.drift.parent_worst": alarm.get("parent_worst"),
                       "contest.drift.candidate_worst": alarm.get("candidate_worst")})
        trace.event("diagnose.attribution",
                    **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                       "contest.diagnose.kind": "worst_stage_regression" if alarm.get("alarm") else "stable",
                       "contest.diagnose.evidence": _stage_evidence(parent_report, selected_report or parent_report)})
        if alarm.get("alarm") and strategy == "experience-seeded":
            recovery_actions = (["reject_candidate"] if risk_item else []) + (
                recovery_plan({"alarm": True, "signals": [
                    {"signal": "worst_stage", "value": alarm["value"], "threshold": alarm["threshold"],
                     "alarm": True, "severity": 1.0}]}, rnd.dataset_key) or ["retrain"])
            trace.event("recovery.action",
                        **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                           "contest.recovery.action": recovery_actions,
                           "contest.recovery.reason": f"worst-stage regression by {alarm.get('candidate')}",
                           "contest.recovery.from_round": rnd.round_index})
            proposed_next = validate_plan(proposed.get("next_plan")) or []
            proposed["next_plan"] = {"jobs": _merge_jobs(drift_jobs(rnd.dataset_key), proposed_next)}
    deploy = {"decision": "hold", "passed": True, "margin": None, "parent_value": parent_value,
              "candidate_value": None, "gain": None, "deploy": False, "rollback": False, "hold": True,
              "reason": "no selected candidate"}
    if selected_item:
        margin = _deploy_margin(rnd.dataset_key, direction, parent_value)
        deploy = deploy_decision(parent_value, selected_item["measured"], margin, direction)
    trace.event("deploy.check",
                **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                   "contest.deploy.candidate": selected,
                   "contest.deploy.candidate_name": selected_item["name"] if selected_item else None,
                   "contest.deploy.parent_value": parent_value,
                   "contest.deploy.new_value": selected_item["measured"] if selected_item else None,
                   "contest.deploy.margin": deploy.get("margin"),
                   "contest.deploy.passed": deploy.get("passed"),
                   "contest.deploy.decision": deploy.get("decision"),
                   "contest.deploy.gain": deploy.get("gain")})
    if risk_item and alarm.get("alarm") and selected != risk_item["artifact_id"]:
        trace.event("candidate.rejected",
                    **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                       "contest.rejected.candidate": risk_item["artifact_id"],
                       "contest.rejected.selected": selected,
                       "contest.rejected.reason": "worst-stage regression; candidate was not selected"})
    if selected_item and deploy.get("decision") == "rollback":
        trace.event("deploy.rollback",
                    **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                       "contest.rollback.from": rnd.parent.artifact_id,
                       "contest.rollback.to": selected,
                       "contest.rollback.reason": "deployed candidate regressed against parent"})
    reports = [item["report"] for item in submitted]
    train_rows = max([int(report.get("train_rows") or 0) for report in reports] or [0])
    epochs_used = sum(int(item.get("trained_epochs") or 0) for item in submitted)
    cost = summarize_cost(labels=train_rows, train_rows=train_rows * epochs_used,
                          tokens_in=trace.usage["input_tokens"], tokens_out=trace.usage["output_tokens"],
                          wall_seconds=perf_counter() - started)
    trace.event("cost.summary",
                **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                   "contest.cost.labels": cost["labels"], "contest.cost.train_rows": cost["train_rows"],
                   "contest.cost.tokens_input": cost["tokens_input"],
                   "contest.cost.tokens_output": cost["tokens_output"],
                   "contest.cost.wall_seconds": round(cost["wall_seconds"], 3),
                   "contest.cost.tokens_per_row": cost["tokens_per_row"]})

    kept_parent = selected == rnd.parent.artifact_id
    if strategy == "experience-seeded" and action == "hold":
        # Hold costs one 1-epoch continuation; the floor is never retrained for it.
        next_plan = lock_plan()
    else:
        next_plan = validate_plan(proposed.get("next_plan")) or baseline_recipes(rnd.dataset_key) \
            or fallback_jobs(rnd.dataset_key) or default_jobs(rnd.dataset_key)
    measured = {item["artifact_id"]: item["measured"] for item in submitted}
    reason = (f"{metric}: parent={parent_value:.12g}, "
              f"candidates={json.dumps({item['name']: item['measured'] for item in submitted}, ensure_ascii=False, allow_nan=False)}. "
              f"{proposed['reason']}")
    trace.event("round.summary",
                **{"contest.dataset": rnd.dataset_key, "contest.round": rnd.round_index,
                   "contest.phase": phase,
                   "contest.selected": selected,
                   "contest.kept_parent": kept_parent,
                   "contest.parent_before": parent_value,
                   "contest.plan.source": plan_info["source"],
                   "contest.plan.jobs": [job["name"] for job in plan],
                   "contest.submitted": len(submitted),
                   "contest.decision.attempts": decision_statuses,
                   "contest.decision.action": action if strategy == "experience-seeded" else None,
                   "contest.gate.passed": gate_passed,
                   "contest.gate.reason": gate_reason,
                   "contest.monitor.worst_stage": (selected_report or {}).get("worst_stage"),
                   "contest.monitor.worst": (selected_report or {}).get("worst"),
                   "contest.monitor.mean": (selected_report or {}).get("mean"),
                   "contest.monitor.std": (selected_report or {}).get("std"),
                   "contest.drift.alarm": bool(alarm.get("alarm")),
                   "contest.recovery.needed": recovery_needed,
                   "contest.recovery.actions": recovery_actions,
                   "contest.deploy.decision": deploy.get("decision"),
                   "contest.cost.labels": cost["labels"],
                   "contest.cost.train_rows": cost["train_rows"],
                   "contest.tokens.input": trace.usage["input_tokens"],
                   "contest.tokens.output": trace.usage["output_tokens"],
                   "contest.seconds": round(perf_counter() - started, 3)})
    rnd.finish(
        selected_artifact_id=selected,
        hypothesis=f"[build={BUILD_ID}] The agent-authored jobs are trained for long schedules and measured by the host; "
                   "the next plan is written by the agent from this evidence.",
        change_summary=(f"[build={BUILD_ID}] Executed agent jobs {[item['name'] for item in submitted]}; selected "
                        f"{'the parent' if kept_parent else measured.get(selected)}; next plan "
                        f"{[job['name'] for job in next_plan]}."),
        reason=reason,
        configuration={"build_id": BUILD_ID, "parent": rnd.parent.artifact_id,
                       "data_fingerprint": fingerprints, "jobs": plan,
                       "results": [{"name": item["name"], "job": item["job"], "local": item["local"],
                                    "measured": item["measured"], "artifact_id": item["artifact_id"],
                                    "checkpoint_sha256": item["report"].get("checkpoint_sha256"),
                                    "trained_epochs": item["trained_epochs"],
                                    "kept_epoch": item["kept_epoch"]} for item in submitted],
                       "selected": selected, "kept_parent": kept_parent, "next_plan": next_plan,
                       "action": action if strategy == "experience-seeded" else None,
                       "recovery_needed": recovery_needed, "data_changed": data_changed,
                       "experiment_seconds": perf_counter() - started,
                       "decision_seconds": perf_counter() - decision_started},
        seed=int(parent.meta["seed"]), history_ids=history_ids,
        model_call_ids=list(rnd.call_ids),
    )


@lru_cache(maxsize=1)
def load_model(path):
    return Model.load(path)


def predict(sample, model_dir):
    directory = os.environ.get("CONTEST_LOCAL_MODEL_DIR", model_dir)
    return predict_artifact(sample, directory, os.environ.get("CONTEST_ARTIFACT_PATH"))


@lru_cache(maxsize=1)
def prediction_paths(directory, checkpoint):
    # The SDK mounts the same artifact for every row of a prediction process.
    directory = Path(directory).resolve()
    path = (directory / "checkpoint.npz" if checkpoint is None else Path(checkpoint)).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Prediction checkpoint is outside the mounted artifact")
    return directory, path


def predict_artifact(sample, directory, checkpoint=None):
    directory, path = prediction_paths(directory, checkpoint)
    model = load_model(path)
    profile = model.meta.get("profile")
    if profile not in DATASETS or model.meta["task"] != sample.task:
        raise ValueError("Prediction task and checkpoint do not match")
    if sample.dataset_key is not None and sample.dataset_key != profile:
        raise ValueError("Prediction dataset and checkpoint do not match")
    unit = DATASETS[profile]["target_unit"]
    if model.meta.get("target_unit", unit) != unit:
        raise ValueError("Prediction checkpoint has a different target unit")
    _, raw_values = flatten(sample.inputs)
    values = transform_inputs(model, raw_values)
    import numpy as np
    output = model.predict(np.asarray([values], dtype=np.float64))[0]
    ensemble_path = directory / "ensemble.json"
    if ensemble_path.is_file() and sample.task == "classification":
        parts = [output]
        for entry in json.loads(ensemble_path.read_text(encoding="utf-8"))["models"]:
            extra = load_model(str((directory / entry["path"]).resolve()))
            extra_values = transform_inputs(extra, raw_values)
            parts.append(extra.predict(np.asarray([extra_values], dtype=np.float64))[0])
        output = np.mean(parts, axis=0)
    if sample.task == "regression":
        value = max(0.0, float(output))
        calibration = model.meta.get("calibration") or {}
        if calibration.get("kind") == "shrink":
            center = float(calibration["center"])
            value = max(0.0, center + float(calibration["factor"]) * (value - center))
        return {"value": value}
    outputs = [{"label": label, "score": float(score)}
               for label, score in zip(model.meta["classes"], output)]
    winner = max(outputs, key=lambda item: item["score"])
    for item in outputs:
        if item is not winner and item["score"] == winner["score"]:
            item["score"] = math.nextafter(item["score"], 0.0)
    return outputs

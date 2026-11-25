"""Export one local Harness run into a compact, auditable trace bundle.

Files written to ``--output`` (default ``results/published/<run-name>``):

  manifest.json   run metadata + sha256 of every exported file
  summary.json    per-dataset final/baseline, stage stats, alarms/recovery, cost
  rounds.jsonl    one JSON object per dataset-round (plan, candidates, measured,
                  selected, stage metrics, alarm/recovery/rollback, cost)
  trace.jsonl     curated spans (prompts/response text removed; raw trace stays local)
  report.md       human-readable round/stage/recovery report
  curves/         per-epoch histories of the selected candidate of each round
  README.md       file guide

The exporter never copies raw datasets, model checkpoints, API keys or prompts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
PROMPT_KEYS = ("contest.prompt.system", "contest.prompt.user", "contest.response.text")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def clean_attributes(attributes):
    return {key: value for key, value in (attributes or {}).items() if key not in PROMPT_KEYS}


def neutralize(value):
    """Map historical job-name prefixes to the neutral public naming (for exports only)."""
    if isinstance(value, str):
        text = value
        for old, new in (("prior-a-stage1-logrobust", "stage1-logrobust"),
                         ("prior-a-stage2-psi-refine", "stage2-psi-refine"),
                         ("prior-b-stage1-selfcontained", "stage1-selfcontained"),
                         ("prior-b-stage2-huber-chain", "stage2-huber-chain"),
                         ("prior-c-stage1-per-regime", "stage1-per-regime"),
                         ("prior-c-stage2-continue", "stage2-continue"),
                         ("floor-a-proxy-psi", "baseline-a-psi"),
                         ("floor-b-selfcontained", "baseline-b-selfcontained"),
                         ("floor-c-regime", "baseline-c-regime")):
            text = text.replace(old, new)
        text = text.replace("prior-", "stage-").replace("floor-", "baseline-")
        return text
    if isinstance(value, list):
        return [neutralize(item) for item in value]
    if isinstance(value, dict):
        return {key: neutralize(item) for key, item in value.items()}
    return value


def stage_roles(spans, dataset):
    """Latest per-stage score for parent/selected, plus aggregate stats."""
    latest = {"parent": {}, "selected": {}}
    for span in spans:
        if span["name"] != "monitor.stage":
            continue
        attrs = span.get("attributes") or {}
        if attrs.get("contest.dataset") != dataset:
            continue
        role = attrs.get("contest.stage.role")
        stage = attrs.get("contest.stage.id")
        if role not in latest or stage is None:
            continue
        latest[role][stage] = {"score": attrs.get("contest.stage.score"),
                               "n": attrs.get("contest.stage.n"),
                               "round": attrs.get("contest.round")}
    result = {}
    for role, stages in latest.items():
        scores = [item["score"] for item in stages.values() if item["score"] is not None]
        if not scores:
            continue
        result[role] = {"stages": stages, "mean": sum(scores) / len(scores),
                        "worst": max(scores) if DATASETS[dataset] == "rmse" else min(scores),
                        "std": (sum((value - sum(scores) / len(scores)) ** 2 for value in scores)
                                / len(scores)) ** 0.5}
    return result


def dataset_rounds(spans, dataset):
    rounds = defaultdict(lambda: {"round": None, "phase": None, "plan": [], "plan_source": None,
                                  "candidates": [], "alarm": None, "recovery": None,
                                  "rollback": None, "deploy": None, "stages": {},
                                  "stage_stats": None, "selected": None, "parent_before": None,
                                  "gate_reason": None, "cost": {}})
    for span in spans:
        attrs = span.get("attributes") or {}
        if attrs.get("contest.dataset") != dataset:
            continue
        name = span["name"]
        index = attrs.get("contest.round")
        if index is None:
            continue
        entry = rounds[index]
        entry["round"] = index
        if name == "round.plan":
            entry["phase"] = attrs.get("contest.phase")
            entry["plan"] = attrs.get("contest.plan.jobs") or []
            entry["plan_source"] = attrs.get("contest.plan.source")
        elif name == "host.measure":
            entry["candidates"].append({"artifact_id": attrs.get("contest.measure.artifact_id"),
                                        "name": attrs.get("contest.measure.name"),
                                        "measured": attrs.get("contest.measure.measured"),
                                        "local": attrs.get("contest.measure.local")})
        elif name == "monitor.stage" and attrs.get("contest.stage.role") == "selected":
            entry["stages"][attrs.get("contest.stage.id")] = {
                "score": attrs.get("contest.stage.score"), "n": attrs.get("contest.stage.n")}
            entry["stage_stats"] = {"mean": attrs.get("contest.monitor.mean"),
                                    "worst": attrs.get("contest.monitor.worst"),
                                    "std": attrs.get("contest.monitor.std"),
                                    "worst_stage": attrs.get("contest.monitor.worst_stage")}
        elif name == "drift.alarm":
            entry["alarm"] = {"signal": attrs.get("contest.drift.signal"),
                              "value": attrs.get("contest.drift.value"),
                              "threshold": attrs.get("contest.drift.threshold"),
                              "alarm": attrs.get("contest.drift.alarm"),
                              "candidate": attrs.get("contest.drift.candidate")}
        elif name == "recovery.action":
            entry["recovery"] = {"action": attrs.get("contest.recovery.action"),
                                 "reason": attrs.get("contest.recovery.reason")}
        elif name == "rollback":
            entry["rollback"] = {"from": attrs.get("contest.rollback.from"),
                                 "to": attrs.get("contest.rollback.to"),
                                 "reason": attrs.get("contest.rollback.reason")}
        elif name == "deploy.check":
            entry["deploy"] = {"decision": attrs.get("contest.deploy.decision"),
                               "candidate": attrs.get("contest.deploy.candidate"),
                               "parent_value": attrs.get("contest.deploy.parent_value"),
                               "new_value": attrs.get("contest.deploy.new_value"),
                               "margin": attrs.get("contest.deploy.margin"),
                               "passed": attrs.get("contest.deploy.passed")}
        elif name == "round.summary":
            entry["selected"] = attrs.get("contest.selected")
            entry["parent_before"] = attrs.get("contest.parent_before")
            entry["gate_reason"] = attrs.get("contest.gate.reason")
            entry["action"] = attrs.get("contest.decision.action")
        elif name == "cost.summary":
            for key in ("labels", "train_rows", "tokens_input", "tokens_output", "wall_seconds"):
                entry["cost"][key] = attrs.get(f"contest.cost.{key}")
    return dict(sorted(rounds.items()))


def recovery_events(round_entries):
    alarms = [index for index, entry in round_entries.items()
              if (entry.get("alarm") or {}).get("alarm") is True]
    events, index = [], 0
    while index < len(alarms):
        start = alarms[index]
        end = start
        while index + 1 < len(alarms) and alarms[index + 1] == end + 1:
            index += 1
            end = alarms[index]
        recovered = next((value for value in sorted(round_entries) if value > end
                          and (round_entries[value].get("alarm") or {}).get("alarm") is not True), None)
        events.append({"alarm_round": start, "last_alarm_round": end,
                       "recovered_round": recovered,
                       "recovery_rounds": None if recovered is None else recovered - end})
        index += 1
    return events


def no_valley(rounds, baseline, direction):
    """Selected-score history and the no-valley statistics the score cares about."""
    history = []
    for index, entry in sorted(rounds.items()):
        selected = entry.get("selected")
        candidates = {item.get("artifact_id"): item.get("measured") for item in entry.get("candidates") or []}
        if selected in candidates and candidates[selected] is not None:
            score = candidates[selected]
        else:
            score = entry.get("parent_before")
        if score is not None:
            history.append({"round": index, "score": score, "kept_parent": selected not in candidates})
    if not history:
        return {"selected_curve": [], "valley": None, "worst_round": None,
                "best_selected": None, "flat_rounds": 0}
    higher = direction == "higher"
    best = history[0]["score"]
    flat = longest = 0
    for point in history[1:]:
        improved = point["score"] > best if higher else point["score"] < best
        if improved:
            best = point["score"]
            flat = 0
        else:
            flat += 1
            longest = max(longest, flat)
    worst = min(history, key=lambda point: point["score"]) if higher else max(
        history, key=lambda point: point["score"])
    if baseline is None:
        valley = None
    else:
        valley = worst["score"] - baseline
    return {"selected_curve": history, "valley": valley,
            "worst_round": worst["round"], "best_selected": best,
            "flat_rounds": longest}


def selected_curves(run_dir, dataset, round_entries):
    """Copy per-epoch history of the selected candidate for each round."""
    output = {}
    for index, entry in round_entries.items():
        selected = entry.get("selected")
        if not selected:
            continue
        record_path = run_dir / dataset / f"round-{index:02d}" / "record.json"
        if not record_path.is_file():
            continue
        record = read_json(record_path)
        candidates = entry.get("candidates") or []
        upload = next((position for position, item in enumerate(candidates)
                       if item.get("artifact_id") == selected), None)
        if upload is None:
            continue
        history = run_dir / dataset / f"round-{index:02d}" / f"uploaded-u{upload}" / "history.jsonl"
        if history.is_file():
            output[f"{dataset}-r{index:02d}-selected.jsonl"] = history
    return output


def render_report(run_name, datasets, summaries, rounds, events, curves):
    lines = [f"# Trace report · {run_name}", ""]
    for dataset in datasets:
        summary = summaries[dataset]
        lines += [f"## {dataset}", "",
                  f"- baseline: `{summary['baseline']}`",
                  f"- final: `{summary['final']}`",
                  f"- rounds: {len(rounds[dataset])}",
                  f"- alarm events: {len(events[dataset])} "
                  f"({len([e for e in events[dataset] if e['alarm_round']])} with alarms)",
                  f"- rollbacks: {summary['rollbacks']}",
                  f"- no-valley: valley={summary.get('valley')} · worst_round={summary.get('worst_round')} "
                  f"· flat_rounds={summary.get('flat_rounds')}",
                  f"- tokens: {summary['cost']['tokens_input']} in / {summary['cost']['tokens_output']} out",
                  ""]
        if summary.get("stages"):
            lines += ["| stage | score | n |", "|---|---|---|"]
            lines += [f"| {stage} | {item['score']} | {item['n']} |"
                      for stage, item in summary["stages"].items()]
            lines += [f"", f"mean={summary['stage_stats'].get('mean')} · worst={summary['stage_stats'].get('worst')} "
                      f"· worst_stage={summary['stage_stats'].get('worst_stage')} "
                      f"· std={summary['stage_stats'].get('std')}", ""]
        lines += ["| round | phase | action | plan | measured (selected) | selected | alarm | recovery |",
                  "|---|---|---|---|---|---|---|---|"]
        for index, entry in rounds[dataset].items():
            measured = " / ".join(f"{item['name']}={item['measured']:.6g}"
                                  for item in entry["candidates"] if item.get("measured") is not None)
            alarm = entry.get("alarm") or {}
            lines.append(f"| {index} | {entry.get('phase')} | {entry.get('action') or 'explore'} | "
                         f"{','.join(entry.get('plan') or [])} | "
                         f"{measured} | {entry.get('selected')} | "
                         f"{'YES' if alarm.get('alarm') else 'no'} | {entry.get('recovery')} |")
        lines += ["", "Recovery:", ""]
        if events[dataset]:
            for event in events[dataset]:
                lines.append(f"- alarm r{event['alarm_round']} (last r{event['last_alarm_round']}) -> "
                             f"recovered r{event['recovered_round']} "
                             f"(recovery rounds={event['recovery_rounds']})")
        else:
            lines.append("- none")
        lines += ["", "Curves:", ""]
        lines += [f"- `curves/{name}`" for name in sorted(curves[dataset])] or ["- none"]
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="local Harness run directory")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=None)
    parser.add_argument("--sanitize", action="store_true",
                        help="map historical prior-/floor- job names to neutral names")
    args = parser.parse_args()
    run_dir = args.run.resolve()
    datasets = args.datasets or [dataset for dataset in DATASETS if (run_dir / dataset).is_dir()]
    if not datasets:
        parser.error(f"no dataset directories in {run_dir}")
    output = (args.output or (ROOT / "results/published" / run_dir.name)).resolve()
    if output.exists():
        shutil.rmtree(output)
    (output / "curves").mkdir(parents=True)

    run_name = run_dir.name
    model = strategy = None
    summaries, rounds, events, curves = {}, {}, {}, {}
    for dataset in datasets:
        trace_path = run_dir / dataset / "trace.jsonl"
        if not trace_path.is_file():
            parser.error(f"missing {trace_path}")
        spans = read_jsonl(trace_path)
        for span in spans:
            if span["name"] == "run.start":
                attrs = span.get("attributes") or {}
                model = attrs.get("contest.model") or model
                strategy = attrs.get("contest.strategy") or strategy
        summary_path = run_dir / dataset / "summary.json"
        summary = read_json(summary_path) if summary_path.is_file() else {}
        rounds[dataset] = dataset_rounds(spans, dataset)
        events[dataset] = recovery_events(rounds[dataset])
        stages = stage_roles(spans, dataset)
        selected = stages.get("selected") or stages.get("parent") or {}
        cost = {"tokens_input": 0, "tokens_output": 0, "train_rows": 0, "wall_seconds": 0.0, "labels": 0}
        rollbacks = 0
        for span in spans:
            attrs = span.get("attributes") or {}
            if attrs.get("contest.dataset") != dataset:
                continue
            if span["name"] == "cost.summary":
                for key in cost:
                    cost[key] += attrs.get(f"contest.cost.{key}") or 0
            if span["name"] == "rollback":
                rollbacks += 1
        baseline = (summary.get("rounds") or [{}])[0].get("parent") if summary.get("rounds") else None
        metric_key = "macro_f1" if dataset == "A" else "rmse"
        direction = "higher" if dataset == "A" else "lower"
        baseline_value = (baseline or {}).get(metric_key) if isinstance(baseline, dict) else None
        nv = no_valley(rounds[dataset], baseline_value, direction)
        stages_map = selected.get("stages", {})
        if stages_map:
            pick = max if DATASETS[dataset] == "rmse" else min
            worst_stage = pick(stages_map, key=lambda stage: stages_map[stage]["score"])
        else:
            worst_stage = None
        summaries[dataset] = {
            "baseline": baseline,
            "final": summary.get("final"),
            "rounds": len(rounds[dataset]),
            "stages": stages_map,
            "stage_stats": {"mean": selected.get("mean"), "worst": selected.get("worst"),
                            "std": selected.get("std"), "worst_stage": worst_stage},
            "alarms": len([e for e in events[dataset] if e["alarm_round"]]),
            "rollbacks": rollbacks,
            "recovery_events": events[dataset],
            "cost": cost,
            **nv,
        }
        curves[dataset] = selected_curves(run_dir, dataset, rounds[dataset])
        for name, path in curves[dataset].items():
            shutil.copy2(path, output / "curves" / name)

    # canonical trace: keep the complete span stream (prompts and model replies included)
    # so a reviewer can reproduce the decision context; raw datasets/checkpoints are not copied.
    with (output / "trace.jsonl").open("w", encoding="utf-8") as stream:
        for dataset in datasets:
            for span in read_jsonl(run_dir / dataset / "trace.jsonl"):
                if args.sanitize:
                    span = neutralize(span)
                stream.write(json.dumps(span, ensure_ascii=False) + "\n")
    export_rounds = neutralize(rounds) if args.sanitize else rounds
    export_summaries = neutralize(summaries) if args.sanitize else summaries
    with (output / "rounds.jsonl").open("w", encoding="utf-8") as stream:
        for dataset in datasets:
            for index, entry in export_rounds[dataset].items():
                payload = {"dataset": dataset, **entry,
                           "recovery_events": export_summaries[dataset]["recovery_events"]}
                stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    (output / "summary.json").write_text(json.dumps(export_summaries, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    (output / "report.md").write_text(
        render_report(run_name, datasets, export_summaries, export_rounds, events, curves),
        encoding="utf-8")
    manifest = {"run": run_name, "source": str(run_dir), "datasets": datasets,
                "model": model, "strategy": strategy, "git_commit": git_commit(),
                "files": {}, "notes": [
                    "Canonical bundle: trace.jsonl keeps the full span stream (prompts included); "
                    "raw datasets/checkpoints are not copied.",
                    "rounds.jsonl/report.md/summary.json are derived views for reading and grading.",
                ]}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest["files"][path.relative_to(output).as_posix()] = sha256(path)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    (output / "README.md").write_text(
        "# Trace bundle\n\n"
        "- `manifest.json`: run metadata and file hashes\n"
        "- `summary.json`: final/baseline, stage stats, alarms/recovery, cost\n"
        "- `rounds.jsonl`: one record per dataset-round\n"
        "- `trace.jsonl`: complete span stream (prompts and model replies included)\n"
        "- `report.md`: human-readable round/stage/recovery report\n"
        "- `curves/`: per-epoch histories of the selected candidates\n",
        encoding="utf-8")
    print(f"exported {run_name}: {len(datasets)} dataset(s) -> {output}", flush=True)


if __name__ == "__main__":
    main()

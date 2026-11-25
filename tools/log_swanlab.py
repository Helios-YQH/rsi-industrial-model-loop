"""Record the multi-candidate rounds and recipe sweeps in SwanLab.

Layouts understood:
  results/<run>/<A|B|C>/summary.json   {"dataset","rounds":[{round_index,parent,parent_id,
                                       record,candidates}],"final"}   (tools.run_local_harness)
  results/sweeps/<run>/summary.json    {"datasets":{"A":{"metric","baseline","results":[...]}}}

Round runs log per-epoch curves (SwanLab hides charts whose filtered axis has no points),
then the final parent/candidate metrics and a Text evidence block.  With ``--round-curves``
each dataset gets one continuous selected-checkpoint trajectory with the round on the x axis.
"""
from __future__ import annotations

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import registry
from tools.swanlab_history import METRIC, candidate_history, read_history

DATASETS = {"A": "classification", "B": "regression", "C": "regression"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def round_curve_runs(folder):
    """One continuous selected-checkpoint trajectory per dataset."""
    for dataset, metric in METRIC.items():
        path = folder / dataset / "summary.json"
        if not path.is_file():
            continue
        summary = read_json(path)
        rounds = sorted(summary.get("rounds", ()), key=lambda entry: entry["round_index"])
        if not rounds:
            continue
        selected_key = f"round/selected/{metric}"
        points = [(0, {selected_key: rounds[0]["parent"][metric]})]
        best = max if dataset == "A" else min
        for entry in rounds:
            parent = entry["parent"][metric]
            selected = entry["record"]["selected_artifact_id"]
            candidates = {item["id"]: item["scores"][metric] for item in entry.get("candidates", ())}
            values = {selected_key: parent if selected == entry["parent_id"] else candidates[selected],
                      f"round/parent/{metric}": parent, "round/candidate_count": len(candidates)}
            if candidates:
                values[f"round/best_candidate/{metric}"] = best(candidates.values())
            points.append((entry["round_index"], values))
        if points[-1][1][selected_key] != summary["final"][metric]:
            raise ValueError(f"Final score does not match recorded rounds: {path}")
        yield f"{dataset}-{folder.name}-rounds", {"dataset": dataset, "source": folder.name}, points


def round_runs(folder):
    for dataset in ("A", "B", "C"):
        summary_path = folder / dataset / "summary.json"
        if not summary_path.is_file():
            continue
        summary = read_json(summary_path)
        for entry in summary.get("rounds", ()):
            record = entry["record"]
            measured = {item["recipe"]: item["scores"] for item in entry.get("candidates", ())}
            yield (f"{dataset}-{folder.name}-round-{entry['round_index']:02d}", {
                "dataset": dataset, "task": DATASETS[dataset], "round": entry["round_index"],
                "parent_id": entry.get("parent_id"), "selected": record["selected_artifact_id"],
                "kept_parent": (record.get("configuration") or {}).get("kept_parent"),
                "recipes": (record.get("configuration") or {}).get("recipes"),
                "results": (record.get("configuration") or {}).get("results"),
                "measured": measured, "parent_score": entry.get("parent"),
                "final": summary.get("final"),
                "hypothesis": record.get("hypothesis"), "reason": record.get("reason"),
            }, summary_path.parent / f"round-{entry['round_index']:02d}")


def sweep_runs(folder):
    summary_path = folder / "summary.json"
    if not summary_path.is_file():
        return
    summary = read_json(summary_path)
    for dataset, data in (summary.get("datasets") or {}).items():
        for item in data.get("results", ()):
            history = folder / dataset / item["recipe"] / "history.jsonl"
            yield (f"{dataset}-{folder.name}-{item['recipe']}", {
                "dataset": dataset, "task": DATASETS[dataset], "recipe": item["recipe"],
                "metric": data["metric"], "baseline": data["baseline"],
                "score": item["score"], "delta": item["delta"], "relative": item["relative"],
                "epochs": item["epochs"], "seconds": item["seconds"], "config": item["config"],
            }, history if history.is_file() else None)


def history_curves(round_dir, measured):
    root = Path(round_dir) / "work" / "experiments"
    uploads = {recipe: index for index, recipe in enumerate(measured)}
    work = sorted(path.name for path in root.iterdir() if path.is_dir()) if root.is_dir() else []
    curves = {}
    for recipe in dict.fromkeys([*uploads, *work]):
        path = candidate_history(round_dir, recipe, uploads.get(recipe))
        if path and (rows := read_history(path)):
            curves[recipe] = rows
    return curves


def epoch_points(curves, config, metric):
    matched = next((item.get("name") for item in config.get("results") or ()
                    if item.get("artifact_id") == config.get("selected")), None)
    measured = config.get("measured") or {}
    scored = {recipe: measured[recipe][metric] for recipe in curves
              if metric in measured.get(recipe, {})}
    best = max if metric == "macro_f1" else min
    primary = matched if matched in curves else best(scored, key=scored.get, default=next(iter(curves), None))
    points = {}
    for recipe, rows in curves.items():
        prefix = "" if recipe == primary else f"exp/{recipe}/"
        for row in rows:
            values = points.setdefault(int(row["epoch"]), {})
            for name, value in (("loss", row.get("loss")), ("lr", row.get("lr"))):
                if value is not None:
                    values[f"{prefix}train/{name}"] = value
            values.update({f"{prefix}validation/{name}": value for name, value in row["validation"].items()
                           if value is not None})
    return sorted(points.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--workspace", default="Helios-YQH")
    parser.add_argument("--project", default="Beijing_AI_contest_driftloop")
    parser.add_argument("--group", default=None,
                        help="SwanLab group, e.g. a campaign name shared by A/B/C runs")
    parser.add_argument("--tags", nargs="*", default=None,
                        help="SwanLab tags, e.g. drift-loop C 4B ablation")
    parser.add_argument("--description", default=None,
                        help="human-readable run description shown in SwanLab")
    parser.add_argument("--job-type", default="harness-campaign")
    parser.add_argument("--mode", choices=("offline", "online"), default="online")
    parser.add_argument("--prompt-key", action="store_true")
    parser.add_argument("--round-curves", action="store_true",
                        help="log one selected-checkpoint curve per dataset, with rounds on the x axis")
    args = parser.parse_args()
    if args.prompt_key:
        key = getpass("SwanLab API Key (input hidden): ").strip()
        if not key:
            parser.error("An API Key is needed for online logging")
        os.environ["SWANLAB_API_KEY"] = key
    for probe in ("HARDWARE", "RUNTIME", "REQUIREMENTS", "CONDA", "GIT", "SWANLAB", "MONITOR"):
        os.environ[f"SWANLAB_PROBE_{probe}"] = "false"
    os.environ["SWANLAB_TERMINAL_PROXY_TYPE"] = "none"
    import swanlab

    runs = registry.load_import_index()
    total = 0
    for path in args.results:
        folder = (ROOT / path).resolve()
        if not folder.is_relative_to(ROOT):
            raise ValueError(f"Results must be within the project: {path}")
        entries = list(round_curve_runs(folder)) if args.round_curves else (
            list(round_runs(folder)) or list(sweep_runs(folder)))
        if not entries:
            parser.error(f"No matching results in {folder}")
        for name, config, data in entries:
            key = registry.dedupe_key("harness-swanlab-v5", args.workspace, args.project, args.mode,
                                      args.group, folder.relative_to(ROOT).as_posix(),
                                      args.round_curves, name)
            if key in runs:
                print(f"Already recorded: {runs[key].get('url') or name}")
                continue
            metric_name = METRIC[config["dataset"]]
            measured = config.get("measured") or {}
            if args.round_curves:
                points = data
            else:
                curves = {}
                if data and "recipe" in config:
                    curves[config["recipe"]] = read_history(data)
                elif data:
                    curves = history_curves(data, measured)
                points = epoch_points(curves, config, metric_name)
            config = dict(config)
            config.update({"campaign": args.group, "tags": args.tags,
                           "description": args.description, "source_run": folder.name})
            run = swanlab.init(workspace=args.workspace, project=args.project,
                               name=name, config=config, mode=args.mode, on_online_error="raise",
                               group=args.group, tags=args.tags, description=args.description,
                               job_type=args.job_type)
            for step, values in points:
                run.log(values, step=step)
            last_step = points[-1][0] if points else 0
            metrics = {}
            parent = config.get("parent_score")
            if isinstance(parent, dict) and metric_name in parent:
                metrics[f"parent/{metric_name}"] = parent[metric_name]
            for recipe, scores in measured.items():
                if isinstance(scores, dict) and metric_name in scores:
                    metrics[f"candidate/{recipe}/{metric_name}"] = scores[metric_name]
            if "score" in config:
                metrics[f"recipe/{config['metric']}"] = config["score"]
                metrics["recipe/delta"] = config["delta"]
            if config.get("kept_parent") is not None:
                metrics["round/selected_candidate"] = int(config["kept_parent"] is False)
            if metrics:
                run.log(metrics, step=last_step + 1)
            if not args.round_curves:
                run.log({"evidence/record": swanlab.Text(json.dumps(
                    config, ensure_ascii=False, indent=2, default=str))}, step=last_step + 2)
            run.finish()
            url = run.url if args.mode == "online" else None
            runs[key] = registry.mark_imported(key, name, url=url)
            total += 1
            print(f"Recorded {name} {url or ''}", flush=True)
    print(f"total logged: {total}", flush=True)


if __name__ == "__main__":
    main()

"""Offline proxy gate for a finished run: is the agent artifact better than the baseline floor?

The platform only exposes the public validation metric, so a run that looks like a win on
`validation` can be a regression on the hidden drift / NASA proxy (A: batch 3-10, C: CMAPSS
truncated test).  This tool re-scores the artifacts a run actually selected, compares them
with the measured baseline champion, and writes a recommendation that `summarize_final` / the
submission decision can consume.  It is local-only: `data/raw` is not shipped in the image.

    python -m tools.proxy_gate --run results/final-qwen27b/run-01

Writes ``<run>/<dataset>/proxy.jsonl`` (one row per round) and ``<run>/proxy_gate.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.trace import Trace  # noqa: E402

FLOOR = {
    "A": ROOT / "experiments/A/best/A-proxy-twostage",
    "C": ROOT / "experiments/C/best/rank1-s11-r02-pr-pr-h",
}
METRIC = {"A": "macro_f1", "C": "rmse"}
HIGHER = {"A": True, "C": False}


def better(value, reference, higher):
    """True when ``value`` beats ``reference`` under the metric direction."""
    if not isinstance(value, (int, float)) or not isinstance(reference, (int, float)):
        return False
    return value > reference if higher else value < reference


def recommendation(agent_score, floor_score, higher):
    """'agent' when the agent artifact reproduces/beats the floor, else 'floor'."""
    if agent_score is None:
        return "floor"
    if floor_score is None:
        return "agent"
    return "agent" if better(agent_score, floor_score, higher) else "floor"


def load_proxy(dataset):
    from tools.proxy_eval import evaluate, load_cmapss, load_gas_batches
    if dataset == "A":
        batches = load_gas_batches()
        rows = [row for batch in batches.values() for row in batch]
        groups = [batch for batch, items in batches.items() for _ in items]
    else:
        rows, groups = load_cmapss()
    return evaluate, rows, groups


def score(evaluate, dataset, directory, rows, groups):
    result = evaluate(dataset, Path(directory), rows, groups)
    pooled = result.get("pooled") or {}
    return {"metric": METRIC[dataset], "score": pooled.get(METRIC[dataset]),
            "nasa": pooled.get("nasa"), "pooled": pooled,
            "per_batch": result.get("per_batch"), "tune_b3_6": result.get("tune_b3_6"),
            "holdout_b7_10": result.get("holdout_b7_10")}


def artifact_directory(dataset_run, round_index, artifact_id, results):
    """Locate the artifact directory that a round selected (work dir first, upload fallback)."""
    index = next((position for position, item in enumerate(results)
                  if item.get("artifact_id") == artifact_id), None)
    if index is None:
        return None
    name = results[index].get("name") or ""
    round_dir = dataset_run / f"round-{round_index:02d}"
    for candidate in (round_dir / "work" / "experiments" / name / "candidate",
                      round_dir / f"uploaded-u{index}"):
        if (candidate / "checkpoint.npz").is_file():
            return candidate
    return None


def append_trace(dataset_run, round_index, row):
    """Add a proxy.eval span to the run trace when one exists (best effort)."""
    path = dataset_run / "trace.jsonl"
    if not path.is_file():
        return
    try:
        trace_id = json.loads(path.read_text(encoding="utf-8").splitlines()[0]).get("trace_id")
        trace = Trace(path, run_id=trace_id)
        trace.event("proxy.eval", **{"contest.round": round_index,
                                     "contest.proxy.metric": row["metric"],
                                     "contest.proxy.score": row["score"],
                                     "contest.proxy.floor": row["floor_score"],
                                     "contest.proxy.recommendation": row["recommendation"]})
    except (OSError, ValueError, IndexError):
        return


def gate_dataset(run, dataset, output=None, floor_artifact=None):
    dataset_run = run / dataset
    summary_path = dataset_run / "summary.json"
    if not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    floor_dir = Path(floor_artifact) if floor_artifact else FLOOR.get(dataset)
    if floor_dir is None or not (floor_dir / "checkpoint.npz").is_file():
        print(f"{dataset}: no floor artifact ({floor_dir}), skipped")
        return None
    evaluate, rows, groups = load_proxy(dataset)
    higher = HIGHER[dataset]
    floor_eval = score(evaluate, dataset, floor_dir, rows, groups)
    rows_out = []
    for entry in summary.get("rounds", []):
        round_index = entry.get("round_index")
        record = entry.get("record") or {}
        configuration = record.get("configuration") or {}
        selected = record.get("selected_artifact_id")
        results = configuration.get("results") or []
        directory = artifact_directory(dataset_run, round_index, selected, results)
        if directory is None:
            continue
        measured = score(evaluate, dataset, directory, rows, groups)
        item = next((result for result in results if result.get("artifact_id") == selected), {})
        row = {"round": round_index, "artifact_id": selected, "name": item.get("name"),
               "artifact": str(directory.relative_to(ROOT)) if directory.is_relative_to(ROOT) else str(directory),
               "metric": measured["metric"], "score": measured["score"], "nasa": measured["nasa"],
               "floor_artifact": str(floor_dir), "floor_score": floor_eval["score"],
               "floor_nasa": floor_eval["nasa"],
               "better_than_floor": better(measured["score"], floor_eval["score"], higher),
               "recommendation": recommendation(measured["score"], floor_eval["score"], higher),
               "tune_b3_6": measured.get("tune_b3_6"), "holdout_b7_10": measured.get("holdout_b7_10")}
        rows_out.append(row)
        append_trace(dataset_run, round_index, row)
    with (dataset_run / "proxy.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not rows_out:
        return {"dataset": dataset, "floor": floor_eval, "rows": [], "best": None}
    if higher:
        best = max(rows_out, key=lambda row: (row["score"] if row["score"] is not None else -1))
    else:
        best = min(rows_out, key=lambda row: (row["score"] if row["score"] is not None else 1e9))
    best_row = {key: best[key] for key in ("round", "artifact_id", "name", "artifact", "score",
                                           "nasa", "recommendation", "floor_score")}
    best_row["final_recommendation"] = recommendation(best["score"], floor_eval["score"], higher)
    payload = {"dataset": dataset, "metric": METRIC[dataset], "higher_is_better": higher,
               "floor": {**floor_eval, "artifact": str(floor_dir)},
               "selected_per_round": rows_out, "best": best_row}
    (dataset_run / "proxy_gate.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    floor_nasa = f" NASA={floor_eval['nasa']:.0f}" if floor_eval.get("nasa") else ""
    best_nasa = f" NASA={best['nasa']:.0f}" if best.get("nasa") else ""
    print(f"{dataset}: floor {METRIC[dataset]}={floor_eval['score']:.4f}{floor_nasa} | "
          f"best agent {best['name']} r{best['round']:02d} {METRIC[dataset]}={best['score']:.4f}{best_nasa} "
          f"-> {best_row['final_recommendation']}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", choices=("A", "C", "all"), default="all")
    parser.add_argument("--floor-artifact", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None,
                        help="where to write the aggregate proxy_gate.json (default: <run>/proxy_gate.json)")
    args = parser.parse_args()
    run = (ROOT / args.run).resolve() if not args.run.is_absolute() else args.run
    datasets = ("A", "C") if args.dataset == "all" else (args.dataset,)
    payloads = {}
    for dataset in datasets:
        payload = gate_dataset(run, dataset, output=args.output, floor_artifact=args.floor_artifact)
        if payload:
            payloads[dataset] = payload
    if payloads:
        aggregate = {
            dataset: {"metric": payload["metric"], "higher_is_better": payload["higher_is_better"],
                      "floor_score": payload["floor"]["score"], "floor_artifact": payload["floor"]["artifact"],
                      "best": payload["best"], "rounds": len(payload["selected_per_round"])}
            for dataset, payload in payloads.items()}
        target = Path(args.output) if args.output else run / "proxy_gate.json"
        target.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {target}")


if __name__ == "__main__":
    main()

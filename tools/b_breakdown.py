"""Per-bearing B metrics for a checkpoint: pooled / balanced / worst RMSE.

B is scored on pooled RMSE but the baseline selection uses per-bearing balanced RMSE, so a
campaign result without it cannot be compared with the measured baseline champion.

    python -m tools.b_breakdown --candidate run01=results/.../candidate \
        --candidate floor=experiments/... --baseline inputs/B/checkpoint.npz
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.baseline_runtime import INPUTS  # noqa: E402
from app.training import _submission_predict  # noqa: E402

BEARING = re.compile(r"Bearing(?P<bearing>\d+_\d+)_s\d+")


def bearing_of(sample_id):
    match = BEARING.search(sample_id or "")
    return match.group("bearing") if match else (sample_id or "unknown")


def load_rows(dataset="B"):
    path = INPUTS / dataset / "public" / "validation.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def measure(directory, rows):
    errors, groups = [], {}
    for row in rows:
        prediction = _submission_predict(directory, "B", "regression", row["inputs"])["value"]
        error = prediction - row["answer"]
        errors.append(error)
        groups.setdefault(bearing_of(row.get("id")), []).append(error)
    per = {bearing: math.sqrt(sum(value * value for value in values) / len(values))
           for bearing, values in groups.items()}
    return {"val": math.sqrt(sum(error * error for error in errors) / len(errors)),
            "mae": sum(abs(error) for error in errors) / len(errors),
            "balanced": sum(per.values()) / len(per),
            "worst": max(per.values()),
            "worst_bearing": max(per, key=per.get),
            "per_bearing": per,
            "rows": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=INPUTS / "B")
    parser.add_argument("--candidate", action="append", default=[], help="label=checkpoint_dir")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = load_rows()
    entries = [("baseline", args.baseline)] + [tuple(item.split("=", 1)) for item in args.candidate]
    summary = {}
    for label, directory in entries:
        result = measure(directory if Path(directory).is_absolute() else ROOT / directory, rows)
        summary[label] = result
        print(f"B {label:16s} val={result['val']:8.2f} balanced={result['balanced']:8.2f} "
              f"worst={result['worst']:8.2f} ({result['worst_bearing']})", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

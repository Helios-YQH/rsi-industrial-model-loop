"""Build an ensemble candidate directory from existing checkpoints.

    python -m tools.make_ensemble --out results/ens/A-log-robust-robust \
        --model results/opt/r6/log-robust-noise05 --model results/opt/r2/robust-3e3-noise-200

The first model's files become the candidate (checkpoint.npz + training.json +
history.jsonl); extra checkpoints are copied beside it and listed in ensemble.json,
which app.contest_submission.predict averages at prediction time. The report's
validation_after is recomputed through the same prediction path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.baseline_runtime import read_json, sha256  # noqa: E402
from app.trainer import predict_scores  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True,
                        help="candidate directory (repeat; first is the primary)")
    parser.add_argument("--dataset", required=True, choices=("A", "B", "C"))
    args = parser.parse_args()
    models = [Path(item).resolve() for item in args.model]
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    primary = models[0]
    for name in ("checkpoint.npz", "training.json", "history.jsonl"):
        shutil.copy2(primary / name, out / name)
    entries = []
    for index, model in enumerate(models[1:], start=2):
        target = f"checkpoint_{index}.npz"
        shutil.copy2(model / "checkpoint.npz", out / target)
        entries.append({"path": target, "source": str(model)})
    (out / "ensemble.json").write_text(json.dumps({"models": entries}, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")

    task = {"A": "classification", "B": "regression", "C": "regression"}[args.dataset]
    rows = [json.loads(line) for line in
            (ROOT / "inputs" / args.dataset / "public/validation.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    scores = predict_scores(out, args.dataset, task, rows)
    report = read_json(out / "training.json")
    report["validation_after"] = scores
    report["checkpoint_sha256"] = sha256(out / "checkpoint.npz")
    report["configuration"]["ensemble"] = [str(item["path"]) for item in entries]
    (out / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps({"out": str(out), "validation_after": scores, "models": len(models)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

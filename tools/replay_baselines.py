"""Re-score the shipped checkpoints and run one continuation epoch for A/B/C."""
import argparse
import json
import math
from pathlib import Path

from app.baseline_runtime import INPUTS, read_json, run_baseline, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for dataset in ("A", "B", "C"):
        source = INPUTS / dataset
        checkpoint = source / "checkpoint.npz"
        if sha256(checkpoint) != read_json(source / "baseline-info.json")["checkpoint_sha256"]:
            raise ValueError(f"Unexpected baseline digest for {dataset}")
        report = run_baseline(
            dataset, source / "public/train.jsonl", source / "public/validation.jsonl",
            checkpoint, args.output / dataset, "baseline-replay",
        )
        original = read_json(source / "training.json")
        for split in ("train", "validation"):
            if report[f"{split}_sha256"] != original[f"{split}_sha256"]:
                raise ValueError(f"{dataset} {split} data differs from the original report")
        recorded = original["validation_after"]
        replayed = report["validation_before"]
        if recorded.keys() != replayed.keys() or any(
            not math.isclose(replayed[key], recorded[key], rel_tol=1e-9, abs_tol=1e-10)
            for key in recorded
        ):
            raise ValueError(f"{dataset} validation replay mismatch: {replayed} vs {recorded}")
        summary[dataset] = {
            "recorded_validation": recorded, "replayed_validation": replayed,
            "after_one_epoch": report["validation_after"], "seed": report["seed"],
            "steps": [report["initial_steps"], report["final_steps"]],
            "epochs": [report["initial_epochs"], report["final_epochs"]],
            "training_seconds": report["training_seconds"],
            "parent_checkpoint_sha256": report["parent_checkpoint_sha256"],
            "checkpoint_sha256": report["checkpoint_sha256"],
        }
        print(f"{dataset}: {replayed} -> {report['validation_after']}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

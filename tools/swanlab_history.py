"""Locate training history in complete and archived local Harness runs."""

import json


METRIC = {"A": "macro_f1", "B": "rmse", "C": "rmse"}


def candidate_history(round_dir, recipe, upload=None):
    work = round_dir / "work" / "experiments" / recipe / "candidate" / "history.jsonl"
    if work.is_file():
        return work
    if upload is not None:
        archived = round_dir / f"uploaded-u{upload}" / "history.jsonl"
        if archived.is_file():
            return archived
    return None


def read_history(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

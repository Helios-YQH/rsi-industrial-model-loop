"""Invoke the unchanged, dataset-specific CPU trainers in isolated processes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def training_command(dataset, train, validation, checkpoint, output, stage, learning_rate=None):
    command = [
        sys.executable, "-X", "utf8", "-m", "baselines.train",
        "--profile", dataset, "--train", str(Path(train).resolve()),
        "--validation", str(Path(validation).resolve()),
        "--resume", str(Path(checkpoint).resolve()), "--epochs", "1",
        "--output", str(Path(output).resolve()), "--stage-id", stage,
    ]
    if learning_rate is not None:
        command.extend(["--learning-rate", str(learning_rate)])
    return command


def training_env():
    return dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", BASELINE_CPU_THREADS="1")


def verify_training(dataset, checkpoint, output):
    report = read_json(Path(output) / "training.json")
    if (
        report["parent_checkpoint_sha256"] != sha256(Path(checkpoint))
        or report["checkpoint_sha256"] != sha256(Path(output) / "checkpoint.npz")
        or report["final_epochs"] != report["initial_epochs"] + 1
        or report["final_steps"] <= report["initial_steps"]
    ):
        raise RuntimeError(f"Baseline {dataset} did not preserve the expected checkpoint lineage")
    return report


def run_baseline(dataset, train, validation, checkpoint, output, stage):
    result = subprocess.run(
        training_command(dataset, train, validation, checkpoint, output, stage),
        cwd=INPUTS / dataset, env=training_env(), stdin=subprocess.DEVNULL,
        capture_output=True, encoding="utf-8", timeout=120, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Baseline {dataset} failed:\n{result.stderr}")
    return verify_training(dataset, checkpoint, output)

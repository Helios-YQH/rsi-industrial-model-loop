"""Run the agent-authored training jobs as cancellable subprocesses."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from threading import RLock
from time import monotonic

from .baseline_runtime import ROOT, training_env


FILES = frozenset({"checkpoint.npz", "training.json", "history.jsonl"})


@dataclass
class Experiment:
    directory: Path
    process: subprocess.Popen
    started: float
    logs: tuple
    progress: tuple = ()
    last_progress: float = 0.0
    cancelled: bool = False


class JobPool:
    """Executes the validated job list the agent wrote for this round."""

    def __init__(self, dataset, train, validation, checkpoint, work, stage):
        self.work = work
        self.dataset = dataset
        self.train = train
        self.validation = validation
        self.checkpoint = checkpoint
        self.stage = stage
        self.jobs = {}
        self.lock = RLock()

    def command(self, job, output):
        return [
            sys.executable, "-X", "utf8", "-m", "app.trainer",
            "--dataset", self.dataset,
            "--train", str(Path(self.train).resolve()),
            "--validation", str(Path(self.validation).resolve()),
            "--parent", str(Path(self.checkpoint).resolve()),
            "--output", str(Path(output).resolve()),
            "--job-json", json.dumps(job, ensure_ascii=False, allow_nan=False),
            "--stage", f"{self.stage}-{job['name']}",
        ]

    def start(self, job):
        name = job["name"]
        safe = Path(str(name)).name
        if safe in ("", ".", "..") or safe != str(name):
            raise ValueError(f"Invalid job name: {name!r}")
        with self.lock:
            if name in self.jobs:
                raise ValueError(f"Job already started: {name}")
            folder = self.work / safe
            folder.mkdir(parents=True)
            output = folder / "candidate"
            stdout_path, stderr_path = folder / "stdout.log", folder / "stderr.log"
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                process = subprocess.Popen(self.command(job, output), cwd=ROOT, env=training_env(),
                                           stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
            now = monotonic()
            self.jobs[name] = Experiment(output, process, now, (stdout_path, stderr_path), last_progress=now)
            return self.poll(name)

    def poll(self, name):
        with self.lock:
            job = self.jobs[name]
            status = job.process.poll()
            state = "running" if status is None else "cancelled" if job.cancelled else "completed" if status == 0 else "failed"
            return {"id": name, "state": state, "returncode": status,
                    "elapsed_seconds": monotonic() - job.started}

    def stop(self, name):
        with self.lock:
            job = self.jobs[name]
            if job.process.poll() is None:
                job.cancelled = True
                job.process.terminate()
                try:
                    job.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    job.process.kill()
                    job.process.wait(timeout=3)
            return self.poll(name)

    def stop_all(self):
        with self.lock:
            return [self.stop(name) for name in self.jobs]

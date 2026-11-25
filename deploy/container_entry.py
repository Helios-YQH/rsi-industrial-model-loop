"""Relay the local host protocol to the image with contest-style filesystem mounts."""

import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread


def bind(command, source, target, *, writable=False):
    mount = f"type=bind,source={source},target={target}"
    command.extend(("--mount", mount if writable else f"{mount},readonly"))


def relay(writer, first):
    try:
        with writer:
            writer.write(json.dumps(first, ensure_ascii=False).encode("utf-8") + b"\n")
            writer.flush()
            for line in sys.stdin.buffer:
                writer.write(line)
                writer.flush()
    except BrokenPipeError:
        pass


def main():
    image, mode = sys.argv[1:]
    command = [
        "docker", "run", "--rm", "--init", "-i", "--platform", "linux/amd64", "--network", "none",
        "--read-only", "--cpus", "2", "--memory", "4g", "--memory-swap", "4g",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=1g",
    ]
    if mode == "predict":
        bind(command, os.environ["CONTEST_LOCAL_MODEL_DIR"], "/model")
        for name in ("CONTEST_DATASET_KEY", "CONTEST_TASK", "CONTEST_PREDICTION_CONTEXT"):
            command.extend(("--env", name))
        command.extend(("--env", "CONTEST_ARTIFACT_PATH=/model/checkpoint.npz"))
    if mode != "train":
        os.execvp(command[0], [*command, image, mode])

    first = json.loads(sys.stdin.buffer.readline())
    projection = first["task_contract"]["public_projection"]
    for field, target in (("train_path", "/data/train.jsonl"), ("validation_path", "/data/validation.jsonl")):
        bind(command, projection[field], target)
        projection[field] = target
    if first["state_path"]:
        bind(command, first["state_path"], "/state")
        first["state_path"] = "/state"
    parent = Path(os.environ["CONTEST_LOCAL_PARENT_DIR"]) / "checkpoint.npz"
    bind(command, parent, "/previous/checkpoint.npz")
    work = Path(os.environ["CONTEST_WORK"])
    # The runner owns this temporary bind mount, while the image runs as UID 65534.
    work.chmod(0o777)
    bind(command, work, "/workspace", writable=True)
    if "CONTEST_WATCHDOG_FAULT" in os.environ:
        command.extend(("--env", "CONTEST_WATCHDOG_FAULT"))
    with subprocess.Popen([*command, image, mode], stdin=subprocess.PIPE) as process:
        Thread(target=relay, args=(process.stdin, first), daemon=True).start()
        return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())

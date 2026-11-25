"""Offline host emulator for the workspace v2 protocol with multi-candidate rounds.

The participant process is `python -m app.harness train`; this host answers the
SDK frames, measures every submitted candidate with an independent prediction
process, and serves the Pi decision turn.
"""
import argparse
import base64
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from app.baseline_runtime import INPUTS, ROOT, read_json, sha256
from app.contest_submission import DATASETS, PREDICT_ARGV
from app.plan import default_jobs
from app.trace import Trace
from contest_harness.protocol import PROTOCOL
from tools.pytrio_model import PyTrioDecision, PyTrioError, message_text


COMMAND = [sys.executable, "-X", "utf8", "-m", "app.harness"]
ARTIFACT = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [], "predict_argv": PREDICT_ARGV}
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
           CONTEST_SUBMISSION="app.contest_submission", BASELINE_CPU_THREADS="1")
for _key in ("PYTRIO_API_KEY", "PYTRIO_MODEL", "CONTEST_PI", "CONTEST_MEMORY_TOKENIZER",
             "CONTEST_WATCHDOG_TOKENIZER", "CONTEST_WATCHDOG_FAULT"):
    ENV.pop(_key, None)
PROMPT = "从官方基线与公开训练、验证数据出发，在授权预算内自主提出假设。"
ROUNDS_PER_DATASET = 10
MAX_OUTPUT_TOKENS = 4096
#: Local-only shortcut: score a candidate with the batched matrix forward instead of
#: spawning the SDK predict loop per row.  The platform still uses the SDK path; this
#: flag makes local 10-round campaigns practical on the 23k-row C validation set.
FAST_MEASURE = False
STATE_FILES = ()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def measure(dataset, rows, directory, artifact_id):
    task = DATASETS[dataset]["task"]
    if FAST_MEASURE:
        from app.training import predict_scores as batched_scores
        return batched_scores(directory, dataset, task, rows)
    context = {"protocol": "contest.predict-context.v1", "dataset_key": dataset, "task": task,
               "artifact": ARTIFACT, "artifact_id": artifact_id}
    env = dict(ENV, CONTEST_LOCAL_MODEL_DIR=str(directory), CONTEST_DATASET_KEY=dataset,
               CONTEST_TASK=task, CONTEST_ARTIFACT_PATH=str(directory / "checkpoint.npz"),
               CONTEST_PREDICTION_CONTEXT=json.dumps(context))
    requests = "".join(json.dumps({"task": task, "inputs": row["inputs"]}) + "\n" for row in rows)
    result = subprocess.run([*COMMAND, "predict"], input=requests, encoding="utf-8", env=env, cwd=ROOT,
                            capture_output=True, timeout=300, check=False)
    require(result.returncode == 0, f"{artifact_id} failed prediction:\n{result.stderr}")
    predictions = [json.loads(line)["outputs"] for line in result.stdout.splitlines()]
    require(len(predictions) == len(rows), f"{artifact_id} prediction row count differs")
    expected = [row["answer"] for row in rows]
    if task == "classification":
        classes = set(read_json(INPUTS / dataset / f"baselines/configs/{dataset}.json")["classes"])
        require(all({item["label"] for item in output} == classes for output in predictions),
                f"{artifact_id} did not score all classes")
        labels = [max(output, key=lambda item: item["score"])["label"] for output in predictions]
        actual, predicted, correct = Counter(expected), Counter(labels), Counter()
        for label, target in zip(labels, expected):
            if label == target:
                correct[label] += 1
        observed = actual.keys() | predicted.keys()
        per_class = {label: 2 * correct[label] / (actual[label] + predicted[label]) for label in observed}
        return {"accuracy": correct.total() / len(rows), "macro_f1": math.fsum(per_class.values()) / len(observed)}
    errors = [output["value"] - target for output, target in zip(predictions, expected)]
    return {"mae": math.fsum(abs(error) for error in errors) / len(rows),
            "rmse": math.sqrt(math.fsum(error ** 2 for error in errors) / len(rows))}


@dataclass(frozen=True)
class Artifact:
    id: str
    directory: Path
    digest: str
    scores: dict
    recipe: str = ""


class LocalHost:
    def __init__(self, dataset, round_dir, round_index, rows, parent, history, *, provider=None,
                 strategy="explore"):
        self.dataset = dataset
        self.strategy = strategy
        self.output = round_dir
        self.round_index = round_index
        self.rows = rows
        self.parent = parent
        self.history = list(history)
        self.provider = provider
        self.contract = DATASETS[dataset]
        self.uploads = {}
        self.upload_finished = {}
        self.candidates = []
        self.call_ids = []
        self.completion = None
        self.record = None
        self.evidence = None
        self.frames = []
        self.received = 0

    # ---- protocol -------------------------------------------------------
    def start_frame(self):
        digest = self.parent.digest
        parent = {"artifact_id": self.parent.id, "artifact_sha256": digest, "artifact": ARTIFACT,
                  "files": [{"path": "checkpoint.npz", "sha256": digest,
                             "size_bytes": (self.parent.directory / "checkpoint.npz").stat().st_size}]}
        projection = {"train_path": str(INPUTS / self.dataset / "public/train.jsonl"),
                      "validation_path": str(INPUTS / self.dataset / "public/validation.jsonl"),
                      "row_fields": ["id", "inputs", "answer"], "source_metadata": False}
        return {
            "protocol": PROTOCOL, "run_id": f"local-{self.dataset}", "dataset_key": self.dataset,
            "round_index": self.round_index, "stage_id": f"local-round-{self.round_index:02d}",
            "prompt": PROMPT, "prompt_version": "industrial-workspace-flexible-v3",
            "rounds_per_dataset": ROUNDS_PER_DATASET, "parent_checkpoint_sha256": digest,
            "task_contract": {"dataset_key": self.dataset, "task": self.contract["task"],
                              "metric": self.contract["metric"], "metric_direction": self.contract["direction"],
                              "public_projection": projection},
            "model_name": self.provider.model_name if self.provider else "base:local-stub",
            "parent_artifact": parent, "artifacts": [parent],
            "state_sha256": "", "state_path": None, "max_output_tokens": MAX_OUTPUT_TOKENS,
            "resource_limits": {"artifact_upload_protocol": "chunked-v1",
                                "artifact_bytes": 512 * 1024 ** 2, "state_bytes": 512 * 1024 ** 2,
                                "candidate_upload_bytes_per_round": 1024 ** 3,
                                "state_upload_bytes_per_round": 512 * 1024 ** 2},
            "current_validation": self.parent.scores, "wall_seconds": 600,
        }

    def run(self):
        env = dict(ENV, CONTEST_LOCAL_PARENT_DIR=str(self.parent.directory),
                   CONTEST_WORK=str(self.output / "work"))
        env.update(CONTEST_TRACE_PATH=str(self.output.parent / "trace.jsonl"),
                   CONTEST_RUN_ID=f"{self.output.parent.parent.name}-{self.dataset}",
                   CONTEST_STRATEGY=self.strategy)
        (self.output / "work").mkdir()
        process = subprocess.Popen([*COMMAND, "train"], cwd=ROOT, env=env, text=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None)
        process.stdin.write(json.dumps(self.start_frame(), ensure_ascii=False) + "\n")
        process.stdin.flush()
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("participant closed stdout")
            frame = json.loads(line)
            kind = frame.get("type")
            if kind == "round_failed":
                error = frame.get("error")
                for _ in process.stdout:
                    pass
                process.wait(timeout=60)
                raise RuntimeError("participant failed: " + str(error))
            if kind == "round_complete":
                self.record = frame["record"]
                process.stdin.write(json.dumps({"type": "round_ack", "accepted": True}) + "\n")
                process.stdin.flush()
                process.stdin.close()
                process.wait(timeout=120)
                write_json(self.output / "protocol.json", self.frames)
                return self.record
            require(frame.get("id") == self.received, "rpc sequence mismatch")
            self.received += 1
            if kind == "history_request":
                reply = {"type": "history_response", "id": frame["id"], "records": self.history}
            elif kind == "upload_begin_request":
                upload_id = f"u{len(self.uploads)}"
                self.uploads[upload_id] = {item["path"]: bytearray() for item in frame["files"]}
                reply = {"type": "upload_begin_response", "id": frame["id"], "upload_id": upload_id}
            elif kind == "upload_chunk_request":
                data = self.uploads[frame["upload_id"]][frame["path"]]
                require(frame["offset"] == len(data), "upload offset mismatch")
                data.extend(base64.b64decode(frame["data_base64"], validate=True))
                reply = {"type": "upload_chunk_response", "id": frame["id"], "offset": len(data)}
            elif kind == "upload_finish_request":
                upload_id = frame["upload_id"]
                reply = {"type": "upload_finish_response", "id": frame["id"], "upload_id": upload_id}
                self.upload_finished[upload_id] = self.accept_upload(upload_id)
            elif kind == "candidate_request":
                reply = {"type": "candidate_response", "id": frame["id"], **self.accept_candidate(frame)}
            elif kind == "model_request":
                reply = {"type": "model_response", "id": frame["id"], **self.reply_model(frame)}
            else:
                raise RuntimeError("unexpected frame " + str(kind))
            process.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
            process.stdin.flush()

    def accept_upload(self, upload_id):
        target = self.output / f"uploaded-{upload_id}"
        target.mkdir()
        for path, data in self.uploads[upload_id].items():
            (target / path).write_bytes(bytes(data))
        return target

    def accept_candidate(self, frame):
        require(frame.get("upload_id") in self.upload_finished, "candidate upload missing")
        require(frame["artifact"] == ARTIFACT and frame["parent_artifact_id"] == self.parent.id
                and frame["parent_checkpoint_sha256"] == self.parent.digest,
                "candidate lineage does not match the parent")
        mount = self.upload_finished[frame["upload_id"]]
        report = read_json(mount / "training.json")
        require(report["parent_checkpoint_sha256"] == frame["parent_checkpoint_sha256"]
                and report["checkpoint_sha256"] == sha256(mount / "checkpoint.npz")
                and report["final_steps"] > report["initial_steps"]
                and report["final_epochs"] > report["initial_epochs"], "invalid continuation evidence")
        job = ((report.get("configuration") or {}).get("job") or {})
        recipe = str(job.get("name", "candidate"))
        artifact_id = f"{self.dataset}-r{self.round_index:02d}-c{len(self.candidates) + 1}-{recipe}"
        scores = measure(self.dataset, self.rows, mount, artifact_id)
        require(scores.keys() == report["validation_after"].keys(), "candidate metric shape differs")
        for key, value in scores.items():
            require(math.isclose(value, report["validation_after"][key], rel_tol=1e-9, abs_tol=1e-10),
                    f"candidate replay differs for {key}: {value} vs {report['validation_after'][key]}")
        self.candidates.append(Artifact(artifact_id, mount, report["checkpoint_sha256"], scores, recipe))
        return {"artifact_id": artifact_id, "summary": {"metrics": scores}}

    # ---- model turns ----------------------------------------------------
    def build_evidence(self):
        metric = self.contract["metric"]
        return {"metric": metric, "direction": self.contract["direction"],
                "parent": {"id": self.parent.id, "value": self.parent.scores[metric]},
                "candidates": [{"id": item.id, "recipe": item.recipe, "measured": item.scores[metric]}
                               for item in self.candidates],
                "experience": self.experience()}

    def experience(self):
        rows = []
        for record in self.history:
            configuration = record.get("configuration") or {}
            if configuration.get("results"):
                rows.append({"round": record.get("round_index") or record.get("id"),
                             "results": configuration["results"],
                             "selected": configuration.get("selected")})
        return rows

    def best_id(self):
        metric = self.contract["metric"]
        direction = self.contract["direction"]
        if not self.candidates:
            return self.parent.id
        best = max(self.candidates, key=lambda item: item.scores[metric] if direction == "higher"
                   else -item.scores[metric])
        better = best.scores[metric] > self.parent.scores[metric] if direction == "higher" \
            else best.scores[metric] < self.parent.scores[metric]
        return best.id if better else self.parent.id

    def reply_model(self, frame):
        payload = json.loads(message_text(frame["messages"][-1]["content"]))
        if self.provider:
            try:
                response = self.provider.complete(frame["messages"], max_tokens=frame["max_tokens"], temperature=0)
                call_id = response["id"]
            except Exception as error:  # provider failure must not kill the round
                print(f"provider error in planner/decision turn: {type(error).__name__}: {error}", flush=True)
                call_id = f"provider-error-{len(self.call_ids) + 1}"
                response = {"choices": [{"message": {"role": "assistant", "content": ""},
                                          "finish_reason": "error"}]}
        else:
            if "parent" not in payload:  # planner request
                content = json.dumps({"jobs": default_jobs(self.dataset)}, ensure_ascii=False)
            else:
                content = json.dumps({"artifact_id": self.best_id(),
                                      "next_plan": {"jobs": default_jobs(self.dataset)},
                                      "reason": "Local stub controller compared the measured metric."})
            call_id = f"stub-{self.dataset}-r{self.round_index:02d}-{len(self.call_ids) + 1:02d}"
            response = {"choices": [{"message": {"role": "assistant", "content": content}}]}
        self.call_ids.append(call_id)
        self.completion = response
        self.frames.append({"request": frame, "response": {"type": "model_response", "call_id": call_id,
                                                              "response": response}})
        return {"call_id": call_id, "response": response}

def selected_artifact(host, record):
    selected = record["selected_artifact_id"]
    if selected == host.parent.id:
        return host.parent
    for item in host.candidates:
        if item.id == selected:
            return item
    raise RuntimeError(f"selected artifact {selected} was not submitted this round")


def run_dataset(dataset, output, *, provider=None, rounds=2, strategy="explore"):
    source = INPUTS / dataset
    trace = Trace(output / "trace.jsonl", run_id=f"{output.parent.name}-{dataset}")
    trace.event("run.start", **{"contest.dataset": dataset, "contest.rounds": rounds,
                                "contest.model": provider.model_name if provider else "base:local-stub",
                                "contest.max_output_tokens": MAX_OUTPUT_TOKENS,
                                "contest.strategy": strategy,
                                "contest.fast_measure": FAST_MEASURE,
                                "contest.output": str(output)})
    rows = [json.loads(line) for line in
            (source / "public/validation.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    baseline_digest = read_json(source / "baseline-info.json")["checkpoint_sha256"]
    require(sha256(source / "checkpoint.npz") == baseline_digest, "official checkpoint digest mismatch")
    baseline = Artifact(f"local-{dataset}-baseline", source, baseline_digest, measure(dataset, rows, source, f"local-{dataset}-baseline"))
    parent, history = baseline, [{"id": baseline.id, "source": "package training.json",
                                  "metrics": baseline.scores, "checkpoint_sha256": baseline.digest}]
    results = []
    for round_index in range(1, rounds + 1):
        round_dir = output / f"round-{round_index:02d}"
        round_dir.mkdir(parents=True)
        host = LocalHost(dataset, round_dir, round_index, rows, parent, history, provider=provider,
                         strategy=strategy)
        record = host.run()
        write_json(round_dir / "record.json", record)
        results.append({"round_index": round_index, "parent_id": parent.id, "parent": parent.scores,
                        "record": record, "candidates": [{"id": item.id, "recipe": item.recipe,
                                                          "scores": item.scores} for item in host.candidates]})
        parent = selected_artifact(host, record)
        history.append({"id": f"{dataset}-r{round_index:02d}-round", "source": "local harness",
                        "metrics": parent.scores, "checkpoint_sha256": parent.digest,
                        "configuration": record.get("configuration") or {}})
        trace.event("host.round",
                    **{"contest.dataset": dataset, "contest.round": round_index,
                       "contest.parent": parent.scores,
                       "contest.selected": record["selected_artifact_id"],
                       "contest.candidates": [item.recipe for item in host.candidates]})
        print(f"{dataset} round {round_index}: parent={parent.scores} selected={record['selected_artifact_id']} "
              f"candidates={[item['recipe'] for item in results[-1]['candidates']]}", flush=True)
    summary = {"dataset": dataset, "rounds": results, "final": parent.scores}
    trace.event("run.summary",
                **{"contest.dataset": dataset, "contest.final": parent.scores,
                   "contest.rounds": len(results),
                   "contest.selected": results[-1]["record"]["selected_artifact_id"] if results else None})
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--rounds", type=int, default=2, help="rounds per dataset (1-10)")
    parser.add_argument("--pytrio", action="store_true", help="Use real PyTRiO for the decision turns")
    parser.add_argument("--prompt-key", action="store_true", help="Read the PyTRiO API key without echoing it")
    parser.add_argument("--strategy", choices=("explore", "baseline-chain", "experience-seeded"),
                        default=os.environ.get("CONTEST_STRATEGY", "explore"),
                        help="explore: agent plans every round; baseline-chain: fixed suggested chain then "
                             "coast; experience-seeded: few-shot suggestions -> exploration -> recovery -> hold")
    parser.add_argument("--fast-measure", action="store_true",
                        help="local only: score candidates with the batched matrix forward")
    args = parser.parse_args()
    if not 1 <= args.rounds <= ROUNDS_PER_DATASET:
        parser.error("--rounds must be within 1..10")
    global FAST_MEASURE
    FAST_MEASURE = args.fast_measure
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    provider = None
    if args.pytrio and args.strategy != "baseline-chain":
        from getpass import getpass
        key = getpass("PyTRiO API Key (input hidden): ") if args.prompt_key else os.environ.get("PYTRIO_API_KEY", "")
        if not key:
            parser.error("Set PYTRIO_API_KEY or use --prompt-key")
        provider = PyTrioDecision(key.strip(), request_limit=300)
    for dataset in args.datasets:
        run_dataset(dataset, output / dataset, provider=provider, rounds=args.rounds, strategy=args.strategy)


if __name__ == "__main__":
    main()

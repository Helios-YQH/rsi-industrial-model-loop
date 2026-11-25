"""Exercise the built image offline: describe plus multi-candidate rounds for A/B/C.

Every round starts several multi-epoch recipes, submits each candidate, and one
agent decision keeps the artifact to continue from. This smoke test checks the
protocol, the recipe pipeline and the decision path without PyTRiO or SwanLab.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tools import run_local_harness as harness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    harness.COMMAND = [sys.executable, "-B", "-m", "deploy.container_entry", args.image]
    description = json.loads(subprocess.check_output([*harness.COMMAND, "describe"], env=harness.ENV))
    harness.require(
        description["protocol"] == harness.PROTOCOL and description["sdk_version"] == "1.0.4"
        and description["model_access"] == "host_gateway_rpc"
        and set(description["tasks"]) == {"classification", "regression"},
        f"Unexpected image description: {description}",
    )

    summary = {"image": args.image, "describe": description, "datasets": {}}
    for dataset in ("A", "B", "C"):
        print(f"Checking {dataset}: ten rounds", flush=True)
        result = harness.run_dataset(dataset, output / dataset, rounds=10)
        rounds = result["rounds"]
        harness.require(len(rounds) == 10, f"{dataset} did not complete ten rounds")
        measured = 0
        for entry in rounds:
            record = entry["record"]
            allowed = [entry["parent_id"], *[item["id"] for item in entry["candidates"]]]
            harness.require(record["selected_artifact_id"] in allowed, f"{dataset} selected an unknown artifact")
            harness.require(len(entry["candidates"]) >= 1, f"{dataset} round without a measured candidate")
            if record["selected_artifact_id"] != entry["parent_id"]:
                measured += 1
        if dataset == "A":
            harness.require(measured >= 1, "A must keep a candidate at least once")
        recipes = [item["recipe"] for entry in rounds for item in entry["candidates"]]
        harness.require(len(set(recipes)) >= 3, f"{dataset} did not sweep several recipes")
        summary["datasets"][dataset] = result
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()

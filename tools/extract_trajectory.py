"""Extract one Qwen27B 3x10-round run into a readable trajectory markdown.

    python -m tools.extract_trajectory --run results/final-qwen27b/run-03 \
        --output results/final-qwen27b/trajectory-27b-run-03.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
METRIC = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
NAMES = {"A": "气体六类分类（Macro-F1 ↑）", "B": "轴承 RUL（RMSE 分钟 ↓）", "C": "C-MAPSS RUL（RMSE 循环 ↓）"}
KEYS = ("prep", "lr", "epochs", "batch_size", "noise_sigma", "scale_jitter", "weight_decay",
        "ema", "loss", "huber_delta", "psi_scale", "class_weight", "init", "seed", "min_epochs", "patience")
ARTIFACT = re.compile(r"^[A-C]-r\d{2}-c\d+-(?P<name>.+)$")


def artifact_name(artifact_id):
    """Strip the host-generated ``A-r03-c2-`` prefix without splitting on ``-c``."""
    match = ARTIFACT.match(artifact_id or "")
    if match:
        return match.group("name")
    return (artifact_id or "").split("-c")[-1]


def plan_names(plan):
    """Names of a next plan stored either as a list (record) or {"jobs": [...]} (reply)."""
    if isinstance(plan, dict):
        plan = plan.get("jobs") or []
    return [job.get("name") for job in plan if isinstance(job, dict)]


def job_summary(job):
    parts = []
    for key in KEYS:
        if job.get(key) not in (None, 0, 0.0, False, {}, []):
            parts.append(f"{key}={job[key]}")
    return ", ".join(parts)


def training_info(round_dir, job_name):
    path = round_dir / "work" / "experiments" / job_name / "candidate" / "training.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run = (ROOT / args.run).resolve() if not args.run.is_absolute() else args.run
    lines = [f"# Qwen3.8-27B 十轮轨迹：`{run.name}`", "",
             "每轮：27B 写训练 jobs → 宿主独立测量每个候选 → 27B 选择保留 artifact 并写下一轮 plan。", ""]
    for dataset in ("A", "B", "C"):
        summary = run / dataset / "summary.json"
        if not summary.is_file():
            continue
        data = json.loads(summary.read_text(encoding="utf-8"))
        metric = METRIC[dataset]
        final = data.get("final", {}).get(metric)
        lines += [f"## {dataset}：{NAMES[dataset]}", "",
                  f"- 最终公开验证：**{final:.4f}**" if isinstance(final, (int, float)) else "- 最终公开验证：—",
                  "", "| 轮 | 父模型 | 候选 job（关键参数） | 实测 | 选中 | 下一轮 plan |",
                  "|---|---|---|---|---|---|"]
        rounds = data.get("rounds", [])
        for entry in rounds:
            record = entry.get("record") or {}
            configuration = record.get("configuration") or {}
            parent = entry.get("parent")
            if isinstance(parent, dict):
                parent = parent.get(metric)
            parent_text = f"{parent:.4f}" if isinstance(parent, (int, float)) else "—"
            selected = record.get("selected_artifact_id") or ""
            jobs = {job.get("name"): job for job in configuration.get("jobs") or []}
            results = configuration.get("results") or []
            next_plan = plan_names(configuration.get("next_plan"))
            candidates = []
            for item in results:
                name = item.get("name") or ""
                job = item.get("job") or jobs.get(name) or {}
                value = item.get("measured")
                mark = " ✅" if selected.endswith(name) or selected == item.get("artifact_id") else ""
                candidates.append(f"`{name}`（{job_summary(job)}）→ {value:.4f}{mark}"
                                  if isinstance(value, (int, float)) else f"`{name}`")
            lines.append(f"| {entry.get('round_index')} | {parent_text} | " + "<br>".join(candidates) +
                         f" | {len(results)} 个 | `{artifact_name(selected)}` | " + (", ".join(next_plan) or "—") + " |")
        lines += ["", "### 该数据集逐轮收敛（选中候选的 epoch 曲线摘要）", "",
                  "| 轮 | 选中 job | trained epochs | kept epoch（相对父模型） | 最终 val | 报告里的曲线端点 |",
                  "|---|---|---|---|---|---|"]
        for entry in rounds:
            round_dir = run / dataset / f"round-{entry.get('round_index'):02d}"
            record = entry.get("record") or {}
            selected = record.get("selected_artifact_id") or ""
            results = (record.get("configuration") or {}).get("results") or []
            matched = next((item for item in results if item.get("artifact_id") == selected), None)
            if not matched:
                continue
            name = matched.get("name") or ""
            report = training_info(round_dir, name)
            history = round_dir / "work" / "experiments" / name / "candidate" / "history.jsonl"
            first = last = None
            if history.is_file():
                rows = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines() if line.strip()]
                if rows:
                    first = rows[0]["validation"].get(metric)
                    last = rows[-1]["validation"].get(metric)
            lines.append(f"| {entry.get('round_index')} | `{name}` | {report.get('trained_epochs')} | "
                         f"{report.get('final_epochs', 0) - report.get('initial_epochs', 0)} | "
                         f"{matched.get('measured'):.4f} | "
                         f"{first:.4f} → {last:.4f} |" if isinstance(matched.get('measured'), (int, float))
                         else f"| {entry.get('round_index')} | `{name}` | — | — | — | — |")
        lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

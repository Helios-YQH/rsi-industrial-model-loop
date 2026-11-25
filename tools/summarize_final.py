"""Summarise final ABC Qwen27B runs into a README + summary.json.

    python -m tools.summarize_final                      # results/final-qwen27b
    python -m tools.summarize_final --root results/final-qwen27b-v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "final-qwen27b"
DATASETS = {"A": ("macro_f1", 0.714030), "B": ("rmse", 681.1598), "C": ("rmse", 52.8686)}
NAMES = {"A": "气体六类 Macro-F1", "B": "轴承 RUL RMSE(分钟)", "C": "C-MAPSS RUL RMSE(循环)"}


def load(run):
    out = {}
    for dataset, (metric, baseline) in DATASETS.items():
        path = run / dataset / "summary.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        value = data.get("final", {}).get(metric)
        rounds = data.get("rounds") or []
        last = rounds[-1].get("record", {}) if rounds else {}
        selected = last.get("selected_artifact_id")
        jobs_by_id = {}
        for entry in rounds:
            for item in (entry.get("record", {}).get("configuration", {}).get("results") or []):
                jobs_by_id[item.get("artifact_id")] = item.get("job")
        configuration = last.get("configuration", {})
        jobs = {job.get("name"): job for job in configuration.get("jobs") or []}
        results = configuration.get("results") or []
        matched = next((item for item in results if item.get("artifact_id") == selected), None)
        gate = {}
        gate_path = run / dataset / "proxy_gate.json"
        if gate_path.is_file():
            try:
                gate = json.loads(gate_path.read_text(encoding="utf-8"))
            except ValueError:
                gate = {}
        out[dataset] = {"value": value, "baseline": baseline, "metric": metric,
                        "selected": selected,
                        "job": (matched or {}).get("job") or jobs.get(selected) or jobs_by_id.get(selected),
                        "rounds": len(rounds),
                        "proxy": (gate.get("best") or {}).get("score"),
                        "proxy_recommendation": (gate.get("best") or {}).get("final_recommendation"),
                        "floor_score": (gate.get("floor") or {}).get("score")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=FINAL,
                        help="directory holding run-* subdirectories (default: results/final-qwen27b)")
    args = parser.parse_args()
    final = args.root if args.root.is_absolute() else ROOT / args.root
    runs = sorted(final.glob("run-*"))
    runs = [run for run in runs if (run / "A" / "summary.json").is_file()]
    data = {run.name: load(run) for run in runs}
    lines = [f"# 最终 ABC Qwen3.8-27B 测试（{len(runs)} 次）", "",
             "协议：本地完整 10 轮宿主，27B 每轮写训练 jobs、宿主独立计分每个候选、27B 选择保留 artifact 并写下一轮 plan。",
             f"A/B/C 各 10 轮，连续跑 {len(runs)} 次。", ""]
    lines += ["## 结果", "",
              "| run | A Macro-F1 | B RMSE | C RMSE |",
              "|---|---|---|---|"]
    for name, datasets in data.items():
        row = [name]
        for dataset in ("A", "B", "C"):
            item = datasets.get(dataset) or {}
            value = item.get("value")
            row.append(f"{value:.4f}" if isinstance(value, (int, float)) else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "| 数据集 | 基线 | 均值 | 变化 | 选中 artifact |", "|---|---|---|---|---|"]
    for dataset, (metric, baseline) in DATASETS.items():
        values = [item[dataset]["value"] for item in data.values() if dataset in item and item[dataset]["value"] is not None]
        if values:
            mean = sum(values) / len(values)
            lines.append(f"| {dataset} | {baseline} | {mean:.4f} | {(mean - baseline) / baseline * 100:+.2f}% | "
                         f"{data[runs[0].name][dataset].get('selected')} |")
    lines += ["", "## 选中训练配置（第一次 run）", ""]
    for dataset in ("A", "B", "C"):
        item = data[runs[0].name].get(dataset) or {}
        lines.append(f"- **{dataset}** ({NAMES[dataset]}): `{json.dumps(item.get('job'), ensure_ascii=False)}`")
    lines += ["", "## 离线代理门控（有 proxy_gate.json 时）", ""]
    gate_rows = []
    for name, datasets in data.items():
        for dataset, item in datasets.items():
            if item.get("proxy") is None:
                continue
            gate_rows.append(f"| {name} | {dataset} | {item.get('value')} | "
                             f"{item.get('proxy'):.4f} | {item.get('floor_score')} | "
                             f"{item.get('proxy_recommendation')} |")
    if gate_rows:
        lines += ["| run | 数据集 | 公开验证 | 离线代理 | 先验 floor | 建议 |", "|---|---|---|---|---|---|"]
        lines += gate_rows
    else:
        lines.append("_尚未运行 tools.proxy_gate.py_")
    lines += ["", "## 说明", "",
              f"- 27B 调用经 PyTRiO（Qwen/Qwen3.8-27B，temperature 0）；{len(runs)} 次运行的训练计划不同，结果差异来自 agent 的决策差异。",
              "- 每轮候选都由宿主重新测量（不是训练脚本自报）；agent 的 next_plan 直接进入下一轮。",
              "- 缺失的数据集表示本次未跑完（例如 C 单轮约 7 分钟，本机 CPU 时间不足时暂缓，可后续长跑）。",
              "- 集成进代码的先验：A 的 log_robust/psi_scale、B 的 robust+wd0.4+huber、C 的 per_regime。",
              "- 所有自主实验（A 533 / B 454 / C 318 条）与这 3 次测试的候选都记录在 SwanLab（Helios-YQH/Beijing_AI_contest）。",
              "- 复现：`python -m tools.run_abc_tests --runs 3 --output results/final-qwen27b`（需 PYTRIO_API_KEY）。"]
    (final / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (final / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for run in runs:
        target = final / "summaries"
        target.mkdir(exist_ok=True)
        for dataset, item in data[run.name].items():
            if item.get("value") is not None:
                (target / f"{run.name}-{dataset}.json").write_text(
                    json.dumps(item, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print((final / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

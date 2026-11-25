"""Render a self-contained HTML dashboard for one or more Harness runs.

The page shows, per dataset: final/baseline, stage scores, a 10-round timeline, and a
collapsible panel per round with the agent prompts, model replies, job configs,
host measurements, gate/alarm/recovery/rollback and cost.  No external JS/CSS/CDN.

    python -m tools.render_dashboard --run _tmp/online-a4 --run _tmp/real4-c10v2 \
        --output _archive/dashboard/index.html
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
PROMPT_KEYS = ("contest.prompt.system", "contest.prompt.user", "contest.response.text")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_run(run_dir):
    run_dir = Path(run_dir).resolve()
    datasets = {}
    for dataset in DATASETS:
        folder = run_dir / dataset
        trace = folder / "trace.jsonl"
        if not trace.is_file():
            continue
        summary = read_json(folder / "summary.json") if (folder / "summary.json").is_file() else {}
        spans = read_jsonl(trace)
        records = {}
        for round_dir in sorted(folder.glob("round-*")):
            record_path = round_dir / "record.json"
            if record_path.is_file():
                try:
                    records[int(round_dir.name.split("-")[1])] = read_json(record_path)
                except (ValueError, json.JSONDecodeError):
                    continue
        datasets[dataset] = {"summary": summary, "spans": spans, "records": records}
    return run_dir.name, datasets


def round_panels(spans, dataset):
    panels = {}
    for span in spans:
        attrs = span.get("attributes") or {}
        if attrs.get("contest.dataset") != dataset:
            continue
        index = attrs.get("contest.round")
        if index is None:
            continue
        panel = panels.setdefault(index, {"plan": [], "plan_calls": [], "decision_calls": [],
                                          "measured": [], "monitor": [], "alarm": None,
                                          "recovery": None, "rollback": None, "deploy": None,
                                          "cost": None, "phase": None, "selected": None,
                                          "gate": None, "parent": None, "summary": None,
                                          "action": None})
        name = span["name"]
        if name == "round.plan":
            panel["phase"] = attrs.get("contest.phase")
            panel["plan"] = attrs.get("contest.plan.jobs") or []
        elif name == "agent.plan":
            panel["plan_calls"].append({"kind": "plan", "prompt": attrs.get("contest.prompt.user"),
                                        "system": attrs.get("contest.prompt.system"),
                                        "response": attrs.get("contest.response.text"),
                                        "usage": {"input": attrs.get("gen_ai.usage.input_tokens"),
                                                  "output": attrs.get("gen_ai.usage.output_tokens")}})
        elif name == "agent.decision":
            panel["decision_calls"].append({"kind": "decision", "prompt": attrs.get("contest.prompt.user"),
                                            "system": attrs.get("contest.prompt.system"),
                                            "response": attrs.get("contest.response.text"),
                                            "usage": {"input": attrs.get("gen_ai.usage.input_tokens"),
                                                      "output": attrs.get("gen_ai.usage.output_tokens")}})
        elif name == "host.measure":
            panel["measured"].append({"name": attrs.get("contest.measure.name"),
                                      "artifact_id": attrs.get("contest.measure.artifact_id"),
                                      "measured": attrs.get("contest.measure.measured"),
                                      "local": attrs.get("contest.measure.local")})
        elif name == "monitor.stage":
            panel["monitor"].append({"stage": attrs.get("contest.stage.id"),
                                     "score": attrs.get("contest.stage.score"),
                                     "n": attrs.get("contest.stage.n")})
        elif name == "drift.alarm":
            panel["alarm"] = {"signal": attrs.get("contest.drift.signal"),
                              "value": attrs.get("contest.drift.value"),
                              "threshold": attrs.get("contest.drift.threshold"),
                              "alarm": attrs.get("contest.drift.alarm"),
                              "candidate": attrs.get("contest.drift.candidate")}
        elif name == "recovery.action":
            panel["recovery"] = {"action": attrs.get("contest.recovery.action"),
                                 "reason": attrs.get("contest.recovery.reason")}
        elif name == "rollback":
            panel["rollback"] = {"from": attrs.get("contest.rollback.from"),
                                 "to": attrs.get("contest.rollback.to"),
                                 "reason": attrs.get("contest.rollback.reason")}
        elif name == "deploy.check":
            panel["deploy"] = {"decision": attrs.get("contest.deploy.decision"),
                               "candidate": attrs.get("contest.deploy.candidate"),
                               "parent": attrs.get("contest.deploy.parent_value"),
                               "new": attrs.get("contest.deploy.new_value"),
                               "margin": attrs.get("contest.deploy.margin")}
        elif name == "cost.summary":
            panel["cost"] = {"tokens_input": attrs.get("contest.cost.tokens_input"),
                             "tokens_output": attrs.get("contest.cost.tokens_output"),
                             "train_rows": attrs.get("contest.cost.train_rows"),
                             "seconds": attrs.get("contest.cost.wall_seconds")}
        elif name == "round.summary":
            panel["selected"] = attrs.get("contest.selected")
            panel["parent"] = attrs.get("contest.parent_before")
            panel["action"] = attrs.get("contest.decision.action")
            panel["gate"] = {"passed": attrs.get("contest.gate.passed"),
                             "reason": attrs.get("contest.gate.reason")}
            panel["summary"] = {"worst_stage": attrs.get("contest.monitor.worst_stage"),
                                "worst": attrs.get("contest.monitor.worst"),
                                "mean": attrs.get("contest.monitor.mean"),
                                "std": attrs.get("contest.monitor.std"),
                                "alarm": attrs.get("contest.drift.alarm")}
    return dict(sorted(panels.items()))


def job_configs(records, panel):
    """Map job names to configs from the round record (full job body lives there)."""
    configs = {}
    for record in records.values():
        for job in (record.get("configuration") or {}).get("jobs") or []:
            if isinstance(job, dict) and job.get("name"):
                configs[job["name"]] = job
        for item in (record.get("configuration") or {}).get("results") or []:
            if isinstance(item, dict) and item.get("job"):
                configs[item.get("name") or item["job"].get("name")] = item["job"]
    return configs


def fmt(value, digits=4):
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def selected_stats(panels, baseline, metric):
    higher = metric == "macro_f1"
    scores = []
    for index, panel in panels.items():
        selected = panel.get("selected")
        measured = next((item["measured"] for item in panel["measured"]
                         if item.get("artifact_id") == selected), None)
        if measured is None:
            measured = panel.get("parent")
        if measured is not None:
            scores.append({"round": index, "score": measured})
    if not scores:
        return {"valley": None, "worst_round": None, "flat_rounds": 0}
    best = scores[0]["score"]
    flat = longest = 0
    for point in scores[1:]:
        improved = point["score"] > best if higher else point["score"] < best
        if improved:
            best = point["score"]
            flat = 0
        else:
            flat += 1
            longest = max(longest, flat)
    worst = min(scores, key=lambda p: p["score"]) if higher else max(scores, key=lambda p: p["score"])
    base = (baseline or {}).get(metric) if isinstance(baseline, dict) else None
    valley = None if base is None else worst["score"] - base
    return {"valley": valley, "worst_round": worst["round"], "flat_rounds": longest}


def render_chart(panels, metric, baseline):
    """Inline SVG line chart: selected score per round + baseline + worst stage."""
    higher = metric == "macro_f1"
    points = []
    for index, panel in sorted(panels.items()):
        selected = panel.get("selected")
        measured = next((item["measured"] for item in panel["measured"]
                         if item.get("artifact_id") == selected), None)
        if measured is None:
            measured = panel.get("parent")
        if measured is None:
            continue
        worst = None
        if panel["monitor"]:
            values = [item["score"] for item in panel["monitor"] if item["score"] is not None]
            if values:
                worst = min(values) if higher else max(values)
        points.append({"round": index, "selected": measured, "worst": worst})
    if not points:
        return "<p class='muted'>no chart data</p>"
    base = (baseline or {}).get(metric) if isinstance(baseline, dict) else None
    values = [p["selected"] for p in points] + [p["worst"] for p in points if p["worst"] is not None]
    if base is not None:
        values.append(base)
    low, high = min(values), max(values)
    pad = (high - low) * 0.12 or max(abs(high) * 0.02, 0.01)
    low, high = low - pad, high + pad
    width, height = 760, 240
    left, right, top, bottom = 54, 18, 18, 36
    plot_w, plot_h = width - left - right, height - top - bottom
    rounds = [p["round"] for p in points]
    min_round, max_round = min(rounds), max(rounds)

    def x(round_index):
        span = max(max_round - min_round, 1)
        return left + (round_index - min_round) / span * plot_w

    def y(value):
        return top + (high - value) / (high - low) * plot_h

    grid = []
    for step in range(5):
        value = low + (high - low) * step / 4
        yy = y(value)
        grid.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e6edf5"/>')
        grid.append(f'<text x="{left-8}" y="{yy+4:.1f}" text-anchor="end" class="axis">{fmt(value)}</text>')
    for round_index in rounds:
        xx = x(round_index)
        grid.append(f'<text x="{xx:.1f}" y="{height-14}" text-anchor="middle" class="axis">r{round_index}</text>')
    selected_line = " ".join(f"{x(p['round']):.1f},{y(p['selected']):.1f}" for p in points)
    selected_area = f"{left},{top+plot_h} {selected_line} {x(points[-1]['round']):.1f},{top+plot_h}"
    markers = "".join(
        f'<circle cx="{x(p["round"]):.1f}" cy="{y(p["selected"]):.1f}" r="3.5" fill="#1f77b4">'
        f'<title>round {p["round"]}: {fmt(p["selected"])}</title></circle>' for p in points)
    worst_line = ""
    if any(p["worst"] is not None for p in points):
        coords = " ".join(f"{x(p['round']):.1f},{y(p['worst']):.1f}"
                          for p in points if p["worst"] is not None)
        worst_line = (f'<polyline points="{coords}" fill="none" stroke="#d95f02" '
                      f'stroke-width="1.5" stroke-dasharray="4 4"/>')
    baseline_line = ""
    if base is not None:
        yy = y(base)
        baseline_line = (f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" '
                         f'stroke="#7a8794" stroke-width="1.5" stroke-dasharray="6 4"/>'
                         f'<text x="{width-right-2}" y="{yy-5:.1f}" text-anchor="end" class="axis">baseline</text>')
    legend = (f'<text x="{left}" y="{top+10}" class="legend">selected</text>'
              f'<text x="{left+90}" y="{top+10}" class="legend" fill="#d95f02">worst stage</text>'
              f'<text x="{left+200}" y="{top+10}" class="legend" fill="#7a8794">baseline</text>')
    return (f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">'
            f'{"".join(grid)}{baseline_line}'
            f'<polygon points="{selected_area}" fill="#1f77b4" opacity="0.08"/>'
            f'<polyline points="{selected_line}" fill="none" stroke="#1f77b4" stroke-width="2"/>'
            f'{worst_line}{markers}{legend}</svg>')


def render_run(run_name, datasets):
    sections = [f'<section class="run"><h2>{html.escape(run_name)}</h2>']
    for dataset, data in datasets.items():
        metric = DATASETS[dataset]
        summary = data["summary"]
        final = summary.get("final") or {}
        baseline = (summary.get("rounds") or [{}])[0].get("parent") if summary.get("rounds") else {}
        panels = round_panels(data["spans"], dataset)
        nv = selected_stats(panels, baseline, metric)
        tabs = []
        for index, panel in panels.items():
            phase = panel.get("phase") or ""
            selected = panel.get("selected") or ""
            alarm = " ⚠" if (panel.get("alarm") or {}).get("alarm") else ""
            measured = ", ".join(f"{item['name']}={fmt(item['measured'])}" for item in panel["measured"])
            tabs.append(f"""
<details class="round">
  <summary><b>Round {index}</b> · {html.escape(phase)}{alarm} · action <code>{html.escape(str(panel.get('action') or 'explore'))}</code> · selected <code>{html.escape(str(selected))}</code>
  <span class="muted">({len(panel['measured'])} candidates)</span></summary>
  <div class="metrics"><span>measured: {html.escape(measured)}</span>
  <span>worst: {html.escape(str((panel.get('summary') or {}).get('worst')))}</span>
  <span>alarm: {html.escape(str((panel.get('alarm') or {}).get('alarm')))}</span>
  <span>recovery: {html.escape(str((panel.get('recovery') or {}).get('action')))}</span>
  <span>deploy: {html.escape(str((panel.get('deploy') or {}).get('decision')))}</span></div>
  <div class="cols">
    <div>
      <h4>Plan jobs</h4><pre>{html.escape(json.dumps(panel['plan'], ensure_ascii=False, indent=2))}</pre>
      <h4>Gate / measurement</h4><pre>{html.escape(json.dumps({'gate': panel['gate'], 'deploy': panel['deploy'], 'recovery': panel['recovery'], 'rollback': panel['rollback'], 'cost': panel['cost']}, ensure_ascii=False, indent=2))}</pre>
    </div>
    <div>
      <h4>Agent calls</h4>
      {''.join(render_call(call) for call in panel['plan_calls'])}
      {''.join(render_call(call) for call in panel['decision_calls'])}
    </div>
  </div>
</details>""")
        sections.append(f"""
<section class="dataset">
<h3>{dataset} · {metric}</h3>
<p>baseline <code>{html.escape(json.dumps(baseline, ensure_ascii=False))}</code> → final
<code>{html.escape(json.dumps(final, ensure_ascii=False))}</code></p>
<p class="muted">no-valley: valley={html.escape(str(nv['valley']))} ·
worst_round={html.escape(str(nv['worst_round']))} ·
flat_rounds={html.escape(str(nv['flat_rounds']))}</p>
{render_chart(panels, metric, baseline)}
{render_stages(panels)}
{''.join(tabs)}
</section>""")
    sections.append("</section>")
    return "\n".join(sections)


def render_call(call):
    usage = call.get("usage") or {}
    return f"""
<details class="call"><summary>{html.escape(call.get('kind'))} call · tokens {usage.get('input')}→{usage.get('output')}</summary>
<h5>system</h5><pre>{html.escape(call.get('system') or '')}</pre>
<h5>user</h5><pre>{html.escape(call.get('prompt') or '')}</pre>
<h5>response</h5><pre>{html.escape(call.get('response') or '')}</pre>
</details>"""


def render_stages(panels):
    latest = {}
    for panel in panels.values():
        for item in panel["monitor"]:
            latest[item["stage"]] = item
    if not latest:
        return "<p class='muted'>no stage metrics</p>"
    rows = "".join(f"<tr><td>{html.escape(str(stage))}</td><td>{fmt(item['score'])}</td>"
                   f"<td>{item['n']}</td></tr>" for stage, item in latest.items())
    return f"<table><tr><th>stage</th><th>score</th><th>rows</th></tr>{rows}</table>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path,
                        help="Harness run directory (contains A/B/C summary.json + trace.jsonl)")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runs = [load_run(path) for path in args.run]
    body = "\n".join(render_run(name, datasets) for name, datasets in runs)
    page = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>Drift-loop trace dashboard</title>
<style>
body{{font-family:Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:24px;color:#17212b;background:#f7f9fc}}
h1{{margin-top:0}} h2{{border-bottom:2px solid #d7e2ee;padding-bottom:4px;margin-top:36px}}
h3{{color:#1f5f99}} .muted{{color:#7a8794;font-weight:normal}}
section.dataset{{background:#fff;border:1px solid #dbe4ee;border-radius:8px;padding:12px 16px;margin:14px 0}}
table{{border-collapse:collapse;margin:8px 0}} th,td{{border:1px solid #dbe4ee;padding:4px 8px;text-align:left}}
details.round{{background:#fbfdff;border:1px solid #e1e9f2;border-radius:6px;margin:8px 0;padding:6px 10px}}
details.call{{background:#f4f7fb;border:1px solid #e1e9f2;border-radius:4px;margin:6px 0;padding:4px 8px}}
summary{{cursor:pointer;font-weight:600}} .cols{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
pre{{white-space:pre-wrap;word-break:break-word;background:#f7f9fc;border:1px solid #e1e9f2;padding:8px;max-height:360px;overflow:auto;font-size:12px}}
.metrics span{{margin-right:14px;font-size:12px;color:#3b4a59}} code{{font-size:12px;background:#eef3f8;padding:1px 4px;border-radius:3px}}
.chart{{width:100%;max-width:780px;height:auto;background:#fff;border:1px solid #e1e9f2;border-radius:6px;margin:8px 0}}
.axis{{font:11px sans-serif;fill:#7a8794}} .legend{{font:11px sans-serif;fill:#1f77b4}}
</style></head><body><h1>Drift-loop trace dashboard</h1>
<p>每个 round 可展开查看 system prompt、user prompt、模型返回、候选实测、gate/告警/恢复/回滚与成本。</p>
{body}
</body></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"dashboard -> {args.output}", flush=True)


if __name__ == "__main__":
    main()

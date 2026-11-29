# Trace 格式（app/trace.py）

> 模块放在 `app/` 而不是 `tools/`：提交镜像只复制 `app/`（见 Dockerfile），
> 这样平台运行时也能写 trace；仓库侧工具从 `app.trace` 导入读取函数。

一轮一个 trace，每个操作一个 span，源文件是本地 append-only 的 `trace.jsonl`：
一行一个 JSON 对象，字段名对齐 OpenTelemetry GenAI semconv（`gen_ai.*`），
便于以后导出到 MLflow / Phoenix / Langfuse 等 OTLP 后端。

没有网络也能写：容器里只落本地文件；是否需要 trace 由 `CONTEST_TRACE_PATH` 控制。

## 启用

- `CONTEST_TRACE_PATH=<run_dir>/trace.jsonl`：写到指定文件（本地 harness 默认设置）。
- `CONTEST_TRACE=1`：写到 `./trace.jsonl`（无路径时）。
- `CONTEST_RUN_ID`：trace_id，本地 harness 传 `<output-dir-name>-<dataset>`。
- 两者都没有时是 no-op，不影响正常训练。

## 一行 span 的字段

```json
{"trace_id": "run-...-A",
 "span_id": "span-000012",
 "parent_span_id": "span-000008",
 "name": "agent.plan",
 "kind": "internal",
 "start_ms": 1795470468147,
 "end_ms": 1795470469123,
 "status": {"code": "OK", "message": null},
 "attributes": {
   "contest.run_id": "run-...-A",
   "contest.dataset": "A",
   "contest.round": 3,
   "gen_ai.operation.name": "plan",
   "gen_ai.request.model": "Qwen/Qwen3.8-27B",
   "gen_ai.request.max_tokens": 900,
   "gen_ai.request.temperature": 0,
   "gen_ai.usage.input_tokens": 3297,
   "gen_ai.usage.output_tokens": 900,
   "gen_ai.response.finish_reasons": ["length"],
   "gen_ai.response.id": "cmpl-...",
   "contest.plan.attempt": 1,
   "contest.plan.parse_status": "truncated",
   "contest.prompt.system": "...完整 system 文本...",
   "contest.prompt.user": "...完整 user 文本...",
   "contest.response.text": "...完整输出...",
   "contest.plan.jobs_requested": 6,
   "contest.plan.jobs_valid": 0,
   "contest.plan.clamped_fields": {"epochs": 2},
   "contest.plan.fallback": "floor",
   "contest.plan.fallback_reason": "three truncated attempts"
 },
 "events": [{"name": "truncated", "time_ms": 1795470469120, "attributes": {"reason": "max_tokens"}}]}
```

## span 命名（每轮）

| name | 含义 | 关键 attributes |
|---|---|---|
| `run` | 整个 run（root） | `contest.model`、`contest.git_sha`、`contest.git_dirty`、`contest.max_output_tokens`、`contest.datasets` |
| `dataset` | 单个数据集 | `contest.dataset`、`contest.rounds` |
| `round` | 单轮（root 下的父 span） | `contest.round`、`contest.parent_metric`、`contest.plan_source` |
| `memory.snapshot` | 注入模型的压缩状态 | `contest.memory.rounds`、`contest.memory.estimated_tokens`、`contest.memory.text` |
| `agent.plan` | 规划模型调用（每次 attempt 一个） | `gen_ai.*`、`contest.plan.*`（见上）、prompt/response 原文 |
| `agent.decision` | 决策模型调用 | 同上 + `contest.decision.allowed`、`contest.decision.selected`、`contest.decision.kept_parent`、`contest.decision.next_plan` |
| `train.job` | 单个训练候选 | `contest.job.name`、`contest.job.config_hash`、`contest.job.trained_epochs`、`contest.job.kept_epoch`、`contest.job.seconds`、`contest.job.validation_before/after`、`contest.job.history` |
| `host.measure` | 宿主独立计分 | `contest.measure.artifact_id`、`contest.measure.local`、`contest.measure.measured`、`contest.measure.metric` |
| `gate.check` | 保底/门槛检查 | `contest.gate.floor_present`、`contest.gate.proxy`、`contest.gate.balanced`、`contest.gate.passed`、`contest.gate.reason` |
| `round.summary` | 轮末汇总 | `contest.round`、`contest.selected`、`contest.parent_before/after`、`contest.tokens.input/output`、`contest.seconds` |
| `error` | 异常 | `status.code=ERROR` |

`events` 里可追加 `truncated`、`fallback`、`duplicate_pruned`、`noop_detected`、`provider_error`。

## 读取

```python
from app.trace import read_trace, span_attr, truncation_flags
spans = list(read_trace(run_dir / "trace.jsonl"))
```

- 视图：`python -m tools.show_trace --run <run_dir> --dataset A --round 3 --html trace.html`
- 体检：`python -m tools.trace_audit --run <run_dir>`（输出 `health.json` + markdown）
- 旧 run 回填：`python -m tools.trace_from_protocol --run <run_dir>`（读 protocol/record/training.json，无原文时用占位 hash）

## 存储与脱敏

- 原始 `trace.jsonl` 留在 `runs/<run_id>/`（gitignore），含 prompt/response 原文与分析用上下文。
- 入库的只有 `results/published/<run_id>/trace-<dataset>.md`：裁剪后的上下文摘要 + 指标 + 决策，不写 API key / 完整数据行。

## 漂移流闭环 span（2026-11-29 v7 起）

比赛评分里的“最差阶段与恢复速度/稳定性/资源效率”对应下面这些 span；每轮的 `round` 是父 span。

| name | 含义 | 关键 attributes |
|---|---|---|
| `data.fingerprint` | 当前阶段公开投影指纹（判断 train/val 是否变化） | `contest.data.train_sha`、`contest.data.validation_sha`、`contest.data.train_rows`、`contest.data.previous_train_sha`、`contest.data.changed` |
| `monitor.stage` | 每个阶段的指标 | `contest.stage.id`、`contest.stage.kind`（batch/bearing/subset/regime）、`contest.stage.score`、`contest.stage.n`、`contest.monitor.mean`、`contest.monitor.worst`、`contest.monitor.std`、`contest.monitor.worst_stage` |
| `drift.alarm` | 漂移告警 | `contest.drift.signal`（psi/confidence/entropy/worst_stage）、`contest.drift.value`、`contest.drift.threshold`、`contest.drift.alarm` |
| `diagnose.attribution` | 漂移归因 | `contest.diagnose.kind`（covariate/label_mix/unknown）、`contest.diagnose.evidence` |
| `recovery.action` | 恢复动作 | `contest.recovery.action`（replay/psi/regime/retrain/rollback/hold）、`contest.recovery.reason`、`contest.recovery.from_round` |
| `deploy.check` | 上线判定 | `contest.deploy.candidate`、`contest.deploy.parent_value`、`contest.deploy.new_value`、`contest.deploy.margin`、`contest.deploy.passed`、`contest.deploy.decision`（deploy/rollback/hold） |
| `gate.check` | 保留/门槛检查 | `contest.gate.passed`、`contest.gate.reason`、`contest.gate.parent`、`contest.gate.selected_before`、`contest.gate.selected_after`、`contest.gate.floor_measured`、`contest.gate.floor_reused` |
| `gate.a_anchor_default` | A 的 stage canary 默认选中（v7） | `contest.a_anchor.name`、`contest.a_anchor.measured`、`contest.a_anchor.replaced`、`contest.gate.selected_after` |
| `gate.b_late_adopt` | B 的 late chain 1% 容差采用（v7.1） | `contest.b_late.name`、`contest.b_late.measured`、`contest.b_late.parent`、`contest.b_late.replaced`、`contest.gate.selected_after` |
| `memory.snapshot` | 本轮有界记忆快照（v7 起 memory v2） | `contest.memory.mode`（compact/compact-v2）、`contest.memory.rounds`、`contest.memory.chars`、`contest.memory.text` |

v7 补充约定：

- `round.plan` 的 `contest.plan.source` 可为 `experience-suggested` / `experience-recover` / `agent-hold` / `drift-hold` / `policy-hold` / `c-adapt` / `c-recover`；`policy-hold` 时 `contest.plan.jobs=[]`，该轮没有 `train.job`（C 第 4 轮起零训练 hold）。
- decision prompt 在 v7 带 `stage_journal`、`decision_log`、`drift_timeline`；plan prompt 的 `history` 是 memory v2（含 `stages`/`decisions`/`drift`）。
- `agent.plan` / `agent.decision` 仍记录 `contest.prompt.system`、`contest.prompt.user`、`contest.request.max_tokens`、`contest.request.optional_fields`、`contest.plan.parse_status` / `contest.decision.parse_status`。
| `rollback` | 回滚记录 | `contest.rollback.from`、`contest.rollback.to`、`contest.rollback.reason` |
| `cost.summary` | 成本 | `contest.cost.labels`、`contest.cost.train_rows`、`contest.cost.tokens_input`、`contest.cost.tokens_output`、`contest.cost.wall_seconds` |
| `stage.stream` | 模拟漂移流的阶段到达事件（仅内部开发） | `contest.stream.stage`、`contest.stream.rows`、`contest.stream.source`（`public` 或内部代理） |

约束：

- 提交路径的 `stage.stream.source` 只能是 `public`；`internal-proxy` 仅在本地开发显式开关下出现，且不会进入镜像/发布产物。
- `monitor.*` 的分数来自公开验证集（或内部代理的显式开关），绝不写隐藏标签。
- 恢复/回滚必须写清 `reason` 与轮次，报告里的“恢复轮数”直接由这些 span 计算。


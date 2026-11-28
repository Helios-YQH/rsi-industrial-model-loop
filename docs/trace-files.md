# Trace 文件选型与内容规范

> 目标：一次 Harness 运行结束后，留下**可审计、可复现、可对照 SwanLab**的文件，而不是只留一段终端日志。

## 1. 文件选型

`python -m tools.export_trace --run <run-dir> --output results/published/<run-id>` 生成：

| 文件 | 格式 | 作用 |
|---|---|---|
| `trace.jsonl` | JSONL，一行一个 span | 完整运行轨迹（agent 上下文、模型返回、训练、宿主测量、阶段、告警、恢复、回滚、成本） |
| `rounds.jsonl` | JSONL，一行一个 dataset-round | 从 trace 派生出的决策记录，适合快速审阅/评分/做表 |
| `summary.json` | JSON | 最终指标、baseline、阶段统计、告警/恢复事件、成本合计 |
| `report.md` | Markdown | 人类可读的逐轮/阶段/恢复/成本报告 |
| `curves/` | 每轮一个 JSONL | 被选中候选的逐 epoch 历史（SwanLab 曲线与复现依据） |
| `manifest.json` | JSON | run 元数据、模型/策略、git commit、所有文件 sha256 |
| `README.md` | Markdown | 文件说明 |

选择理由：

- **JSONL**：span/round 是追加式事件流，单行一条、可流式处理、坏一条不影响整体；比 CSV 能表达嵌套（prompt、candidates、阶段向量）。
- **JSON**：summary/manifest 是整体快照，需要嵌套结构。
- **Markdown**：报告给人和专家评审看，不依赖工具。
- **curves/JSONL**：逐 epoch 曲线是 SwanLab 的输入，也用于检查“保留 epoch / 训练 epoch”是否一致。

## 2. 每个文件要体现什么

### `trace.jsonl`（完整轨迹）

一行一个 span，保留：

- `trace_id` / `span_id` / `parent_span_id` / `start_ms` / `end_ms` / `status`；
- `data.fingerprint`：当前 train/val 的 sha256、行数、上一轮 train sha、是否变化；
- `round`、`agent.plan`、`agent.decision`：system/user prompt、模型返回、usage、finish_reason、attempt、parse status；v7 的 decision prompt 带 `stage_journal` / `decision_log` / `drift_timeline`，plan prompt 带 memory v2；
- `round.plan`：阶段（explore/hold）、plan source、jobs、计划裁剪；`source=policy-hold` 时 `jobs=[]`，该轮没有 `train.job`；
- `agent.decision` 的 `action`：agent/控制器自己选择 explore 或 hold（hold 不是固定轮次）；
- `train.job`：job 配置 hash、epochs、seed、checkpoint sha、history 路径、训练前后验证；
- `host.measure`：宿主独立测量值（不是训练脚本自报）；
- `monitor.stage`：每个阶段（A batch / B bearing / C subset）的分数与 n，以及 mean/worst/std/worst_stage；v7 只对 parent + 本地最优的 1 个候选计算；
- `drift.alarm`、`diagnose.attribution`、`recovery.action`、`deploy.check`、`gate.check`、`gate.a_anchor_default`、`rollback`；
- `cost.summary`：labels/train_rows/tokens/wall；
- `memory.snapshot`：读到的 history ids 与有界记忆；v7 的 `contest.memory.mode=compact-v2`，`contest.memory.text` 内含 `stages`（按数据指纹分组、记录阶段结束选中件）、`decisions`（最近 3 次）、`drift`（train 投影变化时间线）。

不写入：原始数据集、checkpoint 二进制、API key、外部隐藏数据。

### `rounds.jsonl`（决策记录）

一行一个 dataset-round：

```json
{"dataset":"C","round":2,"phase":"explore","plan":["stage2-continue",...],
 "candidates":[{"artifact_id":"C-r02-c3...","name":"stage2-continue","measured":68.21,"local":68.21}],
 "selected":"C-r02-c3...","parent_before":46.45,
 "alarm":{"signal":"worst_stage","value":23.99,"threshold":5.53,"alarm":true},
 "recovery":{"action":["rollback","per_regime","retrain"]},
 "rollback":{"from":"...","to":"..."},
 "deploy":{"decision":"rollback","parent_value":46.45,"new_value":68.21},
 "stages":{"FD001":37.0,...},"stage_stats":{"mean":65.9,"worst":79.3,"std":10.9},
 "cost":{"tokens_input":4842,"wall_seconds":46.2}}
```

v7 的零训练 hold 轮（C 第 4 轮起）：`"phase":"hold","plan":[],"candidates":[],"selected":"<parent>"`，没有 `train.job`，只有 heartbeat 模型调用和 parent 的阶段监控。

### `summary.json`

- baseline（round 1 的 parent）/ final；
- 每个阶段最终分数、mean/worst/std/worst_stage；
- 告警事件、恢复事件（`alarm_round`、`recovered_round`、`recovery_rounds`）；
- rollback 次数；
- token、训练样本×epoch、wall 合计。

### `report.md`

给评审直接看的表：

- baseline vs final；
- 阶段表（stage/score/n + mean/worst/worst_stage/std）；
- 逐轮表（phase/plan/measured/selected/alarm/recovery）；
- 恢复事件表（告警轮 → 恢复轮 → 恢复轮数）；
- 成本与曲线清单。

### `curves/`

被选中候选的 `history.jsonl` 原样复制，文件名 `C-r05-selected.jsonl`。SwanLab 的 `log_final_curves`/`--round-curves` 从这里取数，保证“曲线上的点”和“最终选中的 checkpoint”是同一个训练过程。

### `manifest.json`

- run 名、源目录、dataset 列表、模型、策略；
- `git_commit`；
- 每个导出文件的 sha256，便于校验没有手工改动；
- 导出说明（prompts 保留、raw data 不复制）。

## 3. 与 SwanLab 的对应关系

```powershell
# 离线验证（无需 key）
python -m tools.log_swanlab --mode offline --round-curves --results <run-dir>
python -m tools.log_final_curves --mode offline --root <run-dir>

# 在线（需要 key）；一条命令把 round 曲线 + 逐 epoch 曲线写入同一个 group
$env:SWANLAB_API_KEY = "<key>"
python -m tools.log_campaign --run <run-dir> `
  --project Beijing_AI_contest_driftloop --group drift-loop-2026-11-29 `
  --tags drift-loop A 27B campaign `
  --description "A 27B 10-round experience-seeded campaign"
```

- `--group` 用于把同一 campaign 的 A/B/C 记录放在一起；`--tags` 标记 dataset/model/类型；`--description` 写清实验目的和最终指标。

- `log_swanlab --round-curves`：每个数据集一条“选中 checkpoint 随轮次变化”的曲线（step 0 = 父模型），x 轴是轮次，记录 `round/selected/<metric>`、父模型分、候选数、最佳候选。
- `log_final_curves`：每个被选中的候选一条逐 epoch 曲线（`train/loss`、`train/lr`、`validation/<metric>`），与 `curves/` 文件一致。
- 去重：`registry.dedupe_key` + `results/swanlab-import/index.jsonl`，重复运行不会产生重复 SwanLab run；offline/online 分别索引。

## 4. HTML 总看板

`tools.render_dashboard.py` 从一次或多次 Harness run 生成自包含 HTML（无 CDN/外部 JS）：

```powershell
python -m tools.render_dashboard --run _tmp/online-a4 --run _tmp/real4-c10v2 `
  --output _archive/dashboard/index.html
```

页面按 run/dataset 展示：

- final/baseline 与阶段表；
- SwanLab 风格内联 SVG 折线图：每轮 selected、worst stage、baseline 虚线；
- 10 轮时间线，每轮可展开；
- 每轮展开后：plan job、宿主测量、复核/告警/恢复/回滚/成本；
- `agent.plan` / `agent.decision` 的 **system prompt、user prompt、模型返回、token** 全部可展开查看。

生成的 HTML 属于实验记录，放在 `_archive/`（gitignored），不提交到仓库。

## 6. 约束

- 提交材料只放 `results/published/<run-id>/` 的上述文件；内部 `_tmp/`、原始代理数据、隐藏等价数据不进提交包。
- 报告不写平台未公开评测分数；`summary.json` 只记录公开验证/阶段指标。
- 每次 campaign 结束先跑 `tools.trace_audit --require-monitor`，再 `export_trace`，最后 SwanLab；顺序固定，保证曲线与记录一致。

# 工业模型自进化系统（A/B/C 漂移流）

本仓库是**第二届北京 AI 竞赛（Beijing 2nd AI Competition，RSI）**的参赛实现。

本项目实现一个由大模型驱动的工业模型持续优化系统：每一轮由 agent 读取历史记录、写出训练计划，宿主独立训练并测量候选，agent 再根据实测结果选择 artifact、决定是否上线或回滚。系统面向三个工业任务（A 气体识别、B 轴承 RUL、C 涡扇 RUL），在官方公开训练/验证数据上运行，不读取任何未公开评测数据。

## 快速开始

```powershell
python -m tools.prepare_inputs          # 从 _archive/vendor/ 解包官方数据到 inputs/（不进 git）
python -m unittest discover -s tests    # 172 个单元测试
python -m tools.run_local_harness --datasets A --rounds 10 --strategy experience-seeded --fast-measure --output _tmp/run-a
python -m tools.show_trace --run _tmp/run-a
python -m tools.trace_audit --run _tmp/run-a --require-monitor
python -m tools.export_trace --run _tmp/run-a --output results/published/run-a
python -m tools.log_swanlab --mode offline --round-curves --results _tmp/run-a
python -m tools.log_final_curves --mode offline --root _tmp/run-a
python -m tools.render_dashboard --run _tmp/run-a --output _archive/dashboard/index.html
```

> 实验记录/实验数据（`results/`、`experiments/`、trace bundle、HTML 看板）**不进 git**；仓库只保留代码、文档和工具，记录在 SwanLab 或本地归档目录。
>
> 官方数据集/SDK 压缩包也不进 git：本地归档在 `_archive/vendor/`（或设置 `CONTEST_ARCHIVE_DIR`）；新 clone 需从平台重新下载后放到该目录再 `prepare_inputs`/构建镜像。

接真实模型时加 `--pytrio`，并通过环境变量 `PYTRIO_API_KEY`/`PYTRIO_MODEL` 指定 key 与模型；不接模型时本地 stub 只用于跑通流程。

## 十轮控制策略

不预设“第几轮做什么”：每一轮 agent 都基于历史 plan/decision 提出候选，宿主独立测量并复核；上一轮出现告警或回滚时，下一轮注入恢复候选；任意轮 agent 都可以选择 `action=hold`。

每一轮都记录：读到的历史、提示词、模型返回、训练配置、宿主独立测量、阶段指标、告警/归因、上线判定、回滚与成本。宿主对候选做独立复核，最终交付采用在公开验证上更稳定的 artifact。

**hold 是 agent 自己的选择**：由模型根据历史判断并写理由；trace 里能看到 `contest.decision.action` 和 `contest.plan.source=agent-hold`。恢复动作也是 explore 的一部分（`experience-recover`），不是单独阶段。

**资源效率**：C 前 3 轮保留真实实验（第 1 轮 per_regime，第 2–3 轮便宜的 parent fine-tune），第 4 轮起纯 hold、不再提交候选；floor 只训练一次，后续轮次复用其测量值作门槛；每轮候选上限按数据集（A 3 / B 3 / C 2），解析失败只重试一次。trace 的 `contest.cost.*` 与 `gate.floor_reused` 记录这一行为。

**选择策略（v7）**：取消 C 的 tiny-gain gate 和 A 的多指标 gate；保留 host 的硬门槛（候选比 parent/floor 差才退回）和 floor 兜底。A 的 psi anchor 作为 stage canary 默认在每个阶段结束时选中（除非某个候选在同轮 public 上比 anchor 高 0.05 F1 以上），因为平台用“该阶段结束时实际选中的产物”计算阶段增益。B 在最后两轮注入两个不同 seed 的 huber 链；数据投影变化时再跑一个 30 epoch 的 `b-adapt-ft` 做恢复；late chain 只要在 parent 的 1% 以内就采用（B 的 hidden 方差远大于 public 差异）。C 第 4 轮后默认零训练 hold，但数据投影变化的轮次会跑一次 `c-adapt-ft5` 恢复后再 hold。

**漂移与投影**：平台下发的 `/data/train.jsonl`、`/data/validation.jsonl` 是“当前阶段公开投影”，同一份 artifact 在不同阶段的公开读数会变（A 尤其明显）。系统每轮记录 train/val 指纹（sha256、行数），只做同轮比较；检测到 train 投影变化时，hold 自动切换为便宜的适配候选（A：psi anchor 1 epoch 重测 + 5 epoch parent fine-tune；B：后期复跑 huber 链）。计划去重按“配方 + 训练数据指纹 + parent”计算，同一配方在新数据/新父模型上是新实验。阶段监控只算 parent + 本地最优的 1 个候选、每 stage ≤300 行并缓存。

**记忆（memory v2）**：每轮重建结构化记忆——`working/episodic` 行、按数据指纹分组并记录“阶段结束选中件”的 `stages`、最近 3 次 `decisions`、train 投影变化 `drift` 时间线；有界、可审计，失败实验不累积。decision 提示词直接携带阶段日志/决策日志，plan 提示词保留完整记忆；两者都做了去重和压缩（本地 10 轮 A 的 prompt 字符数约 −35%）。

**no-valley 指标**：导出 bundle 会计算 selected 分数历史、`valley`（相对 baseline 的最差偏离）、`worst_round`、`flat_rounds`，直接对应“最差阶段/恢复速度/稳定性”。

## 可观测性

- `trace.jsonl` 记录 `round / data.fingerprint / agent.plan / agent.decision / train.job / host.measure / monitor.stage / drift.alarm / diagnose.attribution / recovery.action / deploy.check / gate.check / gate.a_anchor_default / memory.snapshot / rollback / cost.summary`。
- `tools/show_trace.py` 渲染每轮时间线和阶段/告警/恢复/成本汇总。
- `tools/trace_audit.py` 输出截断、非法解析、回退、重复配置、阶段指标、告警/回滚与成本，`--require-monitor` 可强制要求漂移闭环记录。
- `tools/export_trace.py` 把一次运行落成可审计的 trace bundle（完整 span、逐轮决策、阶段/恢复/成本报告、选中曲线、manifest sha256），文件选型见 [docs/trace-files.md](docs/trace-files.md)。
- `tools/render_dashboard.py` 生成自包含 HTML 看板：SwanLab 风格折线图（selected / worst stage / baseline）、no-valley、每轮可展开的 system/user prompt 与模型返回。
- `tools/log_swanlab.py --round-curves` 与 `tools/log_final_curves.py` 把选中 checkpoint 的轮次曲线与逐 epoch 曲线写入 SwanLab；保留全部实际训练 epoch（checkpoint 仍按最佳 epoch/EMA 选择）。
- 历史记录通过 SDK 的 `history_ids` 真正读取，不是自报。

## 公开验证结果

以下为最近一次 10 轮 campaign 的**公开验证**结果（最终选中 artifact；不代表平台隐藏评测分数）：

| 数据集 | 静态基线 | 最终选中（公开验证） | 说明 |
|---|---|---|---|
| A 气体六类（Macro-F1） | 0.7140 | **0.9192** | 训练中公开峰值 0.9623；v7 以 psi anchor 作为阶段结束默认选中 |
| B 轴承 RUL（RMSE 分钟） | 681.16 | **246.50** | 最后两轮多 seed huber 链；MAE 181.60 |
| C 涡扇 RUL（RMSE 循环） | 52.87 | **46.45** | 前 3 轮真实实验后 hold；MAE 32.61 |

三个 10 轮 campaign 均完整完成，trace 记录了数据指纹、阶段指标、告警和恢复动作。

## 镜像

| | |
|---|---|
| 镜像 | `rsi-industrial-model-loop:20261125-v7` |
| build id | `CONTEST_BUILD_ID=20261125-v7` |
| image id | `sha256:4177611177c2a20cd14188c041bb73eccfc50bd484c7e1cb1729c1a616fb7086` |
| tar | `deploy/image/rsi-industrial-model-loop-20261125-v7.tar` |
| tar sha256 | `DF110AB2DD758DF5A1E5C5E12939881A1D9837C178A9FC757FAA49E716DC3C54` |

镜像与 manifest 的完整说明见 [deploy/image/manifest.json](deploy/image/manifest.json)；v6 tar 归档在 `_archive/image/`。

## 模型选择：4B / 27B

本地和平台试运行对比过 4B 与 27B。B/C 上两者最终表现接近，但 **A 上 4B 明显更不稳定**（隐藏表现显著低于 27B），而 A 的 psi anchor 是 v7 的关键机制。因此默认选择 **27B**；4B 只保留为低成本 ablation，不作为交付版本。

## 目录

```
app/            agent 控制器、训练器、监控、trace、经验建议
tools/          本地宿主、trace 查看/审计、评测工具
inputs/         官方公开数据（train/validation）与 baseline
tests/          单元测试
docs/           对外说明（提交说明、trace schema）
results/        本地 campaign 结果
```

## 合规说明

- 运行期只使用官方 `public/train.jsonl` 与 `public/validation.jsonl`；不读取平台未公开的评测数据，也不把外部数据打包进镜像。
- 所有训练、测量、决策记录都在 trace/实验记录中可追溯；重复运行使用固定 seed。
- 更详细的系统设计、实验分析与复现命令见 [docs/提交说明.md](docs/提交说明.md)。

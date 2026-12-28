# D1 · Reef Flex 交接

本轮已封存。历史 72/72。新集 184/192，上轮 Sail 102，规则 178，对规则单赢 7 单输 1，成组检验 p = 0.109。相对 Sail 节电 9.38%，相对 rule 仅少耗 0.38%，相对 matched 多耗 0.62%。锁慢速 186，去成本 185 且 D435 首接触为零，恒窄幅 184 且更省电。没有依据在独立测试后替换已冻结的控制器。优先处理相机与前足之间的风险转移。

## 继续之前

- 优先阅读 [实验报告](REEF.md)、[逐条失败](results/reef_flex/failures.json)、[接触勘误](results/reef_flex/legacy_correction.json)和[失败动作穷举](results/reef_flex/counterfactual.json)。旧名称 blind、shift 指上轮 Sail 的 296 条，reef_blind、reef_shift 指本轮全新 192 条。后续所有已公开结果仅用于回归，需要换种子再封独立集。
- 六份需要区分的结果为 history 72、legacy 64、regress 296、dev 24、blind 128、shift 64。训练和开发的强制分支单独存为 jsonl。每轮权重与源文件有锁，保持原文件不变，新版本新增模块。首阶段与 Flex 的同名 reef 含义不同，发布版取 reef_flex。
- 旧 70 条修复 63，新增失败 7 条，最终 282/296。14 条中 11 条有替代动作能通过。先用新训练样本扩充约束相冲突的路线，覆盖两侧前足、前小腿与 D435 连续扫掠净空，同时采集窄、宽动作完整交叉。对三条 24 臂全失败形态增加带传感反馈的制动和中途回切。不要以障碍序号、真实碰撞距离、障碍坐标驱动策略。
- 测试继续报告规则、共享进近控制的 matched、固定紧凑、去成本与锁速度，逐项核对样本通过、能耗、时间。验证随机照明、掉深度、姿态漂移需另建感知噪声模型。本轮只验证模拟环境。
- 官方 XML、11 个 STL、22 处挂载与 D435，保持厂商文件在本机。Pages 分块入口 reef-start.html，网格传输索引由 reef_mesh_index.py 生成，离线版 D1-Reef-Drive.html 可直接打开。改驾驶外观后复跑 test_sail_ui.cjs --reef 和 test_sail_start.cjs 的 reef 模式。

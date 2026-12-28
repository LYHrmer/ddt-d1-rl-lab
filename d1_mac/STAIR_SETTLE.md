# D1 减速上四级 8 cm 台阶时，什么时候应该退出恢复

[试驾 RS25](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=RS25&stairPolicy=settle&v=24df74aee5da) · [同工况切换到上轮网页策略](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=RS25&stairPolicy=phase&v=24df74aee5da) · [网页训练与消融](GRIP_SETTLE_WEB.md) · [上轮 Mac 原生策略](STAIR_FEEDBACK.md)

这轮在 Mac 上用 MuJoCo 训练并冻结了两套可选的 Settle 策略。**原生策略修复 15 个历史失败中的 14 个。新样本四级全主动通过增加了 12 次，台沿向上支撑冲量降低了 17.8%，但固定低附着少过 2 次，跟速也变差。** 网页版在独立样本上全主动通过减少。交互驾驶保留原生 Axle 和网页减速 Margin 默认值。网页为轻量模型，单独训练与评测。

## 论文和开源给出的设计线索

1. **把训练分布和终止条件写进任务设计。** Qiayuan Liao 等人的 [BeyondMimic](https://arxiv.org/html/2508.08241v4) 将任务空间跟踪、参考初态、偏离终止与难段重采样配合使用。[开源采样实现](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L207-L246)保留了常规样本机会。D1 没有逐帧的人形参考轨迹。这里让相机地形记忆和轮载历史从静止开始形成，提高失败工况与邻域的出现频率，同时保留已通过的样本。对速度和俯仰按标称误差尺度给正值高斯分数，单独检验全程是否完成。一般偏差允许纠正，沿用原判停和验收条件。
2. **区分动作内容和动作终止。** [Option-Critic](https://arxiv.org/abs/1609.05140) 把技能内部策略与终止条件一起学习。[Deliberation Cost](https://arxiv.org/abs/1709.04571) 讨论切换代价如何影响技能的持续时间。D1 分别参数化继续恢复的分数、介入期间的轮腿修正和退出后的承重调整。给短时间反复切换设置成本，仍允许风险上升时立即再介入。学习器用整段轨迹的交叉熵法策略搜索（CEM），没有使用 Option-Critic 的梯度更新或重新训练 PPO。
3. **跟踪局部动作时还要看任务进度。** [轮腿机器人盲爬楼梯研究](https://arxiv.org/html/2402.06143v1)用限时到达目标位置来描述任务。[Keep Rollin’](https://arxiv.org/abs/1809.03557) 将轮子的滚动接触约束纳入运动规划。[legged_gym](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py#L872-L891) 提供了速度跟踪奖励和接触历史的实现例子。这里保留 D1 的相机、速度指令和接触测量，既检查速度误差，也检查过沿、落轮和最终推进。轴卸载时撤销该轴的额外修正。论文里的真机数据不代表 D1 的性能。

### Mac 原生实现

[Settle](grip_settle.py) 在 [Feedback](grip_feedback.py) 上增加 18 个可学习系数。仍由原有深度感知和风险预测提供输入。仅在前进、减速且判定需要高台阶协同时，每 20 ms 执行以下判断。

- 用前后轴接触程度、前轴承重份额估计的变化、滑移和俯仰角速度估计承重稳定度，单轴可靠承重也可以退出。指令余量分正反方向，按轮速补偿与限幅的距离、接触和滑移估计，不能换算成真实牵引力或功率。
- 刚介入时倾向于维持，随后随持续时间和承重状态调整。学习到的初始维持项衰减时间尺度约 383 ms，实际退出仍由当前分数决定。恢复中的姿态修正与轮速差动会随风险和推进余量变化。
- 主动退出即清除原恢复指令，用最新轮载、姿态和速度偏差计算最多 8 拍的衰减修正。再次进入、退出有效窗口或人工接管会中止这段调整。退出后短时间内提高低风险再入代价，风险升高时可打断。160 ms 是本项目选用的观察和衰减窗口。风险模型、观测范围、动作限幅、奖励权重及窗口长度仍是设计选择。

### 训练和选择

[训练](train_settle.py) 运行 12 代，每代 12 个候选，每个候选 8 条完整行程，共 1,152 次。每批包括轮转的 2 个旧失败、根据近期失败率抽取的 2 个旧失败、1 个邻域扰动、1 个历史保护样本和 2 个旧成功。改变附着、减速时刻、时长和两端速度，保留均匀采样机会。[采样和回报记录](results/stair_settle/training.json)可逐代检查。速度和俯仰误差尺度为 0.19 m/s、23°，另计完成、主动抬轮、进度、支撑冲量、限幅、切换和恢复时长。只有通过才得到台沿冲量相关得分，防止提前摔倒因接触少获益。

[筛选](results/stair_settle/selection.json)先在 15 个难例及 7 个保护样本上比较 12 个优胜者，再在 198 条开发工况上比较前三名。编号 0 能救回 15 个难例，但总通过 184，四级全主动 153。按预设综合分锁定编号 6，总通过 186，四级全主动 155，救回 14 个难例，开发组另有 5 个原可通过工况退步。独立集不参与选模。

[难例复测](results/stair_settle/focus.json)的 15 条来自上一轮新增的 12 次翻倒和 3 次卡阶。9 条恢复到四级全主动，5 条通过但未全主动，V12 仍翻倒。7 个保护样本都通过，Old-V60 主动级数从 4 降到 3，Old-HV10 台沿冲量从 130.85 增至 237.29 N·s。V24 从第三级后翻倒变为四级全主动通过，介入次数 5 → 2。

## 原生独立评估

[192 组同条件从静止重跑](results/stair_settle/blind.json)对比原生 Feedback（`9422ef8`）与 Settle。起始指令 0.62–0.80 m/s，降至 0.45–0.59 m/s，减速历时 0.55–1.50 s。固定低附着系数 0.36–0.58，变附着由 0.70–0.92 降到 0.35–0.45，含渐变及局部湿滑。质量、惯量、阻尼及指令延迟也随机化。工况编号、真实附着和未来轨迹不进入恢复控制。

| 路面 | 通过 | 四级全主动且通过 | 翻倒 | 卡阶 | 双方通过时的速度 RMSE，m/s |
|---|---:|---:|---:|---:|---:|
| 固定低附着，96 组 | 91 → 89 | 67 → 77 | 4 → 6 | 1 → 1 | 0.1565 → 0.1714 |
| 变附着，96 组 | 87 → 90 | 70 → 72 | 7 → 5 | 2 → 1 | 0.1562 → 0.1669 |
| 总计，192 组 | 178 → 179 | 137 → 149 | 11 → 11 | 3 → 2 | 0.1564 → 0.1692 |

[验收](grip_train.py)要求到达终点，四轮都越过所有台沿，轮胎后缘过末级、轮心高于顶面。每级按[原主动抬轮判据](mixed_audit.py)检查四轮首次接触前的屈腿指令和超过 10 mm 的抬升，持续至少 20 ms。四级全主动率分母含失败。主动抬轮后仍可能借台沿支撑，因此另报支撑冲量。RMSE 在台阶区间及两头各 0.5 m 内按每次行程计算后取平均。

- 救回 8 次，新增 7 次失败。5,000 次按工况配对自举，整体通过率差 +0.52 个百分点，95% 区间 −3.65 至 +4.69。四级全主动率 71.35% → 77.60%，差值区间 +1.04 至 +11.46 个百分点。区间仅反映这批工况的抽样误差。
- 双方均通过的 171 次，台沿向上冲量 162.91 → 133.85 N·s，差值区间 −34.47 至 −24.09 N·s。俯仰绝对峰值均值 17.61° → 17.42°。跟速误差差值区间 +0.0096 至 +0.0159 m/s。前轴正向临近限幅时长 18.95 → 5.15 ms，反向由 42.92 增到 54.74 ms。含失败行程平均 RMSE 为 0.1835 → 0.1925 m/s。

### 退出更稳，还是介入更久

| 192 次累计或加权指标 | Feedback | Settle |
|---|---:|---:|
| 每次介入平均时长，含判停截断 | 481 ms | 1,018 ms |
| 每回合恢复总时长均值 | 1.223 s | 1.341 s |
| 至少有一次自主退出的回合 | 168 | 97 |
| 同一有效窗口内再次介入次数 | 296 | 61 |
| 自主退出后 160 ms 内再次介入 | 129/380 | 2/130 |
| 因离开有效窗口强制结束 | 95 | 110 |

快速再介入是过早退出的一种迹象。减少退出机会同样会让次数下降。按 [诊断数据](results/stair_settle/diagnostics.json) 分两步检查承重稳定性。

1. 86 组双方都通过且都有可测退出的行程，分别取各自自主退出当拍起 8 帧。总轮载连续两帧均至少 56 N 时计算前轴承重份额的绝对变化，先在行程内平均，再等权跨行程平均。10.47 → 9.24 个百分点，差值区间 −2.27 至 −0.13 个百分点。重叠窗口按各次退出计算。两策略退出的实际位置和时机可以不同。
2. 在 Settle 有主动退出的 97 组中，[重新仿真](settle_diagnostics.py)核对首次退出前轮载完全一致。对齐退出后第 1 至 8 帧，比较关闭退出后修正和完整策略，保留两侧同时有支撑的相邻帧。承重份额变化仅 8.76 → 8.67 个百分点，差值区间 −0.62 至 +0.42 个百分点。总轮载不足 56 N 的帧占比 2.84% → 2.71%。这组对照不足以证明附加动作本身改善了承重。

### 消融与失败定位

[每个版本独立重跑 192 条](results/stair_settle/ablation.json)，未重训。下面的连续量只取五个版本共同通过的 168 条。

| 版本 | 通过 | 四级全主动且通过 | 速度 RMSE，m/s | 台沿冲量，N·s |
|---|---:|---:|---:|---:|
| 上轮 Feedback | 178 | 137 | 0.1559 | 162.91 |
| 本轮 Settle | 179 | 149 | 0.1691 | 132.73 |
| 恢复决策沿用上轮时机 | 181 | 144 | 0.1676 | 135.54 |
| 关闭退出后承重修正 | 179 | 149 | 0.1692 | 133.15 |
| 关闭恢复中新增动作修正 | 179 | 146 | 0.1564 | 157.71 |

新增翻倒 NL17、NL26、NL27、NL30、NL87、NV13、NV16 都只介入一次，持续 1.68–2.84 s，判停时还没退出。关闭恢复中新增修正可救回其中 6 次，但会损失其他成功，台沿冲量也回升。沿用旧时机能救回 NL30 和 NV13。下一步应比较短时实际推进与目标进度，结合俯仰是否收敛，学习何时减弱或重选恢复动作。需要用新样本验证，不能依据这批独立组改选权重。

## 其他能力和网页

[两端固定回归](results/stair_settle/regression.json)对照上次完整归档 `b0ebefa`。原生 45/45、网页 109/109，另用网页 Navigator 显式加载 Settle 的 48 组均通过。两端 5 m/s 平地指令实测巡航 5.0013 m/s，RMSE 0.00244 m/s。两端各 100 组人流全部到达停稳、零碰撞。11 cm 跳跃原生 183、网页 24 组均通过并落稳。固定回归与归档一致，不能外推为实车能力或 5 m/s 爬楼。

两端相同的 24 组标称跳跃中，平均全程估算电耗 689.46 J，瞬时峰值均值 3,459.85 W。相对功率分配改造前的 `6ba68d1` 降低 10.14% 和 29.75%。这部分收益沿用既有策略，属于仿真电机模型估计。

[网页版](GRIP_SETTLE_WEB.md)对照上轮 Phase。RS25、RS31、RS85、RS120 从翻倒恢复为四级全主动。独立 128 组通过 125 → 125，全主动 110 → 100。共同通过的 123 组台沿冲量 175.09 → 181.10 N·s。持续恢复到离开有效区的消融组能过 128 次，但全主动仍只有 101 次。网页控制和原生策略独立，首退诊断窗口分别为 200 和 160 ms。

## 复现与原厂外观回放

在仓库根目录按 [Mac 说明](README.md) 准备 MuJoCo、原厂本地模型、ATEC 资源和前端依赖并激活虚拟环境。只看已冻结策略可直接运行前两行。回放含 15 个旧失败、7 个历史保护、15 个独立组通过状态变化和 2 个共同通过的中位冲量变化案例。原厂网格和渲染文件保存在本机。

```sh
python -m d1_mac.settle_replay .mac-cache/settle-film --review --workers 2
open .mac-cache/settle-film/D1-Settle.html
python -m d1_mac.drive_server --open --route stairs_80 --stair-policy settle
```

重训会重写本轮结果目录。按顺序运行以复现选模、独立组和对齐诊断。网页权重另见[网页复现步骤](GRIP_SETTLE_WEB.md#复现)。

```sh
out=.mac-cache/settle
python -m d1_mac.settle_cases "$out" --workers 4
python -m d1_mac.train_settle "$out" --workers 6
python -m d1_mac.select_settle "$out" --workers 3
python -m d1_mac.select_settle "$out" --final --workers 7
for part in focus blind ablation
do
  python -m d1_mac.test_settle "$out" "$part" --workers 5
done
python -m d1_mac.settle_diagnostics --workers 3
python -m unittest d1_mac.test_feedback_control d1_mac.test_feedback d1_mac.test_phase d1_mac.test_drive_server d1_mac.test_drive_ui d1_mac.test_margin d1_mac.test_axle d1_mac.test_reserve d1_mac.test_settle
python -m d1_mac.drive_build "$out/site"
node d1_mac/test_settle_demo.mjs "$out/site"
python -m d1_mac.test_adaptive_regression "$out/regression" --reference b0ebefa --native-stair-policy settle --full-grip Settle --jump-savings --workers 4
```

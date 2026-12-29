# Span 实验记录

[主报告](../../SPAN.md) · [封存协议](../../SPAN_PROTOCOL.md) · [交接](../../SPAN_NEXT.md)

## 数据与边界

- [lock.json](lock.json) 记录正式测试前的 SHA-256、对照列表和上一轮的锁。主数据可用 `python -c 'from d1_mac.span_eval import check; check()'` 核对。网页、回放和探索性分析独立于选模。
- [diagnosis.json](diagnosis.json) 是复现 Prism 上轮 15 次未起跳碰撞得到的传感器日志，仅用于定位问题。[pilot.json](pilot.json) 是 43 条训练样本的刹车试验，同一批路线比较六种实现。可以用 [span_pilot.py](../../span_pilot.py) 复跑。ramp 为每个指令周期的减速量，0 表示原制动器，fade 表示俯仰角速度阻尼渐退。
- [train.json](train.json) 和 [train.npz](train.npz) 为训练动作和未来传感器读数，[cal.json](cal.json) 与 [cal.npz](cal.npz) 用于风险校准。起点无法到达的路线保留结局。可到达者有同一 tick、同一 87 维 x 的 7 个 runs。每个压缩文件的 paths 数组形状为路线数 × 7 × 24 × 24。无观测处为 NaN，训练与误差统计均按掩码处理。[stop_compare_train.json](stop_compare_train.json) 与 [stop_compare_cal.json](stop_compare_cal.json) 保存更换停车响应前后的第 6 号分支。只在训练子集选参数。
- [net.json](net.json) 是四种随机初始化的网络集合。[tree.json](tree.json) 是初版阈值树。[calibration.json](calibration.json) 是后小腿预警余量。[route.json](route.json) 是全程训练的对称扰动日志，[selection.json](selection.json) 保存两组各四个开发候选。[actor.json](actor.json) 和 [rule.json](rule.json) 是锁定的完整策略与同动作库规则。底层继承 Prism 的封存权重。
- [test.json](test.json) 与 [stress.json](stress.json) 保存 224 条独立路线的 13 组全程结果。[probe.json](probe.json) 与 [probe.npz](probe.npz) 是独立两障预测验证。[forecast.json](forecast.json) 为每条可决策路线所选动作与参考结果。
- [archive.json](archive.json) 为上轮 224 条逐项复现与新策略配对，[regression.json](regression.json) 为更早 636 条回归。停车使用 [brake.json](brake.json)、[pair_stop.json](pair_stop.json)、[old_brake.json](old_brake.json)。runs 是刹车后 2 秒或更早终止的原始记录，holds 是从相同状态再连续 4 秒的结果。统计用 strictStop，不能用仅前两秒的 success 代替。pair_stop 还要求高速越过首障。
- [summary.json](summary.json) 是通过率、双侧检验和共同高速通过路段的能量等配对统计，wins、losses 和 delta 均从 Span 角度计算。[review.json](review.json) 汇总预测、预警、制动和历史复核。[failures.json](failures.json) 列出所有 Span 失败，其他策略失误保留在各组原始文件。[diagnostics.json](diagnostics.json) 是补充描述性分析，包括同轨预警、风险转移及从训练集计算的动作差基线，不影响封存结论。
- [history.json](history.json) 与 [regression-platform.json](regression-platform.json) 属于保留技能。[replay.json](replay.json) 是原厂模型同步回放的复算记录。[web.json](web.json) 是本地浏览器和离线核验，[public.log](public.log) 记录公开站点实测。

## 记录格式

actions 是 Prism 的起跳历史，字段沿用 [Prism 说明](../prism/README.md)。plans 为 Span 每次选择的时点、阶段及动作号。tick 从 1 开始，指令时刻为 (tick − 1) × 20 ms。air、land、approach 为传感器驱动的相位或接近窗口。0 号保留原姿态，1 到 5 号是不同前后腿与轮速的反馈修正，6 号请求制动。安全保护可以独立触发。phase 由策略维护，不能当作真实离地或触地标签。

Span 的 pred 为 7 行 15 列，每行对应一个动作，列从 0 起。0 至 5 为两障高速完成、2 秒安全停稳、碰撞、翻倒、未起跳碰撞、后小腿低净空的估计概率。6 至 8 为完成时电量 J、最大倾角 rad、后小腿净空 m。9 为首障过中心达速且未撞首障，10 为第二跳已发起。11 至 13 为未来轨迹的最大绝对俯仰角 rad、最大绝对俯仰角速度 rad/s、末端前速 m/s。14 为排序分数，显示值保留七位小数。停车候选无完整跨障能耗标签，其能量和小腿数值不作为决策依据。不同消融仅保留实际选择。

每条预测的 24 帧间隔 120 ms。每帧 24 维依次为估计横滚、俯仰、偏航、三轴角速度、前向及侧向速度，随后按 FL、FR、RL、RR 各三个关节角及轮速。角度用弧度，角速度用弧度每秒，线速度用米每秒。训练及探针文件保存实际观测目标，可由相同 x 和网络重新生成全部候选预测。

bodyMin 为每道障碍在中心前后 0.88 m 窗内的最小前足、后足、前小腿、后小腿距离，左右取小。未到达时可能保留初始值，不能当作有净空。正式通过另查全身全程。端点能耗只在每对同时高速通过时用于比较。

# Pivot 数据索引

[独立协议](../../PIVOT_PROTOCOL.md) · [实验报告](../../PIVOT.md) · [交接](../../PIVOT_NEXT.md)

## 复盘与训练

* [before](before.json) 是复演的 53 条 Lever 失败记录。7 条未触发全部在后续障碍发生前足碰撞。部分在恢复交接时已有不足 1.4 m 的近距观测，部分在近距复核前估计速度或朝向偏差偏大。12 次翻倒中 11 次在恢复阶段，另 1 次在制动阶段。不得将回放中的真值传回控制器。
* [pilot](pilot.json) 是 48 条先导双障。与参考相比，单改空中轮速的完成数相同，翻倒从 1 增为 3，双方通过时平均少用 23.15 J。联合修正的程序 7 完成 37 条，参考 32 条。用它的控制方向初始化，先导数据不用于主检验。
* [halt](halt.json) 为 144 条接近制动训练，136 条到达匹配前缀。[braking](braking.json) 保存三动作岭回归。[init](init.json) 是循环初值。初值曾在固定双 11 cm 用例第二障未起跳，3.86 秒右前足碰撞。保留这一回归用例并单独核验。[stop_training](stop_training.json) 保存停车反馈训练与开发，含旧斜坡。[stopping](stopping.json) 是所选制动参数。
* [train](train.json) 保存 512 条双障的对称扰动和保持参考试验。[base](base.json) 是第一阶段模型。[match](match.json) 保留配对前缀及无法到达的记录。[crossfit](crossfit.json) 为四折预测。[critic](critic.json) 为五个收益网络。[calibration](calibration.json) 是阈值选择。[intermediate](intermediate.json) 是长程训练起点。
* [route](route.json) 为 160 条整程训练。[selection](selection.json) 包括两个控制器在 64 条开发路线的全部候选。[specialist](specialist.json) 是分阶段拟合与折外误差。[confirmation](confirmation.json) 是另 64 条开发路线的收益头比较。[alternate](alternate.json) 是未选中版。[actor](actor.json) 和 [rule](rule.json) 为正式权重，部署还需原参考控制器与估计器。[lock](lock.json) 为测试前封存清单。

## 测试与回归

* [test](test.json) 与 [stress](stress.json) 分别为 96 和 128 条，保存完整场景和各组实测终局。effects 是按拍的门控和动作修正，usage 依次为阶段总拍数、门为零、发出非零修正、可见且门为正。brake 项指接近阶段比较制动动作，stopTrace 是制动开始后的连续控制量。两者分别记录。动作与感知均有延迟，非零请求不代表电机必定达到目标。
* [summary](summary.json) 汇总配对检验和共同成功耗能。wins 和 losses 从 Pivot 视角记录。停车必须读取 strictStop，不能把 success 当作六秒停车成绩。[probe](probe.json) 按保持、逐拍反馈、最终决策排列，未到达分支点的记录无 runs。[review](review.json) 为故障、干预、历史增减及探针诊断。[intervals](intervals.json) 为按区间的门控输出。[attribution](attribution.json) 分解每组的新增和消除风险。[transitions](transitions.json) 为至少一组失败的路线对照。[failures](failures.json) 保留 Pivot 每条未通过路线及其他组通过情况。
* [brake](brake.json)、[pair_stop](pair_stop.json)、[old_brake](old_brake.json)、[old_pair_stop](old_pair_stop.json) 均同时保留 2 秒和续测至 6 秒的记录，未达到安全续测条件的也保留。[archive](archive.json) 逐项核对上轮 Lever 并复测 Pivot。[regression](regression.json) 是其余 1,084 条历史路线。
* [history](history.json) 和 [regression-platform](regression-platform.json) 是独立技能及平台验证。[web](web.json)、[公开站日志](public.log)、[回放数据](replay.json)、[本地媒体摘要](media.json) 用于核验模型、控制器与回放版本。视频仅是节选，主结论使用全部独立路线。

## 控制权诊断

[逐拍分解](authority.json)对常规、加压各前 32 条在相同传感器历史上分解瞬时动作请求。[原厂复演](forensics.json)详细追踪 Lever 旧档的 7 条新增通过和 14 条新增失败。旧 7 次未触发中 3 条整程救回，又新增 3 条。新失败中的 3 条区间门分别阻断 55、52、47 拍正的逐拍干预请求。stress22 连续 6 拍的后膝请求在限幅后没有产生直接增量。应区分读出的动作、限幅后的目标和物理接触，不宜据此调低保护门槛。

[verification](verification.json) 保存初值失败、最终感知验收和旧版单测日志。[decisions](decisions.json) 区分区间门、逐拍强度和接近制动选择，所有统计仅作封存后诊断。

# Lever 数据索引

[完整报告](../../LEVER.md) · [封存协议](../../LEVER_PROTOCOL.md) · [下一轮交接](../../LEVER_NEXT.md)

## 从模拟器到部署

1. [before.json](before.json) 是逐条复算的 46 条 Span 历史路线，只用于诊断。[pilot.json](pilot.json) 和 [timing.json](timing.json) 在同一批 40 条训练专用先导路线比较后腿、轮速和预压时机。两个文件的 0 号相同。
2. [train.json](train.json) 是 448 条双障路线，首次预压后 160 ms 的七个候选各跑一次，复查相同 tick 和 x。441 条能到达分支点，5 条提前进入停车、2 条提前碰撞。[cal.json](cal.json) 是独立预警校准流。[halt.json](halt.json) 是三动作制动训练流。每个阶段的无分支样本只保留实际结局。
3. [paired.json](paired.json) 保存五次初始化的参考与动作差网络，[direct.json](direct.json) 保存从头训练的直接预测对照。两者均含制动网络和配对模板。[calibration.json](calibration.json) 保存独立校准样本数和保守修正量。[tree.json](tree.json) 为初始阈值树及训练集固定残差。开发选模前的整程训练在 [route.json](route.json)，四组候选与全开发集结果在 [selection.json](selection.json)。
4. [actor.json](actor.json) 是正式权重，[rule.json](rule.json) 是正式调优规则。二者都依赖上轮冻结的 Span。调用 [lever_build.py](../../lever_build.py) 会打包完整依赖。控制器只读指令、本体和光学历史，上游分支监督、轨迹模拟与统计代码不进入控制环。
5. [lock.json](lock.json) 保存独立测试前各文件的 SHA-256，递归校验 Span 等底层版本。用 `python -c 'from d1_mac.lever_eval import check; check()'` 校验，不关闭断言。

## 复核顺序

- [test.json](test.json) 和 [stress.json](stress.json) 为独立常规与加压路线，含 17 种控制配置的原始轨迹摘要。[summary.json](summary.json) 逐项统计，wins、losses、delta 围绕 Lever 计算，common 只用双方共同完成的路线。停车统计请使用 strictStop。
- [probe.json](probe.json) 为固定首跳动作分支实验，[choices.json](choices.json) 是按实际观测在分支点给出的动作表。按同一上下文内候选 1 至 6 相对 0 的变化计算误差，然后等权平均上下文。训练及探针中每次只干预一跳，后续保持底层实时改选。整程评估每跳都重新选择。
- [archive.json](archive.json) 是上轮 224 条新旧配对，要求原版结果逐项一致。[regression.json](regression.json) 为更早 860 条复测。另有 [brake.json](brake.json)、[pair_stop.json](pair_stop.json)、[old_brake.json](old_brake.json)、[old_pair_stop.json](old_pair_stop.json)。停车 runs 为制动后 2 秒或提前终止记录，holds 是继续模拟 4 秒的结果。
- [review.json](review.json) 包含探针、预警、制动、历史和动作分布。[warnings_all.json](warnings_all.json) 和 [warnings_archive.json](warnings_archive.json) 为逐动作风险记录。[failures.json](failures.json) 包含全部 Lever 失败。[transitions.json](transitions.json) 列出独立集 Lever 失败或关键对照未通过的路线与逐臂结局，所有组原始失败保留在各自 runs 中。
- [history.json](history.json) 与 [regression-platform.json](regression-platform.json) 为保留技能复跑。[replay.json](replay.json) 为原厂模型同步回放复核。[web.json](web.json) 为浏览器与离线部署核对，[public.log](public.log) 是公网验收记录。

## 字段说明

actions 记录底层起跳与 Prism 复测。plans 是 Span 的参考提议，含基于原动作的预测，不能当成 Lever 的实测未来。effects 是实际新增决策。tick 从 1 开始，对应命令时刻为 (tick − 1) × 20 ms。index 是当前分支所选的动作编号。部分对照不保存预测矩阵。

- load 干预的 pred 有 7 行，每行 17 列，按 0 开始索引。0 至 2 为前足、后足和后小腿最小净空 m，3 为恢复代价，4 至 6 为下一跳启动、两障高速成功及危险终止概率，7 是相对 0 号的电量差 J。8 和 9 是后足和后小腿低于 20 mm 的风险，10 是选项分数。11 和 12 是经保守校准的后足和后小腿下界 m。13 为下次启动相对当前决策的时长 s，14 为下次启动速度 m/s，15 是下一障后足净空 m，16 为未触发碰撞风险。部分连续量只在未来事件存在时可测，条件估计不得当成保证。
- brake 是接近时比较继续、减速、主动停止。pred 的 3 行依次是上述动作，4 列为高速完成概率、两秒停稳概率、危险终止概率和分数。option 为最终执行的底层选项。停止会放弃通关，原安全保护仍能独立接管。危险终止包括碰撞、翻倒、未停稳。
- 分支 feedback 每隔 120 ms 采集，最长 2.88 秒。每帧依次为估计横滚角、俯仰角、横滚及俯仰角速度、前速、四个膝角及四轮角速度，角度用弧度，每组顺序均为 FL、FR、RL、RR。缺测不插值。gaps 或 bodyMin 分别为每障前足、后足、前小腿和后小腿最小间隙，左右取小。未到达时可能保留初始值，分析按[可测条件](../../lever_fit.py)屏蔽。判定通过另行审核全身全程。

## 开发阶段的失败

`first_*.json` 保留 20 维制动输入导致大量误停的首次开发试验。第二次仅修改制动输入和制动树训练，学习权重与正式版共用 paired、direct、tree，整程参数和开发记录见 `second_*.json`。dev_reference 是同一开发集上的两项历史参照。详见[协议修订记录](../../LEVER_PROTOCOL.md)。这些试验使用同一批训练、开发路线，没有额外独立测试资格。

[diagnostics.json](diagnostics.json) 补充历史漏报逐条核验、新集预测停车反事实、共同能量样本和动作变化方向比较。[表格生成](../../lever_tables.py)只读取存档。排位及方向的分母是满足条件的同一状态动作对，统计时每个可评状态等权。

[probe_audit.json](probe_audit.json) 为事后解释，列出独立探针所有动作相对参考的实际和预测变化，以及所选动作相对参考的打分贡献。见 [复算脚本](../../lever_probe_audit.py)。

[changes.json](changes.json) 记录不同选择器改变轮腿序列的路线、旧版空中预警、新集所有停车与未触发碰撞。由 [lever_changes.py](../../lever_changes.py) 事后生成。[media.json](media.json) 保存本机影片、交互页、离线驾驶包和截图的字节数与校验值。

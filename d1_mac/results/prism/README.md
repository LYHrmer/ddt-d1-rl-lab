# Prism 数据索引

[主报告](../../PRISM.md) · [验收协议](../../PRISM_PROTOCOL.md) · [交接](../../PRISM_NEXT.md)

- [lock.json](lock.json) 保存打开新测试前的 SHA-256 摘要、比较组及制动组。上轮 Vault 锁递归校验更早的训练输入和控制代码。
- [pilots.json](pilots.json) 保存两次先导试验的候选参数、轮速修正截止相位及逐次失败。两次共用同一批 40 条路线，与后续数据分离。[train.json](train.json) 包含实际训练的两个观测向量和十个候选各自的接触、速度、最低间隙、恢复、电耗与结局。缺少 runs 表示到不了决策点。
- [net.json](net.json) 与 [short.json](short.json) 为五个训练种子的完整与短历史集成。[reference.json](reference.json) 与 [observer.json](observer.json) 是独立的 Keel 参考动作数据和旁路模型。旁路不参与驾驶。
- [rules.json](rules.json) 是阈值表拟合记录。[route.json](route.json) 保存两种策略的全程回报搜索，[selection.json](selection.json) 保存开发选择。[actor.json](actor.json) 与 [rule.json](rule.json) 是正式模型，均建立在封存的 Vault 底层控制器上。
- [test.json](test.json)、[stress.json](stress.json) 为正式独立全程试验。[probe.json](probe.json) 与 [counterfactual.json](counterfactual.json) 为单独的十动作复核。旧 Vault 224 条在 [archive.json](archive.json)，早期 112 与 300 条在 [regression.json](regression.json)。[brake.json](brake.json) 与 [old_brake.json](old_brake.json) 分列新旧保护和延长静止记录。
- [summary.json](summary.json) 汇总配对统计。wins 和 losses 均以 Prism 为主体。common 只含配对共同高速成功样本。[review.json](review.json) 核查低净空误报漏报、同一道动作风险转移、历史修复与退化。[legacy_detection.json](legacy_detection.json) 保留旧双频逐事件预测。[failures.json](failures.json) 列出 Prism 失败和该路线其他通过者。单臂回归不填对照。
- [history.json](history.json) 与 [regression-platform.json](regression-platform.json) 属于保留技能。[replay.json](replay.json) 为本地原厂模型同步回放复算记录，无网格。

## 字段

每条路线 runs 中 actions 按起跳顺序排列。early 为预压首帧，decision 为 160 毫秒后。index 从 0 开始，0 为继续 Vault。Prism 的 pred 每行是一个动作。0 到 3 列依次为前足、后足、前小腿、后小腿的期望最低净空，4 是恢复代价，5 为预测单障电耗，6 到 9 是相应部位净空低于 20 mm 的概率，10 为失败概率，11 为选动作的评分，12 到 15 是上述四路的 15% 分位。评分取最大值，显示值保留八位小数。各对照不要求输出完整预测表。

所有物理距离单位为米。bodyMin 是四部位的事后窗口测量，wheelMin 取前两项。未走到的障碍可能保留初始化上限。正式通关使用全身全程检测。energy 和 joules 单位为模拟电池焦耳，碰撞提前终止时的能量不可当作节能收益。所有命令使用相同传感器和关节执行边界。

[diagnostics.json](diagnostics.json) 是在主协议之外补充的描述性分析。对同一独立单障场景，第 1 至 9 项分别减第 0 项，只用两者均可观测的通道。zeroMAE 表示假设动作没有影响的平均绝对误差。共享同一个场景的多个差值不能作为独立样本做显著性检验。[web.json](web.json) 记录本地网页、断网离线版、传感器重放和工件摘要，网页未纳入原生盲测封存。

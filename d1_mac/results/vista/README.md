# Vista 数据

- [协议](../../VISTA_PROTOCOL.md)与 [封存清单](lock.json)定义数据边界。执行 `python -m d1_mac.vista_eval lock` 校验。
- [同状态动作](pairs.json)、[电机参考搜索](motor_search.json)、[初次拟合](fit.json)、[重新拟合](refit.json)、[开发选择](selection.json) 只涉及训练、开发数据。
- [空间决策器](spatial.json)、[循环初值](warm.json)、[PPO](ppo.json)、[各轮开发结果](ppo_dev.json)、[最终模型](actor.json)、[调优规则](rule.json)。部署只导出停车头、制动回归、连续运动网络和原传感器控制栈所需参数。
- [常规](test.json)、[压力](stress.json)、[首障制动](brake.json)、[连续制动](pair_stop.json)、[配对汇总](summary.json)。刹停看 strictStop。常规与压力路线看 fast。
- [上轮回归](archive.json)、[更早越障](regression.json)、[旧单障刹停](old_brake.json)、[旧双障刹停](old_pair_stop.json)、[失败](failures.json)、[转移和动作测量](review.json)。
- [历史 72](history.json)、[稳定平台](regression-platform.json) 独立于新高速试验道。原厂几何和本地播放器不放入仓库。
- [动作变化与实际离地](effects.json)、[传感器与平台检查](verification.json)、[同阶段平均动作](means.json)、[补充封存](feedback_lock.json)、[补充双障对照](feedback.json)。补充诊断独立列出，未用于选模型。

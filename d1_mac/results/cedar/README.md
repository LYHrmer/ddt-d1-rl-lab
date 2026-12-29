# Cedar 可复核记录

[实验报告](../../CEDAR.md) · [封存协议](../../CEDAR_PROTOCOL.md) · [下一轮交接](../../CEDAR_NEXT.md)

| 文件 | 用途 |
| --- | --- |
| [before](before.json) | 上轮 45 条失败逐条重放。含最后的传感、动作和撞击诊断，未加入拟合 |
| [predict](predict.json) · [init](init.json) | 20 ms 后编码器等效零力矩点拟合、验证和确定性起点 |
| [train_policy](train_policy.json) · [train_short](train_short.json) · [train_rule](train_rule.json) | 40 轮完整、短回报与受限固定反馈训练。记录每回合成败、回报、探索、轨迹摘要及每轮训练后权重 |
| [update_check](update_check.json) | 首批 40 个回合独立复演与三组更新复算 |
| [selection](selection.json) · [actor](actor.json) · [short](short.json) · [rule](rule.json) | 64 + 32 开发结果和各自选定的增量模型。还需保留基础技能权重 |
| [lock](lock.json) | 训练、评估输入、代码、协议和历史封存链的 SHA-256 |
| [test](test.json) · [stress](stress.json) | 96 常规 + 128 压力，逐条场景和 22 组全程闭环实测 |
| [summary](summary.json) · [review](review.json) | 配对比较、双侧精确检验和 Holm 校正、共同完成电耗、门变化、真实离地、力矩、停车和历史 |
| [probe](probe.json) | 96 条同前缀双障短窗口干预，独立于主评估 |
| [failures](failures.json) · [transitions](transitions.json) · [attribution](attribution.json) | 所有正式 Cedar 未达标场景、各组出现失败的独立路线、成败变化及风险转移 |
| [stop_diagnosis](stop_diagnosis.json) | 封存后补充的预测停车诊断，含实测光学、离线定位及停车读出下界。未参与模型选择 |
| [brake](brake.json) · [pair_stop](pair_stop.json) · [old_brake](old_brake.json) · [old_pair_stop](old_pair_stop.json) | 单障与越一停二，前 2 秒及连续追加 4 秒分列。最终只取 strictStop |
| [archive](archive.json) · [regression](regression.json) | 224 条 Pivot 原场景逐项对照、1,308 条更早场景复跑 |
| [history](history.json) · [regression-platform](regression-platform.json) | 原技能 72 条存档、原生与网页专项 |
| [servo](servo.json) · [verification](verification.json) | 传感总线脱离仿真器复演及自动化测试 |
| [web](web.json) · [public.log](public.log) | 本地 Chrome、离线和公开站点记录 |
| [replay](replay.json) · [media](media.json) | 同步回放记录和本地媒体校验值，完整媒体用[复算步骤](../../CEDAR.md#复算)生成 |

## 记录口径

* 主判据 `runs[策略].fast`，必须同时满足整程和每一障的原验收条件。`passed` 只代表抵达。`wins` 和 `losses` 从 Cedar 角度读。每个比较的 `common` 分母单独计算。`states.veto` 不能作为越障通过。
* `effects` 为每八拍、首尾及门和状态切换处的稀疏记录。`usage` 统计每一拍。`stages` 的四列依次是总拍、运动门关闭、有效修正、光学轨迹可用且有修正。`split` 是前后大腿、前后膝、前后轮修正差和左右膝差非零的拍数。完整动作可从场景和权重确定性重放。
* `audit[策略].stats` 共 11 行，依次为原始请求、请求被屏蔽、目标有变化、变化后超过预测力矩、参考本已超过预测力矩、有后续拍可核验的目标变化、首个伺服脉冲改变、五脉冲中至少一个改变、全部饱和脉冲、达到 1% 和 5% 额定限幅的改变量。列顺序为左前、右前、左后、右后，各含髋、大腿、膝、轮。饱和以 4 ms 为单位，其余以单电机每 20 ms 为单位。左右分配和叠加可能抵消，原始请求和实际目标按各自阈值统计。
* `audit[策略].flight` 按已启动跳跃记录离地起始样本与持续样本数，单位 2 ms，空值代表没有匹配的持续腾空。`probe.runs` 顺序为关闭、全开、网络重算。不能将探针中的成功计入主成绩。
* 所有公开路线今后只作回归。若要新一轮独立检验，先换随机流，训练和开发完成后再冻结。

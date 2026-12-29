# Vault 结果索引

[实验协议](../../VAULT_PROTOCOL.md) · [报告](../../VAULT.md)

- lock.json 记录独立测试前的文件摘要。actor.json、gap.json 和 Keel 的冻结权重一起构成控制器。rule.json、shared.json 是两种重训对照。
- returns.json 保存净空模型的训练样本和回报，crossfit.json 是整条训练路线分组的六折验证。training.json 保存增量策略训练的场景下标与正反扰动回报。candidates.json 是原始开发候选，selection_*.json 包含各组最优开发候选及基于净空差值的两个补充候选。
- invalid_shared.json 是独立测试前被单元测试拒绝的错误共享训练记录及原始指纹。摆腿系数曾使用不同的尺度，未能保持严格绑定。该训练结果不得用于比较。正式版本的共享轴从初值重训，成对扰动前和更新后均验证相等。
- test.json、stress.json 是独立通过率试验，brake.json 是单列的独立制动试验，旧路线复测为 archive.json、regression.json、old_brake.json。制动扩展观测保存在 hold 中。history.json 和 regression-platform.json 归属于旧技能。
- summary.json 汇总配对比较与净空预测。review.json 比较每条旧后足碰撞与整程结果，index 为从零开始的横障编号。failures.json 为 Vault 失败清单。单臂回归的 otherPassed 留空。replay.json 记录同步回放与原厂装配校验，不含网格。
- gap、wheelMin、gaps、revised 和实际回报距离单位为米。gaps 和 revised 为预压开始和最后一次修正时预测的 Keel 参考动作余量。wheelMin 是所执行策略的轮端物理间隙，只用于事后评分。未走到的横障可能保留截断上限。主判定还要求全身几何正净空和无接触。预测误差以执行 Keel 的轨迹评分，未完成且未接触的轴不计，缺失值不作零处理。

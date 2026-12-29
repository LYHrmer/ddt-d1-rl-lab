# Keel 数据说明

[报告](../../KEEL.md) · [预定协议](../../KEEL_PROTOCOL.md)

- lock.json 保存开启独立集前的文件指纹，并校验上轮 Axis 封存。training、candidates、actor、shared、rule 分别记录训练、开发选模、最终增量、重训共享和调优固定公式。增量权重需配合已有 Flux 和底层姿态库。
- test、stress、brake 是新独立集。old_brake、regression、history、regression-platform 属于旧场景复测。summary 保存按路线配对的统计。failures 收录 Keel 的 35 次新越障和 27 次旧越障失败。旧越障只有单臂，otherPassed 为空不代表其它版本也失败。
- 预测比较只读 audit.json。逐路线原始 forecastMAE、forecastCount 有跨障目标切换问题，保留仅供复算。audit 先在相同接受帧上预测，再由离线评分匹配运动目标。medianRMSE 两行依次为惯导和融合。mae 两行依次为 0.30 和 0.56 秒，列依次为静止假设、Flux 和 Keel。距离单位为米。
- hold 是同一物理状态继续 4 秒后的制动检查。drift 和 spectrum 仅用于开发诊断。impacts 是独立结果冻结后的接触分析，步长 2 ms。extendStep 表示相应轴进入伸展相位的命令时刻。delayedGap 仅记录在 20 ms 后尚未接触的采样，缺失无数值含义。
- replay 保存同步回放选择、评分和装配校验信息，不含原厂网格。报告中列有重新生成命令。

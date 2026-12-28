# D1 Tack Trim 交接

先看 [实验报告与复现命令](TACK.md)、[独立集配对表](results/tack_trim/combined.json)、[逐条失败](results/tack_trim/failures.json)和[四条回归失败的动作复跑](results/tack_trim/diagnostics.json)。[在线试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/tack-start.html?route=nav_hub&challenge=tack&stairPolicy=tack&build=97de91a)发布的是由开发集选出的追加版。以 [Tack](results/tack/lock.json) 和 [Trim](results/tack_trim/lock.json) 两份锁为准。保持封存源文件、数据、原低层控制和验收不变，新实验另建模块和目录。

- 72/72 和 64/64 保持。旧 296 路线 Reef Flex 282、Tack 293、Trim 292。旧 14 次碰撞中 13 条恢复，1 条变为卡停，新增 3 次碰撞。上轮 192 分别为 184、189、187。新增复测与制动轨迹有效，延长制动在开发集提高 2 条，在三组大样本上分别少过 1、2、1 条。
- 本轮独立常规与外推分别为 126/128、56/64，合计 182/192。规则 175，matched 176，首次锁定 185，锁慢 184，去主成本 183。相比规则的配对检验 p = 0.09375，共同成功平均少耗 0.76%，能耗差区间跨零。独立集 10 次碰撞中 7 次是相机与墙。前足碰横障为零，后小腿碰横障两次。
- 本轮独立集从此仅供回归。不得按其结果直接换用 open、重调阈值或宣称节能。扩充全新的训练族，重点覆盖长侧墙、早到的对侧墙、窄走廊与回切后紧跟低横障。把第一帧计划作为候选，与第二帧估计及当前运动状态联合比较，训练何时保持原计划。将第三次修正的后果回传到选侧和动作价值。单独评估无制动、无复测与无成本，保留 matched、open、crawl。在新种子上按镜像族报告配对差与能耗。另建传感噪声测试。
- [历史 17 组回放摘要](results/tack_trim/replay17.json)和[精选 9 组](results/tack_trim/replay.json)含相同初态的对照。浏览器支持断点续传和离线包。原厂模型 11 STL 和 XML 保留本机，勿将模型本体、构建缓存或离线包提交 Git。源码与权重走 main，网页走 gh-pages。重新构建时复测下载受损、断点恢复、冷启动、缓存和完整试跑。
- Python 测试覆盖两个阶段的分组、指纹、逐条日志、复用、验收、原生与 JavaScript 决策一致性以及诊断。模拟接触与地形标注仅作评分。D435 为模拟理想深度，运动状态使用理想 IMU 和积分里程，需另行验证真实传感误差。

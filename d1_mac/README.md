# D1 在 Apple 芯片 Mac 上的轻量 PPO 训练

> **[D1 Kite · 连续轮腿与均值替换实验](https://lyhrmer.github.io/ddt-d1-rl-lab/kite-start.html?route=nav_hub&challenge=kite&stairPolicy=kite&build=80863b9)** · [报告](KITE.md) · [协议](KITE_PROTOCOL.md) · [交接](KITE_NEXT.md)
>
> 原厂 D1 仿真，每 20 ms 直接生成前后轴目标。独立越障 160/224，隐状态分组均值 133、调优固定规则 161、Vista 166、直接预测 176。保留为可选研究车道，稳定版不变。首次载入原厂模型可能较慢。

> **[D1 Vista · 连续轮腿控制实验](https://lyhrmer.github.io/ddt-d1-rl-lab/vista-start.html?route=nav_hub&challenge=vista&stairPolicy=vista&build=9b24fb1)** · [实验报告](VISTA.md) · [复现与交接](VISTA_NEXT.md)
>
> 原厂 D1 模型。新独立集 162/224，固定规则与 Pivot 各 168，直接预测 174。模型能改变实际离地与轮腿动作，但未超过基线。保留为可选实验，默认稳定技能不变。

> **[Orbit · 四动作离线强化学习与陌生地形消融](ORBIT.md)**　[在线试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=orbit&stairPolicy=orbit&v=e2e69bc36381&build=51716707)。原生用 `--stair-policy orbit`，上轮对照用 `--stair-policy sense`。新策略在随机三段组合中提高了相对上轮的完成率，和调参规则共同完成 68/72 条。

> **[Sense · 模拟电流、编码器和 IMU 估计轮载](STAIR_SENSE.md)**　用 `--stair-policy sense` 启用分层运控，`--stair-policy delta` 对照上轮。新连续赛道全程只给速度，完成 46/48 趟。原生 5 m/s 巡航、183 次跳跃、100 次人流导航通过，固定地形 39/40。详见[交叉验收](SENSE_REGRESSION.md)和[网页试驾](GRIP_SENSE_WEB.md)。

> **[四级 8 cm 台阶 · 同状态反事实价值、牵引不确定性和连续动作](STAIR_DELTA.md)**　原生用 `--stair-policy delta` 试验，用 `--stair-policy chain` 复测上轮。两批新行程通过率 89.58% → 92.19%，全主动 79.43% → 78.13%。附六组 3D 回放和两条单次动作替换对照。[网页试驾 AD60](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AD60&stairPolicy=delta&v=946b9f7c6bcd&build=93f75de3) · [网页实验](GRIP_DELTA_WEB.md) · [固定回归](DELTA_REGRESSION.md)

> **[四级 8 cm 台阶 · 连续三步动作价值和前轴有效牵引预测](STAIR_CHAIN.md)**　用 `--stair-policy chain` 体验前后轴轮速与驱动扭矩分配，`--stair-policy blend` 复现上轮。BL56、BV38 恢复四级全主动，两批新行程通过率 94.01% → 90.89%，四级全主动率 79.69% → 76.82%。附六组原厂外观 3D 对照、同状态动作比较和四项消融。[网页试驾 AC41](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AC41&stairPolicy=chain&v=d1a6bfb08837&build=a49d66ccd) · [网页训练](GRIP_CHAIN_WEB.md) · [跨任务回归](CHAIN_REGRESSION.md)

> **[四级 8 cm 台阶 · 自适应时间尺度与牵引价值](STAIR_BLEND.md)**　使用 `--stair-policy blend` 试驾，`--stair-policy horizon` 对比上轮。含 HL0、HV36 和四条独立行程的原厂外观 3D 回放生成命令。原生两批新工况通过率 94.53% → 93.49%，四级全主动率 80.47% → 82.29%。[网页试驾 AB93](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AB93&stairPolicy=blend&v=a8e55a4aeb8c&build=c44896d) · [网页实验](GRIP_BLEND_WEB.md) · [巡航、地形、人流与跳跃](BLEND_REGRESSION.md)

> **[四级 8 cm 台阶 · 多时间尺度动作价值学习](STAIR_HORIZON.md)**　用 `--stair-policy horizon` 查看 400 ms、1.2 s 和整程的动作估值。`conditional` 复现上一轮，`horizon-active` 比较优先全主动的候选。附 CV64、L33 和四组新工况的同步 3D 回放生成命令。两批原生新工况合计通过 353/384，低于上轮的 356/384。[网页试驾 HZ5](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=HZ5&stairPolicy=horizon&v=023b9916ee17) · [网页结果](GRIP_HORIZON_WEB.md) · [巡航、地形、人流和跳跃回归](HORIZON_REGRESSION.md)

> **[四级 8 cm 台阶 · 条件动作价值学习](STAIR_CONDITIONAL.md)**　用 `--stair-policy conditional` 让原生推进模型根据髋膝动作选择前后轴分配，`conditional-raw` 去掉整程参数校准，`balanced-value` 复现上轮。附 CV64 八种动作及三条独立工况的原厂 3D 对照。[网页试驾 CQ55](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=CQ55&stairPolicy=conditional&v=63de5e34f447) · [网页结果](GRIP_CONDITIONAL_WEB.md) · [直行、地形、人流和跳跃回归](CONDITIONAL_REGRESSION.md)

> **[Mac 原生驾驶 · 姿态与推进动作价值](STAIR_SPLIT_VALUE.md)**　启动时加 `--stair-policy balanced-value` 查看两项分数和各自的选择。用 `split-value` 对比首版，`effect` 复现上轮，`settle` 复现两套新模型的基础控制。附同一状态下四种恢复动作的离线对照页生成命令。

> **[本末科技 D1 · 四级 8 cm 台阶恢复效果实验](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=RE96&stairPolicy=effect&v=42507d23b6f2)**　按住 W 复现 RE96，切换「上轮实验」从起点比较。原生策略修复 V12 等 7/8 个历史翻倒，独立通过 181 → 173/192。共同通过时跟速改善，台沿冲量变化不明确。网页版独立通过 123/128 持平，全主动减少。新版可选，原默认策略保留。[训练、消融与 3D 回放](STAIR_EFFECT.md) · [网页实验](GRIP_EFFECT_WEB.md) · [上轮原生](STAIR_SETTLE.md) · [上轮网页](GRIP_SETTLE_WEB.md) · [11 cm 跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=nav_hub&challenge=leap&v=42507d23b6f2)

> **[11 cm 跳跃功率对照](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapPower&v=f61af14cfc01)**　选择侧视并点「试跑」，切换「11 cm · 早期策略」复跑。24 组标称仿真中，平均瞬时峰值下降 29.7%，全程电耗下降 9.6%，最小净空减少 8.8 mm。[低附着四级 8 cm 台阶](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=low&v=116590763ccb)按住 W 驾驶。原生随机扰动通过率从 53/80 提高到 73/80。[跳跃训练与回放](JUMP_POWER.md) · [楼梯难例与失败边界](GRIP_STAIRS.md)

> **[D1 鲁棒节能试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&costMode=robust&navPeriodMs=60&v=f316ecac76d8)**　点「试跑」，切换「低峰值」「平均电耗」「上轮电耗」从同一起点复跑。所有读数均为未标定的仿真估计。[训练、消融与跨域测试](NAV_P0.md) · [电机模型](P0_MOTOR.md) · [上一轮电耗](NAV_ENERGY.md) · [越障动作](NAV_LINKS.md)

> **[相机自主越障 · 11 cm 横条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=b70c3d0423c4)**　点「侧视」和「试跑」，观察 D1 测量横条、选择动作并落地。可切换到[旧手工动作](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapManual&v=b70c3d0423c4)或[落区受阻](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapBlock&v=b70c3d0423c4)。封闭仿真试验道中，24 组未参与训练的 11 × 4 cm 横条均跳越到达。[训练方法、逐次数据与适用范围](NAV_LEAP.md)

> **[110 × 70 米换乘枢纽](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)**　[5 cm 横条跳越](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=jump&v=4263e307f81e) · [同场绕行](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=detour&v=4263e307f81e) · [13 人前后交汇](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rear&motionSeed=106&localMode=density&v=4263e307f81e) · [仿真结果与适用范围](NAV_MARGIN.md)。在跳越页点「侧视」和「试跑」查看起落。原有 5 cm 标定动作保留作对照。行人场景继续使用避让。

> **[地铁站自主调速 · 12 人交汇 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=peak&motionSeed=106&localMode=density&v=4263e307f81e)**　点「试跑」看 D1 判断前向占用和风险。保留种子，切换「PPO 人流避让」和「PPO 自适应车速」对比。还可以试 [8 人双向横穿](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=dense&motionSeed=42&localMode=density&v=4263e307f81e)。[训练、同场对照与边界](NAV_DENSITY.md)

> **[地铁人流避让 · 高峰 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rush&motionSeed=106&localMode=people&v=4263e307f81e)**　点「试跑」穿过站厅。关闭「行人避让」可观察 D1 如何应对继续前进的行人。保留种子，切换「PPO 动态避障」和「PPO 人流避让」对比两轮策略。[训练、消融与逐次结果](NAV_PEOPLE.md)

> **[D1 动态避障 · 随机试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=random&motionSeed=42&localMode=motion&v=4263e307f81e)**　点「试跑」看 D1 避让移动搬运车，点「换一组」可重抽车流。也可直接试 [双车交错 #42](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=traffic&motionSeed=42&localMode=motion&v=4263e307f81e)，切换静态、动态 PPO 对比。[训练与同场评测](NAV_MOTION.md)

> **[D1 相机避障 · PPO 试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&localMode=ppo&challenge=center&v=4263e307f81e)**　点「试跑」绕过全局地图上没有的临时箱。还可以试 [Q-learning 全局选路与 PPO 双箱转弯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&method=qlearn&localMode=ppo&challenge=transfer&v=4263e307f81e)。[训练、实测与局限](NAV_PPO.md)
>
> **[强化学习导航 · 与 A* 同图对比](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=rl&method=qlearn&v=4263e307f81e)**　点选目的地，切换 Q-learning 和 Expected SARSA，再点「沿所选路线出发」。[训练方法、400 组新起终点和仿真记录](NAV_RL.md)
>
> **[换乘枢纽 · 对比路线](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)**　110 × 70 米，10 个预设目的地、14 处起伏路面。在同一起点和目标间对比 8 种规划方式，或从「试走路面」选择门槛、盲道、减速带等 7 类地形。[传统规划的 144 次导航记录](results/nav/hub.csv)
>
> **[原站厅点选导航](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav&v=418097696234)**　点击地图空地，D1 自动绕行、减速和停车。可先选「A 东厅」，途中再点「C 南厅」换目标。Mac 双击 `run_nav.command` 默认打开新枢纽和原厂外观模型。[原理与仿真验证](NAVIGATION.md)
>
> **越野试驾**　[变速错台 #56123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_56123_split&v=5241b85869e3) · [复合道 #52101 · 0.6075](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6075&v=5241b85869e3) · [0.6175](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6175&v=5241b85869e3) · [0.6325 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6325&v=5241b85869e3) · [变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)
>
> 在网页保留预设速度，按住 **W**。看第四块松石后的航向和后轴承重，再看错台上最慢一秒的推进距离。[难例训练与独立评估](FLOW.md) · [五组原厂 3D 对照](results/flow/replay/D1-Flow.gif) · 在 Mac 双击 `run_flow.command` 逐帧回放。
>
> **上轮路线**　[复合道 #52101 · 0.58 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_058&v=5241b85869e3) · [0.62 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_062&v=5241b85869e3) · [错台 #54122](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54122_split&v=5241b85869e3) · [错台 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_split&v=5241b85869e3) · [复合道 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_cross&v=5241b85869e3) · [变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)
>
> 保留预设速度，按住 **W**。#52101 的两次失稳来自 Mac，网页的三次卡点来自 #54122 和 #54123。[跨速度训练与未解决工况](RANGE.md) · [六组原厂 3D 对比动图](results/range/replay/D1-Range.gif) · 双击 `run_range.command` 逐帧查看。
>
> **历史路线**　[复合越野道 #52101](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101&v=5241b85869e3) · [变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)。保留预设速度，按住 **W**。看第四块松石前的轴间承重变化，再看错台减速后的俯仰峰值。
>
> [连续承重、姿态恢复与配对评估](SUPPORT.md) · [原厂模型 3D 新旧对照](results/support/replay/D1-Support.gif) · 在 Mac 双击 `run_support.command`，逐帧查看三组回放。
>
> **历史路线**　[变速复合道 #50123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_50123&v=5241b85869e3) · [低速起步错台 #48131](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48131_slow&v=5241b85869e3)。保留预设速度，按住 **W**。两条路线分别从 0.67 和 0.52 m/s 起步，行驶中自动变速。
>
> [变速时机、承重切换与两端评估](TEMPO.md) · [原厂模型 3D 对比动图](results/tempo/replay/D1-Tempo.gif) · 在 Mac 双击 `run_tempo.command`，逐帧比较两次历史卡点。
>
> **历史路线**　[变速错台 #48131](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48131&v=5241b85869e3) · [复合越野道 #48108](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48108&v=5241b85869e3)。保持预设速度，按住 **W**。错台在 0.68 与 0.52 m/s 之间自动切换，复合道保持 0.60 m/s。
>
> [前轮时机和承重切换训练](STRIDE.md) · [两次卡点的原厂模型 3D 对照](results/stride/replay/D1-Stride.gif) · 双击 `run_stride.command` 在 Mac 回放原生仿真和网页端轨迹。
>
> **试驾 D1**　[复合越野道 #43202](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_43202&v=5241b85869e3)（0.68 m/s） · [低速错台 #43202](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_43202_slow&v=5241b85869e3)（0.52 m/s） · [错台 #44111](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_44111&v=5241b85869e3)（0.60 m/s）。打开后按住 **W**。
>
> [变速与错台训练报告](RELAY.md) · [两版策略 3D 对照动图](results/relay/replay/D1-Relay.gif) · 双击 `run_relay.command` 在 Mac 上切换三组历史失败和一组行驶中变速的回放。
>
> [平地直线 5 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=flat&v=5241b85869e3) · 前进滑条调到 **5.00**，按住 **W**。松键后约 5.5 m 停稳。仅平地仿真放宽轮电机限幅，高速混合路线维持 2.20 m/s。
>
> [重跑 #44112 复合越野道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_44112&v=5241b85869e3) · 保持 **0.60 m/s**，按住 **W**，观察前轮触地后怎样修正后轮抬腿。[训练和速度实测](TRACTION.md) · [双车 3D 动图](results/traction/replay/D1-Traction.gif) · 双击 `run_traction.command` 在 Mac 上回放。
>
> [驾驶 20.6 m 复合越野道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_cross&v=5241b85869e3) · 保持 0.60 m/s，按住 **W**，观察 D1 四条腿怎样分别应对松散石阵、左右错台和交替横坡。[训练报告](QUAD.md) · [双车 3D 动图](results/quad/replay/D1-Quad.gif) · 双击 `run_quad.command` 在 Mac 上回放。
>
> [在线驾驶本末科技 D1](https://lyhrmer.github.io/ddt-d1-rl-lab/?v=418097696234) · 在 43 个场景里选[碎石波浪道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=fusion_trail&v=418097696234)或[起伏山脊道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=fusion_ridge&v=418097696234)，按住 **W** 自动绕障、过坡和爬阶。新道长 30.9 m 和 36.9 m，宽 5.6 m。[操作说明](DRIVE_WEB.md)
>
> [四级 8 cm 与长场地训练](SUMMIT.md) · [#30211 双车对照](results/summit/replay/D1-Balance.gif) · 双击 `run_summit.command` 生成三组原厂 3D 回放。#30211 末级后轮有效离地从 2 ms 提高到 100 ms，俯仰峰值从 20.91° 降至 16.37°。
>
> [7 和 8 cm 难例训练](RECOVERY.md) · [#28704 双车动图](results/recovery/replay/D1-Recovery.gif) · 双击 `run_recovery.command` 播放原厂模型。Mac 独立布局 7 cm 全主动 22/32 → 32/32，8 cm 通过 32/32、全主动 31/32。网页轻量版另行评估。
>
> [上一轮统一策略与五组对照](FUSION.md) · [原厂外观双车动图](results/fusion/replay/D1-Fusion.gif) · [5–8 cm 新布局实测](results/fusion/fresh.json) · 双击 `run_fusion.command` 回放。新布局 80 次全程通过，75 次四级全主动，另有两例早期压力测试未完成。
>
> [三轴速度策略与对照试验](VECTOR.md) · [双车动图](results/vector/replay/D1-Vector.gif) · [随机布局数据](results/vector/obstacles.json) · 双击 `run_vector.command` 看五组原厂外观回放。双击 `run_drive_web.command` 启动 Mac 仿真驾驶。

> [四级 8 cm 难例训练与平地侧步](EIGHT.md) · [左右迈步](results/eight/lateral/D1-Side.gif) · [#60 新旧对比](results/eight/replay/D1-Eight.gif) · 双击 `run_eight.command` 查看六组 3D 回放。高速固定进深 24/24 全主动保速，可变进深 14/24。全速台沿支撑仍需改善。

> [上一版地形通过能力评估](TERRAIN_CONTROL.md) · [碎路接 6 cm 双车回放](results/terrain/replay/D1-Curriculum.gif) · 双击 `run_terrain.command` 查看当时的 8 个场景。

> [D1 局部高程图与多地形课程](CURRICULUM.md) · [四级 8 cm 双车动图](results/curriculum/replay/D1-Curriculum.gif) · [配对统计与 ATEC 全部 15 段](results/curriculum/summary.png)。双击 `run_curriculum.command` 查看 8 个场景。

> [D1 跨速度协同与复杂地形](CONTINUOUS.md) · 双击 `run_continuous.command` 查看 [#6758](results/continuous/replay/6758/D1-6758.gif) 和 [#6698](results/continuous/replay/6698/D1-6698.gif) 双车对比及[五条地形回放](results/continuous/replay/terrain/preview.png)。新权重作为仿真候选保留。

> [D1 不规则台阶难例训练与承重切换](HARD.md) · 双击 `run_hard.command` 回放 #6570。查看[双车 3D 动图](results/hard/D1-Hard.gif)和[推进与承重曲线](results/hard/trace/trace6570.png)。

> [Mac 训练提速与四级台阶复测](EFFICIENT.md) · 运行 `./run_efficient.command train 8` 继续训练轮速反馈，查看[耗时与效果对比](results/efficient/efficient.png)。

> [D1 第三级承重切换与车速跟踪](CONFIDENCE.md) · 双击 `run_confidence.command` 回放 #6350。查看[双车 3D 动图](results/confidence/D1-Confidence.gif)、[第三次后轮抬腿时的承重](results/confidence/trace/trace6350.png)、[480 组独立测试](results/confidence/holdout/confidence.png)和[1,014 组回归对比](results/confidence/audit/confidence.png)。

> [D1 台阶进深变化下的推进与承重切换](TRANSFER.md) · 双击 `run_transfer.command` 对比回放 #6082。查看[双车 3D 动图](results/transfer/D1-Transfer.gif)、[承重与推进曲线](results/transfer/trace/trace6082.png)和[968 组配对评测](results/transfer/audit/transfer.png)。

> [D1 感知抗干扰训练](ROBUST.md) · 双击 `run_robust.command` 对比回放 #6193 和 #6101。查看[双车 3D 动图](results/robust/D1-Robust.gif)、[580 组配对评测](results/robust/audit/robust.png)和[不规则台阶失败案例](results/robust/terrain.png)。

> [D1 局部高程地图与强化学习](ELEVATION.md) · 双击 `run_elevation.command` 回放 #5180，查看[相机和动作回放](results/elevation/preview.png)、[单帧地形重建](results/elevation/check/scenes.png)和[三组策略对照](results/elevation/audit/summary.json)。

> [D1 轮速补偿和第二级掉速复盘](DRIVE.md) · 双击 `run_drive.command` 对比 #5180 与低速 #5538。查看[双车 3D 回放](results/drive/drive.gif)、[第二级推进轨迹](results/drive/trace5180.png)、[低速瞬时车速和负载](results/drive/window.png)及[480 组独立测试](results/drive/drive.png)。

> [D1 前后轮负载与瞬时车速](BALANCE.md) · 双击 `run_balance.command` 同步回放低速与中速，或查看[3D 对比](results/balance/balance.gif)、[480 组评测](results/balance/balance.png)和[第二级掉速复盘](results/balance/slowdown.png)。

> [D1 第二级卡阶复盘与低速后轮支撑](ADVANCE.md) · 双击 `run_advance.command` 同步回放 #3353。查看[3D 对比](results/advance/advance.gif)、[推进轨迹](results/advance/trace3353.png)和[480 组测试结果](results/advance/advance.png)。

> [D1 机身姿态、车速波动与过沿净空](SMOOTH.md) · 双击 `run_smooth.command` 同步比较本轮与上轮解耦策略，或查看[独立测试图](results/smooth/smooth.png)和[3D 慢放](results/smooth/smooth.gif)。

> [D1 轮速与抬腿解耦](SPLIT.md) · 双击 `run_split.command` 同步回放低速与高速越阶。查看[360 组车速与支撑受力](results/split/split.png)和[双画面对比](results/split/split.gif)。

> [D1 四级台阶六项消融实验](ABLATION.md) · 双击 `run_ablation.command` 在同一工况切换六组对照，或查看[贡献图](results/ablation/contributions.png)与[三栏 3D 回放](results/ablation/ablation.gif)。

> [D435 连续台阶的车速与台沿受力](PACE.md) · 双击 `run_d435.command` 切换新旧策略，查看四级 5 cm 台阶上的实际车速与过沿前冲量，或直接看[慢动作对比](results/pace/pace.gif)。

> [D435 联合学习抬腿时机与幅度](CLEARANCE.md) · 运行 `./run_d435.command clearance` 对比第二、三级的后轮净空和连续承重，或直接查看[过沿慢放](results/clearance/clearance.gif)。

> [D435 高速第二、三级后轮抬升高度](HEIGHT.md) · 运行 `./run_d435.command height` 对比两版轮腿动作，或直接看[两级慢放](results/height/lift.gif)。

> [D435 高速第二级抬腿训练](FAST.md) · 运行 `./run_d435.command fast` 对比高速第 764 号工况，或直接看[第二级触阶慢放](results/fast/second.gif)。

> [D435 随机起距与速度训练](RANDOMIZED.md) · 运行 `./run_d435.command random` 查看[第三级回放](results/randomized/third.gif)。

> [上版 D435 深度与连续台阶同步回放](D435.md) · 运行 `./run_d435.command replay` 查看上版微调前后对比。

> [PPO 学习收腿时机与第二级卡滞复盘](TIMING.md) · 在配置好的 Mac 上双击 `run_timing.command`，同步比较学习时机与原规则。

> [D1 自主抬腿与 5 cm 连续台阶](MIXED.md) · 在已配置的 Mac 上双击 `run_mixed.command` 查看两条路线，运行 `./run_mixed.command stalled` 复盘卡滞。

原平地任务用原生 CPU MuJoCo 模拟 D1 的 16 个执行器，训练平地直线起步、跟速和停车。PPO 学习一个四轮共用的轮速指令，腿部由固定控制器支撑。全部实验限于仿真。策略输入、动作、增益和权重格式都不同于原来的全身策略，不能直接接入实机或原项目的部署程序。

## 从 ATEC 相机训练与回放开始

[基础地形实测和复现步骤](TERRAIN.md) · [Task A 端](https://github.com/LYHrmer/atec-robotics-projects/blob/main/task_a/docs/D1_PERCEPTION.md) · [小型策略和评测记录](results/)

安装文末的 Python 依赖，并在仓库上一级目录并列克隆 `LYHrmer/atec-robotics-projects`。双击 `run_atec.command` 加载仓库内的 NumPy 策略，以 ATEC 前置 RGB-D 深度重新仿真单级越障并生成离线 3D 回放。运行 `./run_atec.command train 42` 从头训练四种地形的跟速策略和单独的台阶策略，再对台阶策略做相机续训。

## 原始 P0 与 P1 单级 4 cm 上台

双击仓库根目录的 `run_step4.command` 可在已配置好的 Mac 上重新训练一个种子、运行对照并打开 3D 回放。默认种子 42。在终端运行 `./run_step4.command 41` 可改种子。每次写入新的时间戳目录，保留旧权重。已经生成的结果也能直接查看。

- P0 在固定支撑上训练速度前馈的修正量，共 16,384 步。用陀螺仪与电机编码器基于底部无滑动约束估速。停车用固定减速斜坡。
- P1 冻结 P0，使用 10 Hz 的 66 束模拟深度测距（原发射点忽略前壳遮挡，仅用于复现旧基线和预训练），40 ms 延迟，两次有效立面拟合后开始跟踪，用轮式里程计更新距离。PPO 在固定的准备、收腿、落轮时序函数上输出六维幅度，控制两组腿位置和轮速。首批 32,768 步，随后从该检查点带优化器状态续训 32,768 步，强化触沿前净空及参考跟踪。学习与测试全程使用该参考结构。
- 保留 20 ms 动作延迟、250 Hz 伺服、500 Hz 物理、腿部 80 N·m 和轮端 4 N·m 仿真限矩。小腿位置残差的归一化比例由 0.25 调整到 0.40 rad，参考实际最大幅值为 0.32 rad。P1 仅支持正对单级上台，平台从 2.5 m 延长至 12 m。没有真机或下台测试。
- 本地实验使用 `mac_runs/lift4-s{41,42,43}`，新训练请改用脚本打印的目录。每组有 P0 和 P1 的权重与训练记录，`audit.csv` 含固定矩阵、训练前、固定参考、遮挡与关腿对照，`extra.csv` 另测起点和速度，`trace.json` 存储三条真实 MuJoCo 轨迹。不同种子的 P0 基座独立。
- 运行 `.venv_mac/bin/python -m d1_mac.step_view mac_runs/lift4-s42/trace.json mac_runs/lift4-s42/replay.html` 可直接从轨迹重建回放。运行 `.venv_mac/bin/python -m unittest d1_mac.test_env d1_mac.test_visual d1_mac.test_step` 验证延迟、估速、测距、原厂视觉装配和配对回放。
- 评测的 `complete` 要求跑满 7 秒、无非轮接触或异常、末轮越沿 30 cm、四轮同时在台面法向承重至少 100 ms。平地仅检查全程无异常。`park_pass` 加上停车后溜不超过 10 mm、末半秒速度峰值不超过 0.05 m/s。`active_pass` 再要求四个小腿均在各自首次触阶前收到超过 0.05 rad 的收腿修正，四轮分别提前离地超过 10 mm 并持续至少 20 ms。高度和穿透量以轮心减去碰撞半径 87 mm 估算。

## 查看原厂三维外观

平地训练完成后双击 `view_3d.command`，脚本会校验或下载 11 份原厂 STL，读取最近一次平地训练并打开 3D 回放。生成的 `replay3d.html` 可离线查看。3D 页面内嵌了本地网格，和厂商原文件一样请留在本地使用。

- 拖动旋转，滚轮或双指缩放。斜视、侧视和俯视按钮可重置相机。关闭“跟随”可以看全程位移。
- 切换“训练前”和“训练后”可以比较同一时刻的姿态。空格切换播放和暂停，左右方向键逐帧查看。
- 默认按部件分色，点击“原始灰模”恢复厂商 XML 的颜色。两种显示均用同一套完整几何，无产品照片贴图。
- 本末的[固定版本说明](https://github.com/DDTRobot/ddt_ros2_control/blob/e7b32d9746df900680641ff2845ffb0b5ffe99ed/README.md#L91)指定 D1 仿真使用 [d1h_description 下的共用网格](https://github.com/DDTRobot/ddt_ros2_control/tree/e7b32d9746df900680641ff2845ffb0b5ffe99ed/urdfs/d1h_description/meshes)。这里按 D1 四轮足 XML 的 22 处挂点装配，合计 836,780 个三角面。轮胎可见胎面半径约 93 mm，碰撞圆柱半径为 87 mm，接地处可能有几毫米视觉重叠。外观不参与碰撞，不修改仿真状态。
- 训练仍使用轻量模型。[外观构建器](visual_model.py) 将原始网格附到 MuJoCo 模型中。[回放程序](view3d.py) 复跑存档策略，核对最终位移和平均速度误差，再用每个时刻的完整关节状态计算世界坐标和旋转。每段 4 秒，共 201 帧，显示时在相邻姿态间插值。

在新机器上先按下文安装 Python 环境并运行一次训练。旧结果可以在仓库根目录指定路径。例如将下方目录换成你自己的本地训练目录。

```bash
./view_3d.command mac_runs/m5-seed42
.venv_mac/bin/python -m unittest -v d1_mac.test_visual
```

首次生成会校验或下载缺少的厂商 XML、STL 和 Three.js 0.160.1。网格放在 `.d1-mjcf/meshes/`，Three.js 及其 MIT 许可在 `.mac-cache/three/`。生成页面包含 Three.js 许可声明。用 `.venv_mac/bin/python -m d1_mac.view3d mac_runs/m5-seed42` 可只生成页面，不启动浏览器。请只加载可信的本地训练存档。

## 在这台 Mac 上再跑一次

在 Finder 打开仓库根目录，双击 `run_mac.command`。首次运行请按文末说明创建环境并联网获取模型。默认训练 32,768 步，终端最后会打印结果目录。若已配置网格与 Three.js 缓存，会同时生成 `replay3d.html` 和 `replay.html`，可以拖动时间轴对照训练前后。每次新训练都会新建目录，旧结果会保留。

在仓库根目录使用终端也可以运行。

```bash
./run_mac.command
./run_mac.command --seed 7 --steps 16384
./run_mac.command --evaluate mac_runs/m5-seed42
.venv_mac/bin/python -m unittest -v d1_mac.test_env
```

步数必须是 512 的正整数倍。复验命令只加载自己训练的本地模型，以相同的指令重跑并严格比较记录。更换硬件或依赖后可能出现浮点差异。

## 本机实测

Apple M5，32 GB 内存，macOS 26.6，Python 3.12，CPU。每个种子单独从随机权重训练。下表时间只包含 PPO 采样和更新，未计入解释器启动、模型加载、评估和回放生成。

| 随机种子 | 训练用时 | 训练前误差 | 训练后误差 | 停车末段平均绝对速度 | 完整运行 |
|---|---:|---:|---:|---:|---:|
| 41 | 7.84 s | 0.4891 m/s | 0.0943 m/s | 0.0166 m/s | 9/9 |
| 42 | 7.48 s | 0.4890 m/s | 0.0892 m/s | 0.0078 m/s | 9/9 |
| 43 | 7.56 s | 0.4889 m/s | 0.0938 m/s | 0.0091 m/s | 9/9 |

每个种子用训练前和训练后的确定性策略分别评估 9 档目标速度，从 0.35 到 1.15 m/s，间隔 0.10 m/s。每次从相同姿态开始，静止 0.2 秒，前进 2.6 秒，停车 1.2 秒。全程平均绝对速度误差取 200 个控制周期末的实际前进速度与本周期指令之差的绝对值，再对速度档和种子等权平均。均值从 0.4890 降至 0.0924 m/s，下降 81.1%。回放只显示 0.75 m/s 一档，因此数值与整组评估有别。

“完整运行”只统计是否达到 4 秒且没有在采样时检测到翻倒、机身过低或轮子以外的部位接触地面。初始策略基本静止，也能跑满 4 秒。跟速效果请看速度误差。巡航取刹车前 1 秒的平均速度，停车末段取最后 0.5 秒速度绝对值的均值。以种子 42 为例，0.75 m/s 指令对应约 0.775 m/s 的巡航速度，刹车后有短暂回摆。种子 41 在 1.15 m/s 指令下巡航约 1.052 m/s。评估只覆盖训练范围内的平地直行，尚未测试负载扰动、转向和障碍。

每个 `mac_runs/` 子目录包含以下文件。

| 文件 | 内容 |
|---|---|
| `before.zip`、`after.zip` | Stable-Baselines3 策略及其训练状态 |
| `summary.json` | 逐档结果、训练步数、用时与依赖版本 |
| `training.csv` | 每 512 步的训练奖励、速度误差和提前终止次数，包含探索噪声 |
| `replay3d.html` | 带原厂 STL 和轨迹的交互回放，本地资源已备齐时自动生成 |
| `replay.html` | 依据实际 MuJoCo 关节坐标绘制的离线侧视回放，车身与车轮外形简化 |

## 轻量化改动

- [env.py](env.py) 使用 [原版 D1 模型构建器](../d1_gpu_lab/assets/__init__.py)、原始关节布局、碰撞、初始化和单周期动作延迟，策略、伺服和物理频率分别为 50、250、500 Hz。
- 移除主动腿部策略后，原腿部 PD 参数不足以支撑站姿。仿真中设置腿部 Kp 为 450、Kd 为 12，保留腿部力矩上限，轮端力矩限制为 4 N·m，降低高速急停时的倾覆风险。这里的参数只在本仿真任务中验证。
- 轮速指令归一化到 −1 至 1，映射为 ±20 rad/s。观测包括速度指令、仿真世界系纵速、跟速误差、平均轮速、俯仰角速度、上一步动作。奖励鼓励跟速并惩罚停车残速、动作变化、倾斜和摔倒。
- [train.py](train.py) 用 Stable-Baselines3 PPO 和两个 32 单元隐藏层。4 个环境串行采样，每环境每轮 128 步，共 64 轮。无需 CUDA、MuJoCo Warp、雷达或作者的预训练模型。原来的 GPU 源码保持不变。

## 换机器或重建虚拟环境

系统自带的 Python 3.9 不适用于这套依赖，建议使用 Apple 芯片原生 Python 3.12。在新副本根目录运行以下命令。

```bash
python3.12 -m venv .venv_mac
.venv_mac/bin/python -m pip install -r d1_mac/requirements.txt
./run_mac.command
```

首次启动若缺少模型，脚本只下载[厂商固定版本的两个 XML 文件](https://github.com/DDTRobot/ddt_ros2_control/tree/e7b32d9746df900680641ff2845ffb0b5ffe99ed/urdfs/d1_description/mujoco)，按原项目 SHA-256 校验后保存在 `.d1-mjcf/`。已有模型也可通过 `D1_MJCF_DIR` 指定。校验不通过时不会覆盖现有文件。环境、厂商文件和运行记录都由 Git 忽略。请勿将它们一并发布。

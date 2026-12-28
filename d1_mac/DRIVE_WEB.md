# 本末科技 D1 实时驾驶

> **[本末科技 D1 · 四级 8 cm 台阶恢复效果实验](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=RE96&stairPolicy=effect&v=42507d23b6f2)**　按住 W 复现 RE96，切换「上轮实验」从起点比较。原生策略修复 V12 等 7/8 个历史翻倒，独立通过 181 → 173/192。共同通过时跟速改善，台沿冲量变化不明确。网页版独立通过 123/128 持平，全主动减少。新版可选，原默认策略保留。[训练、消融与 3D 回放](STAIR_EFFECT.md) · [网页实验](GRIP_EFFECT_WEB.md) · [上轮原生](STAIR_SETTLE.md) · [上轮网页](GRIP_SETTLE_WEB.md) · [11 cm 跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=nav_hub&challenge=leap&v=42507d23b6f2)

> **[11 cm 跳跃功率对照](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapPower&v=f61af14cfc01)**　选择侧视并点「试跑」，切换「11 cm · 早期策略」复跑。24 组标称仿真中，平均瞬时峰值下降 29.7%，全程电耗下降 9.6%，最小净空减少 8.8 mm。[低附着四级 8 cm 台阶](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=low&v=116590763ccb)按住 W 驾驶。原生随机扰动通过率从 53/80 提高到 73/80。[跳跃训练与回放](JUMP_POWER.md) · [楼梯难例与失败边界](GRIP_STAIRS.md)

> **[D1 鲁棒节能试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&costMode=robust&navPeriodMs=60&v=f316ecac76d8)**　点「试跑」，切换「低峰值」「平均电耗」「上轮电耗」从同一起点复跑。所有读数均为未标定的仿真估计。[训练、消融与跨域测试](NAV_P0.md) · [电机模型](P0_MOTOR.md) · [上一轮电耗](NAV_ENERGY.md) · [越障动作](NAV_LINKS.md)

**[相机自主越障 · 11 cm 横条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=b70c3d0423c4)**　点「侧视」和「试跑」，观察 D1 测量横条、选择动作并落地。可切换到[旧手工动作](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapManual&v=b70c3d0423c4)或[落区受阻](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapBlock&v=b70c3d0423c4)。封闭仿真试验道中，24 组未参与训练的 11 × 4 cm 横条均跳越到达。[训练方法、逐次数据与适用范围](NAV_LEAP.md)

**[110 × 70 米换乘枢纽](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)**　[5 cm 横条跳越](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=jump&v=4263e307f81e) · [同场绕行](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=detour&v=4263e307f81e) · [13 人前后交汇](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rear&motionSeed=106&localMode=density&v=4263e307f81e) · [仿真结果与适用范围](NAV_MARGIN.md)。在跳越页点「侧视」和「试跑」查看起落。原有 5 cm 标定动作保留作对照。行人场景继续使用避让。

**[地铁站自主调速 · 12 人交汇 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=peak&motionSeed=106&localMode=density&v=4263e307f81e)**　点「试跑」看 D1 判断前向占用和风险。保留种子，切换「PPO 人流避让」和「PPO 自适应车速」对比。还可以试 [8 人双向横穿](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=dense&motionSeed=42&localMode=density&v=4263e307f81e)。[训练、同场对照与边界](NAV_DENSITY.md)

**[地铁人流避让 · 高峰 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rush&motionSeed=106&localMode=people&v=4263e307f81e)**　点「试跑」穿过站厅。关闭「行人避让」可观察 D1 如何应对继续前进的行人。保留种子，切换「PPO 动态避障」和「PPO 人流避让」对比两轮策略。[训练、消融与逐次结果](NAV_PEOPLE.md)

**[D1 动态避障 · 随机试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=random&motionSeed=42&localMode=motion&v=4263e307f81e)**　点「试跑」看 D1 避让移动搬运车，点「换一组」可重抽车流。也可直接试 [双车交错 #42](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=traffic&motionSeed=42&localMode=motion&v=4263e307f81e)，切换静态、动态 PPO 对比。[训练与同场评测](NAV_MOTION.md)

**[D1 相机避障 · PPO 试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&localMode=ppo&challenge=center&v=4263e307f81e)**　点「试跑」绕过全局地图上没有的临时箱。还可以试 [Q-learning 全局选路与 PPO 双箱转弯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&method=qlearn&localMode=ppo&challenge=transfer&v=4263e307f81e)。[训练、实测与局限](NAV_PPO.md)

[**打开在线驾驶页**](https://lyhrmer.github.io/ddt-d1-rl-lab/?v=418097696234) · [操作键位](#控制和观察) · [Mac 完整版](#mac-完整版) · [8 cm 台阶与侧步回放](EIGHT.md)

**[强化学习导航 · 与 A* 同图对比](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=rl&method=qlearn&v=4263e307f81e)**　点选目的地，切换 Q-learning 和 Expected SARSA，再点「沿所选路线出发」。[训练方法、400 组新起终点和仿真记录](NAV_RL.md)

**[换乘枢纽 · 对比路线](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)**　110 × 70 米，10 个预设目的地、14 处起伏路面。在同一起点和目标间对比 8 种规划方式，或从「试走路面」选择门槛、盲道、减速带等 7 类地形。[传统规划的 144 次导航记录](results/nav/hub.csv)

**[原站厅点选导航](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav&v=418097696234)**　点击地图空地即可出发。再次点击会更换目的地，空格取消并制动。Mac 可双击 [run_nav.command](../run_nav.command)，自动选择可用端口并进入新枢纽。两张地图使用静态地图和仿真定位。[查看导航设计与实测](NAVIGATION.md)

**越野试驾**　[变速错台 #56123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_56123_split&v=5241b85869e3) · [复合道 #52101 · 0.6075](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6075&v=5241b85869e3) · [0.6175](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6175&v=5241b85869e3) · [0.6325 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6325&v=5241b85869e3) · [变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)

选择「变速恢复与精细测速」，保持预设速度，按住 **W**。#56123 从 0.64 m/s 起步，在 2.56、5.74、9.12、11.70 秒和 0.55 m/s 交替。看第 11 秒左后轮是否越沿。#52101 的三个新入口保留四位小数，关注第四块松石上的后轴承重和后续错台。#52124 继续使用上轮换速时刻。拖动滑块可接管，按 **R** 重开。

[![网页端 0.6075 m/s 下的松石路面与局部高程图](results/flow/drive.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6075&v=5241b85869e3)

[训练结果和实测对照](FLOW.md)包含网页 WASM 五组原厂模型回放。本轮只更新网页控制权重，Mac 原生试驾新增相同入口，沿用 Range 策略。

**上轮路线**　[复合道 #52101 · 0.58 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_058&v=5241b85869e3) · [0.62 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_062&v=5241b85869e3) · [错台 #54122](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54122_split&v=5241b85869e3) · [错台 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_split&v=5241b85869e3) · [复合道 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_cross&v=5241b85869e3)

保留预设速度，按住 **W**。#52101 是 Mac 的两组恒速难例。网页端的两个错台从 0.65 m/s 开始，复合道 #54123 从 0.54 m/s 开始。两档在 2.62、5.90、9.04、11.92、16.20、20.70、26.54 秒交替，抵达终点后停止。拖动滑块可接管，按 **R** 重开。

观察 #54123 复合道第 15 秒附近的车身侧移，再试[变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)，观察减速后的俯仰峰值。两端相机分辨率和权重有差异，部分新速度和新布局仍会卡住。[六组原厂模型回放与独立评估](RANGE.md)

[![网页轻量版变速错台](results/range/drive.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54122_split&v=5241b85869e3)

**历史路线**　[复合越野道 #52101](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101&v=5241b85869e3) 保持 0.60 m/s，第 4 块松石处看后轴有没有卸载。[变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3) 从 0.66 m/s 起步，在 2.44、5.78、9.18、11.72 秒与 0.53 m/s 交替。保留预设速度，按住 **W**。调整滑块可接管速度，按 **R** 重开。

下方实时显示两轴承重占比和俯仰角绝对值峰值。峰值按 50 Hz 仿真控制周期记录，达到 12° 后变色，重开清零。[训练、逐帧回放和限制](SUPPORT.md)

[![变速错台上的前后轮承重与姿态](results/support/drive.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)

**历史路线**　[变速复合道 #50123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_50123&v=5241b85869e3) 从 0.67 m/s 起步，与 0.54 m/s 交替，第 8.84 秒在第六块松石前减速。[低速起步错台 #48131](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48131_slow&v=5241b85869e3) 从 0.52 m/s 起步，第 3、6、9、12 秒在 0.68 和 0.52 m/s 之间切换。保留预设速度并按住 **W**，看左上角的变速目标和下方的四轮承重。调离预设速度可手动接管，按 **R** 重来。[训练与新旧策略回放](TEMPO.md)

[![低速起步后加速，右前轮接近第四组错台](results/tempo/drive.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48131_slow&v=5241b85869e3)

**历史路线**　[变速错台 #48131](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48131&v=5241b85869e3) · [复合越野道 #48108](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48108&v=5241b85869e3)。#48131 保留 0.68 m/s 并按住 **W** 直行，在仿真第 3、6、9、12 秒交替切换至 0.52、0.68、0.52、0.68 m/s。看仪表的目标速度。调离预设值可自行控制速度，**R** 从起点重来。#48108 保留 0.60 m/s，注意第四块松石前的右前轮。[前后轮承重、训练与回放](STRIDE.md)

[![网页端复合道上的第四块松石](results/stride/drive.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48108&v=5241b85869e3)

**变速与错台**　[复合越野道 #43202](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_43202&v=5241b85869e3)（0.68 m/s） · [低速错台 #43202](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_43202_slow&v=5241b85869e3)（0.52 m/s） · [错台 #44111](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_44111&v=5241b85869e3)（0.60 m/s）。保留入口预设速度，持续按住 **W**，观察轮载、后轮高程修正和前后轴附加轮速。这三个入口由驾驶者调速，行驶中七次切换速度的对照见 [Mac 回放与评估](RELAY.md)。

[![网页轻量版低速错台](results/relay/drive.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_43202_slow&v=5241b85869e3)

**复现 #44112**　打开 [复合越野道固定布局](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_44112&v=5241b85869e3)，按住 **W**，保持 0.60 m/s。第四块松石曾导致偏航越界。下方显示前轮接触和后轮高程修正。[策略、复测与 3D 回放](TRACTION.md)

**四腿独立控制**　进入 [20.6 m 复合越野道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_cross&v=5241b85869e3)，保留 0.60 m/s，持续按住 **W**。地形菜单还可单选 [松散石阵](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_rocks&v=5241b85869e3)、[左右错台](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_split&v=5241b85869e3) 或 [交替横坡](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_bank&v=5241b85869e3)。网页的四条越野路线使用 40 × 120 的模拟深度采样。观察下方左前、右前、左后、右后的预估地面高度和实际下发的收腿角。负角表示伸展，横线表示缺失观测。侧移、手动转向和倒车会退出四腿直行控制并清空轮迹记忆。[训练、回放与限制](QUAD.md)

**驾驶加长路线**　选择地形，保留 2.20 m/s 的巡航上限，按住 **W**。相机检测障碍和高差后会自动减速。画面下沿显示当前路段、下一段和已行驶距离。按 **C** 切换视角，按 **R** 重试。

| 路线 | 长 × 宽 | 连续路段 | 末段 |
| --- | --- | --- | --- |
| [碎石波浪道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=fusion_trail&v=5241b85869e3) | 30.9 × 5.6 m | 双箱绕行、碎石、两轮波浪、双减速带、凹路和两组坡道 | 四级 8 cm |
| [起伏山脊道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=fusion_ridge&v=5241b85869e3) | 36.9 × 5.6 m | 三箱交错、碎石、5.5° 坡、下凹路、双减速带、三轮波浪和 4° 坡 | 四级 7 cm |

[![碎石波浪道的四级台阶](results/summit/drive.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=fusion_trail&v=5241b85869e3)

每条长路线都分为 11 段。原三条高速混合路线长 16.35 m、宽 3.3 m，仍可选择。碎石使用固定起伏面，路段标记和终点距离只供观察和结算。高台阶会触发新学到的抬腿与驱动修正，独立的「四级 8 cm」保留原控制器。[长场地数据和局限](SUMMIT.md)

**复现 #28704。** 在地形菜单选择「混合 8 cm · #28704」，保持 2.20 m/s 巡航上限，按住 **W**，也可以长按屏幕前进键。D1 绕过两箱后会主动减速、回正并爬四级台阶。用 **C** 切到侧视看前后轮动作。选择「混合 7 cm · #28831」可试另一条路线。[上轮难例对照与限制](RECOVERY.md)

**默认路线。** 等右上角出现「浏览器仿真」，保持默认 2.20 m/s 巡航上限，按住 **W** 或触屏前进键。D1 会自己选择绕行方向，减速穿过两个障碍，回正后驶过碎路、上下坡和四级 5 cm 台阶。默认路线约需 22 秒仿真时间。松键制动，按 R 重置。按 Q / E 或 A / D 会接管横移或转向，组合输入限速 0.80 m/s。终点按位置结束仿真，不测试停车。[策略、测量口径和失败案例](FUSION.md)

选 **平地**，按 Q / E 左右横移，W + Q / E 斜行，W + Q + A 或 W + E + D 同时前进、侧移和转向。三项滑条分别设置纵向、横向和偏航指令。侧步时 Y 表示场地坐标，速度读数沿车身坐标轴。选 **相机绕桩**，保持 0.60 m/s 按住 W，控制器会减速并选择绕行方向。手动侧移或转向会接管这两个方向。

进入[平地直道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=flat&v=5241b85869e3)，把前进滑条调到 **5.00 m/s**，按住 **W**。模拟中 5 m/s 松键后约需 5.5 m 停稳，2.2 m/s 约需 1.23 m。平地直行指令超过 2.2 m/s 时，仿真轮电机限幅从 4 调至 8 N·m，复位后恢复。高速转向或横移会先制动，再执行组合指令。转向后要回正再加速，以免驶出直道。五条高速混合路线仍限 2.20 m/s，其余地形和组合驾驶限 0.80 m/s。此功能只经过仿真验证，未核实实物电机的最高允许转速。[训练方法和限制](VECTOR.md) · [对比动图](results/vector/replay/D1-Vector.gif)

选择四级 5 cm 台阶，设为 0.60 m/s，按 **C** 切成侧视，按住 **W** 或屏幕上的前进键约 7 秒。下方高程图由模拟相机逐帧生成，前后轮指示灯显示收腿指令。指示灯不代表车轮一定离地。

[![浏览器中相机绕障与三轴速度指令](results/vector/web/slalom.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?v=418097696234)

## 浏览器轻量版

交互参考了 [RMUC 在线驾驶的实现](https://github.com/liuskywalkerjskd/RMUC-Perceptive-Locomotion/blob/main/drive_web.py)和 [RM-Drive](https://huggingface.co/spaces/liuskywalkerjskd/RM-Drive)。这里用 GitHub Pages 分发静态文件，访客各自在浏览器内运行 MuJoCo 3.12 WebAssembly 和 Three.js。驾驶指令留在当前页面，关闭 Mac 服务不影响公开版。两版都只运行仿真。

- 使用支持 WebGL 2 和 WebAssembly 的现代浏览器。首次加载优先分 16 块下载合计约 2.4 MB 的 gzip 压缩引擎，按块校验并重试，解压后再校验整包。缺少浏览器支持或分块请求失败时回退到约 10 MB 的原版 WASM。另从 [DDTRobot](https://github.com/DDTRobot/ddt_ros2_control/blob/e7b32d9746df900680641ff2845ffb0b5ffe99ed/urdfs/d1_description/mujoco/robot.xml) 获取固定版本的 D1 动力学模型，校验 SHA-256。外观用简化零件绘制。若提示模型加载失败，请检查网络能否访问 GitHub 原始文件或 jsDelivr。
- [仿真](drive_wasm.js)以 500 Hz 积分，保留轮电机 4 N·m 限幅。每 20 ms 输出控制，每 100 ms 从相机位姿投射 5 × 120 条射线，绕桩与高速混合越障场景扩展为 9 × 120 条。[浏览器控制器](drive_policy.js)用稀疏深度连续观测估计台沿与高度，结合本体状态、P1 网络和原课程策略参数调节腿和轮速。控制器不接收地形名称、路线剖面或台沿真值。
- 轻量版省略了完整支撑带估计，使用人工校准的前轮提前量修正。对相机测到的约 6 cm 高差，最多将抬腿起点向台沿移近 20 mm，向 5 和 7 cm 平滑退回零修正。三轴控制使用与 Mac 相同的参数，纯倒车保留手动轮速。网页试驾和[完整策略的配对评估](EIGHT.md)分开统计。
- 楼梯策略利用相机测得的高差和车速缺口，调整前膝收腿幅度、后轮时机与推进力。检测连续陡坡时增大前后轮间距，上坡调整承重，下坡制动。使用同一份基础网络，新增的辅助参数由仿真试验校准。
- 选择 **四级 8 cm**，保持 0.60 m/s 和正向直行，按住 W 约 6 秒。页面根据相机看到的高差平滑调整前后轴抬腿和承重时机。ATEC 正反坡各约 13 秒，均为短段。
- [网页端 8 cm 速度扫描](results/eight/web/final36.json)中，36 档速度全部通过并保速，20 档满足四级全主动。其他地形仍有局限，7 cm 在 0.52 m/s 失稳，不等高楼梯在 0.57 m/s 未在时限内到达。转向、中途停车、改变速度都会影响结果。[完整对照与限制](EIGHT.md)

## Mac 完整版

已有本项目 Mac 训练环境和同级 ATEC 仓库时，双击 [run_drive_web.command](../run_drive_web.command)。等浏览器打开[本机驾驶页](http://127.0.0.1:7860/)，可直接体验高速混合越障，或选择四级 5 cm 台阶，设为 **0.60 m/s**，按住 **W** 直行约 8 秒。观察台阶前，局部高程图和前后轮抬腿指示的变化。按 **C** 切到侧视更容易看清动作。

关闭网页后，在启动服务的终端按 **Ctrl+C** 结束进程。默认只监听本机回环地址。端口占用时可运行 `D1_DRIVE_PORT=7861 ./run_drive_web.command`。加上 `D1_NO_OPEN=1` 可以手动打开终端显示的地址。

### 只安装驾驶环境

已有训练环境可跳过本节。新环境需要 Python 3.12 和 [ATEC Task A 工具](https://github.com/LYHrmer/atec-robotics-projects/tree/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/tools)。以下命令从 D1 仓库根目录执行。已有 ATEC 时跳过前三行，用 `ATEC_ROOT` 指向该仓库的根目录。

```sh
git clone --filter=blob:none --sparse https://github.com/LYHrmer/atec-robotics-projects.git ../atec-robotics-projects
git -C ../atec-robotics-projects sparse-checkout set task_a/tools
git -C ../atec-robotics-projects checkout d47b7b0dda8fafe7db15971f685347c117b7a008
python3.12 -m venv .venv_mac
.venv_mac/bin/python -m pip install -r d1_mac/drive-requirements.txt
./run_drive_web.command
```

可用 `D1_PYTHON` 指定其他解释器的路径。仅驾驶时加载[直行策略](results/eight/fit/refined.npz)和[三轴策略](results/vector/policy.json)，无需 PyTorch 和 Stable-Baselines3。首次运行会联网下载并校验 D1 模型、原厂外观网格、D435 外壳和 Three.js，资源缓存到 `.d1-mjcf` 和 `.mac-cache`。

## 控制和观察

| 操作 | 功能 |
| --- | --- |
| W / ↑ | 按住前进，平地纯直行上限 5.00 m/s，五条高速混合路线上限 2.20 m/s，其余上限 0.80 m/s |
| S / ↓ | 按住倒车，目标速度为 −0.38 m/s |
| Q、E | 向车身左、右侧迈步，可与前进、倒车、转向组合 |
| A、D / ←、→ | 左右转向，可与前进组合 |
| 空格 | 请求制动，松开后可以重新起步 |
| P / R | 暂停或继续 / 回到起点 |
| C | 切换视角 |

网页也支持触屏按键。松开方向键后目标车速归零，连续 0.45 秒没收到新指令也会制动。制动保留物理惯性。切换场景会重置车辆和感知历史。43 种场景包括换乘枢纽与站厅点选导航、四条基础越野路线、十九个固定布局入口、五条高速混合路线、平地、相机绕桩、四级 5 至 8 cm 台阶、不等高楼梯、碎路混合地形、连续起伏、减速带、缓坡凹坑，以及 ATEC 正反坡的短段。

## Mac 仿真范围

Mac 在本机 CPU 上运行 MuJoCo，物理频率为 500 Hz，控制频率为 50 Hz。浏览器显示 36 个外观部件的姿态，包含摄像头、支架和螺钉。模拟前置 D435 以 10 Hz 采样稀疏深度。地图为 128 × 20 格，每格纵向 2.5 cm、横向 5 cm。空白表示尚无有效观测。较大转向后会清除旧方向的地形记录，重新感知。

Mac 驾驶台的直行模式另有前膝和推力辅助，用于持续按键。本次混合路线的训练、评估和回放均复用驾驶台控制器，保留此辅助。早期独立爬阶评估另有口径。前进时驾驶员指定速度，策略依据深度观测、局部高程和机身状态调节抬腿与轮速。转向和斜行由三轴策略联合调节步幅、前后腿和轮速差。三轴运动时高程图只保留最近一帧，切回直行时清除旧地图。后方没有深度相机。急转、倒车和斜向过阶仍可能卡住或翻倒，可按 **R** 重试。此页面只控制仿真，不连接实机。

完成首次启动后，可在仓库根目录执行 `.venv_mac/bin/python -m unittest d1_mac.test_drive_server`，检查场景、动作、制动、会话隔离和 5 cm 台阶通过情况。

## 复现浏览器版

按上面的 Mac 环境说明配置 ATEC 和 Python，进入仓库根目录。构建时使用课程网络、当前场地配置、融合策略和单独训练的网页高台阶参数，校验固定版本的 MuJoCo 发布包。测试使用 Node.js 22.18 或更新版本。

```sh
.venv_mac/bin/python -m d1_mac.fetch_assets
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/site
node d1_mac/test_drive_browser.mjs .mac-cache/site
node d1_mac/test_drive_stride.mjs .mac-cache/site
node d1_mac/test_drive_range_policy.mjs .mac-cache/site
node d1_mac/test_drive_flow_policy.mjs .mac-cache/site
.venv_mac/bin/python -m d1_mac.web_flow_approach .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_flow_train .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_flow_progress .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_range_train .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_range .mac-cache/site --jobs 4 --full --out .mac-cache/range-web.json
.venv_mac/bin/python -m d1_mac.web_support_train .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_support .mac-cache/site --jobs 3 --out .mac-cache/support-web.json
.venv_mac/bin/python -m d1_mac.web_tempo_train .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_tempo .mac-cache/site --jobs 3 --out .mac-cache/tempo-web.json
.venv_mac/bin/python -m d1_mac.web_stride_train .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_stride .mac-cache/site --jobs 3 --out .mac-cache/stride-web.json
node d1_mac/test_drive_sprint.mjs .mac-cache/site
.venv_mac/bin/python -m d1_mac.web_balance evaluate --site .mac-cache/site
.venv_mac/bin/python -m d1_mac.web_quad .mac-cache/site --jobs 2 --out .mac-cache/quad-web.json
.venv_mac/bin/python -m d1_mac.web_traction .mac-cache/site --jobs 2 --out .mac-cache/traction-web.json
.venv_mac/bin/python -m d1_mac.web_relay_train .mac-cache/site --verify
.venv_mac/bin/python -m d1_mac.web_relay .mac-cache/site --jobs 3 --out .mac-cache/relay-web.json
node d1_mac/test_drive_fusion.mjs .mac-cache/site d1_mac/results/fusion/assessment.json
node d1_mac/test_drive_vector.mjs .mac-cache/site d1_mac/results/vector/obstacles.json
node d1_mac/test_drive_terrain.mjs .mac-cache/site
node d1_mac/test_drive_slopes.mjs .mac-cache/site
.venv_mac/bin/python -m http.server 7871 --bind 127.0.0.1 --directory .mac-cache/site
```

访问 [本地预览](http://127.0.0.1:7871/)。测试覆盖 43 个场景建模、平地速度、正反转向、倒车、默认直行越阶和关闭相机后的动作。正式网页由 `gh-pages` 分支根目录发布，源代码和训练结果保存在 `main`。构建目录中没有原厂 STL 或 XML。

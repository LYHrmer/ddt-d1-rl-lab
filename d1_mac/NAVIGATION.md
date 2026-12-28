# D1 换乘枢纽与站厅导航

> **[本末科技 D1 · 四级 8 cm 台阶恢复效果实验](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=RE96&stairPolicy=effect&v=42507d23b6f2)**　按住 W 复现 RE96，切换「上轮实验」从起点比较。原生策略修复 V12 等 7/8 个历史翻倒，独立通过 181 → 173/192。共同通过时跟速改善，台沿冲量变化不明确。网页版独立通过 123/128 持平，全主动减少。新版可选，原默认策略保留。[训练、消融与 3D 回放](STAIR_EFFECT.md) · [网页实验](GRIP_EFFECT_WEB.md) · [上轮原生](STAIR_SETTLE.md) · [上轮网页](GRIP_SETTLE_WEB.md) · [11 cm 跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=nav_hub&challenge=leap&v=42507d23b6f2)

> **[11 cm 跳跃功率对照](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapPower&v=f61af14cfc01)**　选择侧视并点「试跑」，切换「11 cm · 早期策略」复跑。24 组标称仿真中，平均瞬时峰值下降 29.7%，全程电耗下降 9.6%，最小净空减少 8.8 mm。[低附着四级 8 cm 台阶](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=low&v=116590763ccb)按住 W 驾驶。原生随机扰动通过率从 53/80 提高到 73/80。[跳跃训练与回放](JUMP_POWER.md) · [楼梯难例与失败边界](GRIP_STAIRS.md)

> **[D1 鲁棒节能试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&costMode=robust&navPeriodMs=60&v=f316ecac76d8)**　点「试跑」，切换「低峰值」「平均电耗」「上轮电耗」从同一起点复跑。所有读数均为未标定的仿真估计。[训练、消融与跨域测试](NAV_P0.md) · [电机模型](P0_MOTOR.md) · [上一轮电耗](NAV_ENERGY.md) · [越障动作](NAV_LINKS.md)

**[相机自主越障 · 11 cm 横条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=b70c3d0423c4)**　点「侧视」和「试跑」，观察 D1 测量横条、选择动作并落地。可切换到[旧手工动作](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapManual&v=b70c3d0423c4)或[落区受阻](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapBlock&v=b70c3d0423c4)。封闭仿真试验道中，24 组未参与训练的 11 × 4 cm 横条均跳越到达。[训练方法、逐次数据与适用范围](NAV_LEAP.md)

**[110 × 70 米换乘枢纽](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)**　[5 cm 横条跳越](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=jump&v=4263e307f81e) · [同场绕行](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=detour&v=4263e307f81e) · [13 人前后交汇](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rear&motionSeed=106&localMode=density&v=4263e307f81e) · [仿真结果与适用范围](NAV_MARGIN.md)。在跳越页点「侧视」和「试跑」查看起落。原有 5 cm 标定动作保留作对照。行人场景继续使用避让。

**[地铁站自主调速 · 12 人交汇 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=peak&motionSeed=106&localMode=density&v=4263e307f81e)**　点「试跑」看 D1 判断前向占用和风险。保留种子，切换「PPO 人流避让」和「PPO 自适应车速」对比。还可以试 [8 人双向横穿](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=dense&motionSeed=42&localMode=density&v=4263e307f81e)。[训练、同场对照与边界](NAV_DENSITY.md)

**[地铁人流避让 · 高峰 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rush&motionSeed=106&localMode=people&v=4263e307f81e)**　点「试跑」穿过站厅。关闭「行人避让」可观察 D1 如何应对继续前进的行人。保留种子，切换「PPO 动态避障」和「PPO 人流避让」对比两轮策略。[训练、消融与逐次结果](NAV_PEOPLE.md)

**[D1 动态避障 · 随机试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=random&motionSeed=42&localMode=motion&v=4263e307f81e)**　点「试跑」看 D1 避让移动搬运车，点「换一组」可重抽车流。也可直接试 [双车交错 #42](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=traffic&motionSeed=42&localMode=motion&v=4263e307f81e)，切换静态、动态 PPO 对比。[训练与同场评测](NAV_MOTION.md)

**[D1 相机避障 · PPO 试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&localMode=ppo&challenge=center&v=4263e307f81e)**　点「试跑」绕过全局地图上没有的临时箱。还可以试 [Q-learning 全局选路与 PPO 双箱转弯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&method=qlearn&localMode=ppo&challenge=transfer&v=4263e307f81e)。[训练、实测与局限](NAV_PPO.md)

[直接对比路线](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e) · [进入枢纽驾驶](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&v=4263e307f81e) · [原站厅](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav&v=418097696234) · [Mac 启动器](../run_nav.command) · [驾驶环境](DRIVE_WEB.md#mac-完整版)

双击 `run_nav.command` 默认加载换乘枢纽。用 `D1_DRIVE_ROUTE=nav ./run_nav.command` 可进入原站厅。两张地图都支持点选目的地、滚轮和双指缩放、放大后拖动平移。按「全图」还原视野。仿真使用已知地图和 MuJoCo 位姿，未连接实机。

**[对比强化学习路线](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=rl&method=qlearn&v=4263e307f81e)**　切换 Q-learning 和 Expected SARSA，查看 D1 在同一路口如何选择不同通道。可随时切回「全部算法」。[训练和测试结果](NAV_RL.md)

**试试东厅这条路**　在「对比路线」中选 A 东厅，再依次点 A*、舒适 A* 和 Theta*。实线是当前方案，虚线是其他方案。比较时仿真暂停，所有算法从同一姿态出发。选择「沿所选路线出发」后，D1 执行选中的方案。行驶中可以换算法或点新目标。直接关闭对比窗口会恢复打开前的暂停状态。

**试走一种路面**　选择「试走路面」下的按钮。系统会在相应门洞另一侧寻找可停车的位置，核对当前算法的路线是否横穿这段路，再把它作为比较目标。此时切换算法会保留目标，其他方案可能绕过该路面。需要指定算法经过这块路面时，先选算法再点路面按钮。

[![110 × 70 米枢纽路线比较与试走路面入口](results/nav/expanded.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)

## 站厅扩展与地形

新枢纽为 110 × 70 米，面积是原站厅的 25 倍。181 个静态实体包括围墙、隔断、立柱、服务台、商铺和闸机。保留原五个厅区的 14 处路面，外围新增北广场、南廊、东广场、巴士厅与接驳厅。地图橙色部分可以通行，斜纹部分为避让区。

| 路面 | 峰高 | 仿真建模 |
| --- | ---: | --- |
| 门槛 | 12 mm | 两侧有竖直边缘的窄条 |
| 缓坡 | 25 mm | 斜面、短平台与回落段 |
| 减速带 | 22 mm | 四段斜面拼成起伏轮廓 |
| 盲道 | 9 mm | 底板与五条平行凸棱 |
| 拼缝地砖 | 11 mm | 12 块高低交错的板材，缝宽 24 mm |
| 路缘过渡 | 18 mm | 上坡、平台和带小落差的下坡 |
| 线缆盖 | 17 mm | 短斜面与窄平台 |

[场景定义](nav_world.py)同时生成物理碰撞、D435 射线可见的表面和 3D 网格参数。全局规划和接近路面时的减速使用已知位置。常规导航直行指令上限为 0.80 m/s，独立跳越试验道助跑指令为 1.20 m/s，车身中心距地形区域 1.05 m 内逐渐限速，接近缓坡时上限为 0.60 m/s，其他六类为 0.48 m/s。实际瞬时速度受惯性、坡度和转向影响。底层继续使用已有三轴策略，新增训练仅涉及全局路径规划。

## 八种可选规划方式

[栅格与路径简化](nav_planner.js)和[采样规划](nav_sampling.js)共用 0.62 m 圆形车身包络及整段碰撞检查。大地图栅格间距为 0.25 m，原站厅为 0.125 m。无障碍直线满足余量时可以直接采用。搜索后简化折线，大图跟踪每次只衔接相邻拐点，避免跳过选定的通道。

| 规划方式 | 采用的方法 |
| --- | --- |
| A* | 八邻域栅格搜索，采用直线距离启发和靠墙惩罚 |
| 舒适 A* | 在 A* 上增加穿过不同起伏路面的代价，简化和跟踪时也检查额外代价 |
| Theta* | 尝试将节点连接到可见的父辈节点，允许任意方向的线段 |
| Dijkstra | 以累计代价扩展，和 A* 共用基础栅格代价 |
| RRT-Connect | 从起点和终点分别生长随机树并连接 |
| PRM | 在空地上采样，构建可复用的通路图，再接入起终点查询 |
| Q-learning | 根据当前路点和目标路点查表选动作，奖励侧重缩短路程 |
| Expected SARSA | 学习时考虑探索动作的期望回报，另加贴墙和起伏路面惩罚 |

两种采样算法使用固定种子。地图有路时，有限采样仍可能找不到通路。页面显示每次调用的实际规划耗时，含首次栅格或路网初始化，重复查询可复用缓存。舒适 A* 对穿越路面的长度加权，权重是仿真设计值，不能据此保证俯仰最小。

## 强化学习全局选路实测（原跟踪器）

当前 110 × 70 米地图上，两种学习策略在 Mac 和网页端各完成 10 个目标的行驶与停车，共 40/40 次成功。[逐次记录](results/nav/rl_hub_110x70.csv) · [重训与检验](NAV_RL.md)

### 原 66 × 42 米地图记录

Mac 原生与 WASM 各完成 34/34 次枢纽行驶，最大停车误差 10.69 cm。每种策略测试 5 个固定目标、5 个新目标和 7 类指定路面。[逐次记录](results/nav/rl_hub.csv) · [与 A* 对比](NAV_RL.md)

## 传统规划枢纽实测（原 66 × 42 米地图）

Mac 原生和浏览器 WASM 各测 6 种方案 × 5 个固定目标、6 种方案 × 7 类指定路面。两端均从初始姿态重新出发，每 60 ms 更新一次指令。指定路面还需记录到车身中心进入相应路面区域。两端共享地图和控制代码，属于同一组任务的两种实现。[查看逐次记录](results/nav/hub.csv)

| 环境 | 固定目标 | 指定路面 | 最大停车误差 |
| --- | ---: | ---: | ---: |
| Mac 原生 | 30/30 | 42/42 | 10.73 cm |
| 浏览器 WASM | 30/30 | 42/42 | 10.58 cm |

另用原生仿真从两个方向以 0.48 m/s 指令穿过每个门洞，共 28/28 次通过，逐次检查相机射线命中和物理接触。上述低矮起伏没有覆盖高台阶、动态行人、陌生地图或定位误差。

**从起点去 A 东厅的 Mac 原生测试**

| 规划方式 | 规划长度 | 实际行程 | 仿真用时 | 采样俯仰峰值 |
| --- | ---: | ---: | ---: | ---: |
| A* | 60.51 m | 61.30 m | 89.70 s | 4.30° |
| 舒适 A* | 61.49 m | 62.04 m | 89.82 s | 5.40° |
| Theta* | 59.65 m | 60.09 m | 86.52 s | 4.12° |
| Dijkstra | 60.51 m | 61.29 m | 89.46 s | 4.28° |
| RRT-Connect | 74.59 m | 75.00 m | 112.26 s | 8.69° |
| PRM | 60.43 m | 60.73 m | 87.24 s | 3.70° |

这组测试中，Theta* 到东厅最快，PRM 的采样俯仰峰值最低。舒适 A* 多规划了 0.98 米，绕过了减速带，但采样俯仰峰值高于 A*。换目标、换随机种子或换指令周期时排序可能变化。

## 原站厅与通用操作

在地图上点一块没有斜纹的空地，D1 就会规划路线并出发。可以先选 **A 东厅**，看它怎样绕过正前方的服务台，再从闸机之间穿过。绿色线是规划路线，蓝色线是实际行驶轨迹，金色环是目标。到达后可以继续点选下一站。**回起点** 会规划返程，**重开** 会直接复位仿真。

[![站厅导航与浏览器轻量版 D1](results/nav/station.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav&v=418097696234)

| 操作 | 行为 |
| --- | --- |
| 行驶中重新点选 | 用当前位置重新规划，替换原目标 |
| 点击墙、柱、服务台、闸机或斜纹避让区 | 拒绝目标并取消原导航，发出制动指令 |
| P 或暂停 | 保留目标并冻结仿真，再按继续 |
| 空格或紧急制动 | 取消当前任务，发出制动指令，保留物理惯性 |
| 方向键、WASD、Q/E | 取消导航并手动接管，松键制动 |
| C 或视角按钮 | 切换跟随、侧视、车载、俯视 |

### 原站厅地图、路径与控制

设计参考了浙江大学 Hello World 战队的[轮腿哨兵导航开源分享](https://bbs.robomaster.com/article/1938205?source=4)和 [HWSentryNav26](https://github.com/Polyacetone/HWSentryNav26)。这里借鉴了分阶段规划和状态机的思路，在现有 D1 的 JS 与 MuJoCo 环境中独立实现。无需 ROS 2。

1. [站厅模型](nav_world.py)长 22 m、宽 14 m。四面围墙、六根立柱、一个服务台和四台闸机共用一份几何数据，分别用于物理碰撞、地图和 3D 显示。起点为 (0, 0)，地图向右为 +X，向上为 +Y。
2. [路径搜索](nav_planner.js)默认以 12.5 cm 栅格做八邻域 A*。用半径 0.62 m 的圆近似带转向余量的车身，拒绝切角，靠墙路径代价更高。简化折线时沿整条线段检查圆形包络，空间允许时额外保留 16 cm。
3. [跟踪器](nav_control.js)根据位姿、航向误差、角速度和距转折点的距离规划局部速度。大转角先转向，直段加速，接近目标时减速。靠近障碍的目标允许向空旷侧微调转向参考，最多 6 cm。地图标记、到达判定与停车误差始终采用原始点击坐标。
4. [三轴策略](vector_policy.js)执行前进和偏航指令，启用 PPO 后可同时执行横移，原跟踪器的侧移指令为零。前进指令上限 0.80 m/s，实际车速可以有瞬态超调。轨迹由轮地接触和关节驱动产生。导航层不会改写机器人位姿。失去直达下一路点的通道时重新搜索，多次失败或持续 5 s 没有进展会取消行驶。
5. 距目标不超过 9.5 cm 时开始停车确认，允许惯性造成的偏差至 15 cm。行驶后需连续 0.20 s 满足平面速度低于 0.045 m/s、偏航角速度绝对值低于 0.09 rad/s，才显示到达。

**适用范围**　这是独立的平地站厅仿真，使用预先给定的静态几何和 MuJoCo 的位姿。D435 深度帧参与局部避障。当前全局规划不从相机重建地图。尚未接入真实站点、SLAM、动态行人预测、跨楼层或上下台阶导航，也没有移植原项目的动力学 A*、MINCO 或 FDDP 控制器。原有越野路线和训练权重保持不变。

### 原站厅仿真测试

固定路线连续行驶到 A 东厅、B 北厅、C 南厅，再返回起点。每组四段之间不复位。每个目标只有满足停车判据才算成功。表中最小距离从采样时的机身中心量到最近障碍表面，包含 0.62 m 的规划包络。

| 测试 | 完成 | 停车误差 | 最小中心距离 |
| --- | ---: | ---: | ---: |
| Mac 原生，40 ms、交替 20–100 ms、80 ms | 12/12 | 6.2–9.5 cm | 0.739 m |
| 浏览器 WASM，20、40、80 ms | 12/12 | 5.0–9.4 cm | 0.743 m |
| 浏览器 WASM，固定 68 个随机目标，20–80 ms 变间隔 | 68/68 | 3.2–11.6 cm | 0.646 m |

随机目标平均停车误差 8.3 cm。初测时靠近西南立柱的目标 (0.052, −3.922) 触发了避让区保护。加入末段转向余量后，按原目标和指令间隔重测，这一段的停车误差为 7.5 cm。固定测试集用于开发回归，结果仅代表该场景。两端还在 Chrome 中检查了误点、暂停恢复、中途改点、手动接管、制动、复位和移动端布局。

在已配置好驾驶环境并已缓存 D1 资源的仓库根目录运行以下命令。WASM 测试从本机读取已校验的原厂 XML，静态网页不会打包原厂 XML 或网格。

```sh
.venv_mac/bin/python -m unittest d1_mac.test_drive_server d1_mac.test_drive_ui
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/site
node d1_mac/test_nav_planner.mjs .mac-cache/site
node d1_mac/test_nav_sampling.mjs .mac-cache/site
node d1_mac/test_nav_map.mjs
node d1_mac/test_nav_native.mjs --hub
node d1_mac/test_nav_native.mjs --hub --floors
node d1_mac/test_nav_wasm.mjs .mac-cache/site --hub
node d1_mac/test_nav_wasm.mjs .mac-cache/site --hub --floors
node d1_mac/test_nav_native.mjs
node d1_mac/test_nav_wasm.mjs .mac-cache/site
node d1_mac/test_nav_wasm.mjs .mac-cache/site --stress
node d1_mac/test_drive_browser.mjs .mac-cache/site
node d1_mac/test_drive_stride.mjs .mac-cache/site
```

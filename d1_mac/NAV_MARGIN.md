# D1 在大站厅里绕行、跳越与让行

> **[相机自主越障 · 11 cm 横条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=b70c3d0423c4)**　点「侧视」和「试跑」，观察 D1 测量横条、选择动作并落地。可切换到[旧手工动作](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapManual&v=b70c3d0423c4)或[落区受阻](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapBlock&v=b70c3d0423c4)。封闭仿真试验道中，24 组未参与训练的 11 × 4 cm 横条均跳越到达。[训练方法、逐次数据与适用范围](NAV_LEAP.md)

[大地图与路线对比](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e) · [固定横条跳越](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=jump&v=4263e307f81e) · [同一横条绕行](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=detour&v=4263e307f81e) · [13 人前后交汇](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rear&motionSeed=106&localMode=density&v=4263e307f81e)

Mac 运行 [run_nav.command](../run_nav.command)，使用本地原厂外观模型。公开版使用轻量外观。两个版本都运行 MuJoCo 仿真，均未连接实机。

## 大地图

枢纽由 66 × 42 m 扩至 110 × 70 m，面积从 2,772 增至 7,700 m²。保留核心地面、起点、A–E 和 14 处原有路面，增加 F 北广场、G 南廊、H 东广场、I 巴士厅与 J 接驳厅。点「俯视」再点「全景」查看全站。选择「对比路线」和 I，可同时看 8 种算法。原站厅仍可单独选择。

![通往 I 巴士厅的八种路线](results/nav/expanded.png)

本轮重训了全局 Q-learning 和 Expected SARSA。每种策略在两个仿真引擎上都从起点分别驶向十个目标，使用原跟踪器，每次独立重置。[40 次闭环行驶](results/nav/rl_hub_110x70.csv)均停车达标，最大停车误差 9.75 cm。详见[训练和规划评估](NAV_RL.md)。这些长路线按静态站厅测试，人流另在起点附近测试。

## 同一根横条，两种走法

在「封闭试验道」选「5 cm 横条 · 跳越」，切到「侧视」，点「试跑」。然后选择「同一横条 · 绕行」再试一次。起点与终点不变，终点为 (4.8, 0) m。横条中心在 (2.5, 0) m，横长 1.64 m、高 5 cm、进深 4 cm。任一部件碰到横条都会判碰撞。

![在线轻量版跳越试跑](results/nav_jump/demo.png)

| 通行方式 | Mac 达标 | 网页达标 | 两端平均仿真用时 | 最大停车误差 |
|---|---:|---:|---:|---:|
| A* 绕行 | 4/4 | 4/4 | 12.09 s | 11.22 cm |
| 直线跳越 | 4/4 | 4/4 | 5.58 s | 8.06 cm |

[16 次试跑](results/nav_jump/routes.csv)改变的是上层指令间隔（20、40、60、80 ms），均使用同一固定横条。绕行按常规导航上限 0.80 m/s，跳越有 1.20 m/s 助跑，时间差同时包含路线与速度的影响。

1. [规划器](nav_planner.js)仅允许标定的低横条通过直线路径检查。默认地图仍将横条视作实体。检查进近与落地区间的静态净空、路面、朝向、初速及深度有效性。选其他目标时按常规规划。加上横条后路网与训练布局不符，表格策略回退到 A*。对比窗口显示普通绕行路线，跳越用专用试跑入口。
2. [上层导航](nav_control.js)授权本次动作。[Mac](drive_server.py)与[浏览器](drive_adapter.js)均在 50 Hz 校验航向、姿态、横向偏差、车速和前向回波。中心距横条首次进入 0.70–0.74 m、速度在 1.16–1.26 m/s 才触发。进近条件失效即取消。制动、通信超时或手动接管会撤销动作，已获得的动量仍由物理仿真推进。
3. 跳跃使用手工设定的关节时序，依次预蹲、蹬伸、收腿、缓冲和恢复。保持现有电机、限幅、延迟及轮地碰撞。未直接改写位姿，也未施加外部冲量。普通人流和车辆场景禁用跳跃。前向深度只检查可见障碍，横条尺寸和定位来自已知场地。未训练跳跃 PPO，未验证陌生障碍识别或实机着陆。

独立底层实验在 2 ms 物理子步检查接触和轮面到横条的几何距离。1.20 m/s 助跑下，最长连续无接触 0.296 s，机身前移 45.22 cm，最低轮底离地峰值 18.35 cm，机身升高 12.11 cm，俯仰峰值 2.604°，轮面到横条的最小距离为 4.69 cm。同样直行而关闭腿部动作会碰撞。[40 组尺寸扫描](results/nav_jump/sizes.csv)中有 24 组通过。在相同 4 cm 进深下，高度 10 cm 时余量仅约 8 mm，11 cm 时碰撞。轮底离地峰值不能用作可跨越高度。

## 前后交汇与停车

沿用[原自适应车速 PPO 权重](NAV_DENSITY.md)。前向 D435 稀疏观测仍负责估计占用和接近风险。在最后一个前景回波消失后平滑恢复速度，减少连续横穿时的抢行。临近终点调整减速曲线，制动距离门槛从 9.5 cm 改为 7 cm。停车判据不变。

新增的**仿真后向测距器**位于车身中心后方 40 cm、低 12.5 cm，随航向转动，10 Hz、33 束、160°、量程 3 m。紫色点和「后距」表示回波，后距从车体中心计算。[后向约束](nav_rear.js)按曝光位姿对齐最近 0.31 s 的回波，估算接近速度，只收缩朝障碍接近的指令分量。帧缺失或超过 0.24 s 时禁止倒车和横移。控制器不读取行人身份或真实轨迹。实机若要获得相同观测，需要另配后向传感器并验证视野与安装位置。侧方依然有盲区。

![13 人前后交汇中的后向测距](results/nav_margin/demo.png)

| 工况 | 每端到达 | 平均用时 Mac / 网页 | 最小人距 Mac / 网页 |
|---|---:|---:|---:|
| 原七类人流 | 35/35 | 12.02 / 12.04 s | 0.8257 / 0.8253 m |
| 目标偏至 (4.6, 0.5) m | 35/35 | 11.90 / 11.97 s | 0.6304 / 0.6305 m |
| 13 人前后交汇 | 5/5 | 14.14 / 14.03 s | 0.7080 / 0.7085 m |
| 前后交汇追加种子 | 20/20 | 14.28 / 14.22 s | 0.7057 / 0.7057 m |
| 前后交汇关闭行人避让 | 5/5 | 14.14 / 14.03 s | 0.7080 / 0.7085 m |

[逐次记录](results/nav_margin/evaluation.csv)含本轮 200 次和 30 次对照。两端都到达 100/100 次，物理子步未检测到碰撞。人距为 60 ms 采样的 D1 中心到行人圆柱表面距离。0.62 m 是规划包络半径。最紧的一次是偏置目标下的 12 人交汇 #7419，仅余约 1 cm，不能据此保证未测试的人流安全。

- 原 35 组平均时间此前为 12.10 / 12.12 s，最大停车误差从 10.51 / 11.43 cm 降至 9.22 / 9.25 cm。
- 偏置目标下的聚集 #106，Mac 人距从 0.6121 增至 0.7048 m，用时从 22.68 增至 23.34 s。网页人距从 0.6121 增至 0.7055 m，用时从 22.56 增至 23.34 s。
- 新场景保留原来的 12 人，再加 1 名从后方横穿的行人。上一版仅用前向观测时两端各 5/5 碰撞。本轮屏蔽后向回波也各 5/5 碰撞。前后观测同时启用才通过。表中各组共用部分种子和场景，不能按独立随机样本解读。

## 复跑

在仓库根目录完成[驾驶环境安装](DRIVE_WEB.md)后，沿用同一 Python 环境与 Node。尺寸扫描是单独的物理实验。网页故障注入测试另外需要 Playwright 与 Chrome。

```sh
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/site
.venv_mac/bin/python -m unittest d1_mac.test_jump_physics
.venv_mac/bin/python -m d1_mac.test_jump_physics --sizes .mac-cache/sizes.csv
node d1_mac/test_jump_physics.mjs .mac-cache/site
node d1_mac/test_nav_local.mjs
node d1_mac/test_nav_rear.mjs .mac-cache/site
node d1_mac/test_drive_loading.cjs .mac-cache/site
seeds=42,106,973,2026,7419
extra=17,58,721,1971,5625,19551,29131,73467,205446,867520,879,5611,28553,50880,75368,91552,116105,225832,361023,752882
for engine in "" --native; do
  node d1_mac/test_nav_jump.mjs .mac-cache/site $engine
  node d1_mac/test_nav_people.mjs .mac-cache/site $engine --mode=density --strict --seeds=$seeds --case=all
  node d1_mac/test_nav_people.mjs .mac-cache/site $engine --mode=density --strict --seeds=$seeds --case=all --goal=4.6,0.5
  node d1_mac/test_nav_people.mjs .mac-cache/site $engine --mode=density --strict --seeds=$seeds --case=rear
  node d1_mac/test_nav_people.mjs .mac-cache/site $engine --mode=density --strict --seeds=$seeds --case=rear --no-react
  node d1_mac/test_nav_people.mjs .mac-cache/site $engine --mode=density --strict --case=rear --seeds=$extra
  node d1_mac/test_nav_people.mjs .mac-cache/site $engine --mode=front --case=rear --seeds=$seeds
done
```

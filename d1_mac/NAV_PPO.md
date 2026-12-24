# D1 用相机绕开临时障碍

**[D1 动态避障 · 随机试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=random&motionSeed=42&localMode=motion&v=0a3c34e0c695)**　点「试跑」看 D1 避让移动搬运车，点「换一组」可重抽车流。也可直接试 [双车交错 #42](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=traffic&motionSeed=42&localMode=motion&v=0a3c34e0c695)，切换静态、动态 PPO 对比。[训练与同场评测](NAV_MOTION.md)

[居中箱](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&localMode=ppo&challenge=center&v=418097696234) · [Q-learning 与 PPO 双箱转弯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&method=qlearn&localMode=ppo&challenge=transfer&v=418097696234) · [查看 126 条仿真记录](results/nav_ppo/evaluation.csv)

点击「试跑」。青线表示全局计划，蓝线记录实际轨迹，橙点表示深度回波。左下方的 13 根柱从左至右对应相机视野，柱越高代表越近。切换到「原跟踪器」后再点「重新试跑」，可以让同一台 D1 从原位面对同一组箱子。也可点地图另选目标。更换临时箱会复位。按空格制动，方向键可手动接管。

[![网页轻量版 D1 在全局直线外横移，地图显示相机回波与实际轨迹](results/nav_ppo/demo.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&localMode=ppo&challenge=center&v=418097696234)

## 从地图到车轮

1. [八种全局规划器](NAVIGATION.md)依据静态地图给出下一路点。临时箱在 MuJoCo 里可被碰撞和观测，建全局地图时会剔除。评估脚本还会从控制器输入中删去箱体坐标与测试编号。
2. 机身前方的模拟 D435 以 10 Hz 采样。使用 40 列、120 行稀疏深度，按相机外参和重力方向投影，滤掉地面与低矮路面。以相机为原点，在 −30° 到 +30° 每隔 5° 取一个扇区最近水平距离，上限 4 m。代码见 [Mac](drive_server.py) 和 [WASM](drive_adapter.js)。180 对同步数据包的距离在毫米精度一致，曝光时间与位姿也通过了对照。
3. [局部策略](nav_ppo.js)以曝光时的仿真位姿配准回波，再向当前路点方向投影。31 个输入包括 13 个当前距离、11 条带状区域的近期占用、目标方向正弦和余弦、距离、实测前向和横向速度、偏航角速度及局部介入权重。网络两层隐藏层分别为 48 和 32 个单元，输出前进比例、横移和转向修正。在线使用动作均值。
4. [跟踪器](nav_control.js)按障碍与当前路段的距离、前方距离及航向偏差计算混合权重。路线畅通时保留原跟踪指令，出现遮挡时混入 PPO 输出。前进指令不超过 0.8 m/s，横移不超过 0.24 m/s，偏航不超过 0.68 rad/s。实测瞬时速度可能超出指令值。原有低矮路面限速、终点制动、偏离路线再规划、无进展退出和手动接管都保留。深度帧缺失、无效或超过 240 ms 时，PPO 导航请求制动。
5. [三轴运控策略](vector_policy.js)将速度指令转成轮速与腿部动作。局部策略不直接控制关节，也没有修改原有越野权重。

## 训练与仿真迁移

在 Apple 芯片 Mac 的 CPU 上训练。用 [C++ 二维环境](nav_ppo_env.cpp)模拟前置相机、视角盲区、深度噪声、射线丢失、速度滞后和横移响应变化。课程逐步引入更近的箱子、旋转、连续双箱与侧面干扰。箱体真值用于模拟深度、碰撞和计算奖励。奖励鼓励靠近目标并抵达，惩罚碰撞、超时、靠得太近、过大的横移与偏航、长时间偏离原路线。

[PyTorch PPO](nav_ppo_train.py)采用 256 个并行环境、每段 64 步、180 次迭代，共 2,949,120 步。折扣 0.99，GAE 参数 0.95，裁剪 0.2，每轮更新 4 遍。仅在混合权重非零的有效样本上更新动作网络，价值网络使用全部样本。种子 33071，首次训练循环约 11.5 秒，同机复训导出相同权重。[训练记录](results/nav_ppo/training.json)中的成功率是当轮结束的训练回合统计。MuJoCo 只用于后续闭环验证。

**转弯时的盲区**　训练保留 4.5 秒回波。首次用 Q-learning 或 Expected SARSA 接北侧双箱路线时，第二箱在转弯时离开视野。虽然到达，车身中心距箱面最低仅 0.441 m。延长到 8 秒后为 0.554 m。最终部署仍保留 8 秒，并对 1.5 秒以上的历史点逐渐放宽 PPO 介入范围，3.5 秒时最多增加 0.32 m。保持同一网络权重，60 ms 指令周期复测最低 0.803 m。这里调整了控制器与策略的混合方式，这两条北侧路线是开发回归用例。

## 运行结果

每次从同一复位姿态出发。下表为 60 ms 指令周期，要求无碰撞、停稳、误差不超过 15 cm，PPO 另查采样中心到障碍表面的距离大于 0.62 m。两端运行的是同一组任务。测试故意选择穿过箱子或贴近箱子的路线，原跟踪器看不到箱子，结果不能代表任意路线上的事故概率。

| 枢纽工况 | Mac 原跟踪 | Mac PPO | WASM 原跟踪 | WASM PPO | PPO 最小中心净距 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 左偏、右偏、居中、连续双箱 | 0/4 | 4/4 | 0/4 | 4/4 | 0.917 m |
| 预先留出的 6 个不同位置与尺寸 | 0/6 | 6/6 | 0/6 | 6/6 | 0.658 m |
| 多转弯全局路线与临时箱 | 0/8 | 8/8 | 0/8 | 8/8 | 0.707 m |
| 相同目的地、无临时箱 | 1/1 | 1/1 | 1/1 | 1/1 | 1.117 m |

多转弯组包含 A* 的两个北侧目标，Q-learning 和 Expected SARSA 各自的两个北侧目标与西厅目标。部分前段路线重合。用「双箱转弯」与 Q-learning 试跑第一条北侧路线时，全局策略查表 3 次，计划净距只有 0.177 m，PPO 从相机得到障碍信息后绕行，在 24.54 秒停稳。

- 左偏箱时向右绕约 1.15 m，右偏箱时向左绕约 1.16 m。居中箱的前进指令最低降到 0.44 m/s，横移指令峰值 0.23 m/s，停车误差 9.48 cm。无箱直行用时 6.90 秒，居中绕行用时 9.96 秒。
- 原有 A–E 五个目的地，Mac 用 A* 加 PPO 完成 5/5。WASM 分别搭配 A*、Q-learning 和 Expected SARSA 完成 15/15。另将前两组十个箱体用例在 WASM 用 20、40、80 ms 各复测一遍，共完成 30/30，最大停车误差 11.67 cm。
- 逐次记录的 clearance 是采样中心到全部障碍的最小距离，tempGap 只看临时箱，单位米。0.658 m 相对 0.62 m 规划半径只多 3.8 cm。approachCmd 取距箱面 1.6 m 内、离终点超过 1 m 且实测前进速度超过 0.20 m/s 时的最小前进指令。采样净距不能替代连续碰撞检测。

**适用范围**　使用已知全局地图、模拟相机与 MuJoCo 定位。箱子是未写入全局图的静止障碍，历史点不能预测移动行人。低矮台阶、侧后方盲区、完全堵死的通道、定位漂移与实机均未在这些用例中验证。

## 复现

在配置好 [Mac 驾驶环境](DRIVE_WEB.md) 的仓库根目录，使用 C++17、PyTorch 与 Node。已带训练权重，直接运行 ./run_nav.command 即可。以下命令把复训结果写到缓存目录并和发布权重比对。

~~~sh
.venv_mac/bin/python -m d1_mac.nav_ppo_train .mac-cache/ppo
cmp .mac-cache/ppo/policy-180.js d1_mac/results/nav_ppo/policy.js
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/site
node d1_mac/test_nav_depth.mjs .mac-cache/site
node d1_mac/test_nav_local.mjs
node d1_mac/test_nav_ppo.mjs .mac-cache/site --native --classic
node d1_mac/test_nav_ppo.mjs .mac-cache/site --native
node d1_mac/test_nav_ppo.mjs .mac-cache/site --holdout
node d1_mac/test_nav_ppo.mjs .mac-cache/site --combined --method=qlearn
node d1_mac/test_nav_ppo.mjs .mac-cache/site --goals --method=sarsa
~~~

省略 --native 会使用 MuJoCo WASM。加 --trace 输出每 0.12 秒的轨迹、速度、观测和指令。--dt 支持 20、40、60、80 ms。

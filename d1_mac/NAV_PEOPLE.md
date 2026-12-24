# D1 在地铁换乘厅避让行人

**[地铁站自主调速 · 12 人交汇 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=peak&motionSeed=106&localMode=density&v=062ef463e4ff)**　点「试跑」看 D1 判断前向占用和风险。保留种子，切换「PPO 人流避让」和「PPO 自适应车速」对比。还可以试 [8 人双向横穿](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=dense&motionSeed=42&localMode=density&v=062ef463e4ff)。[训练、同场对照与边界](NAV_DENSITY.md)

[试跑高峰人流 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rush&motionSeed=106&localMode=people&v=b757b3c0b6c0) · [随机行人 #42](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=walk&motionSeed=42&localMode=people&v=b757b3c0b6c0) · [逐次评测](results/nav_people/evaluation.csv) · [训练记录](results/nav_people/training.json) · [上一轮搬运车策略](NAV_MOTION.md)

打开页面后点 **试跑**，目标是起点前方 4.8 m 的黄圈。地图上绿色为全局路线，蓝色为实际轨迹，橙点为深度回波。点地图可以另选目的地。用「换一组」重新采样，保留种子、场景和目标，切换「PPO 动态避障」与「PPO 人流避让」即可对比。Mac 上可用 `./run_nav.command` 加载本地 3D 模型。公开网页使用简化模型。

![网页轻量版中的 D1 和高峰人流](results/nav_people/demo.png)

## 五种遭遇

场景只覆盖换乘厅起点附近的通道。每个种子固定行人初始位置、出发时刻、走向和步速等随机量。行人用半径 0.22 m、高 1.70 m 的运动圆柱模拟遮挡和接触，3D 人物按运动方向和步速摆动四肢。D1 主动停下时行人继续行走，暂停仿真时一起冻结。

| 试跑 | 人数 | 行为 |
|---|---:|---|
| 随机行人 `walk` | 2 | 先后从相反方向横穿，速度 0.68–1.28 m/s |
| 人群聚集 `group` | 4 | 三人结伴走到通道中央停留 1.1–2.2 s，旁边还有一人等候 |
| 柱后横穿 `blind` | 1 | 实体立柱遮住视线，行人以 1.05–1.45 m/s 从柱后走出 |
| 互动让行 `social` | 2 | 迎面行人预测冲突后向一侧绕行，另有一人横穿 |
| 高峰人流 `rush` | 5 | 柱后横穿、三人聚停、可主动停步的斜穿行人同时出现 |

互动行人每 20 ms 根据相对位置和速度预测未来 1.85 s 内的最近距离。关闭「行人避让」会保持初始条件，取消迎面侧让和斜穿等待。开启时，D1 行为不同会导致行人后续轨迹不同。行人的反应由规则生成，未模拟拥挤人群之间的推挤、全站客流或真实乘客的行为分布。

## D1 怎样决定让行

1. 全局 A* 使用静态地图和仿真定位。临近立柱时，跟踪器尽量先沿通道通过，再转向有横向偏移的目标。
2. 仿真 D435 以 10 Hz 采集前方 13 个方向的深度，最远 4 m。用曝光时的位姿把最近 2.65 s 的回波投到当前路点坐标系，形成五段历史。网络输入共 85 维，包含当前深度 13、历史 65、路点方向和距离 3、机身速度 3、沿路线的静态地图通行余量 1。行人真值、编号、意图、种子和场景类型均不进入网络。
3. PPO 网络使用 48 和 32 个单元的两层 tanh 隐藏层，输出纵向速度调节、横移和偏航修正。近距离允许倒退。前方最多 2.4 m 的静态净空决定横向动作的可用幅度。人流模式的前进指令上限从上一轮 0.80 降到 0.36 m/s，狭窄处可降到 0.29 m/s。这是局部导航限速，实际瞬时合速度可能更高。
4. 保留明确的保护规则。开阔处，地图外的新回波从超过 2.10 m 突入 1.62 m 以内时制动 0.9 s。窄道里，对快速逼近至 1.11 m 内的目标可触发短时后退，连续一次最多 2.1 s，后退指令为 −0.43 m/s。只检查后方静态地图，缺少后向动态感知。保护后退期间暂缓停滞判断。失去有效深度时停车。

训练使用 C++ 二维代理动力学和 CPU PyTorch，随机化行人的速度、间隔、等待、避让意愿、柱位、终点后方墙距、响应迟滞及滑移。奖励鼓励目标进度、到达和保持距离，惩罚近人高速、贴墙、过度侧移和旋转、耗时、碰撞与超时。训练中开放区最高指令为 0.42 m/s。最终选用的训练在这台 Mac 上运行了 256 × 64 × 1,050 = 17,203,200 步，训练循环 74.21 s，不含编译、其他候选轮次、评测和渲染。末批带探索的训练成功率为 77.18%。下面的到达率来自导出确定性策略后的完整 MuJoCo 闭环仿真。

## 同场对照

每端 5 种场景 × 5 个种子，默认目标 (4.8, 0) m。主测试用于开发和选择策略。两端独立运行同一批工况，不能合并为 50 个独立场景。表中「同时达标」要求到达且全程采样净空超过 0.62 m。

| 控制方式 | Mac 到达 | Mac 同时达标 | 网页到达 | 网页同时达标 |
|---|---:|---:|---:|---:|
| 上一轮动态 PPO `motion` | 20/25 | 13/25 | 20/25 | 14/25 |
| 同样的限速、跟踪和保护，关闭 PPO 输出 `guard` | 22/25 | 20/25 | 22/25 | 20/25 |
| 人流 PPO 加保护 `people` | 25/25 | 25/25 | 25/25 | 25/25 |

- 上一轮每端各碰撞 5 次，新策略各 0 次。关闭 PPO 输出后，每端 3 次碰撞均在人群聚集场景，另 2 次在该场景到达但净空不足。保持同样的保护规则，加入 PPO 后五组均达标。
- Mac 上两轮都到达的 20 组，平均耗时从 12.29 s 增至 16.07 s。网页对应为 12.23 s 和 16.04 s。新策略主测试最小人距为 0.748 m，最大停车误差约 9.0 cm。整体提升包含减速带来的收益。
- Mac 主测试 12/25 组测到持续减速，5/25 组符合严格的先让后走判定，后者均在随机行人场景。人群聚集时平均最大路线偏移 0.88 m。网页分别为 12/25、6/25 和 0.88 m。柱后和高峰主测试在保守限速下通过，未触发严格减速判定。路线偏移也可能来自跟踪器切弯。
- 高峰 #106 中，上一轮在 7.16 s 碰撞，新策略在 15.72 s 到达，停车误差 7.4 cm。关闭行人避让后，上一轮在 3.56 s 碰撞，新策略累计后退约 0.90 m，在 20.70 s 到达。该次属于主动后退，未计入严格让行次数。

### 追加测试与边界

| 条件 | Mac | 网页 | 说明 |
|---|---:|---:|---|
| 目标改为 (4.6, 0.5) m | 25/25 | 25/25 | 早期 Mac 版本有一次停滞，修正通道跟踪后全量复测 |
| 额外种子，每端各 10 个不同种子 | 50/50 | 50/50 | 最小采样净空分别为 0.652 和 0.661 m |
| 关闭行人避让，迎面和高峰各 5 组 | 10/10 | — | Mac 上一轮到达 5/10，净空同时达标 0/10 |

追加测试表中的分子均为新策略到达且净空达标的次数。这些有限测试仅支持局部通道和指定目标下的仿真表现。当前没有验证任意目标、后方来人、密集客流或实机运行。

### 如何读逐次数据

- `evaluation.csv` 有 320 行，含新旧策略、消融及追加工况。按 `suite, engine, mode, kind, seed` 区分试验。单位为 m、s、m/s。每 60 ms 发送指令并采样距离，接触在 MuJoCo 物理子步判断。45 s 内到达目标、误差不超过 0.15 m、合速度小于 0.045 m/s 且偏航角速度小于 0.09 rad/s 才记为到达。
- `minGap` 是 D1 中心到行人圆柱表面的最小采样距离。`clearance` 还计入静态障碍。`envelopeOK` 表示该值严格超过规划半径 0.62 m。这些量不能解释为两者外壳之间的净距。
- `slowed` 要求离终点超过 1 m、附近 2.2 m 内有人，指令与实测合速度相对过去 1.5 s 的同一时刻均下降至少 0.15 m/s，持续至少 0.12 s。
- `robotYield` 要求起步后前方 1.8 m 内有接近的行人、无人主动避让、离终点超过 1 m，指令和实测合速度均降到 0.20 m/s 以下或相等至少 0.24 s，随后均恢复到 0.25 m/s 以上。`pedYieldCount` 单独统计主动避让的行人。`backupMeters` 统计实测纵向速度低于 −0.05 m/s 时的倒退里程。

## 复现

从仓库根目录使用现有 Mac 环境、C++17 和 Node 24.24。构建网页依赖见 [在线驾驶](DRIVE_WEB.md)。测试默认加载仓库中的 `results/nav_people/policy.js`。下面的训练单独写到缓存目录，方便比较权重。浏览器交互采用实际运行节奏，耗时可能略有变化。

```sh
.venv_mac/bin/python -m d1_mac.nav_ppo_train .mac-cache/people --people --iterations 1050 --seed 17043
cmp .mac-cache/people/policy-1050.js d1_mac/results/nav_people/policy.js
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/site
node d1_mac/test_people_world.mjs .mac-cache/site
seeds=42,106,973,2026,7419
for engine in --native ''; do
  for mode in motion guard people; do
    node d1_mac/test_nav_people.mjs .mac-cache/site $engine --mode=$mode --seeds=$seeds
  done
  node d1_mac/test_nav_people.mjs .mac-cache/site $engine --strict --goal=4.6,0.5 --seeds=$seeds
done
for mode in motion people; do
  for scene in social rush; do
    node d1_mac/test_nav_people.mjs .mac-cache/site --native --no-react --mode=$mode --case=$scene --seeds=$seeds
  done
done
node d1_mac/test_nav_people.mjs .mac-cache/site --native --strict --seeds=59105,60374,480185,14745,78672,301022,15867,411727,612196,131636
node d1_mac/test_nav_people.mjs .mac-cache/site --strict --seeds=17,58,721,1971,5625,19551,29131,73467,205446,867520
```

加 `--case=rush --seeds=106 --trace` 输出单场逐帧记录。两端行人几何、遮挡、接触、暂停与互动的交叉测试共检查 3,793 个人物位姿样本。

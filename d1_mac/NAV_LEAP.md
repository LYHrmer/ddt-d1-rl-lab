# D1 用相机选择滚过、抬腿、跳越或绕行

> **[全局越障选路](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=balanced&v=a73b8a44b0d4)**　点「试跑」比较地面绕行与跳越，或在地图上选点。可体验[连续抬腿与跳越](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkChain&v=a73b8a44b0d4)和[落区受阻改道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkBlock&v=a73b8a44b0d4)。[落地恢复训练、选路成本与逐次结果](NAV_LINKS.md)

[11 cm 横条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=b70c3d0423c4) · [强制旧动作对照](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapManual&v=b70c3d0423c4) · [落区受阻](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapBlock&v=b70c3d0423c4)

点「侧视」和「试跑」。右侧显示相机估计的高度、进深、横宽、落区状态、决策时实测车速和动作阶段。换接近速度会复位。Mac 可通过 [run_nav.command](../run_nav.command) 打开原厂外观版本，再选择换乘枢纽里的横条试验。公开版采用轻量模型。

![网页轻量模型跳跃时的收腿、相机读数和路线](results/nav_jump_rl/demo.png)

## 同样高的障碍，什么时候跳

下表是标准试验道的闭环结果。机器人从静止开始，接近速度指令 0.55 m/s，目标在前方 4.8 m。横条沿行进方向的尺寸称为进深，左右方向的尺寸称为横宽。

| 障碍 | 策略选择 | 观察 |
| --- | --- | --- |
| [1.5 cm 压条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapLow&v=b70c3d0423c4) | 滚过 | 轮面接触压条，到达 |
| [5 cm 横条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapStep&v=b70c3d0423c4) | 抬腿 | 前后轮分时越过，车轮未碰横条 |
| 11 cm 高、4 cm 深，落区可用 | 跳越 | 5.50 s 到达，停车误差 7.68 cm |
| [11 cm 高、32 cm 深](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapLong&v=b70c3d0423c4) | 绕行 | 保留障碍占地，走侧面 |
| 11 cm 高、4 cm 深，后方 70 cm 处另有障碍 | 绕行 | 相机检测到落区受阻 |
| [18 cm 高](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapTall&v=b70c3d0423c4) | 绕行 | 走侧面到达 |

## 和原有动作比较

[旧版](NAV_MARGIN.md)只允许在标定的 5 cm 横条上使用手工跳跃。为测试动作余量，本轮**强制**在 11 cm 横条执行旧动作。双方共享相机、接近指令、障碍和目标。旧动作助跑设定 1.20 m/s，新动作 1.28 m/s，起跳时机与关节轨迹也不同。比较反映整套动作的变化，不能单独归因于 PPO。

| 未参与训练的工况 | Mac 原生 | 网页 MuJoCo WASM |
| --- | ---: | ---: |
| 11 × 4 cm，强制旧手工动作 | 1/24 | 1/24 |
| 11 × 4 cm，相机自主选择并跳越到达 | 24/24 | 24/24 |
| 低压条、抬腿、过高、过厚、落区受阻 | 20/20 | 20/20 |

两端使用同一批工况。24 组随机改变起始距离、横宽和接近指令，采样区间分别为 2.32–2.68 m、0.95–1.90 m、0.32–0.80 m/s。决策时实测速度为 0.43–0.70 m/s，接着执行助跑。另 20 组中各端均为 4 次滚过、4 次抬腿、12 次绕行。测试同时检查网络原始选择与实际执行一致。成功要求到达、位置误差小于 15 cm、平面速度小于 0.045 m/s。跳越还检查腾空和无碰撞。

按原生 MuJoCo 每 2 ms 复算全机碰撞几何到横条的最短距离。24 次自主跳越中最小值为 **30.48 mm**，最大绝对俯仰约 **5.11°**。标准场景连续无接触 0.312 s，水平飞行 0.506 m，最近的是左后小腿，间距 32.91 mm。旧动作在 2.54 s 触发后轮碰撞。碰撞按物理引擎接触记录判定，接触裕量可能使几何距离仍略大于零。

[原生与网页逐次记录](results/nav_jump_rl/navigation.csv) · [500 Hz 复算结果](results/nav_jump_rl/clearance.csv) · [障碍生成器](jump_lanes.py)

## 训练设计

1. **观测**。按装配位置和 D435 内参从 MuJoCo 生成理想深度。对 9 列逐行测距，再沿横条密采样估计横宽，结合姿态和地平面检查左右轮的落地区域。10 Hz 更新，最近 5 帧用里程计补偿距离。已知地图用于站厅规划，试验障碍的真实尺寸从规划输入移除，绕行使用实测占地和余量。[相机算法](jump_vision.py) · [策略输入](nav_cross.js)
2. **动作**。交叉熵法（CEM）按物理仿真回报搜索预蹲、蹬伸、收腿、落地、轮速和随实测车速变化的触发距离。最终跳跃训练 28 代，每代 36 个候选，兼顾平均与最差回报，计入轮面和小腿净空、碰撞、俯仰、回弹和速度恢复。输出 50 Hz 的前后腿与轮速序列。抬腿单独拟合前后轮相位。起跳后按序列执行，未训练逐帧空中反馈策略。[动作搜索](jump_train.py) · [跳跃参数](results/nav_jump_rl/motor.json) · [抬腿搜索](jump_step_search.py)
3. **选择**。接近约 0.4 s 后，用高度、进深、横宽、中心距离、实测速度和落区可用标记做一次离散 PPO 决策。72 组训练场景每组执行四种请求，记录 288 条物理试验。回报奖励到达，扣除碰撞、耗时、俯仰、速度波动和动作代价，被安全检查否决的请求单独扣分。先增加低矮障碍采样，再回到全分布。6–24–4 网络按当前策略从缓存回报中采样 650 × 512 次，重复采样不增加物理试验数。[训练程序](jump_choice_train.py) · [原始试验](results/nav_jump_rl/options.jsonl) · [训练记录](results/nav_jump_rl/choice_training.json)
4. **执行限制**。横宽超出视野或落区不确定时只允许绕行。没有有效观测时停止。距障碍中心约 1.1 m 再测一次，落区、尺寸、速度或姿态不符合条件时取消起跳。只在封闭直线试验道开启，假设水平地面、正对单道平顶横条。尚未覆盖真实相机立体匹配误差、任意斜向障碍、连续跳跃或实机落地冲击。

## 原有功能回归

- [地形逐次对照](results/nav_jump_rl/terrain.csv)与提交 `2d42ce0` 比较。80 组路线、10 组直线、48 组楼梯及混合地形、16 组坡道全部通过，154 组比较项一致。5 m/s 直线保持。楼梯和混合地形中原有 4 组速度跟踪误差仍超过 10%。
- [人流逐次对照](results/nav_jump_rl/crowd.csv)中原生与网页各 100 次，全部到达，碰撞 0 次。最小采样距离 0.6304 m，从机器人中心量到行人表面。人流中沿用原避让策略并禁跳。这项复测只验证原功能，没有验证在人群里起跳。

## 在 Mac 上复现

在仓库根目录使用已有的 [Mac 环境和模型](README.md)。以下命令将实验输出保存在缓存目录，闭环测试默认使用仓库内发布的动作和决策权重。

```sh
source .venv_mac/bin/activate
mkdir -p .mac-cache/leap
python -m d1_mac.jump_train .mac-cache/leap --leg-clearance
python -m d1_mac.jump_train .mac-cache/leap --holdout
python -m d1_mac.jump_step_search
node d1_mac/test_nav_cross.mjs --native --set=train > .mac-cache/leap/options.jsonl
python -m d1_mac.jump_choice_train .mac-cache/leap/options.jsonl --out .mac-cache/leap
cmp .mac-cache/leap/choice.js d1_mac/results/nav_jump_rl/choice.js
python -m d1_mac.drive_build .mac-cache/site
python -m unittest d1_mac.test_jump_control d1_mac.test_jump_step d1_mac.test_jump_vision d1_mac.test_jump_physics
node d1_mac/test_jump_vision.mjs .mac-cache/site
for engine in --native .mac-cache/site
do
  node d1_mac/test_nav_cross.mjs "$engine" --set=demo --dt=20 --strict
  node d1_mac/test_nav_cross.mjs "$engine" --set=mix --strict
  node d1_mac/test_nav_cross.mjs "$engine" --set=eval --strict
  node d1_mac/test_nav_cross.mjs "$engine" --set=paired
done
node d1_mac/test_nav_cross.mjs --native --set=eval --trace > .mac-cache/leap/trace.jsonl
python -m d1_mac.jump_score .mac-cache/leap/trace.jsonl --out .mac-cache/leap/gaps.csv
```

仅复训决策网络时，可以直接将 `d1_mac/results/nav_jump_rl/options.jsonl` 传给 `jump_choice_train`。独立动作验证使用已知距离，其[留出集结果](results/nav_jump_rl/motor_holdout.json)和相机闭环数据分开统计。

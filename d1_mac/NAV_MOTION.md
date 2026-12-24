# D1 在换乘通道里避让移动搬运车

**[地铁人流避让 · 高峰 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rush&motionSeed=106&localMode=people&v=b757b3c0b6c0)**　点「试跑」穿过站厅。关闭「行人避让」可观察 D1 如何应对继续前进的行人。保留种子，切换「PPO 动态避障」和「PPO 人流避让」对比两轮策略。[训练、消融与逐次结果](NAV_PEOPLE.md)

[随机动态试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=random&motionSeed=42&localMode=motion&v=0a3c34e0c695) · [双车交错 #42](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=traffic&motionSeed=42&localMode=motion&v=0a3c34e0c695) · [逐次仿真记录](results/nav_motion/evaluation.csv) · [静态避障基线](NAV_PPO.md)

点 **试跑**，D1 从换乘枢纽起点驶向前方 4.8 m 的目标。右侧地图上的橙点是相机回波，绿色是全局路线，蓝色是实际轨迹。先观察前进指令何时下降，再看横移和偏航指令如何变化。

[![双车交错时，D1 根据深度回波降速并离开全局路线](results/nav_motion/demo.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=traffic&motionSeed=42&localMode=motion&v=0a3c34e0c695)

点 **换一组** 会生成新种子并复位，再点 **试跑** 出发。选「随机动态」会同时抽取场景类别。也可固定类别，只改变车速、起点、方向或发车间隔。输入 0 到 999999 之间的整数，按回车确认。同一类别、同一种子可复现车流。选「PPO 静态避障」再点「重新试跑」，就能用同一组车流对比上一轮策略。浏览器的控制周期会受负载影响，D1 的轨迹可能略有变化。

| 场景 | 搬运车如何移动 | 网页动态 PPO 平均用时 | 最小中心到车面距离 |
| --- | --- | ---: | ---: |
| 横穿 | 从通道一侧横过路线 | 10.51 s | 1.307 m |
| 迎面驶来 | 沿通道逆向行驶，横向偏置在 ±28 cm 内 | 12.22 s | 0.833 m |
| 走走停停 | 横穿到路线中间停留 1–2 秒 | 11.10 s | 1.109 m |
| 双车交错 | 两辆车先后从相反方向横穿 | 12.12 s | 0.920 m |

车体碰撞盒为 0.48 × 0.48 × 0.80 m。搬运车按仿真时钟沿预定路线往返，在端点短暂停留。首次行驶后，D1 停下让行时搬运车继续行驶。暂停会冻结双方。Mac 原生与浏览器 MuJoCo 都在物理子步更新搬运车，检测实际接触。相机可以测到车体，静态全局地图中没有这些车。

## 动态 PPO 如何控制速度

全局规划给出下一路点，局部策略使用模拟 D435 的前向稀疏深度、仿真定位、目标方向、距离和机身速度。搬运车真值只用于场景、绘制及评测，策略拿不到种子、类别、物体编号或运动轨迹。

- 深度按 10 Hz 更新，前方 13 个方向的量程上限为 4 m。按曝光位姿把回波对齐到当前目标方向，限制在目标后方 0.48 m 以内。将历史按 0.16、0.46、0.86、1.46、2.65 秒分成五段，每段记录 13 个横向位置的回波强度。这样能分辨相同距离下不同的运动趋势。
- 输入共 84 维，含 6 个目标与速度特征、13 个当前深度特征、65 个历史特征。两层隐藏层分别为 48 和 32 个单元。实测速度先低通滤波。部署时按首次非对称回波统一左右方向，整次相遇保持同一坐标系，再把横移和偏航输出映射回车身坐标。
- 网络调节前进速度、横移和偏航。跟踪器保留航向纠偏、速度限制、靠近目标时的制动和停稳确认。深度无效或超过 240 ms 时，下发零速度。导航限速 0.8 m/s。

在 Mac 上用 [二维环境](nav_motion_env.cpp) 训练，随机改变车速、相遇时刻、停留、运动响应、侧滑和观测噪声，混入静止障碍和空通道。奖励鼓励向目标推进和到达，惩罚耗时、贴近车体、高速接近、过度横移与转向。二维环境以中心距车面小于 0.64 m 作为碰撞近似。正式评测使用三维 MuJoCo 接触结果。

训练用 256 个并行环境，每轮各采 64 步，共 460 轮、7,536,640 步。Mac CPU 训练循环耗时 33.64 秒，不含编译、三维评测及录制。[训练日志](results/nav_motion/training.json) 记录带探索噪声的采样表现。[部署权重](results/nav_motion/policy.js) 取第 460 轮，推理使用确定性动作。

## 同场对照和额外验证

固定 A*，4 类场景各用 42、106、973、2026、7419 五个种子，控制周期 60 ms。要求 45 秒内无碰撞到达并停稳，位置误差不超过 15 cm。另核对每个控制时刻 D1 中心到车体及静态障碍表面的最小距离是否大于 0.62 m 规划半径。该距离包含机器人自身占用的空间，不能当作车身之间的间隙。

| 仿真端 | 局部策略 | 到达停稳 | 碰撞 | 到达且始终满足采样余量 |
| --- | --- | ---: | ---: | ---: |
| Mac 原生 | 静态 PPO | 5/20 | 15 | 2/20 |
| Mac 原生 | 动态 PPO | 20/20 | 0 | 20/20 |
| 网页 WASM | 静态 PPO | 5/20 | 15 | 2/20 |
| 网页 WASM | 动态 PPO | 20/20 | 0 | 20/20 |

静态 PPO 的五次到达均为迎面工况。动态 PPO 在这批工况的最大停车误差为 Mac 10.55 cm、网页 11.15 cm。两个仿真端使用相同的场景，不能合并成独立样本。

调试中，迎面 #33 和随机 #7663 虽然到达，采样中心距离一度只有 0.613 m 和 0.541 m。加入左右对称处理后，开发组 60 次都满足要求。网页端还以 20 和 80 ms 分别重跑同一批 20 组，均通过。最后另留 20 个随机种子作独立检查，包含 8 次横穿、6 次双车、4 次途中停留和 2 次迎面，20 次均到达且满足采样余量，最小中心距离 1.013 m。CSV 共 200 行，按 comparison、development、cadence、holdout 分组。

这些结果只覆盖换乘枢纽起点附近的一段通道。搬运车按轨迹运行，不会主动与 D1 互动。尚未验证遮挡后突然出现的人、密集人群、任意起终点或真实地铁环境。仅供仿真。

## 复现

在已配置好 [Mac 驾驶环境](DRIVE_WEB.md) 的仓库根目录运行。直接试用可双击 `run_nav.command`，选择「枢纽 · 多区换乘」和「随机动态」。发布包已包含权重。

~~~sh
.venv_mac/bin/python -m d1_mac.nav_ppo_train .mac-cache/motion --motion --iterations 460 --seed 84139
cmp .mac-cache/motion/policy-460.js d1_mac/results/nav_motion/policy.js
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/site
node d1_mac/test_nav_local.mjs
node d1_mac/test_nav_carts.mjs .mac-cache/site
seeds=42,106,973,2026,7419
node d1_mac/test_nav_motion.mjs .mac-cache/site --native --mode=ppo --seeds=$seeds
node d1_mac/test_nav_motion.mjs .mac-cache/site --native --strict --seeds=$seeds
node d1_mac/test_nav_motion.mjs .mac-cache/site --mode=ppo --seeds=$seeds
node d1_mac/test_nav_motion.mjs .mac-cache/site --strict --seeds=$seeds
node d1_mac/test_nav_motion.mjs .mac-cache/site --case=random --strict --seeds=12,93,485,894,1992,3825,4782,13111,29568,42424,71116,98314,142388,243871,399232,436181,654221,790067,835817,921221
~~~

可用 `--case=traffic --seeds=42 --trace` 单独输出双车交错的逐步观测、动作与车流。省略 `--case` 会运行四种固定类别。`--dt` 支持 20、40、60 和 80 ms。`--strict` 要求所有试验到达且满足采样余量。

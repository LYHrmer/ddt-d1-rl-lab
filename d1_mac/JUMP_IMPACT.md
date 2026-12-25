# D1 落地缓冲与轮轴承重预测

[11 cm 跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=0206b7d9f085) · [上轮跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapRecovery&v=0206b7d9f085) · [低速楼梯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=slow&v=0206b7d9f085) · [上轮楼梯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=slowPrevious&v=0206b7d9f085)

在 Mac 上运行 MuJoCo，与 [3b2dbe0](https://github.com/LYHrmer/ddt-d1-rl-lab/commit/3b2dbe08f111d69ad84517ef9c525445813560ba) 逐例比较。选「侧视」点「试跑」看跳跃，楼梯按住 W 到终点。网页按刷新节奏运行，配对跳跃测试固定 60 ms 导航周期。两端使用各自的楼梯控制器。

## 11 cm 高、4 cm 深的横条

| 24 组标称跳跃 | 上轮 | 本轮 |
|---|---:|---:|
| 实际跳过并在目标停车 | 24/24 | 24/24 |
| 触地后机身向上加速度峰值均值 | 4.96 g | 4.05 g |
| 最小全身净空 | 23.35 mm | 24.31 mm |
| 平均落地倾角峰值 | 1.093° | 1.100° |
| 平均恢复时间 | 154.6 ms | 174.0 ms |
| 平均起步至停车估计电耗 | 692.48 J | 689.46 J |
| 平均 2 ms 瞬时峰值 | 3,460 W | 3,460 W |
| 平均 100 ms 功率峰值 | 1,877 W | 1,877 W |

[逐例记录](results/jump_impact/paired.json)把越障到达和触地稳定分开统计。仅在连续离地至少 100 ms 后开始检测触地。冲击指标是触地起 400 ms 内，浮动基座世界坐标竖直向上加速度的最大值除以 9.81 m/s²。每 2 ms 采样一次，未滤波。它反映机身减速的集中程度，不能直接换算为轮胎接触力或结构载荷。机身总倾角为俯仰、横滚两角的二范数。

稳定判据沿用上轮。最后 100 ms 内要持续有接触，俯仰、横滚各不超过 1°，竖直速度不超过 0.15 m/s，两轴角速度各不超过 0.20 rad/s。恢复时间从首次触地算到最后一次越限，未满足稳定条件记为 400 ms，仅作为截断标记。净空取所有可碰撞部件与横条的最小距离。能耗和功率采用同一套[未标定电池和电机模型](P0_MOTOR.md)，统计全程而非仅空中动作。

## 难例训练和验证

原版种子 830479 中的第 6、14、15、37、39、44 号工况（从 0 编号）都成功越过横条，触地后却反复俯仰，未能在观察窗口内稳定。新策略在这 6 组中均达到稳定，恢复用时为 224–244 ms。6 组的冲击峰值和全程电耗分别逐例下降，最低全身净空由 15.30 mm 增至 18.83 mm。5 组的落地倾角峰值略有增加，最差由 6.15° 升至 6.37°。

- 保留 PPO 高层动作选择、相机复核、1.28 m/s 助跑、原来的分腿起跳、20 ms 执行延迟和扭矩限制。进入第 31 帧，用俯仰角与陀螺仪角速度线性外推 45 ms，在两组修正量之间插值。各组 28 个参数包含五个阶段的前后腿关节与轮速补偿，以及三个阶段的俯仰角速度反馈。退出跳跃时连续减小修正。阶段、插值范围和安全限幅由设计者指定。
- 从真实导航指令重放到收腿末尾，缓存仿真状态和控制队列。用[交叉熵策略搜索](jump_impact_train.py)优化整段回报。搜索时复用上轮切回行驶后的 160 ms 指令，正式测试全程使用实时闭环控制。探索版本仅优化缓冲时标准组最小净空降至约 10.8 mm，故在正式训练加入后轮过杆距离相对上轮退步的惩罚。
- 大俯仰与普通落地分支分别用 48 代、各 6,248 次候选和选模评估。再加入种子 502187 的第 22、18 号回归工况，[微调大俯仰分支](impact_refine.py) 33 代、3,046 次评估。合计 15,542 次，约 331 秒，未计首次探索、全程复测及渲染。承重估计和楼梯策略另外训练。
- 上轮两组动力学样本、固定压力点和标称样本用于开发与回归。另以种子 841097 重新生成接近速度、质量、惯量、摩擦系数、阻尼及 0–80 ms 指令延迟。几何复用原有 24 个布局，每个布局抽两组新参数。原生与 WASM 的标称组是相同用例，统计中只计一次。

微调阶段单独评估大俯仰修正，普通分支修正暂置零。下表是两支合并后完整导航的结果。所有组均越过横条并停车，表内计数另外要求满足上述稳定条件。

| 样本 | 落地稳定 | 平均冲击峰值 g | 最小全身净空 mm | 最差落地倾角 ° | 平均电耗 J |
|---|---:|---:|---:|---:|---:|
| 6 组难例，包含在 830479 内 | 0 → 6 | 3.33 → 3.09 | 15.30 → 18.83 | 6.15 → 6.37 | 715.90 → 701.03 |
| 830479，48 组 | 42 → 48 | 4.33 → 3.77 | 13.60 → 15.59 | 6.15 → 6.37 | 717.60 → 712.05 |
| 502187，48 组 | 48 → 48 | 4.48 → 3.94 | 15.15 → 15.15 | 5.85 → 6.05 | 701.64 → 698.17 |
| 15 组固定压力点 | 15 → 15 | 4.78 → 4.23 | 22.34 → 22.34 | 2.91 → 3.11 | 703.90 → 700.24 |
| 841097，48 组新参数 | 45 → 48 | 4.41 → 3.87 | 12.67 → 16.31 | 5.45 → 5.67 | 708.05 → 703.73 |

新参数中 44/48 组的冲击峰值下降，44/48 组的全程电耗下降。瞬时峰值仍由蹬伸决定，平均没有下降。标准组的代价是平均恢复时间多了约 19 ms，动力学扰动下的最差触地倾角也有小幅上升。

## 楼梯和既有能力

- [原生承重预测](GRIP_LOAD.md)用当前轮载、轮速及惯性反馈预测未来 20–40 ms 的平均轴载。speed19 从倒退翻倒改为 6.54 s 通过，峰值绝对俯仰从 52.35° 降至 20.53°。历史样本 212/213 → 213/213。另抽 128 组，两版均为 126/128。新失败 newSpeed21 和 patch1 的预测误差仍高于保持当前轴载的方法。
- [网页低速试验](GRIP_WEB.md)预测下一拍前轴承重占比。标称 0.50 m/s 时 1 → 4 级四轮提前抬起，速度 0.5006 → 0.5115 m/s，最大绝对俯仰 20.97° → 16.31°。对应台沿向上支撑冲量 146.21 → 230.45 N·s，回放中该段瞬时电功率峰值约 2,144 → 2,612 W。提前抬轮的同时仍然借力。独立 32 组连续速度和路面组合的通过数 26 → 25，普通驾驶保留上轮步态，在四级 8 cm 页面选择「低速试验」才启用新动作。
- [固定回归](results/jump_impact/regression.json)中原生和网页平地巡航均为 5.00128 m/s，地形和速度共通过 154/154。两端人流测试共 200/200 到达停稳，零碰撞。附加的网页试验步态 48/48 通过，四级全部主动 31 → 32，跟速误差在 ±10% 内保持 44/48。平地、人流、跳跃和楼梯是独立的仿真测试。
- Chrome 对照运行了两版跳跃与低速楼梯，另有 32 个 Python 单测、两端 24 个双向越障用例及 10 个全局路线用例。原厂网格仅供本地回放，在线驾驶继续采用轻量化外观。

## Mac 复跑

按 [Mac 准备说明](README.md) 配好原厂 MJCF 与 ATEC_ROOT，在仓库根目录执行。训练缓存及媒体文件保留在本机。楼梯的训练和复测命令分别列在[原生说明](GRIP_LOAD.md)与[网页说明](GRIP_WEB.md)。

```sh
source .venv_mac/bin/activate
export PYTHON="$PWD/.venv_mac/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
out=.mac-cache/impact
python -m d1_mac.drive_build "$out/site"
python -m d1_mac.jump_impact_train pitched "$out/site" "$out/first" --cache "$out/base.json"
python -m d1_mac.jump_impact_train level "$out/site" "$out/first" --cache "$out/base.json" \
  --fixed "$out/first/pitched.json" --seed 840622
python -m d1_mac.impact_refine "$out/site" "$out/first/pitched.json" "$out/refined" --cache "$out/base.json"
cmp "$out/first/level.json" d1_mac/results/jump_impact/level.json
cmp "$out/refined/pitched.json" d1_mac/results/jump_impact/pitched.json
python -m d1_mac.impact_eval "$out/site" "$out/pairs" --film "$out/fit" --out "$out/paired.json"
python -m d1_mac.test_power_regression "$out/regression" --reference 3b2dbe0 --workers 4
python -m unittest d1_mac.test_jump_impact d1_mac.test_jump_recovery d1_mac.test_grip_load
node d1_mac/test_jump_global.mjs "$out/site"
node d1_mac/test_nav_links.mjs "$out/site" --strict
node d1_mac/grip_replay.mjs "$out/site" "$out/web"
python -m d1_mac.test_grip_load --trace "$out/stairs" --trace-only
python -m d1_mac.power_replay --baseline 3b2dbe0 \
  --jump "$out/fit/jump_old.json" "$out/fit/jump_new.json" \
  --stairs "$out/stairs/old.json" "$out/stairs/new.json" \
  --web "$out/web/old.json" "$out/web/new.json" --out "$out/D1-Impact.html"
node d1_mac/power_replay_frames.cjs "$out/D1-Impact.html" "$out/frames" --frames --cases=1,6,7
```

交互回放含全部 6 组跳跃和两个楼梯样本。录帧命令需要本地 Playwright 与 Chrome，选取 #14、speed19 和网页 0.50 m/s。原生跳跃由记录的导航指令重新积分，同时核对平面位置和能耗。网页楼梯读取实际 WASM 关节轨迹驱动原厂外观。翻倒后停在判停姿态，不能将中止行程的电耗与完整行程直接比较。

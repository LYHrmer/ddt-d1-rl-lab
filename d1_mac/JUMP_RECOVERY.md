# D1 跳跃落地恢复与连续变附着楼梯

[新版跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=f61af14cfc01) · [上轮跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapPower&v=f61af14cfc01) · [逐渐变滑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=smooth&v=f61af14cfc01) · [上轮楼梯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=smoothPrevious&v=f61af14cfc01) · [局部湿滑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=patch&v=f61af14cfc01)

在 Mac 上用 MuJoCo 训练并复测。基线为 [f791951](https://github.com/LYHrmer/ddt-d1-rl-lab/commit/f791951e084e965267037d828c1de005ce2f8f5f) 的[分腿功率控制](JUMP_POWER.md)。24 组标称跳跃的全身净空、落地倾角和恢复时间逐项改善，瞬时功率峰值持平。上一轮 7 个楼梯翻倒点全部修复。新抽取的固定低附着楼梯仍有一次翻倒。

## 复跑和读数

- 跳跃选侧视，点「试跑」。在相同接近速度下切换「落地恢复」与「上轮分腿控功」比较两次停车读数。网页按实际刷新节奏运行，表中固定导航周期 60 ms。场地是高度 11 cm、进深 4 cm 的横条，目标是 (4.8, 0) m。助跑目标 1.28 m/s。5 m/s 只用于平地直线。
- 楼梯按住 W，推荐比较 0.77 m/s 的「逐渐变滑」两版。场地在每个轮心经过 0.92–1.96 m 区间时将摩擦系数从 0.72 平滑降至 0.38。局部湿滑模式随后恢复高附着。仪表按 0–100% 刻度展示风险分数和测量权重，两者都没有经过概率标定。
- 原厂 3D 回放包含标称、上轮恢复最慢的扰动样本之一和 7 个楼梯训练难例。左侧固定为 f791951。楼梯翻倒后保留终止姿态，两版行程不同，不能据此推断楼梯全程节电。网页使用简化外观和浏览器端物理引擎，含原厂网格的回放只保存在本机。

## 跳跃对比

[完整配对数据](results/jump_recovery/paired.json)包含终点结果、恢复窗口、净空、电池侧估计和逐次参数。原生与 WASM 的标称测试是同一批场景。24 组均实际选择跳跃、无碰杆、到达并停稳。两端分别检查动作和落地读数，原生还按记录的导航指令重新积分，逐帧核对平面位置。

| 24 组标称跳跃 | 上轮 | 本轮 |
|---|---:|---:|
| 最小全身净空 | 20.84 mm | 23.35 mm |
| 平均全身净空 | 25.40 mm | 28.72 mm |
| 最小车轮净空 | 23.24 mm | 25.66 mm |
| 平均落地倾角峰值 | 1.486° | 1.093° |
| 最差落地倾角 | 1.728° | 1.095° |
| 平均恢复时间 | 217.0 ms | 154.6 ms |
| 最长恢复时间 | 218 ms | 156 ms |
| 平均电池侧瞬时峰值 | 3,460 W | 3,460 W |
| 平均 100 ms 功率峰值 | 1,877.8 W | 1,877.0 W |
| 平均起步至停车电耗 | 693.33 J | 692.48 J |
| 平均到达时间 | 5.520 s | 5.525 s |

功率和电耗沿用[同一电机与电池模型](P0_MOTOR.md)。其中 17/24 的整程电耗下降。改进主要在落地稳定和净空。回放中的单个标称场景，落地倾角从 1.73° 降至 1.09°，整段最大绝对俯仰却从 5.18° 升至 5.42°。两项指标观测时段不同。

### 扰动下的稳定性

每行两版都跳过了全部横条并在目标处停车。「稳定」还要求触地后 400 ms 的最后 100 ms 全部满足姿态、速度及接触条件。

| 原生配对样本 | 稳定次数 | 最小全身净空 mm | 最差落地倾角 ° | 平均电耗 J |
|---|---:|---:|---:|---:|
| 15 组固定压力点 | 15 → 15 | 17.33 → 22.34 | 2.84 → 2.91 | 703.77 → 703.90 |
| 48 组上轮扰动 | 46 → 48 | 10.37 → 15.15 | 6.16 → 5.85 | 702.36 → 701.64 |
| 48 组新扰动 | 38 → 42 | 8.52 → 13.60 | 7.76 → 6.15 | 717.88 → 717.60 |

新扰动采用种子 830479，沿用原先 24 个横条布局，各抽取两组新动力学与接近速度。质量倍率 0.84–1.18，惯量倍率为质量倍率乘 0.95–1.05，阻尼倍率 0.8–1.2，摩擦系数 0.36–0.84，指令延迟 0–80 ms。旧组种子为 502187。新组里 45/48 净空增加，仍有 6 组未通过落地稳定检查，不能将全部到达等同于全部稳定。

- [落地监测](drive_server.py)在连续离地至少 100 ms 后的首次触地开始。每 2 ms 检查有接触，俯仰与横滚分别不超过 1°，竖向速度不超过 0.15 m/s，两轴角速度分别不超过 0.20 rad/s。恢复时间从触地算到最后一个越限采样点。记录值 0.400 s 代表未满足窗口要求，带此标记的均值只能用作截断统计。落地倾角采用俯仰与横滚的二范数。
- [净空复核](jump_score.py)以 500 Hz 查询机器人所有可碰撞几何体到横条的最小距离，另计四轮最小距离。在线读数来自相同的仿真几何查询，仅供评测，控制器仍从相机、编码器和惯性反馈决策。达到目标要求平面误差小于 0.15 m，平面速度小于 0.045 m/s。

## 学习与部署

1. 保留原有 PPO 动作选择、视觉起跳复核、关节限幅、轮速上限和执行器队列。在[已学动作上增加修正](jump_recovery.py)，分别调整离地前后腿末次发力、前轮收腿时刻、腾空轮速、前后腿着地姿态与承重过渡、反弹抑制和落地反馈增益。
2. [两阶段交叉熵策略搜索](jump_recovery_train.py)用每次物理跳跃的整段回报筛选。优先避免碰杆与摔倒，惩罚净空不足、相对上轮的净空退步、触地倾角、角速度、反弹、恢复拖延和功率增量。训练检查车轮和小腿间隙，按剩余动作段估计恢复，正式测试单独监测全部可碰撞部件和完整 400 ms。回报中的权重、修正时段和安全门限为设计选择。
3. [主策略](results/jump_recovery/training.json)在原有标称与重载动作上训练 62 代，共 10,611 次候选和选模评估。[轻载修正](results/jump_recovery/light_training.json)再训练 48 代，共 6,920 次。Mac 四进程约 95 和 85 秒，不含试验性搜索、评估及渲染。两阶段发布参数的选模回报均已重新计算并核对。
4. 起跳前从四膝角度均值计算一次插值系数。轻载系数从 −1.5365 到 −1.5330 rad 由 0 过渡到 1，重载沿用上轮区间。落地过程中按实时姿态和陀螺仪反馈调整腿部目标。插值区间依赖仿真模型的关节刚度，未校准实车噪声。全局规划器调用新版越障动作，路段代价预测器保留原有权重。

## 四级 8 cm 楼梯与原能力回归

[连续附着估计和 7 个难例](GRIP_ONLINE.md)采用前后轴轮速里程计、轮载与 IMU 速度差，每 20 ms 更新纵向滑移风险。控制器不读取环境摩擦系数。原生端训练 10 个轮腿补偿参数，网页端筛选后保留上轮动作系数，更新连续估计与介入时机。

| 场景 | 上轮通过 | 本轮通过 |
|---|---:|---:|
| 原生 7 个训练难例 | 0/7 | 7/7 |
| 同批其余样本及更早难例 | 75/75 | 75/75 |
| 新随机固定地面 | 75/80 | 79/80 |
| 新平滑变附着 | 12/24 | 24/24 |
| 新局部湿滑 | 17/24 | 24/24 |
| 网页六种路面九档速度回归 | 52/54 | 54/54 |

原生新样本 speed19 在 μ 约 0.432、0.576 m/s 时仍翻倒，旧版能通过。网页 54 项含滤波校准点。几何通过不保证每级都主动抬轮。

[固定回归](results/jump_recovery/regression.json)的地形与速度 154/154，平地巡航 5.00128 m/s。人流仿真 200/200 到达停稳，零碰撞。人流、平地冲刺、跳跃与楼梯是独立测试。另测网页实际控制器 48/48 到达，31/48 四级全部主动抬轮，44/48 满足 ±10% 跟速误差。标称 8 cm 在 0.50 m/s 时俯仰峰值从 17.28° 升至 20.97°，主动级数从 2 降至 1。原生混合越野路段 fusion_trail 的俯仰峰值从 16.63° 增至 17.51°。

## Mac 复现

在项目根目录按 [Mac 环境配置](README.md) 准备 `ATEC_ROOT` 和原厂 MJCF。训练命令写入缓存，闭环评估读取已发布权重。[楼梯训练说明](GRIP_ONLINE.md)另列原生训练及网页选模命令。

```sh
source .venv_mac/bin/activate
export PYTHON="$PWD/.venv_mac/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
out=.mac-cache/jump-recovery
python -m d1_mac.jump_recovery_train --output "$out"
python -m d1_mac.jump_recovery_train --output "$out" --light --seed 93475 --population 40 --rounds 48
cmp "$out/policy.json" d1_mac/results/jump_recovery/policy.json
cmp "$out/light.json" d1_mac/results/jump_recovery/light.json
python -m d1_mac.drive_build "$out/site"
python -m d1_mac.recovery_eval "$out/site" --film "$out/film" --out "$out/paired.json"
python -m d1_mac.test_grip_online --workers 4 --trace "$out/stairs"
python -m d1_mac.test_power_regression "$out/regression" --reference f791951 --workers 3
python -m unittest d1_mac.test_jump_recovery d1_mac.test_grip_online d1_mac.test_power_jump
node d1_mac/test_jump_global.mjs "$out/site"
node d1_mac/test_nav_links.mjs "$out/site" --strict
python -m d1_mac.power_replay --baseline f791951 \
    --jump "$out/film/jump_old.json" "$out/film/jump_new.json" \
    --stairs "$out/stairs/old.json" "$out/stairs/new.json" --out "$out/D1-Recovery.html"
```

可选的 [Chrome 录帧工具](power_replay_frames.cjs)使用本机 Playwright 与 Chrome，传入离线页面、输出目录和 `--frames --cases=0,1,2,3` 生成视频用的 20 fps 画面。原厂网格不随仓库上传。

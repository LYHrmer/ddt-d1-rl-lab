# DDT D1 · 感知轮足运控与 C++ 实时部署

DDT D1 是一台 16-DoF 四轮足机器人，50 Hz 全身策略输出 12 路腿关节位置目标和 4 路轮速目标，底层以 250 Hz 更新 PD 与轮速伺服，仿真以 500 Hz 积分。
在本地 RTX 5060 Laptop GPU（8 GB）上，通过 MJLab、MuJoCo Warp 和 RSL-RL，从零训练带 AME-2 风格因果随动高程图的全身 PPO 策略，冻结权重后直接进入原生 CPU MuJoCo 3.12.0 闭环。
验证覆盖**仿真闭环和离线 C++17 / ORT 1.10.0 实时实测**，50 Hz 全链路 P99 为 **0.46 ms**，通过 Fail-Closed Watchdog 注入验收，实机上电待硬件验证。

![D1 AME-2 对比关键帧](docs/assets/d1_ame2_keyframes.png)

[播放 48.54 秒并排慢放 MP4（2.25 MB）](docs/assets/d1_ame2_perceptive_demo.mp4) · [技术报告与面试底稿](PORTFOLIO.md)

## 硬地形闭环与黑屏反事实

**v3-r3，seed 42。** 七个场景各五个相同初态，三臂各 35 条，合计 105 条原生轨迹。Blackout 使用和 AME-2 完全相同的 ONNX，屏蔽全部雷达回波。区间为按对应轨迹汇总的 Wilson 95% 区间。[逐起点成绩与权重摘要](d1_gpu_lab/results/v3_seed42_hard_eval_r3.json)

| 通过率与 Wilson 95% 区间 | Blind | AME-2 | Same-Weights Blackout |
|---|---:|---:|---:|
| 80 / 110 / 140 mm 上台阶 | 0/15（0%，0–20.4%） | **12/15（80.0%，54.8–93.0%）** | 3/15（20.0%，7.0–45.2%） |
| 六种障碍合计 | 9/30（30.0%，16.7–47.9%） | **21/30（70.0%，52.1–83.3%）** | 8/30（26.7%，14.2–44.4%） |
| 七场景合计，含平地 | 14/35（40.0%，25.6–56.4%） | **21/35（60.0%，43.6–74.4%）** | 8/35（22.9%，12.1–39.0%） |

越障通过要求四轮越过并在远侧承重，同时通过安全判定。r3 感知组在三种单台阶上的巡航均速为 **0.728–0.739 m/s**，同时满足越障与巡航均速 ≥1.40 m/s 的障碍轨迹为 **0/30**。平地综合验收中盲控为 **5/5**，感知为 **0/5**，感知组最大回退为 **17.7 mm**。两级 80 mm 楼梯三臂均为 **0/5**。[评分规则与原始轨迹摘要](d1_gpu_lab/results/v3_seed42_hard_eval_r3.json)

**v3-r2 高速参考。** 感知组在 80 / 110 / 140 mm 上台阶和 160 mm 沟壑各 **5/5**、非轮触地为 **0**，四个场景的巡航均速为 **1.44–1.48 m/s**。两级 80 mm 楼梯 **3/5**，六种障碍共 **26/30（86.7%）**。r3 将全车道的零指令窗恢复为 **18%**。同起点下，感知组平地最差停车峰速从 **0.161** 降至 **0.0523 m/s**，最大回退从 **41.4** 降至 **17.7 mm**，高速越障能力同时下降。视频前两段选取 r2 代表回放，片尾汇总使用 r3 全部起点。[r2 感知及黑屏回执](d1_gpu_lab/results/v3_seed42_hard_eval_r2_ame2.json) · [r3 课程](d1_gpu_lab/env/curriculum.py)

## C++17 运行时

110 mm 台阶、80 mm 下台阶和 160 mm 沟壑各取 25 拍原生数据，对齐 C++ 与 Python 的输入和动作。**627 维本体最大绝对误差为 0，高程图为 5.61e-6，16 维动作为 3.58e-7**。[C1 数值与延迟回执](d1_gpu_lab/results/phase_c1_cpp_runtime.json)

| 单线程 1,000 拍，按 50 Hz 调度 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|
| 地图更新 | 14.1 µs | 20.5 µs | 22.7 µs | 27.5 µs |
| ORT 推理 | 279 µs | 371 µs | 431 µs | 539 µs |
| 全链路 | **0.30 ms** | 0.40 ms | **0.46 ms** | **0.57 ms** |

实测最大耗时约为 20 ms 周期预算的 **1/35**。**10/10 类故障注入通过**，9 类硬故障零力矩锁存，遥控超时强制零指令并以阻尼制动。硬故障需要显式复位和新鲜的推理结果才能恢复。飞行记录仪循环预分配 **1,024 帧**。[门控代码](d1_gpu_lab/runtime_watchdog.hpp) · [C++ 接线与复现](d1_gpu_lab/CPP_DEPLOYMENT.md)

## 系统架构与双引擎门禁

```mermaid
flowchart LR
  lidar["66 束雷达 · 10 Hz · 延迟 40 ms"] --> map["15×7×3 随动高程 / 方差 / 有效位"]
  imu["IMU + 截尾轮速里程计"] --> map
  map --> cnn["三层 CNN"]
  body["IMU / 编码器 / 指令 / 动作历史 · 627D"] --> actor["双分支全身 Actor"]
  cnn --> actor
  actor --> onnx["单输入 942D FP32 ONNX → 16D 动作"]
  onnx --> servo["腿部 PD / 轮速伺服 · 250 Hz"]
```

训练时真线速度、接触和局部地形真值进入 Critic。部署 Actor 使用本体和延迟地图。双引擎对齐在 GPU MuJoCo Warp 3.11.0 与原生 CPU MuJoCo 3.12.0 间验证。[本体契约](d1_gpu_lab/contract.schema.json) · [AME-2 契约](d1_gpu_lab/ame2_contract.schema.json)

| 门禁 | 归档实测 |
|---|---|
| A1 单元测试 | 76 项通过，0 失败。[A1](d1_gpu_lab/results/phase_a_v3_final_a1.json) |
| A2 射线与地图 | 三地形 25 拍最大误差为射线 **1.92 µm**、地图高度 **0.834 µm**，有效掩码差异 0。[A2](d1_gpu_lab/results/phase_a_v3_final_a2.json) |
| A3 轮地物理 | 三地形各 100 个物理步，机身 XYZ 最大分量误差 **0.416 mm**。GPU 最深轮地接触距 **−10.22 mm**，检查到的 EPA 接触违规 0。[A3](d1_gpu_lab/results/phase_a_v3_final_a3.json) |
| A4 并行基准 | RTX 5060 上 512 个环境，约 **30,977 策略步/s**、**309,769 物理步/s**，整卡显存峰值 **0.907 GB**。[A4](d1_gpu_lab/results/phase_a_v3_final_a4.json) |

## 五个工程修复

1. **圆柱轮撞有限路板时误报深穿透。** 在轮缘完全落在路板宽度内时，按圆柱与盒体的 XZ 支撑距离复核异常接触，A3 用下台阶和沟壑同时验收。[接触修复](d1_gpu_lab/road_contact.py)
2. **腿部动作可达空间卡住轮缘抬升。** 硬地形把大腿和小腿动作从 ±0.25 rad 放宽到 ±0.60 rad。回归检查在固定机身下验证两前轮均能抬升至少 180 mm。[运动学回归](d1_gpu_lab/tests/test_phase_b.py)
3. **跨棱边时高度参考跳变。** 以四个轮心高度定义支撑高度，用局部地形高差连续放松边缘的腿姿惩罚和高度终止阈值。[支撑高度与终止](d1_gpu_lab/env/vector.py) · [边缘门控](d1_gpu_lab/env/rewards.py)
4. **左右动作泛化需要显式约束。** 镜像损失同时映射关节、转向和地图横向，MuJoCo 单步回归核对镜像符号。横向漂移的收益留待镜像单变量消融。[镜像实现](d1_gpu_lab/symmetry.py) · [对称动力学回归](d1_gpu_lab/tests/test_phase_b.py)
5. **通用负项钳幅压平了刹车代价。** 硬地形为驻车制动保留单独的惩罚下限，并在 r3 恢复全部车道的驻停曝光。原生评测按巡航、停车峰速和回退逐条核验。[奖励](d1_gpu_lab/env/rewards.py) · [课程](d1_gpu_lab/env/curriculum.py)

## 复现与目录

先准备经校验的厂方 MJCF、ORT SDK、本地已导出的三份 Actor 和相邻验签 JSON。训练依赖通过项目 venv 安装，原生工具使用带 MuJoCo 3.12.0 的系统解释器。以下验收只使用已导出的权重，输出到新路径。[环境搭建](d1_gpu_lab/SETUP.md)

```bash
export D1_MJCF_DIR=/path/to/verified-d1-mjcf
export D1_ORT_CPP_SDK=/path/to/onnxruntime-linux-x64-1.10.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
env -u PYTHONPATH -u PYTHONHOME .venv_gpu/bin/python -B -m pytest -q d1_gpu_lab/tests
/usr/bin/python3 -B -m d1_gpu_lab.eval_hard_cpu \
  --actor d1_gpu_lab/runs/v3-ame2-42-r3/actor.onnx \
  --blind-actor d1_gpu_lab/runs/v3-blind42-r3/actor.onnx \
  --output d1_gpu_lab/runs/checks/hard_eval_replay.json
/usr/bin/python3 -B -m d1_gpu_lab.tests.test_cpp_ame2_runtime \
  --output d1_gpu_lab/runs/checks/c1_replay.json
MUJOCO_GL=egl /usr/bin/python3 -B -m d1_gpu_lab.render_demo_video \
  --c1 d1_gpu_lab/results/phase_c1_cpp_runtime.json --output d1_gpu_lab/runs/demo-replay
```

| 路径 | 内容 |
|---|---|
| [d1_gpu_lab/](d1_gpu_lab/) | 当前主线，GPU 训练、原生闭环、ONNX、C++ 组包与安全监督 |
| [d1_gpu_lab/results/](d1_gpu_lab/results/) | 七份可追踪回执，包含评分规则、轨迹摘要或实测门禁 |
| [docs/assets/](docs/assets/) | 演示视频和关键帧 |
| [docs/](docs/) · [reports/](reports/) | 早期 CPU 控制、可微世界模型和评测记录，源代码沿原 `tools04`–`tools120` 目录保留 |

模型权重、外部 SDK、厂方原始资产和大体积逐步日志使用本地归档。[MIT License](LICENSE) · [第三方来源](THIRD_PARTY_NOTICES.md) · [GitHub 静态检查](https://github.com/LYHrmer/ddt-d1-rl-lab/actions/workflows/static-checks.yml)

<details>
<summary>开源学习记录与上游索引</summary>

- **直接关联当前链路。** AME-2 的随动局部高程与不确定度、GPU 仿真和部署运行时。[AME-2](https://github.com/leggedrobotics/ame2_minimal) · [本地对读](docs/ame2_learning.md) · [MJLab](https://github.com/mujocolab/mjlab) · [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) · [RSL-RL](https://github.com/leggedrobotics/rsl_rl) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [ONNX Runtime](https://github.com/microsoft/onnxruntime)
- **世界模型与预测。** 驻坡动作响应、时序配对及部署观测审计。[SuperMimic](https://github.com/HybridRobotics/supermimic) · [JEPLO](https://github.com/ASIG-X/JEPLO) · [MBPO](https://github.com/jannerm/mbpo) · [XSoma](https://github.com/nico-bohlinger/xsoma) · [LocoWM](https://github.com/zhaozijie2022/locowm) · [FLORES](https://github.com/ZhichengSong6/FLORES) · [SRU](https://github.com/leggedrobotics/sru-navigation-sim) · [PROOF](https://github.com/syw-robotics/proof-loco) · [TGI](https://github.com/leggedrobotics/terrain-grounded-imagination) · [Open-DiffLoco](https://github.com/MartinOpat/open-diffloco) · [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) · [DiffRL](https://github.com/NVlabs/DiffRL) · [DMO](https://github.com/machines-in-motion/DMO_code) · [本地世界模型盲测](docs/supermimic_late_response99_results.md) · [动作窗口](docs/jeplo_action_window103_results.md)
- **点云、运动补偿和安装。** 对照采集时钟、遮挡、支撑面与外参。[elevation_mapping](https://github.com/ANYbotics/elevation_mapping) · [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) · [Livox ROS Driver 2](https://github.com/Livox-SDK/livox_ros_driver2) · [elevation_mapping_cupy](https://github.com/leggedrobotics/elevation_mapping_cupy) · [PCL](https://github.com/PointCloudLibrary/pcl) · [OctoMap](https://github.com/OctoMap/octomap) · [ANYmal D](https://github.com/ANYbotics/anymal_d_simple_description) · [Unitree ROS](https://github.com/unitreerobotics/unitree_ros) · [Spot SDK](https://github.com/boston-dynamics/spot-sdk) · [运动补偿记录](docs/jeplo_motion_compensation104.md) · [安装核验](docs/d1_sensor_mount107.md)
- **轮腿模型与训练部署。** 对照执行器、速度课程、复现范围与统计口径。[厂方 ddt_ros2_control](https://github.com/DDTRobot/ddt_ros2_control) · [WMP-D1-loco](https://github.com/Rangens/WMP-D1-loco) · [厂方 d1_mjlab](https://github.com/DDTRobot/d1_mjlab) · [quadruped_robot_lab](https://github.com/Taojunfeng123/quadruped_robot_lab) · [XYEGA](https://github.com/chushanxiaodaoshi/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy) · [SCUT sim2sim](https://github.com/scutrobotlab/wheelbipe_ros2_sim2sim) · [SCUT 训练](https://github.com/scutrobotlab/wheeled-legged_RL) · [Wheel-Legged-Gym](https://github.com/clearlab-sustech/Wheel-Legged-Gym) · [robot_lab](https://github.com/fan-ziqi/robot_lab) · [legged_gym](https://github.com/leggedrobotics/legged_gym) · [ddt_rl_isaacgym](https://github.com/DDTRobot/ddt_rl_isaacgym) · [DDT_Lab](https://github.com/DDTRobot/DDT_Lab) · [PACE](https://github.com/leggedrobotics/pace-sim2real) · [ATEC](https://github.com/LYHrmer/atec-robotics-projects) · [rliable](https://github.com/google-research/rliable) · [固定版本对读](docs/upstream_reference_review_20261017.md)
- **其他仿真和部署工具。** 历史工作中的 CPU 接触、导出与接口核对。[MotrixSim](https://github.com/Motphys/motrixsim) · [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) · [mujoco_sim_ros2](https://github.com/rxdu/mujoco_sim_ros2) · [mujoco_ros2_control](https://github.com/rxdu/mujoco_ros2_control) · [nlohmann/json](https://github.com/nlohmann/json) · [Isaac Lab](https://github.com/isaac-sim/IsaacLab) · [Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [C++34 回放](docs/cpp_reference34_usage.md)
- **来自论文和文章的代码入口。** 代码研读待补。[simple_fastlio_localization](https://github.com/kiyoshiiriemon/simple_fastlio_localization) · [RC_Legged_Training_Simulation](https://github.com/wusi321/RC_Legged_Training_Simulation) · [RC_Legged_Control](https://github.com/Dichen33/RC_Legged_Control)
- **同系列项目。** 经典运控与有界残差 RL 的独立实验。[wheel-legged-control-lab](https://github.com/LYHrmer/wheel-legged-control-lab)

</details>

# D1 C++ Actor 部署接口

## AME-2 v3 Phase C1

[`Ame2PolicyInput`](local_elevation_map.hpp) 用标准 C++17 组装单输入 FP32 `actor_obs [1,942]`。前 627 维来自 `PolicyInput<false>` 的当前帧和十帧历史，后 315 维按 `C × X × Y` 排列，Y 连续。三个通道分别是归一化相对高程、对数方差和观测标志，未知格为 `[0,1,0]`。[AME-2 接口契约](ame2_contract.schema.json)

每 20 ms 提供 IMU 姿态和角速度、关节编码器、有效遥控指令及上一拍裁剪动作。第 0、5、10… 拍提供采集时刻的 66 束量程，组包器负责 40 ms 队列与两次里程计补偿。部署端使用实际量程，训练期模拟掉束和噪声属于 Python 训练环境。已有传输延迟的节点需要按采集时间对齐姿态与轮速，并核对从采集到融合的总延迟。进入 `PREPARE` 时将组包器、上拍动作和伺服 FIFO 一同复位。

[`RuntimeWatchdog`](runtime_watchdog.hpp) 由独立于推理的伺服监督循环持有。采集、开始推理、完成推理和伺服检查使用同一单调时钟。监督循环在每次写力矩前调用 `gate_torque()`，并在推理挂起时继续 `poll()`。用 `begin_inference()` 的票据归属结果，旧回合的迟到结果会被拒绝。组包异常调用 `report_bad_observation()`，推理异常用当前票据调用 `report_inference_error()`。推理线程经同步的消息交接提交事件，监督循环独占状态机。

| 条件 | 电机边界行为 |
|---|---|
| IMU 年龄 >20 ms，电机反馈年龄 >100 ms | 输出零力矩并锁存 |
| 本拍推理或最近一次有效结果年龄 >50 ms | 输出零力矩并锁存 |
| 距最后一包有有效返回的雷达包 >500 ms | 输出零力矩并锁存 |
| 非有限观测或动作、倾角 >0.90 rad、时钟回退 | 输出零力矩并锁存 |
| 速度指令年龄 >500 ms | 有效指令归零，按测得关节速度做有界阻尼 |

锁存后，传感器恢复只会更新诊断。显式调用 `clear_fault_and_rearm()` 并通过健康检查后进入 `PREPARE`，收到新的有限推理结果后才能 `activate()`。命令超时使用阻尼，接线时同步清理旧驱动 FIFO，再由新鲜指令产生下一拍动作。故障或准备阶段的零力矩由看门狗直接送到电机门控端。

`TraceRingBuffer` 在控制拍内写入预分配的 1,024 个槽位。将 CSV 写入放到控制循环外。记录包含采样、地图、组包、推理与总耗时，以及各传感器年龄、有效地图格数、故障位和状态。[C++17 推理与注入夹具](tests/test_cpp_ame2_runtime.cpp)

### 工作站实测

使用 `v3-ame2-42-r4/actor.onnx`、原生 MuJoCo 3.12.0 和 C++ ORT 1.10.0。110 mm 台阶、80 mm 下台阶和 160 mm 沟壑分别采集 25 拍，对齐覆盖组包复位与无效射线。627 维本体最大绝对误差 **0**，局部地图 **3.9e-06**，16 维动作 **1.03e-06**。

| 单线程 1,000 拍，50 Hz | P50（µs） | P95（µs） | P99（µs） | Max（µs） |
|---|---:|---:|---:|---:|
| 采样与接线 | 1.75 | 2.99 | 4.37 | 15.06 |
| 地图更新 | 8.64 | 19.96 | 25.54 | 32.24 |
| 组包 | 2.54 | 4.61 | 6.11 | 18.91 |
| ORT 推理 | 269.72 | 410.58 | 463.18 | 589.27 |
| 全链路 | 284.99 | 434.86 | 490.63 | 621.16 |

看门狗 **10/10** 类注入通过，9 类硬故障零力矩锁存，遥控超时归零并施加阻尼。飞行记录仪保留并导出 1,024 帧。 基准按墙钟 50 Hz 调度，统计覆盖每拍计算和门控，最长 621.16 µs，周期预算 20,000 µs。验收范围是工作站 C++ 推理与监督循环。[r4 实测回执](results/phase_c1_cpp_runtime.json)

```bash
export D1_MJCF_DIR="$PWD/d1_gpu_lab/runs/checks/phase_a_v3_vendor"
export D1_ORT_CPP_SDK="$PWD/d1_gpu_lab/runs/deps/onnxruntime-linux-x64-1.10.0"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /usr/bin/python3 -B -m d1_gpu_lab.tests.test_cpp_ame2_runtime \
    --output d1_gpu_lab/runs/checks/phase_c1_r4_replay.json
```

实测 JSON 纳入 `d1_gpu_lab/results/`，两份 CSV 留在本机 `d1_gpu_lab/runs/checks/`。原生对比视频通过 `MUJOCO_GL=egl /usr/bin/python3 -B -m d1_gpu_lab.render_demo_video` 生成。渲染前逐条核对初态哈希、速度和接触指标与归档评测一致。复跑时使用新的输出文件名或目录保留已有产物。

## v2 盲控与四束感知接口

ONNX 接收一个名为 `actor_obs` 的 float32 张量，固定 batch 为 1。盲策略宽 627，四束感知策略宽 635。输出 `nn_output` 形状为 `[1,16]`，顺序为 FL、FR、RL、RR，各腿依次为 hip、thigh、calf、foot。图中包含最终动作裁剪。启用观测统计归一化的旧权重也会把相应统计量导入图中。[逐字段契约](contract.schema.json)

导出使用 opset 15，兼容原生 ONNX Runtime 1.10.0 SDK。在导出命令增加 `--cpp-sdk "$D1_ORT_CPP_SDK"` 即可让 C++ 与 Python ORT 在同样的 64 个输入上分别对照 PyTorch，误差写入 `.verification.json`。[原生探针](tests/policy_ort_fixture.cpp) · [ONNX Runtime 的 opset 与 IR 支持表](https://onnxruntime.ai/docs/reference/compatibility.html#onnx-opset-support)

厂家包 `controller/rl_controller/src/fsm/FSMState_RL.cpp` 的 `update_forward` 分别传递当前帧和十帧历史，`ONNXInferrer::computeActions` 会校验张量数量。v2 导出需要在节点另加单输入分支。头文件中的 `RawActorSensors` 直接接收机载测量，每台机器人持有独立的陀螺仪滤波器、历史和两拍测距队列。[可编译的组包器](policy_input.hpp)

```cpp
// 节点成员。进入模式时调用 packer.reset()，并将上一次发出的动作清零。
d1_gpu_lab::PolicyInput<true> packer;

// 每 20 ms 调用：角速度为机体系 rad/s，姿态是 body-to-world 四元数 wxyz。
d1_gpu_lab::RawActorSensors raw;
raw.gyro_body_rad_s = imu_gyro;
raw.imu_quat_wxyz = imu_orientation;
raw.command_vx_vy_wz = remote_request;
raw.joint_q_rad = encoder_angles;
raw.joint_dq_rad_s = encoder_rates;
raw.last_clipped_action = last_issued_action;
raw.wheelpath_ranges_m = measured_ranges;  // 米，左近/远、右近/远。缺包用 no_returns。
auto packed = packer.step(raw);
std::vector<float> actor_row(packed.begin(), packed.end());
auto clipped_action = inferrer_->computeActions({actor_row});
```

组包器用 0.97 倍当前角速度加 0.03 倍上一拍滤波值，按四元数计算投影重力。它会裁剪三轴遥控请求，依次乘 2、2、0.25，减去默认腿姿，清零车轮转角栏，缩放关节速度，再填入上一次发出的裁剪动作。已有 v2 编码器的调用方也可使用 `step(current_frame, ranges)`。

盲策略使用 `PolicyInput<false>`。感知策略在 627 个数之后附四路延迟轮迹相对高度和四个有效位，高度来自固定安装角、标定高度和采样时的有效量程。首两拍传八个零。已有测距缓冲的节点应按样本采集时间接入，确保总延迟为两拍。厂家包 `controller/rl_controller/config/d1/controllers.yaml` 的 `rl_flat_lab` 使用旧参数。接入 v2 时，轮速动作倍率为 20 rad/s，动作进入一拍 FIFO，每 4 ms 重算腿部位置 PD 和轮速反馈。

`env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv_gpu/bin/python -B -m pytest -q -p no:cacheprovider d1_gpu_lab/tests/test_policy_input.py` 以 C++17 编译组包器。两种模式各输入 19 拍相同的原始 IMU、遥控、编码器、上拍动作和测距包，让 C++ 与 PyTorch 各自生成整行输入。样本覆盖两次复位、越界遥控、满量程、负量程、NaN 缺测及传感延迟。此次验证在工作站离线完成，实机 ROS 节点尚未加载 v2 Actor，驱动时标和带电电机仍待硬件验证。

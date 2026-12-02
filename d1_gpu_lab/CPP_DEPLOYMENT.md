# C++ 节点怎样接 v2 Actor

ONNX 接收一个名为 `actor_obs` 的 float32 张量，固定 batch 为 1。盲策略宽 627，感知策略宽 635。输出 `nn_output` 形状为 `[1,16]`，顺序为 FL、FR、RL、RR，各腿依次为 hip、thigh、calf、foot。图中包含训练所得的输入均值、方差和最终动作裁剪。[逐字段契约](contract.schema.json)

导出使用 opset 15，兼容工作站为 D1 保留的原生 ONNX Runtime 1.10.0 SDK。在导出命令增加 `--cpp-sdk /home/lyh/ddt_ros2_ws/downloads/onnxruntime-linux-x64-1.10.0` 即可让 C++ 与 Python ORT 在同样的 64 个输入上分别对照 PyTorch，误差写入 `.verification.json`。[原生探针](tests/policy_ort_fixture.cpp) · [ONNX Runtime 的 opset 与 IR 支持表](https://onnxruntime.ai/docs/reference/compatibility.html#onnx-opset-support)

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

# Pulse 高速轮腿控制实验

## 结论

[在线四连跳](https://lyhrmer.github.io/ddt-d1-rl-lab/pulse-start.html?route=nav_hub&challenge=pulse&stairPolicy=pulse&build=8dcb3fa) · [稳定版](https://lyhrmer.github.io/ddt-d1-rl-lab/tack-start.html?route=nav_hub&challenge=tack&stairPolicy=tack&build=97de91a) · [最终权重](results/pulse/actor.json) · [冻结记录](results/pulse/lock.json) · [独立汇总](results/pulse/summary.json) · [未达到高速标准的记录](results/pulse/failures.json)

轮腿闭环的主要收益发生在连续落地之后。常规独立集上，三连障和四连障合计 39/40，同速初始控制器 11/40，保留学习到的时间基但关闭反馈后 12/40。单道 11 cm 三者都是 20/20。在未见过的低附着、强扰动和更大单侧起伏组合下，四连障只过 2/10。保留 Tack Trim 为默认通用驾驶，Pulse 仅作为独立高速试验入口。全程仍有触发器、定时动作窗口、保护和 PD，不具备自由规划落足和任意时长腾空的能力。

在这台 Mac 上用原厂 D1 与 D435 进行 1,536 + 320 次整程训练采样，另做开发验证。初始开发集高速通过 11/24，第一阶段选中第 48 轮的 23/24，第二阶段第 20 轮 24/24。训练过程见[采样与回报](results/pulse/training.json)、[开发候选](results/pulse/candidates.json)、[横向训练](results/pulse/balance_fit.json)。第一阶段曾有 NumPy 矩阵运算浮点警告，日志有限值检查和逐轮独立重算均通过。开发选择沿用训练的轮圈间距近似，独立结果另做全碰撞几何复核。测试后未改权重、样本或阈值。

### 七组同场实测

各格为整程通过数 / 其中满足高速要求数。Tack 保留原有导航限速，仅用于对比稳定版实际表现。prior 和消融均与 Pulse 共用高速轮速限幅、执行延迟和深度前端。最后一列为 Pulse 高速通过率减去该行，按合并的 90 条路线配对 bootstrap 的 95% 区间，单位为百分点。合并结果只代表本次 60 和 30 条路线的配比。

| 策略 | [常规 60](results/pulse/test.json) | [加压 30](results/pulse/stress.json) | 合计 90 | 配对差区间 |
|---|---:|---:|---:|---:|
| Pulse | 59 / 59 | 20 / 20 | 79 / 79 | — |
| Tack Trim | 35 / 0 | 10 / 0 | 45 / 0 | +80.0 至 +94.4 |
| prior 同速初始化 | 31 / 31 | 11 / 11 | 42 / 42 | +31.1 至 +52.2 |
| blind 关闭学习反馈 | 32 / 32 | 13 / 13 | 45 / 45 | +26.7 至 +48.9 |
| motor 仅第一阶段 | 58 / 58 | 18 / 18 | 76 / 76 | −2.2 至 +8.9 |
| no_com 关闭显式质心特征 | 60 / 60 | 19 / 19 | 79 / 79 | −4.4 至 +4.4 |
| no_wheel 关闭跳跃轮速调制 | 60 / 60 | 17 / 17 | 77 / 77 | −3.3 至 +7.8 |

对 prior 配对多过 38 条、少过 1 条，对 blind 多过 36 条、少过 2 条。对 no_com 两边各多过 2 条。显式质心、独立调轮和第二阶段的单项通过率收益都没有得到充分证明。关闭质心特征仍有姿态和编码器信号。消融只在推理时屏蔽相应通道，没有分别重新训练。所有区间只反映场景采样，未覆盖多次训练的随机性，也没有多重比较校正。

| Pulse 地形 | 单道 11 cm | 三连障 | 四连障和交替起伏 | 碰撞 | 保护中止 |
|---|---:|---:|---:|---:|---:|
| 常规 | 20/20 | 20/20 | 19/20 | 0 | 1 |
| 加压 | 10/10 | 8/10 | 2/10 | 2 | 8 |

79 条成功路线中共 198 次过障，中心纵速 2.193–2.644 m/s，按障碍平均 2.422 m/s，最短连续腾空 296 ms。最小几何间距在常规组为 21.5 mm，加压组为 10.2 mm。这里的高速与旧导航越障速度相对，5 m/s 只在平地冲刺项目验证。

### 失败复核与移动物体

[复核程序](pulse_audit.py)在动作返回后用独立的 MuJoCo 数据副本重算相同编码器时刻的质心，并核对 108 条 Pulse 结果与冻结记录完全一致。共 11,416 个动作采样点，质心相对四轮中心的前后、左右平均绝对误差分别为 3.07、0.055 mm，最大为 10.74、1.39 mm。这只验证标称质量分布与理想惯导下的一阶估计。仿真整机质量同比例变化，尚未覆盖偏载、电池移位和编码器偏差。[逐条数据](results/pulse/audit.json)

- test53 第二次预压时迟到 48.3 mm，超过 47 mm 保护界限。没有放宽阈值。
- stress1、2、5、11、14、23、26、29 已通过落区确认，但起跳前偏航绝对值 0.0474–0.0766 rad，超出 0.045 rad。stress17 与 stress25 都在第一道撞到左后小腿。强扰动下的落地航向恢复和后腿收缩仍是短板。
- [独立移动横障](results/pulse/moving.json)额外使用种子 510983，18 条 11 cm 单障，障碍碰撞体按正弦轨迹沿前进方向移动。振幅范围 7.5–17 cm，角频率 1.4–2.3 rad/s，每 2 ms 核验位置。这是规定运动的刚体，未模拟碰撞反作用使障碍改变轨迹。没有加入训练或总表。Pulse 15/18，prior 13/18，Tack 0/18（16 次保护、2 次碰撞）。对 prior 配对净增两条，95% 区间 0 至 +27.8 个百分点，样本不足以确认优势。
- moving2 和 moving11 撞后足，moving6 撞前足。从预压开始按轨迹向前推算半秒，横障分别远离 13.7、13.3 cm 和靠近 12.1 cm。跳跃期间不再测距，缺少对障碍速度的显式预测。成功样本最小间距仅 2.7 mm，不能作为实机安全裕量。

### 速度与电耗

只比较双方整程成功的同一路线。电耗为电机模型估算的电池侧能量，包含接近和结束段。不同对照的共同完成子集不同，短途或容易路线可能占比更高。表中每格先列 Pulse，再列对照。

| 对照 | 共同成功 | 能量 J | 耗时 s | 峰值功率 W | 能量差 95% 区间 J |
|---|---:|---:|---:|---:|---:|
| Tack | 43 | 1931.91 / 1744.73 | 5.40 / 17.59 | 3560 / 2498 | −3.62 至 +375.47 |
| prior | 41 | 1859.90 / 1879.00 | 5.24 / 5.23 | 3540 / 3706 | −23.73 至 −15.05 |
| blind | 43 | 1824.95 / 1832.23 | 5.12 / 5.12 | 3553 / 3609 | −10.00 至 −4.46 |
| motor | 74 | 2434.06 / 2432.87 | 6.66 / 6.66 | 3560 / 3559 | +0.44 至 +2.06 |
| no_com | 77 | 2464.18 / 2459.78 | 6.72 / 6.71 | 3557 / 3561 | +3.52 至 +5.33 |
| no_wheel | 75 | 2461.09 / 2505.67 | 6.68 / 6.70 | 3557 / 3542 | −50.07 至 −39.02 |

相对同速初始化少耗约 1.02%，相对稳定版平均多耗 10.73%，峰值功率也更高。显式质心特征在这批共同成功路线还多耗约 4.4 J。当前不建议用 Pulse 取代低速节能跳跃。

## 研究问题与冻结协议

基线为 [Tack Trim](TACK.md) 的 54d007e。原有路由、技能、历史权重和测试不改，实验用独立控制器。要检验两件事。首先，在原厂 D1 动力学、D435 和相同外部指令下能否连续高速腾越。其次，在同样的高速执行器、深度前端和触发保护下，学习能否超过未训练的动作迁移。Tack 原导航器会把外部速度指令限至 0.8 m/s，跳跃技能另有 1.28 m/s 助跑。Pulse 启用项目已有的混合道路 34 rad/s 轮速范围，普通导航为 20 rad/s。没有启用 5 m/s 冲刺档的 80 rad/s 与 8 N·m。轮端限幅仍为 4 N·m，腿部 80 N·m，关节 PD 250 Hz，策略 50 Hz，MuJoCo 500 Hz，指令延迟一拍。因此与旧版的差异包含执行范围，归因看同范围的 prior 和消融。

### 研究依据

- [廖佬博士答辩笔记 27:15–29:51](https://github.com/LYHrmer/robotics-interview-notes/blob/main/knowledge/41_qiayuan_liao_humanoid_defense.md#L185-L188) 与 [BeyondMimic](https://arxiv.org/abs/2508.08241) 的启发是把相对姿态、任务进度和失败起点分开处理。参照 [开源训练配置](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py) 的关节偏移和扰动设计，以及[参考指令采样实现](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py)，本轮对三类赛道使用统一整程回报，增加训练失败路线的采样。奖励衡量净空、连续腾空、重心相对轮组中心的纵向偏移、倾角、恢复、时间范围内的前进与电耗。无需奖励逐帧复刻关节轨迹。全局位置与姿态因素分项打分，仍共享标量回报。
- [ETH 轮足分层导航](https://arxiv.org/abs/2405.01792)和 [MUJICA](https://arxiv.org/abs/2605.13058)说明导航决策和低层技能可分开验证。这里冻结稳定的通用驾驶入口，专门研究直行腾越中的轮腿协调。Pulse 未实现任意地形的技能路由。传感器使用机载可观测量，计分器与控制器分离。
- [增强随机搜索 ARS](https://arxiv.org/abs/1803.07055)讨论在连续策略参数上做扰动并用整程回报更新。本轮用同场景、相反方向成对扰动，回报差经 tanh 限幅，梯度按批内尺度归一。属于无模型、参数空间的策略搜索。没有实现 BeyondMimic 的全身模仿、世界模型、PPO 或论文的实机验证。

### 自主控制范围

1. 首次由上一轮慢速跳跃的电机示范初始化 17 组时间基函数。每拍基于 11 维反馈和当前时间基输出前后腿大腿、膝关节、轮速目标。另有髋部和左右腿差动。使用理想 IMU 姿态与角速度、积分速度、编码器角度与速率、D435 几何估计和目标速度。重心反馈是对原厂标称质量和关节几何在站姿做的一阶近似，估计机体总质心相对四轮轮心均值的偏移。真质心、仿真碰撞、接触力、障碍真值及外力不进策略。具体而言，读取机体旋转矩阵和机体角速度来模拟无噪声姿态解算与陀螺仪，关节角和关节速度模拟编码器。速度、位移走惯性积分通道。D435 由 9 列光线形成毫米量化深度，不取命中物体编号。未仿真双目匹配失败。不能直接命令质心，策略通过支撑、腿部伸缩与轮速间接调节。
2. 第一阶段 48 轮，每轮 16 对同场整程仿真。使用 96 条训练池，10 条随机样本加 6 个困难起点，首轮困难池为空时用三障碍路线。每 6 轮在开发集验证。按高速通过、整程通过、平均回报排序选择训练过的候选，未训练初始化单独作为对照。
3. 第二阶段在同一训练池的连续路线训练横向反馈。20 轮，每轮 8 对。巡航与跳越各用一组参数，按横向里程、侧速、航向、角速度、侧倾和估计重心调整差速、髋部和左右支撑。每 5 轮验证，高速通过数优先，再比较含横向误差的回报。允许选回零增量。
4. 保留的先验包括直行接近、深度连帧确认、可见落区、速度与姿态保护、手工时间基、固定 1 秒动作窗口、速度前馈、偏航稳定和低层 PD。相机每 60 ms 测量，开始跳越后由惯性与编码器闭环，到期重新采集。预压触发时刻可学习，未实现自由动作时长。实验控制器专用于有可见落区的横障，不替代一般导航和绕行。原技能的接近速度、判定时序与本轮不同，速度误差仍限制在 0.105 m/s、触发迟到距离 47 mm、机身竖直分量至少 0.997。实验保留接触、卡停和终点判据。

### 不可回填的测试

[生成器](pulse_course.py) 的训练、开发、常规独立与加压独立种子依次为 247381、448677、983511、697722。开发 24 条。独立 60+30 条，在选择两阶段权重后锁定，禁止据此选参。每组均分为单道 11 cm、连续三道不同高宽横障、连续四道横障间插入交替单侧起伏。无中途复位，受扰赛道在固定空间区间施加外力和滚转、俯仰力矩。加压组扩大质量、惯量和阻尼范围至 ±9%，降低附着，外推速度、横障进深、单侧坡高和扰动。两组共用生成器，不代表真实地形总体。

- 常规整程通过沿用最后一道之后 2.95 m、横偏绝对值小于 29 cm、每 2.5 s 至少取得 5.5 cm 纵向进展和原分段超时公式。保留翻倒、保护中止、偏离、超时和碰撞。稳定版按原动作允许滚行接触，实验版对全部横障禁止接触。低矮单侧坡面属于支撑地面。
- 高速通过额外要求每道横障中心的实测纵速至少 1.80 m/s、车体在横障覆盖区以内、过中心时无接触、附近连续腾空严格超过 200 ms、相对横障的真机体碰撞几何最小间距为正。速度指越过时的机身纵向速度，非指令、全程均速或最高车速。间距按 2 ms 采样，在中心前后 68 cm 内取最小值。训练中用轮圈几何近似，测试用 MuJoCo 全碰撞几何复核。加压测试与常规分开报告。
- 同场对比 Tack Trim、未训练高速初始化 prior、仅第一阶段 motor、移除状态修正 blind、移除质心特征 no_com、移除跳越时轮速调制 no_wheel、最终策略 pulse。blind 保留触发感知、巡航调速和航向稳定。no_wheel 保留恒定速度前馈和差速。报告共同成功的电耗、峰值功率和耗时，按路线配对重采样 5000 次。

## 原功能回归与交付

原有通用控制器重跑[历史 72 条](results/pulse/history.json)，全部通过，逐条核对 Tack Trim 归档。原 Orbit 的另 72 条变更检查也一致。用本轮构建重新执行[平台回归](results/pulse/regression.json)，与 [Tack 平台归档](results/tack/regression.json)逐字节一致。后续仅校正界面上的状态与指令显示，构建产物的控制代码和参数一致。以下是通用模式成绩，不能归给 Pulse。

| 保留项目 | Mac 原生 | 浏览器 WASM |
|---|---:|---:|
| 固定地形 | 39/40 | 40/40 |
| 六组台阶扫速 | 46/48 | 48/48 |
| 5 m/s 平地巡航 | 5.0013 m/s | 5.0013 m/s |
| 人流到达 | 100/100，零碰撞 | 100/100，零碰撞 |
| 原 11 cm 标称 | 24/24 | 24/24 |
| 平均稳定时间和电耗 | 0.174 s，689.53 J | 0.174 s，689.53 J |

旧跳跃电耗相对 767.22 J 参考值下降 10.13%。原生扩展跳跃 182/183，leapEval17 失败。固定地形 quad_54123_cross 仍会卡住。变速台阶 362/384，其中 305 条四级主动，8 条卡停、14 条翻倒。混合赛道 46/48。没有将历史双墙 292/296 重新计作本轮成绩，Pulse 没有走双墙绕行任务。

[回放生成器](pulse_replay.py)同一仿真时钟对照 11 组完整轨迹，包括 test53、stress14 和 moving2。两侧各自到终点或中止即定格，不把不同时间的起跳强行对齐。先复算并验证每侧的状态、逐障指标和能量，再采集 20 ms 位姿。横障按实际位置运动。画面重心条是评分端真值，在线控制面板显示编码器估计。估计轮载供对照显示，Pulse 不读取。前两段视频局部慢放，其余加速，交互版可逐段查看。视频为 1440 × 960，15 fps，100.8 s，全部 1,512 帧通过解码。

[在线入口](https://lyhrmer.github.io/ddt-d1-rl-lab/pulse-start.html?route=nav_hub&challenge=pulse&stairPolicy=pulse&build=8dcb3fa)点击「试跑」。浏览器用与 Python 同序的 [Pulse 策略](pulse_policy.js)在 MuJoCo WASM 运行。演示路线沿用训练地形的一组布局，单独设置障碍、扰动和速度，不参与任何测试计分。使用原厂 robot.xml、11 个 STL、22 个挂载点及附加 D435。在线版依赖原厂文件上游，校验完整性后缓存，未向公开仓库提交原厂网格。用 Chrome 测了损坏分块、续传、热缓存、离线加载、四连跳与复位。公网冷启动实测 9.74 s 完成，末端横偏约 −3.4 mm。首次加载仍受网络影响。

## 复现

在仓库根目录使用项目的 Mac 环境，设置 ATEC_ROOT 指向本机原厂工程。实测 arm64、Python 3.12.14、NumPy 2.2.6、MuJoCo 3.12.0。浏览器测试需要 Node、Playwright 及 Chrome。以下命令先检查已提交结果。全套 58 项 Python 测试通过，包括两阶段参数更新逐轮重算、输入分流、原始记录、Python 与 JS 的 140 拍输出一致性、受保护基线、回放与审计。

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export ATEC_ROOT="$PWD/../atec-robotics-projects"
work=.mac-cache/pulse-check
mkdir -p "$work"
python -m unittest d1_mac.test_pulse d1_mac.test_tack d1_mac.test_tack_trim d1_mac.test_tack_review d1_mac.test_reef d1_mac.test_reef_flex d1_mac.test_reef_diagnostics d1_mac.test_sail d1_mac.test_arc d1_mac.test_orbit d1_mac.test_jump_control d1_mac.test_sense_policy d1_mac.test_sense_results d1_mac.test_sense_regression
python -m d1_mac.pulse_replay "$work"
node d1_mac/orbit_replay_frames.cjs "$work/D1-Pulse.html" "$work/frames" --pulse
python -m d1_mac.drive_build "$work/site"
python -m d1_mac.pulse_build "$work/site" "$work/D1-Pulse-Drive.html"
node d1_mac/test_sail_start.cjs "$work/site" "$work/D1-Pulse-Drive.html" pulse
node d1_mac/test_sail_ui.cjs "$work/site" "$work" --pulse
node d1_mac/test_sail_ui.cjs "$work/site" "$work" "$work/D1-Pulse-Drive.html" --pulse
node d1_mac/test_reef_resume.cjs
python -m d1_mac.orbit_regression "$work" recheck --workers 4
for stage in native circuit ramps nav-native nav-wasm web; do
  python -m d1_mac.orbit_regression "$work" "$stage" --arc --workers 3 || exit 1
done
python -m d1_mac.orbit_report "$work" --arc --out "$work/regression.json"
cmp "$work/regression.json" d1_mac/results/tack/regression.json
```

重训用独立副本，先把副本中的 d1_mac/results/pulse 移至副本以外，避免覆盖已冻结的数据。保留原有模型和此前所有基线。按下列顺序运行，再生成回放与检查。不同数值库、硬件和版本可能引起轨迹分歧。

```sh
python -m d1_mac.pulse_kinematics
python -m d1_mac.pulse_fit
python -m d1_mac.pulse_balance_fit
python -m d1_mac.pulse_eval lock test stress
python -m d1_mac.pulse_moving
python -m d1_mac.pulse_eval history
python -m d1_mac.pulse_audit
python -m d1_mac.pulse_replay "$work"
```

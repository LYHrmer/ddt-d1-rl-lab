# D1 的路线电耗怎么估算

> 当前节能策略、峰值与电池侧估计见[动力学随机化与鲁棒节能规划](NAV_P0.md)。以下保留历史基线。

[三次启停试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&costMode=energy&navPeriodMs=60&serviceStops=3&v=f316ecac76d8) · [同一目标，不额外停车](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&costMode=energy&navPeriodMs=60&serviceStops=0&v=f316ecac76d8) · [逐次试跑](results/nav_energy/routes.csv) · [选路明细](results/nav_energy/ranking.csv) · [完整误差](results/nav_energy/validation.json)

选「节能」和「上轮电耗」，点「试跑」。面板同时显示出发前估算、前 2 m 反馈修正和沿途累计的电耗估算。切换「上轮正功」可从同一起点复跑。网页例子采用 60 ms 导航周期，三次计划停车各 0.9 s。Chrome 试跑 34.26 s 到达，预计 2794 J，按仿真逐轴积分得到 2692 J，正机械功 1856 J。三者的含义不同。

**D1 电机参数尚未实测标定。** 所有电耗误差都相对于下述仿真电机模型。未计入电池内阻、电脑、相机等辅助用电，无法用来推算实机续航。本轮只更新换乘枢纽横条路线的代价预测与显示，保留原有车体控制、相机否决、落地与成功率约束。

## 哪些情况下估计更准

表中是整段路线电耗的平均绝对误差，单位为 J，越小越好。旧策略只预测正功和时间，因此另用同一批 310 个训练回合拟合线性换算作为比较基线。换算结果为 1.3351 × 预计正功 + 14.0414 × 预计秒数 − 237.2858。单独用正功乘常数时，最终常规集的误差为 59.38 J。

| 场景 | 条数 | 正功与时间换算 | 新模型出发前 | 前 2 m 后 |
|---|---:|---:|---:|---:|
| 常规留出目标 | 96 | 44.61 | 31.00 | 31.00 |
| 其中累计转向至少 10 rad | 46 | 54.53 | 36.14 | 36.14 |
| 三次停车，含低附着 | 16 | 154.20 | 125.92 | 107.62 |
| 其中常规附着、三次停车 | 8 | 138.42 | 107.72 | 107.72 |
| 追加留出测试，含打滑与启停 | 40 | 118.23 | 103.34 | 81.02 |
| 其中低附着、不额外停车 | 24 | 127.86 | 117.88 | 94.02 |

- 常规留出集由 4 个新目标 × 3 种地图 × 2 种导航周期 × 4 个动作组成。对每组候选逐条实际仿真，按电机侧估算比较。旧策略选中最低电耗 19/24，新策略 21/24。所选路线相对同组最优的平均差额从 5.17 降至 2.40 J，仍有 3 次未选中最低电耗。原 E 点两版均为 12/12。误差下降 30.5% 指预测精度，不能解读为省电 30.5%。
- 「三次停车」来自开发集 grip。追加留出集 audit 在另外 2 个新目标上按相同起点、动作、目标与周期配对，每种扰动各 8 次。表内子集存在重叠。所有场景均属于同一换乘枢纽的横条变体，尚未验证跨车站、动态人群和实机泛化。
- [测试原始数据](results/nav_energy/test.jsonl)共 336 条，按 ref 48、blind 96、shift 24、grip 32、final 96、audit 40 分组。blind、shift、grip 已用于开发诊断。final 测常规选路，audit 测追加的低附着反馈。两者均与训练目标坐标分离。另跑原生和 WASM 自动选路各 18 次，全部到达，含各 1 次落区被挡后改道。改道在 CSV 中标为 success=True、completed=False，不能当作原跳越成功。

### 单独测额外电耗

用同一路线正常行驶作差，避免较长的路线掩盖启停和打滑的影响。Δ 表示该次仿真的电机侧积分值减去成对基准，表中误差比较两种模型对这个差值的预测。μ 是仿真测试设置，规划器读不到它。

| 组别与工况，每组 8 对 | 平均 Δ 电耗 | 平均 Δ 正功 | 基线 Δ 误差 | 修正后 Δ 误差 |
|---|---:|---:|---:|---:|
| grip，常规附着，停车 3 次 | +49.95 J | +17.59 J | 68.27 J | 60.02 J |
| audit，μ=0.58 | +106.59 J | +97.93 J | 140.60 J | 77.56 J |
| audit，μ=0.68 | +65.41 J | +55.94 J | 110.57 J | 105.26 J |
| audit，μ=0.76 | −9.05 J | −3.54 J | 95.39 J | 95.75 J |
| audit，μ=0.68，停车 3 次 | +125.01 J | +82.87 J | 125.01 J | 77.59 J |

轻微打滑仍难预测。μ=0.76 时平均接触耗散增加 12.38 J，但仿真通行时间平均缩短 0.34 s，腿电机估计减少 22.24 J，只有 3/8 对总电耗上升。转向子集按实际累计绝对偏航角分组，路线长度、障碍动作也会变，不能从这组比较推断每转一弧度固定多耗多少焦耳。

## 从参考电机模型到 D1

采用 [Motor-modeling-and-power-control 的 MATLAB 拟合方法](https://github.com/LYHrmer/Motor-modeling-and-power-control/blob/53ff95406c1d082ca1cff834db0c7d4119d311fc/model_fit/power_model.m)和 [C 端逐电机计算思路](https://github.com/LYHrmer/Motor-modeling-and-power-control/blob/53ff95406c1d082ca1cff834db0c7d4119d311fc/chassis_power_control.c)。两个硬件平台单独处理。

1. **参考数据复核。** [拟合工具](motor_fit.py)按照脚本，用 24.56 × current 估计带符号母线功率，20 × give_current / 16384 换算指令电流，转速使用 rpm / 9.55，转矩常数取 0.3 × 187 / 3591。损耗项使用原始计数平方和 rpm 平方。保留原始行的时间偏差，跳过 3 行重复表头。12 份文件共 387,680 条。8 份非测试文件直接做普通最小二乘时，两个损耗系数均为负。将 current 集中在约 ±0.819 A 的 ramp2、sin、sin2、sin_4 单列后，用 constantspeed、ramp、sin3、sin_0.25 共 73,343 条做非负拟合。完整留出 test1 至 test4 共 211,982 条，MAE 0.528 W、RMSE 0.845 W、偏差 −0.465 W。单列的 102,355 条 MAE 为 10.188 W。是否存在采样饱和还需核实。[按文件统计及系数](results/nav_energy/reference_fit.json)只适用于这组 C620 日志。
2. **D1 逐轴仿真。** [原生实现](energy_meter.py)与 [WASM 实现](drive_wasm.js)每 2 ms 读取 16 个直接驱动关节的执行器力矩和同一步角速度。先计算每轴 P = τω + aτ² + bω² + c，再累加 max(P,0) − ρ max(−P,0) 并积分。正机械功单独积分 max(τω,0)。ρ 为回收比例，默认 0。静止承重仍有力矩损耗。系数以输出轴为基准，轮、腿分组，尚无 D1 的电流、传动效率或温度实测曲线。
3. **滑移。** 使用 MuJoCo 椭圆摩擦锥接触约束的切向相对速度与力。每个轮子的多接触按法向力加权，腾空贡献零，四轮平均后积分得到滑移距离。切向接触功绝对值的积分仅作诊断，重复计入会高估电耗。实机还需轮速、机身运动估计与接触状态来替代仿真反馈。

| 未标定示例 | a，W/(N·m)² | b，W/(rad/s)² | c，每轴 W |
|---|---:|---:|---:|
| 轮 × 4 | 0.25 | 0.004 | 0.20 |
| 腿 × 12 | 0.012 | 0.020 | 0.12 |

## 路线预测与反馈

- [训练](route_energy_train.py)在[上一轮路线策略](NAV_COST.md)之外增加按完整路线回报拟合的电耗模型。310 条轨迹、13 个目标，交叉验证按目标整体留出。使用[路线几何](nav_energy_features.js)、连续反向弯、急弯减速、路线长度、地面代价、动作、导航周期、已知停车次数，预测累计转角、启动次数、滑移和轮腿分组电耗。用相同周期与动作的近邻结合岭回归，权重由训练折决定。没有重新训练底层运动 PPO。
- [选路](nav_energy.js)只改变节能排序。若候选有超出训练范围的可行路线，全组沿用正功代价。预测接近时采用训练折成对误差中位数 33.12 J 作为分辨阈值，按旧正功排序。原有均衡、省时偏好保持原策略。
- 48 次短程探测用于建立起步航向与导航周期对应的滑移基准。实跑前 2 m 后只修正当前路线的全程估计，不追溯更改出发选择。航向或周期不匹配时跳过。滑移增量限于训练范围。额外 40 条无计划停车轨迹与原训练工况配对，对每档扰动取电耗差的下四分位数，只有其为正时才用中位增量学习分段插值，其余锚点为零。计划停车采用成对训练的线性响应。摩擦档位只用于构建样本，在线输入来自滑移反馈。测试的低附着变化施加于整段仿真，无法证明前 2 m 可以识别后续局部湿滑。
- `serviceStops=0` 至 `4` 指定额外计划停车次数，间隔里程 2.2 m，普通行驶阶段满足速度和间隔条件才触发。导航周期可选 20、40、60、80 ms。实际调度有抖动，表格使用固定周期测试桥。

## 复现与实测接入

在已安装 Mac 依赖、备好模型缓存的项目根目录运行。复验策略可使用已提交的数据，无需下载参考电机日志。

```bash
source .venv_mac/bin/activate
export PYTHON="$PWD/.venv_mac/bin/python"
d=d1_mac/results/nav_energy
python -m d1_mac.drive_build .mac-cache/site
python -m d1_mac.route_energy_train "$d/train.jsonl" --probes "$d/probes.jsonl" --cruise "$d/cruise.jsonl" --out .mac-cache/refit
cmp "$d/policy.js" .mac-cache/refit/policy.js
python -m unittest d1_mac.test_motor_fit
node d1_mac/test_energy_meter.mjs .mac-cache/site
node d1_mac/test_energy_policy.mjs .mac-cache/site
node d1_mac/test_route_cost.mjs .mac-cache/site --native --strict --only=eco --dt=60 --stops=3
node d1_mac/test_route_cost.mjs .mac-cache/site --strict --only=eco --dt=60 --stops=3
```

需要完整重采时，分别用 `--set=energyTrain`、`energySweep`、`energyBends`、`energyStress` 在原生测试桥上跑四批，将标准输出各存为日志。用 `node d1_mac/route_energy_data.mjs` 接这四个日志生成训练 JSONL。`energyCruise` 单独通过相同转换器生成 cruise.jsonl，`energyProbe` 直接保留日志。另行采集和转换 `energyRef`、`energyBlind`、`energyShift`、`energyGrip`、`energyFinal`、`energyAudit` 作为测试集。训练脚本按指定目录导出，验证脚本默认读取仓库中的策略及测试数据。

```bash
python -m d1_mac.motor_fit reference /path/to/Motor-modeling-and-power-control --out .mac-cache/reference_fit.json
python -m d1_mac.motor_fit d1 axes.csv --bus group --regen 0 --out .mac-cache/parameters.json --report .mac-cache/fit-audit.json
node d1_mac/test_route_cost.mjs .mac-cache/site --native --set=energyTrain --coefficients=.mac-cache/parameters.json > .mac-cache/measured-fit.log
```

D1 CSV 表头为 `time_s,group,motor,omega_rad_s,torque_nm,bus_w`。每个时间点按固定轴名单逐轴一行，使用带符号的输出轴角速度和力矩。`group` 取 wheel 或 leg。同一电表同一时刻的每一行重复填写同步母线功率，拟合时只计一次，扣除辅助负载。共母线用 `--bus shared`，需独立测出并提供至少一组每轴空载功率 `--wheel-idle` 或 `--leg-idle`，否则两个截距不可辨识。默认不回收时，只用该电表下所有轴机械功率非负的时刻拟合，制动段单独报告。报告属于样本内检查，部署前需用独立工况验证。

修改系数会改变每步取正的结果。需对整套数据统一重采、重新训练到独立目录，再同步更新两端计量器与模型验证。校准命令不会自动替换在线版本，也不会下发任何实机控制。

# D1 在换乘枢纽里选择绕行或越障

> 本页记录 403d2af 的固定权重基线。当前默认使用[从实测回报学习的路线代价](NAV_COST.md)。要复现本页结果，请在驾驶面板选择「上一轮」。

[打开全局选路](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=balanced&costMode=legacy&v=855a54f2f074) · [连续抬腿与跳越](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkChain&costMode=legacy&v=855a54f2f074) · [临时阻挡](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkBlock&costMode=legacy&v=855a54f2f074)

点「试跑」前往 E 点，也可在地图选一个目标。表格比较地面方案和越障方案的预估里程、通行时间、机械正功与风险。紫色虚线为备选，橙色表示已选越障段。切换「均衡」「省时」「节能」「禁跳」可以观察规划变化。进入越障动作后仍可紧急制动。Mac 可用 [本地启动器](../run_nav.command) 打开原厂外观，在线版使用轻量外观。

## 结果与限制

同一台 Mac 上运行 MuJoCo 原生与网页 WASM。默认起点接近 (0, 0)，终点为 (15.5, −8) 米，地面规划用 A*。表中列出 60 ms 导航更新周期下的实测值，底层控制 50 Hz、物理积分 500 Hz。两端在此周期的结果四舍五入后一致。

| 场景与偏好 | 实际通行方式 | 路程 m | 到达 s | 正机械功 J |
| --- | --- | ---: | ---: | ---: |
| 双横条，禁跳或节能 | 绕行 | 23.83 | 34.98 | 1955 |
| 双横条，均衡 | 跳过 11 cm 横条 | 20.10 | 31.68 | 1930 |
| [落区较窄，均衡](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkRisk&costMode=legacy&v=855a54f2f074) | 绕行 | 23.83 | 34.98 | 1955 |
| [落区较窄，省时](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkRisk&preference=fast&costMode=legacy&v=855a54f2f074) | 跳越 | 20.10 | 31.68 | 1930 |
| 落区临时受阻，均衡 | 起跳前取消并重规划 | 25.77 | 42.90 | 2340 |
| 连续通道，禁跳 | 绕行 | 30.31 | 43.50 | 2369 |
| 连续通道，均衡 | 抬腿过 5 cm 再跳过 11 cm | 25.40 | 44.82 | 2326 |
| [低压条通道，均衡](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkRoll&costMode=legacy&v=855a54f2f074) | 滚过 1.5 cm 再跳过 11 cm | 25.40 | 45.06 | 2270 |

- 标准路线节省 3.30 s，连续通道的抬腿加跳越比绕行慢 1.32 s。模型预计连续越障耗时 41.94 s，低估了转向、对齐和重新起步的时间。
- 节能偏好只最小化估算成本。标准路线预计绕行少用 57 J，实测绕行多用约 26 J。40 ms 周期下绕行反而少用约 58 J。驱动器正功不含电损和制动回收，不能推断续航。
- 每端 60 ms 测试 10 组，20、40、80 ms 各加测 5 组。两端共到达 50/50，包含 26 次跳跃，无终止碰撞，最大停车误差 9.63 cm。相同场景重复测量，地图用于开发调试。另检查五种地图各十个预设目标的规划连通性，这 50 个目标仅做路径检查。
- 落区受阻场景初始规划和标准场景相同。60 ms 时在 24.24 s 识别临时遮挡，标记落地区域、撤销候选并绕行。新建隔断占用了旧 E 点，五个越障场景将 E 点移到通道出口，普通站厅坐标不变。

[路线逐次结果](results/nav_balance/routes.csv)中的 ground 和 via 为规划估计，actual 为实际动作，events 记录选择、确认、取消或通过时的位置和时间。实际里程按导航采样点积分，正功在每个物理子步逐关节累加。

## 谁负责做决定

1. **全局路网**。[站厅地图](nav_world.py)保留 110 × 70 m 的换乘枢纽，增加南侧分隔通道。已测绘横条在普通地面搜索中始终是障碍。对每个允许的行进方向检查 3.25 m 进近与 1.85 m 退出范围，拒绝障碍重叠、地形过渡、起落空间不足的边。用既有地面规划器接通起点、各入口、出口与目标，再按累计代价搜索有向边，可组合多次动作，也可全程绕行。
2. **代价**。[选路代码](nav_links.js)按路程 m、时间 s、机械正功 J、风险分的加权和比较。均衡权重依次为 0.20、1、0.010、11，省时为 0.05、1、0.001、1.5，节能为 0.03、0.08、0.025、3。禁跳只用地面方案。平地以 0.8 m/s、52.1 J/m 的实测稳态为基础，估算转弯、转向调整、地面和起停开销。跳跃整段含对齐、助跑和退出，预算 7.8 s、708 J，其中标准一秒跳跃动作实测约 372 J。风险分由高度和落地区最小侧向余量估计，属于人工成本，不能解释成碰撞概率。
3. **相机与动作**。[上轮 PPO](NAV_LEAP.md)先根据地图先验提出动作，接近时再用 D435 理想深度、姿态、里程计和实测速度复核。低压条在相邻多行追踪前缘以减小侧倾误差。落区受阻、不可见、几何或动作不符时排除该边重规划。跳跃前还在约 1.1 m 处重新观测。落地后恢复姿态并驶出通道，才切换下一段导航。
4. **适用范围**。全局代价和可行性检查由代码定义。本轮训练更新的是落地反馈，通行动作选择沿用上轮 PPO。仅验证正反 X 方向接近的平顶横条、平地起落及已定位的固定路网。没有在任意方向、未知地形、移动人群中起跳，也没有连接实机。

## 落地扰动训练

[训练程序](jump_balance_train.py)通过交叉熵法优化姿态与角速度反馈增益、腿部缓冲和前后轴修正。42 代，含筛选共 7,056 次仿真评估。保持原起跳和空中前段，50 Hz 动作第 31–48 帧加入反馈。独立留出种子 41783，64 组落地前后 20–60 ms 的横滚和俯仰扰动力矩。三种动作都通过并稳定 64/64。

| 指标 | 原跳跃 | 新轨迹冻结反馈 | 新闭环 |
| --- | ---: | ---: | ---: |
| 平均稳定时间 ms | 232 | 201 | 192 |
| 稳定时间 P95 ms | 280 | 244 | 242 |
| 最慢稳定时间 ms | 318 | 248 | 302 |
| 平均落地俯仰峰值 ° | 1.83 | 1.40 | 1.26 |
| 平均落地横滚峰值 ° | 1.02 | 1.02 | 0.94 |

稳定时间从首次触地开始算，要求持续接触、俯仰与横滚均不超过 1°、对应角速率均不超过 0.20 rad/s、竖直速度不超过 0.15 m/s，持续到观察结束且至少 200 ms。独立测试在 49 帧后保持最后的腿和轮速指令观察 400 ms。与原跳跃比较，10 组扰动恢复变慢，最大多用 44 ms。无扰动标准跳跃从 162 ms 变为 164 ms，落地俯仰峰值从 1.31° 降至 0.82°。

[训练记录](results/nav_balance/training.json) · [汇总](results/nav_balance/summary.json) · [逐次扰动](results/nav_balance/holdout.json) · [部署参数](results/nav_balance/balance.json)

## 回归与复现

- 上轮 24 组 11 × 4 cm 的直线相机试验，原生与网页各 24/24 通过。
- 对照 `54b8a2a` 的[地形和车速](results/nav_jump_rl/terrain.csv)与[人流](results/nav_jump_rl/crowd.csv)，本轮复测两张表与归档逐字节相同。154 组地形和车速通过，仍有 4 组误差超过 10%。人流各端 100 次均到达且零碰撞，继续禁跳。最小采样人距从机身中心量到行人表面为 0.6304 m，超过规划半径 1.04 cm。

用[现有 Mac 环境](README.md)在仓库根目录运行。训练输出写入缓存，不覆盖部署权重。

```sh
source .venv_mac/bin/activate
export ATEC_ROOT="$PWD/../atec-robotics-projects"
python -m d1_mac.jump_balance_train .mac-cache/landing --export-js .mac-cache/landing/jump_balance.js
python -m d1_mac.jump_balance_train .mac-cache/landing --evaluate
cmp .mac-cache/landing/balance.json d1_mac/results/nav_balance/balance.json
python -m d1_mac.drive_build .mac-cache/site
python -m unittest d1_mac.test_jump_balance d1_mac.test_jump_global d1_mac.test_jump_control
node d1_mac/test_jump_global.mjs .mac-cache/site
node d1_mac/test_nav_links_plan.mjs .mac-cache/site
for engine in --native .mac-cache/site
do
  node d1_mac/test_nav_links.mjs "$engine" --strict
  for period in 20 40 80
  do
    node d1_mac/test_nav_links.mjs "$engine" --dt="$period" --only=hub,block,ground,chain,roll --strict
  done
done
```

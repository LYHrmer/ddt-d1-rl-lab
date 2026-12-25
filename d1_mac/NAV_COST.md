# D1 如何学习全局路线的通行代价

> 当前节能策略、峰值与电池侧估计见[动力学随机化与鲁棒节能规划](NAV_P0.md)。以下保留历史基线。

> 本文记录 991eab2 的正机械功基线。当前网页的「上轮电耗」增加了[轮腿电机损耗与滑移反馈](NAV_ENERGY.md)。

[双横条 · 节能](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&navPeriodMs=60&costMode=learned&v=f316ecac76d8) · [连续横条 · 均衡](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkChain&preference=balanced&costMode=learned&v=f316ecac76d8) · [临时阻挡](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkBlock&costMode=learned&v=f316ecac76d8)

先点「试跑」，到达后将「上轮正功」切换至「固定权重」，从相同起点重跑同一目标。两轮使用同一套轮腿控制器和跳跃动作。在线版用轻量外观，Mac 本地可用原厂模型。以下均为封闭 MuJoCo 仿真。

## 解决了什么

默认起点，E 点 (15.5, −8) m，导航周期 60 ms。表中是原生端从起步到停稳的实测值，网页端四舍五入结果相同。

| 场景 | 上一轮 403d2af | 学习代价 | 时间变化 | 正机械功变化 |
|---|---|---|---:|---:|
| 5 cm 和 11 cm 连续横条，均衡 | 抬腿再跳 44.82 s | 绕行 43.50 s | −1.32 s | +43.3 J |
| 1.5 cm 和 11 cm 连续横条，均衡 | 滚过再跳 45.06 s | 绕行 43.50 s | −1.56 s | +99.6 J |
| 双横条，节能 | 绕行 34.98 s，1955.41 J | 跳越 31.68 s，1929.65 J | −3.30 s | −25.77 J |

连续动作本身仍有对准、起跳和落地恢复的时间开销。均衡模式通过改变路线节省时间。把第一行改为节能，策略会选正功更低的连续越障。把周期改成 40 ms，该通道抬腿再跳用时 43.20 s，短于绕行的 43.60 s，均衡模式也会选连续越障。

双横条节能模式在 20、60、80 ms 下选跳越，在 [40 ms](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&navPeriodMs=40&costMode=learned&v=f316ecac76d8) 下选绕行。40 ms 时绕行耗费 1903.34 J，跳越耗费约 1961 J。关节正机械功按每个执行器正功率积分，不含驱动电损、待机和制动回收，不能换算为续航。

## 一次选路如何学习

- [规划器](nav_links.js)生成可行地面路径和不重复过同一横条的越障序列。当前场地最多两道横条。已知几何、扫掠区和相机复核仍有否决权。学习模式跳过旧的加权剪枝，保留完整候选。A* 等地面搜索及[局部动作策略](NAV_LINKS.md)保持原样。
- [训练器](route_cost_train.py)采用离线单步强化学习。把整条路线看成一个持续执行至终点或失败的动作，每次复位后探索一个动作。上下文包括导航周期、各地面段长度、转角、起伏路面代价、拐点数、横条高度和落区余量。模型没有地图名、目标坐标、临时障碍真值。296 次原生探索全部到达，292 次按计划完成，148 次完成跳越。4 次相机否决并改道，在原动作成功率中记为失败。
- 用向量蒙特卡洛更新 Q ← Q + (G − Q) / N。回报包括负耗时、负正功、按计划完成标志、负落地倾角峰值与负恢复时间。时间、功和姿态以完成该计划为条件，撤销后改道的代价单独保留在原始日志。按进近路线估计完成率，末段目标不参与预测落区是否可用。该比例来自探索样本，不能当成真实车站的安全概率。
- [推理](nav_cost.js)用相似路线的回报插值，直行段长度修正由训练样本学习。训练集内部轮流留出相同几何，按选错路线多耗的时间或正功选择邻居数量。两项均选出 8。约束取自成功跳跃样本，参考完成率下四分位约 92.86%，落地倾角和恢复时间上界为 0.846° 和 198 ms。均衡另保留落区余量下四分位约 42.56 cm。符合约束的方案按时间或正功排序，同分优先更可靠、姿态更稳的方案。安全规则、目标偏好和训练覆盖范围判断仍由人指定。
- 物理积分 500 Hz，轮腿控制 50 Hz。四轮腾空至少 100 ms 后，从重新接触开始记录 400 ms 的俯仰、滚转和两者合成倾角。最后 100 ms 未持续稳定时，恢复时间记作窗口上限。网页试跑默认每个导航命令保持 60 ms，支持 URL 参数 navPeriodMs=20、40、60、80。手动驾驶和其他地图保留原节拍。Mac 实时服务起步按 60 ms 估计，受机器负载和调度影响，固定周期数据用测试桥复现。

## 独立评估

每个目标、地图和周期组合，分别让四个动作在同一初始状态下实际运行。用新旧规划器各自选中的动作查对应实测值。共 60 组、240 条原生轨迹，均按计划完成。最快或最省的判定限于当次四个候选，平局均算选对。下表的平均差额表示所选动作与该组最优动作的实测差额。

| 分组 | 均衡选中最快 | 均衡平均多耗 | 节能选中最低正功 | 节能平均多耗 |
|---|---:|---:|---:|---:|
| E 点复现，4 种周期 | 6 → 12 / 12 | 0.428 → 0 s | 1 → 12 / 12 | 217.41 → 0 J |
| 开发用新目标 | 18 → 24 / 24 | 0.265 → 0 s | 10 → 17 / 24 | 113.19 → 12.69 J |
| 最终留出目标 | 17 → 23 / 24 | 0.276 → 0.005 s | 11 → 19 / 24 | 110.06 → 4.23 J |

开发组用于定位一次临时阻挡与末段目标的错误关联。最终组另外选取四个目标，各跑三种布局和 40、60 ms 两种周期，没有参与拟合。均衡仅在 40 ms 低压条通道 (15.33, −7.78) 多用 0.12 s。节能误选 5 次，最大差额 56.95 J。所有测试沿用相同起点和同系列地图，尚不能证明换站、换起点后同样有效。

[完整排序](results/nav_cost/ranking.csv) · [训练记录](results/nav_cost/train.jsonl) · [测试记录](results/nav_cost/test.jsonl) · [训练统计](results/nav_cost/training.json) · [双端自动选路实测](results/nav_cost/routes.csv)

两端各自让新旧策略自动执行 17 次，新版 34/34 到达，旧版 34/34 到达。落区临时受阻时，起跳前相机否决并绕行，60 ms 下用时 42.90 s。另检查 50 个站内预设目标的规划连通性。

## 原有能力回归

本轮另跑[地形与速度](results/nav_jump_rl/terrain.csv)和[人流](results/nav_jump_rl/crowd.csv)，两表与上轮逐字节相同，沿用原文件。原生和网页各 40 条路线，另有网页 48 组多速度地形与 16 组坡道，154/154 通过。5 m/s 指令稳态 5.00128 m/s。48 组里仍有 4 组跟速误差超过 10%。

原生和网页各 100 次人流仿真全部停稳到达，零碰撞。最小人距 0.6304 m，较 0.62 m 规划包络仅多 1.04 cm。此距离是每 60 ms 采样的机器人中心到行人圆柱表面的距离。人流与越障在不同场景中测试，行人场景保持禁跳。

## 复现

在仓库根目录按 [Mac 说明](README.md) 准备好环境。先用归档日志复训核对权重，再运行双端测试。

```sh
source .venv_mac/bin/activate
export PYTHON="$PWD/.venv_mac/bin/python"
python -m d1_mac.drive_build .mac-cache/site
python -m d1_mac.route_cost_train d1_mac/results/nav_cost/train.jsonl --out .mac-cache/refit
cmp .mac-cache/refit/policy.js d1_mac/results/nav_cost/policy.js
node d1_mac/test_route_policy.mjs .mac-cache/site d1_mac/results/nav_cost
node d1_mac/test_nav_links_plan.mjs .mac-cache/site
node d1_mac/test_nav_landing.mjs .mac-cache/site
for mode in legacy learned; do
  node d1_mac/test_route_cost.mjs .mac-cache/site --strict --native --mode=$mode
  node d1_mac/test_route_cost.mjs .mac-cache/site --strict --mode=$mode
done
```

重新采样时使用下列命令。单个集合可用 --shard=0/4 至 --shard=3/4 分片，各分片分开保存后拼接。原厂外观和本地回放文件不上传到 Pages。

```sh
for group in train sweep pairs held remaining blind; do
  node d1_mac/test_route_cost.mjs .mac-cache/site --native --set=$group > ".mac-cache/$group.jsonl"
done
python -m d1_mac.route_cost_train .mac-cache/train.jsonl .mac-cache/sweep.jsonl
node d1_mac/test_route_policy.mjs .mac-cache/site d1_mac/results/nav_cost \
  .mac-cache/pairs.jsonl .mac-cache/held.jsonl .mac-cache/remaining.jsonl .mac-cache/blind.jsonl
```

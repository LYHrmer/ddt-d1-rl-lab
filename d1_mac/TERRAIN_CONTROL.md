# 本末科技 D1 地形通过能力复测

[在线驾驶](https://lyhrmer.github.io/ddt-d1-rl-lab/) · [驾驶台说明](DRIVE_WEB.md) · [上轮基线](CURRICULUM.md) · [本轮候选权重](results/terrain/final.npz)

本轮的主要收益在混合路面、7 cm 楼梯和短陡坡。8 cm 的四轮主动离地仍然不足。以下均为 MuJoCo 仿真。三个入口分别运行浏览器轻量策略、带驾驶辅助的 Mac 完整策略、独立评估用的自主策略。三个入口的数据分开统计。

## 在线驾驶

默认起点、0.60 m/s，按住 W，按 C 看侧视。下表的均速取首沿前 0.50 m 至末沿后 0.60 m。到终点必须四轮越过末沿且未失稳，未测停车。主动级数要求每级四轮均有收腿指令，触沿前离地超过 10 mm 且连续至少 20 ms。第二至第四级还要先在上一踏面承重，再开始新的收腿。指示灯只显示命令。

| 地形 | 上版均速 m/s | 本版均速 m/s | 本版主动级数 |
|---|---:|---:|---:|
| 四级 5 cm | 0.527 | 0.607 | 4/4 |
| 四级 6 cm | 0.462 | 0.648 | 4/4 |
| 四级 7 cm | 未通过 | 0.614 | 3/4 |
| 四级 8 cm | 未通过 | 0.627 | 3/4 |
| 碎路、坡道接四级 6 cm | 0.443 | 0.645 | 4/4 |
| 不等高楼梯 | 未通过 | 0.646 | 4/4 |

[轻量控制器](drive_policy.js)保留原有网络权重。根据稀疏深度估计高差、轮子与台沿的距离及车速缺口，增加抬腿期间的轮速补偿和前轮屈膝，调整后轮起步时机。用不同横向位置的深度点估计纵向坡度，前后轮增大间距通过连续陡坡，回落时加入制动。新增反馈经仿真手工校准。未更改车重、几何尺寸、重力、4 N·m 轮电机限幅和控制延时。

| 固定起点，六条楼梯路线 | 驶过 | 驶过且均速在 ±10% 内 | 四级主动且速度达标 |
|---|---:|---:|---:|
| [调参前](results/terrain/web/baseline.json) → [调参后](results/terrain/web/optimized.json)，48 组 | 23 → 48 | 7 → 44 | 6 → 23 |
| [旧版](results/terrain/web/baseline_holdout.json) → [新版](results/terrain/web/optimized_holdout.json)，42 组新速度 | 21 → 40 | 7 → 36 | 6 → 21 |

调参速度从 0.45 到 0.80 m/s，每隔 0.05 m/s。冻结楼梯参数后追加 0.47、0.52、0.57、0.62、0.67、0.72、0.77 m/s。新增坡道辅助后重跑全部 90 组，逐项结果相同。新速度组里 7 cm 在 0.52 m/s 失稳，不等高楼梯在 0.57 m/s 差约 35 mm 超时。两版都通过的 21 组平均绝对相对速度误差从 13.86% 降到 4.05%，峰值俯仰的平均值从 14.01° 增至 15.06°。5 cm 的 15 组均满足主动和速度要求。8 cm 的 15 组全部驶过，四级全主动为 0/15，仍会借助台沿。

ATEC 正反短坡每个方向测试八种调参速度。以车身前向位置达到 7.50 m 计通过，取 1.50 至 6.50 m 区间平均速度。[旧版](results/terrain/web/slopes_old.json) 0/16，[新版](results/terrain/web/slopes_new.json) 16/16，平均绝对相对误差约 3.0%，最大约 5.4%。以上测试覆盖同一固定起点的直行，不含转向和停车。

## Mac 训练和独立评估

双击 [run_terrain.command](../run_terrain.command) 可看 8 组双车回放。左侧为本轮，右侧为上一轮。下图是 #89，碎路和坡道接四级 6 cm。指令 0.766 m/s，主动级数从 2 级变成 4 级，越阶均速由 0.715 变成 0.765 m/s。回放优先展示新增达标的工况，另有 10 cm 失败工况。[全部回放元数据](results/terrain/replay/demo.json)

![混合地形双车回放](results/terrain/replay/D1-Curriculum.gif)

- [第一阶段](results/terrain/fit/fit.json)用相同初始状态下的正负参数扰动收集 800 个回合，按通过、轮子离地、承重、速度与俯仰给回报。候选在开发集上没有超过上一轮。第一轮每种等高楼梯每批只覆盖六个速度档中的五档。
- [第二阶段](results/terrain/refine/fit.json)将每种高度的六档速度独立打乱，同时改变进深、起点、传感器噪声和混合接近段，追加 384 个训练回合。比较原策略、诊断用的连续参数曲线、按回报更新的曲线及其组合。最终通过开发集筛选的三个高度参数组为 blend、lead、blend。它们来自诊断初值及其混合，梯度更新候选均未获选。收益应归于动作空间、反馈和候选筛选，无法归因于新一轮强化学习更新。
- [控制器](terrain_policy.py)利用已确认的台沿和局部图的支撑高度交叉核验，按测得的高差连续插值，调整前后轮提前量、屈膝增益和支撑轮的速度补偿。5.5 cm 以下保留原动作。[短坡辅助](terrain_grade.py)根据三条轮迹中的至少两条识别持续上坡，在 30 cm 窗口内要求至少 10 行一致，结合俯仰与速度调节轴距和腿部承重。此处使用手工校准的闭环控制。仿真路线真值及接触力只进入物理环境和计分。
- [完整审计](results/terrain/audit/audit.json)用 8 进程独立重跑两版，共 693 对、1,386 个回合。楼梯综合达标沿用上轮标准，要四级逐轮主动、通过并停稳、楼梯段均速误差在 ±10% 内。驾驶台按键直行另有前膝与轮速补偿，以下自主评估和双车回放均不启用它。

### 未参与筛选的 120 组随机工况

[第一组](results/terrain/audit/unseen1/summary.json)和[第二组](results/terrain/audit/unseen2/summary.json)合并如下。进深 265–345 mm，随机起点和车速，包含深度噪声、丢帧和姿态扰动。五条路线共享部分起始条件，样本量有限。

| 路线，每项 24 组 | 通过停稳 | 全程主动且停稳 | 综合达标 |
|---|---:|---:|---:|
| 6 cm | 22 → 23 | 16 → 19 | 15 → 17 |
| 7 cm | 19 → 17 | 5 → 13 | 4 → 13 |
| 8 cm | 13 → 17 | 5 → 2 | 3 → 2 |
| 混合接 7 cm | 19 → 21 | 6 → 11 | 6 → 11 |
| 混合接不等高 | 15 → 16 | 8 → 11 | 7 → 11 |
| 合计 | 88 → 94 | 40 → 56 | 35 → 54 |

新增综合达标 25 组，同时丢失旧版的 6 组。两版都完成测速的 77 组均速绝对相对误差从 5.11% 增至 5.75%。7 cm 失稳从 4 次增至 7 次，8 cm 主动性下降。本轮权重作为候选保留，原训练基线与回放不覆盖。

### 历史回归和 ATEC

- [四级 5 cm](results/terrain/audit/standard/summary.json)两版均 192/192 综合达标，均速平均绝对相对误差 0.955%。高速 48 组第二、三级后轮均未触沿，平均净空 29.64、24.51 mm。#6758、#6698 仍达标。
- [固定楼梯](results/terrain/audit/terrain/summary.json)综合达标 28 → 32/54，通过停稳 45 → 43/54。固定 8 cm 停稳 5 → 3/6，10 cm 仍 0/6。[固定扰动楼梯](results/terrain/audit/stress/summary.json)达标 31 → 36/60，停稳 54 → 52/60。两组无楼梯路线均 84/84 达标。[历史随机 A](results/terrain/audit/fresh/summary.json)达标 27 → 27/60，[历史随机 B](results/terrain/audit/confirm/summary.json)达标 25 → 27/60。这些历史工况用于诊断。
- [ATEC 逐段结果](results/terrain/audit/atec/episodes.csv)短正反坡从 0/6 到 6/6，均速误差在 −5.97% 到 +6.10% 之间，瞬时速度仍可能超过指令。所有原高度短段合计 0 → 6/21，加难 20% 并加噪后 1 → 0/21，丢失一组高速楼梯。Task A 原尺寸 15 段仍仅通过 3 段平地，长坡、碎石和大阶梯仍是限制。未运行完整 286 m 赛道。附加通道保持 2/4。

## 复现

按 [D435](D435.md) 配好环境，在仓库根目录运行。训练输出写入新的 mac_runs 目录。动图还需要 Chrome、Node、Playwright 和 Pillow。

```sh
./run_terrain.command train 6
./run_terrain.command audit 8
./run_terrain.command replay
./run_terrain.command gif
```

浏览器版本使用 [驾驶说明](DRIVE_WEB.md) 构建的站点。以下命令分别运行原版和新版的固定速度、追加速度与短坡测试。

```sh
git show 6ee2e89:d1_mac/drive_policy.js > .mac-cache/previous.mjs
for actor in .mac-cache/previous.mjs .mac-cache/site/drive_policy.js; do
  node d1_mac/test_drive_terrain.mjs .mac-cache/site "$actor"
  node d1_mac/test_drive_terrain.mjs .mac-cache/site "$actor" .47,.52,.57,.62,.67,.72,.77
  node d1_mac/test_drive_slopes.mjs .mac-cache/site "$actor"
done
```

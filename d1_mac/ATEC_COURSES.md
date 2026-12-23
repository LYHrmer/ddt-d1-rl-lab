# ATEC 地形在 Mac 上的复现范围

本次以 [ATEC 项目 d47b7b0](https://github.com/LYHrmer/atec-robotics-projects/tree/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/source/atec_rl_lab/atec_rl_lab/tasks) 为准。该目录包含 A、B、D、E 和共用代码，没有独立的 Task C 地形配置。[地形构建器](atec_courses.py)在 MuJoCo 中给 D1 安装同一套 D435，并按赛道定义重建静态碰撞表面。策略只能通过传感器感知地形。地形剖面供评估、终止判定与回放使用。

## Task A 的 15 段

[原始布局](https://github.com/LYHrmer/atec-robotics-projects/blob/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/source/atec_rl_lab/atec_rl_lab/tasks/task_a/terrain.py)是单列 15 块 20 × 20 m 的场地。[原项目](https://github.com/LYHrmer/atec-robotics-projects/blob/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/README.md)的 D1+G2 从 x = −141 m 行进至 x = 145 m。这里使用独立入口，逐段测试 D1 底盘。未验证整条 286 m 连续赛跑、G2 载荷或原环境得分。

| 块号（从 0 开始） | 原场地 x 区间（m） | 地形 | 本次完整块的关键参数 |
| --- | --- | --- | --- |
| 0、1 | −150 至 −110 | 平地 | 连续两块 |
| 2–5 | −110 至 −30 | 随机碎石 | 四组二维随机高程，2、4、6、8、10 cm |
| 6 | −30 至 −10 | 正金字塔坡 | 先上后下，约 21.32° |
| 7 | −10 至 10 | 反金字塔坡 | 先下后上，约 21.39° |
| 8 | 10 至 30 | 正金字塔坡 | 约 21.57° |
| 9 | 30 至 50 | 反金字塔坡 | 约 21.52° |
| 10 | 50 至 70 | 正金字塔楼梯 | 先上后下，一级约 68.64 mm |
| 11 | 70 至 90 | 反金字塔楼梯 | 先下后上，一级约 147.08 mm |
| 12 | 90 至 110 | 正金字塔楼梯 | 一级约 107.55 mm |
| 13 | 110 至 130 | 反金字塔楼梯 | 一级约 197.13 mm |
| 14 | 130 至 150 | 平地 | 冲线段 |

坡度和级高来自[原始生成器的地形顺序覆盖](https://github.com/LYHrmer/atec-robotics-projects/blob/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/source/atec_rl_lab/atec_rl_lab/tasks/task_base/terrain_base.py)及[归档的 Isaac Lab 地形代码](https://github.com/LYHrmer/atec-robotics-projects/tree/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/evidence/full_course_02/audit_dependencies/files/isaaclab/source/isaaclab/isaaclab/terrains)。按非课程模式、难度范围 0–1、种子 0 推算，每块先抽取类别再抽取难度，随后按固定序列覆盖类别。表中数据为重建值，未逐顶点比对原始赛道。

- **坡道**按 0.39–0.40 的坡度比、2.5 m 的平台配置和 0.25 m 的边界配置生成。按原网格的内区尺寸、中心截顶及 5 mm 竖向取整计算高程。横向也有起伏。
- **碎石**和坡道均使用 10 cm 水平网格。碎石直接按块号重新采样，用 MuJoCo 高度场碰撞。随机数序列、三角化和陡边处理与 Isaac Lab 有差异。左右轮可以压到不同高度。
- **楼梯**的级高配置范围为 5–20 cm，踏步进深 30 cm。原生成公式对 1 m 外圈、3 m 平台配置计算出 26 圈踏面加中心平台，单侧共 27 次高差，实际中心宽 2.4 m。正反楼梯均为完整的方形环，反向地形下没有水平地板封住凹陷。
- **短版课程**使用独立的训练变体。碎石和坡道缩至 5 m，坡道中心线上两侧各 1.2 m，楼梯改为每侧 4 级。参数 `level` 只缩放竖向起伏，1 代表对应块的原始强度。短版入口在 x = 1.5 m，完整块也在 x = 1.5 m 前后接平路。控制器不能读取块号或难度。

双向地形以行进、速度和停稳为主。原有的逐级主动抬腿观察器只支持严格升高的台沿，因此这些路线不纳入四级上楼的主动抬腿统计。原厂模型回放使用中心线剖面，斜坡及碎石的横向细节以物理模型为准。

## 其他任务的场地

| 任务 | 物理场景 | D1 单项测试边界 |
| --- | --- | --- |
| [B](https://github.com/LYHrmer/atec-robotics-projects/blob/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/source/atec_rl_lab/atec_rl_lab/tasks/task_b/terrain.py) | 平地上有圆桶，桶心 x = 7 m，外径 2 m，桶壁高 0.5 m、厚 2 cm。桶口使用 64 段近似，地面顶面移到零高 | 直行至桶前停车。无抓取、搬运和投递 |
| [D 场地](https://github.com/LYHrmer/atec-robotics-projects/blob/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/source/atec_rl_lab/atec_rl_lab/tasks/task_d/terrain.py)和[环境覆盖参数](https://github.com/LYHrmer/atec-robotics-projects/blob/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/source/atec_rl_lab/atec_rl_lab/tasks/task_d/env_cfg.py) | 使用通用轮式配置，坑深 1 m，宽 1.3–1.4 m，旁边平台高 1.0–1.2 m。以机型起点 x = −3 m 为基准，坑心前移到测试坐标 x = 3 m。坑和平台同时存在 | 横向平移场地分别对准坑道和高台，仅作直行极限探测。未加入箱子、推箱填坑或绕行 |
| [E](https://github.com/LYHrmer/atec-robotics-projects/blob/d47b7b0dda8fafe7db15971f685347c117b7a008/task_a/source/atec_rl_lab/atec_rl_lab/tasks/task_e/terrain.py) | 水平面 | 平地行进和停车。无机械臂桌面任务 |

这些测试不等同于其他机器人的官方任务验收。独立测试不会改变 Task A 的路线数。

## 验证

在仓库根目录配置好 ATEC_ROOT 和 Mac 环境后运行以下命令。[单元测试](test_atec_courses.py)用垂直射线检查全部 15 块的物理高度、负向地形、楼梯环、碎石横向变化和其他任务的场地布局，并检查短版 D435 深度采样。

```sh
.venv_mac/bin/python -m unittest d1_mac.test_atec_courses
```

```python
from d1_mac.atec_courses import SEQUENCE, build

for i, name in enumerate(SEQUENCE):
    surface = build(name, seed=i, level=1., short=False)
    print(i, name, surface.ground(11.5))
```

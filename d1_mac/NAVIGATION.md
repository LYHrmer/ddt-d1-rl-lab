# D1 站厅点选导航

[打开在线站厅](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav&v=f6fbbe576e8c) · [Mac 原厂外观版启动器](../run_nav.command) · [驾驶环境](DRIVE_WEB.md#mac-完整版)

在地图上点一块没有斜纹的空地，D1 就会规划路线并出发。可以先选 **A 东厅**，看它怎样绕过正前方的服务台，再从闸机之间穿过。绿色线是规划路线，蓝色线是实际行驶轨迹，金色环是目标。到达后可以继续点选下一站。**回起点** 会规划返程，**重开** 会直接复位仿真。

[![站厅导航与浏览器轻量版 D1](results/nav/station.png)](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav&v=f6fbbe576e8c)

| 操作 | 行为 |
| --- | --- |
| 行驶中重新点选 | 用当前位置重新规划，替换原目标 |
| 点击墙、柱、服务台、闸机或斜纹避让区 | 拒绝目标并取消原导航，发出制动指令 |
| P 或暂停 | 保留目标并冻结仿真，再按继续 |
| 空格或紧急制动 | 取消当前任务，发出制动指令，保留物理惯性 |
| 方向键、WASD、Q/E | 取消导航并手动接管，松键制动 |
| C 或视角按钮 | 切换跟随、侧视、车载、俯视 |

## 地图、路径与控制

设计参考了浙江大学 Hello World 战队的[轮腿哨兵导航开源分享](https://bbs.robomaster.com/article/1938205?source=4)和 [HWSentryNav26](https://github.com/Polyacetone/HWSentryNav26)。这里借鉴了分阶段规划和状态机的思路，在现有 D1 的 JS 与 MuJoCo 环境中独立实现。无需 ROS 2。

1. [站厅模型](nav_world.py)长 22 m、宽 14 m。四面围墙、六根立柱、一个服务台和四台闸机共用一份几何数据，分别用于物理碰撞、地图和 3D 显示。起点为 (0, 0)，地图向右为 +X，向上为 +Y。
2. [路径搜索](nav_planner.js)以 12.5 cm 栅格做八邻域 A*。用半径 0.62 m 的圆近似带转向余量的车身，拒绝切角，靠墙路径代价更高。简化折线时沿整条线段检查圆形包络，空间允许时额外保留 16 cm。
3. [跟踪器](nav_control.js)根据位姿、航向误差、角速度和距转折点的距离规划局部速度。大转角先转向，直段加速，接近目标时减速。靠近障碍的目标允许向空旷侧微调转向参考，最多 6 cm。地图标记、到达判定与停车误差始终采用原始点击坐标。
4. [三轴策略](vector_policy.js)执行前进和偏航指令，当前自动导航的侧移指令为零。前进指令上限 0.80 m/s，实际车速可以有瞬态超调。轨迹由轮地接触和关节驱动产生。导航层不会改写机器人位姿。失去直达下一路点的通道时重新搜索，多次失败或持续 5 s 没有进展会取消行驶。
5. 距目标不超过 9.5 cm 时开始停车确认，允许惯性造成的偏差至 15 cm。行驶后需连续 0.20 s 满足平面速度低于 0.045 m/s、偏航角速度绝对值低于 0.09 rad/s，才显示到达。

**适用范围**　这是独立的平地站厅仿真，使用预先给定的静态几何和 MuJoCo 的位姿。下方的 D435 高程图用于观察，当前全局规划不从相机重建地图。尚未接入真实站点、SLAM、动态行人预测、跨楼层或上下台阶导航，也没有移植原项目的动力学 A*、MINCO 或 FDDP 控制器。原有越野路线和训练权重保持不变。

## Mac 上的仿真测试

固定路线连续行驶到 A 东厅、B 北厅、C 南厅，再返回起点。每组四段之间不复位。每个目标只有满足停车判据才算成功。表中最小距离从采样时的机身中心量到最近障碍表面，包含 0.62 m 的规划包络。

| 测试 | 完成 | 停车误差 | 最小中心距离 |
| --- | ---: | ---: | ---: |
| Mac 原生，40 ms、交替 20–100 ms、80 ms | 12/12 | 6.2–9.5 cm | 0.739 m |
| 浏览器 WASM，20、40、80 ms | 12/12 | 5.0–9.4 cm | 0.743 m |
| 浏览器 WASM，固定 68 个随机目标，20–80 ms 变间隔 | 68/68 | 3.2–11.6 cm | 0.646 m |

随机目标平均停车误差 8.3 cm。初测时靠近西南立柱的目标 (0.052, −3.922) 触发了避让区保护。加入末段转向余量后，按原目标和指令间隔重测，这一段的停车误差为 7.5 cm。固定测试集用于开发回归，结果仅代表该场景。两端还在 Chrome 中检查了误点、暂停恢复、中途改点、手动接管、制动、复位和移动端布局。

在已配置好驾驶环境并已缓存 D1 资源的仓库根目录运行以下命令。WASM 测试从本机读取已校验的原厂 XML，静态网页不会打包原厂 XML 或网格。

```sh
.venv_mac/bin/python -m unittest d1_mac.test_drive_server d1_mac.test_drive_ui
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/site
node d1_mac/test_nav_planner.mjs .mac-cache/site
node d1_mac/test_nav_native.mjs
node d1_mac/test_nav_wasm.mjs .mac-cache/site
node d1_mac/test_nav_wasm.mjs .mac-cache/site --stress
node d1_mac/test_drive_browser.mjs .mac-cache/site
node d1_mac/test_drive_stride.mjs .mac-cache/site
```

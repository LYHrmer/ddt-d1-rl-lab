# D1 跨速度越野与姿态恢复

**这轮修复了五个指定卡点。** Mac 上 #52101 的 0.58 和 0.62 m/s 两组均稳定跑完 20.6 m。网页轻量版的三组变速卡点也全部通过。网页 #52124 的俯仰余量从 0.24° 增至 2.27°，代价是耗时与侧偏增加。新布局暴露了另一个问题，网页端 #56123 错台在 0.64 m/s 起步后卡住。

[试驾 #52101 · 0.58](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_058&v=b9e38c1e027b) · [0.62](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_062&v=b9e38c1e027b) · [错台 #54122](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54122_split&v=b9e38c1e027b) · [错台 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_split&v=b9e38c1e027b) · [复合道 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_cross&v=b9e38c1e027b) · [错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=b9e38c1e027b)

保留预设速度，按住 **W**。前两组失败发生在 Mac 原生版。网页对同两组恒速指令原本就能通过。其余三组卡点和最后一组俯仰对照来自网页。自动换速由驾驶程序下发。按 **R** 重开，拖动速度滑块可接管。[驾驶说明](DRIVE_WEB.md) · [上轮 Support](SUPPORT.md)

## 六组原厂模型对照

| 平台与路线 | 指令 m/s | Support | Range | 俯仰绝对峰值 | 四轮提前抬轮 |
|---|---|---|---|---:|---:|
| Mac 复合道 #52101 | 0.58 | 14.64 m 失稳 | 34.56 s 完成 | 52.82° → 6.42° | 5 → 16 / 24 |
| Mac 复合道 #52101 | 0.62 | 8.99 m 卡住 | 32.48 s 完成 | 11.51° → 4.49° | 9 → 17 / 24 |
| 网页错台 #54122 | 0.65 ↔ 0.54 | 6.19 m 卡住 | 13.78 s 完成 | 12.34° → 5.91° | 6 → 8 / 12 |
| 网页错台 #54123 | 0.65 ↔ 0.54 | 6.18 m 卡住 | 13.72 s 完成 | 7.37° → 5.60° | 5 → 7 / 12 |
| 网页复合道 #54123 | 0.54 ↔ 0.65 | 8.76 m 卡住 | 34.74 s 完成 | 25.70° → 11.32° | 4 → 12 / 24 |
| 网页错台 #52124 | 0.66 ↔ 0.53 | 15.00 s 完成 | 15.90 s 完成 | 11.76° → 9.73° | 6 → 6 / 12 |

![六组实测轨迹驱动的原厂模型，左侧为本轮，右侧为上轮](results/range/replay/D1-Range.gif)

在 Mac 上双击 `run_range.command` 可切换六组轨迹、视角和曲线，暂停逐帧核对。左右按相同仿真时钟播放，结束的一侧停在最后一帧。原厂 STL 在本机加载，网页驾驶仍用轻量模型。[逐帧测量摘要](results/range/replay/metrics.json) · [Chrome 驾驶记录](results/range/browser.json)

- **观察第四块松石。** [0.58 m/s](results/range/replay/mac58-yaw.png) 的 6.90 至 8.40 秒内，后轴卸载从 300 缩至 100 ms，前进从 0.556 增至 0.834 m。[0.62 m/s](results/range/replay/mac62-yaw.png) 的 6.46 至 7.96 秒内，卸载从 220 缩至 20 ms，前进从 0.740 增至 0.936 m。全程偏航峰值分别从 33.79°、20.24° 降至 5.93°、6.13°。两组新策略均主动抬轮 24/24，后轮提前合计从 7/24 增至 19/24。
- **观察错台上的后轮。** 在 9.60 至 11.90 秒内，[#54122](results/range/replay/split22-failure.png) 的前进距离从 0.452 增至 1.045 m，[#54123](results/range/replay/split23-failure.png) 从 0.481 增至 1.102 m。两组高侧后轮分别在 11.08、10.96 秒越沿。[#54123 复合道](results/range/replay/cross23-failure.png) 通过时的姿态余量仍小，最大横偏 18.54 cm，距上限只剩 1.46 cm。
- **观察 #52124 的第三次减速。** 在[上轮峰值时刻 9.84 秒](results/range/replay/pitch24-failure.png)，俯仰从 −11.76° 变为 −6.42°。[本轮峰值出现在 10.62 秒](results/range/replay/pitch24-current.png)，全程绝对峰值降低 17.3%。偏航峰值从 14.04° 降至 9.76°，但最大横偏从 4.73 增至 10.64 cm，平均车速从 0.534 降至 0.502 m/s，车速跟踪均方根误差从 0.232 增至 0.280 m/s。Mac 同工况峰值维持 4.93°。

## 训练与策略选择

两端独立训练，采用仿真回报驱动的交叉熵法，在冻结的 Support 上搜索连续动作修正。物理、控制和深度更新分别为 500、50、10 Hz。使用模拟 D435 局部高程、姿态角与角速度、当前及历史指令、实际速度和轮地接触。Mac 深度为 80 × 120，网页为 40 × 120。训练器可以用编号选场景和计算回报，控制器看不到布局编号、绝对位置、未来指令或成功判定。外推时间、触发条件、衰减与限幅仍有人工设计。以下结果限于仿真。

**Mac。** [策略](range_policy.py)外推 85 ms 俯仰，结合对角腿同时屈曲、偏航角速度和前后轴承重变化，在前轮落地前开始调整。短时记住摆动侧，连续调整四腿膝髋、前后轮推进和转向。10 个参数跨速度共享。[搜索](range_train.py)先跑 24 组参数各两个指定速度，再做 4 代各 10 组，每组含两个目标和两个邻近速度。前 5.2 m 共 208 次短轨迹，回报考虑推进、稳定、后轴卸载、轴间负载变化、俯仰、偏航、横偏和速度误差。七个候选各复测 14 组完整路线。六进程训练和初选共 181 秒。

[历史工况复核](range_audit.py)对 408 个不同的旧工况逐一检查。387 个完整轨迹未激活修正且逐项匹配基线，另 21 个需要复算。14 个已在初选覆盖，剩余七个对每名候选再测，共 49 次。[初选](results/range/fit/fit.json)第一的候选 6 在历史恒速和变速各少一次提前抬轮。[最终入选](results/range/fit/selection.json)的候选 0 来自首批探索，14/14 稳定，两套历史提前抬轮计数都保住了。历史筛查约 315 秒，补测约 18 秒。消融中，只去掉新增腿部动作时，0.58 卡住、0.62 越界。分别移除新增轮速或转向修正，两组仍能通过。这个因果对照只覆盖这两组速度。

**网页。** [策略](range_policy.js)外推 80 ms 俯仰，根据减速记忆、前后轴高差、屈腿和承重，分别调整后轮跟进、前轮落地与松石上的姿态恢复。恒速下不激活新增修正。[训练](web_range_train.py)搜索三组各九个动作增益和三个变速记忆门限，共计 291 次 WASM 试验，含 64 次探索、56 次交叉熵搜索、两轮各 62 次旧路线检查、35 次触发区间筛选和 12 次修正比较。从头重跑生成相同的[训练记录](results/range/web-training.json)和[权重](results/range/web-policy.json)。两端的历史工况都参与选型，另用未参与调参的新布局和半档速度衡量泛化。

## 原有路线与独立测试

稳定通过要求到达终点，俯仰和横滚绝对峰值均小于 12°、偏航小于 15°、横偏小于 0.20 m。2.5 秒前进不足 4 cm 判为卡住。提前抬轮要求在距离原始前沿 87 至 240 mm 时收腿超过 0.05 rad、轮心相对起始平地抬高超过 10 mm，且随后对准并越过该前沿。轮心抬升与局部净空是两项不同的量。分母为全部目标轮次，包含卡住后没能到达的目标。

| 路线集合 | 稳定通过 | 四轮提前抬轮 | 后轮提前抬轮 |
|---|---:|---:|---:|
| Mac 原有恒速 | 323/324 不变 | 2628/3888 不变 | 1576/1944 不变 |
| Mac 原有变速 | 68/68 不变 | 817/1224 不变 | 465/612 不变 |
| 网页原有恒速 | 298/300 不变 | 2267/3600 不变 | 1402/1800 不变 |
| 网页原有变速 | 59 → 62 / 62 | 683 → 703 / 1080 | 408 → 426 / 540 |
| Mac 新恒速 | 48/48 不变 | 389 → 388 / 576 | 234/288 不变 |
| Mac 新变速 | 16/16 不变 | 193 → 195 / 288 | 110/144 不变 |
| 网页新恒速 | 48/48 不变 | 359/576 不变 | 226/288 不变 |
| 网页新变速 | 14 → 13 / 16 | 168 → 167 / 288 | 103 → 102 / 144 |

- 原有恒速中，Mac #50103 松石仍失稳。网页全部到达终点，#43202 和 #48107 松石分别因偏航和横偏超限未计为稳定。网页最早的 22 组变速仍全部稳定，四轮提前从 238 增至 242 / 360，后轮从 139 增至 144 / 180。
- #52101 单列速度扫描，避免将 0.60 m/s 与恒速布局重复相加。0.56 至 0.64 m/s 每隔 0.005 m/s 扫描，Mac 稳定率 15 → 17 / 17，提前 265 → 288 / 408，后轮 155 → 169 / 204。网页保持 17/17。插入 16 个半档后，Mac 两版都是 16/16，后轮提前 157 → 159 / 192。网页两版均为 13/16，0.6075、0.6175、0.6325 m/s 均在复合道卡住。测试点之间仍可能有失败速度。
- #56101 至 #56112 各跑四种地形。#56121 至 #56124 各跑复合道、错台和两种起步方向，0.55 与 0.64 m/s 在 2.56、5.74、9.12、11.70、16.04、20.76、26.84 秒交替。Mac 两版均 64/64，网页由 62/64 变为 61/64。三次网页失败均从 0.64 m/s 起步，#56122 与 #56123 复合道仍卡在 7.42、11.77 m，#56123 错台从通过变为卡在 6.19 m，俯仰峰值升到 12.29°。这些留出工况没有用于选型。
- 独立于上述越野集，两端各有 [17 组常规路线](results/range/terrain.json)，含连续楼梯和混合地形，两版全部通过且轨迹摘要逐一相同。平地 5 m/s 指令下，[Mac](results/range/sprint.json) 和[网页](results/range/web-speed.json)均实测巡航 5.0013 m/s，释放指令后的制动距离分别为 5.47 和 5.48 m。5 m/s 仅用于平地直线，复杂地形按表内的低速指令测试。

[原生配对结果](results/range/audit.json) · [网页完整 426 组配对复跑](results/range/web.json) · [网页 33 档恒速](results/range/web-approach.json) · [新旧权重筛选记录](results/range/fit/selection.json)

## 复现

先按 [Mac 环境说明](D435.md)配置 ATEC_ROOT 和虚拟环境，并安装 Node.js 22.18 或更高版本。在仓库根目录运行。每次启动器创建独立的 mac_runs 目录，train 重训 Mac 策略，网页采用仓库内的正式权重。

```sh
./run_range.command replay
./run_range.command train 6
./run_range.command audit 6
```

网页训练可独立复现到本地目录。最后两条命令检查两次训练生成的权重与搜索记录是否一致。

```sh
.venv_mac/bin/python -m d1_mac.drive_build .mac-cache/range-site
node d1_mac/test_drive_range_policy.mjs .mac-cache/range-site
.venv_mac/bin/python -m d1_mac.web_range_train .mac-cache/range-site --verify
.venv_mac/bin/python -m d1_mac.web_range_train .mac-cache/range-site --jobs 4 --out .mac-cache/range-fit
cmp .mac-cache/range-fit/web-policy.json d1_mac/results/range/web-policy.json
cmp .mac-cache/range-fit/web-training.json d1_mac/results/range/web-training.json
```

完整网页审计对每组重跑两版，约 575 秒。快速路径复用未切换指令的历史恒速记录，两种方法的逐组数据一致。复现 17 组常规路线需先取得上轮 Pages 版本。

```sh
git fetch origin gh-pages
mkdir -p .mac-cache/support-site
git archive 9c1e2bd0269d | tar -x -C .mac-cache/support-site
.venv_mac/bin/python -m d1_mac.support_terrain .mac-cache/support-site .mac-cache/range-site --range --out .mac-cache/range-terrain.json
D1_RANGE_SITE=.mac-cache/range-site .venv_mac/bin/python -m unittest d1_mac.test_range_policy d1_mac.test_range_release d1_mac.test_range_replay
```

# D1 基础地形与 ATEC 前视深度

> [D1 自主抬腿与 5 cm 连续台阶](MIXED.md) · 在已配置的 Mac 上双击 `run_mixed.command` 查看两条路线，运行 `./run_mixed.command stalled` 复盘卡滞。

在 Apple 芯片 Mac 上用 CPU MuJoCo 跑了两套独立策略。第一套在平地、起伏路和上下坡共用一个跟速网络。第二套正对 4 cm 单级台阶，在 P0 轮速控制上用 P1 调整前后腿动作。测试按任务分别加载策略，尚未实现混合赛道自动切换。

## 基础地形

在种子 42 上混合训练 65,536 步，每类 16,384 步。先前 32,768 步版本在同一组开发场景通过 46/48。加入 0.45 m/s 低速训练并调整落后于目标速度的惩罚后，从头重训。每类测试 4 个速度与 3 组起点和路面参数。下表以通过并停稳计，误差为行驶期间纵向速度的平均绝对误差。

| 地形 | 深度 PPO | 同一策略屏蔽深度 | 未训练网络 | 深度 PPO 误差 | 屏蔽深度误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 平地 | 12/12 | 12/12 | 12/12 | 0.0233 m/s | 0.0233 m/s |
| 起伏路 | 12/12 | 12/12 | 11/12 | 0.0363 m/s | 0.0433 m/s |
| 上坡 | 12/12 | 10/12 | 9/12 | 0.0263 m/s | 0.0567 m/s |
| 下坡 | 12/12 | 12/12 | 12/12 | 0.0267 m/s | 0.0484 m/s |
| 合计 | 48/48 | 46/48 | 44/48 | 0.0281 m/s | 0.0429 m/s |

起伏路由 10 cm 间隔的分段斜面构成，节点高 2–18 mm。坡道水平长度 1 m，评测角度 3.5°、4°、4.5°。这些都是缩小难度的直线训练场景。测试速度 0.45、0.60、0.70、0.85 m/s。7.2 秒内无失败或物理警告，末轮超过路段末端 10 cm，停车后溜不超过 10 mm，末半秒水平速度峰值不超过 0.05 m/s 才计通过并停稳。仅使用一组训练种子，不能把开发集通过率当作实机可靠性。

[分项结果](results/basic/summary.json) · [逐次评测与前馈对照](results/basic/audit.csv) · [首轮结果](results/basic/first_32768.json) · [训练记录](results/basic/training.json)

## 4 cm 单级台阶

P0 训练 16,384 步。P1 经两轮各 32,768 步预训练后，改用前置相机深度，在 0.45–0.70 m/s 随机速度下每个种子再训练 16,384 步。沿用预设的收腿时序与动作方向，低速时前腿最多提前 13 mm。PPO 只学习六个幅度增益。三个种子为 41、42、43。

| 对照 | 越阶并停稳 | 同时满足主动抬腿 |
| --- | ---: | ---: |
| 相机续训 P1 | 45/45 | 45/45 |
| 同一 P1 使用原始时序 | 45/45 | 27/45 |
| 遮断深度 | 14/45 | 0/45 |
| 只保留轮速修正 | 14/45 | 0/45 |
| 固定动作模板，六个增益均为 1 | 45/45 | 45/45 |

固定矩阵覆盖 0.45、0.50、0.60、0.70、0.95 m/s 和三个起点。另换五档速度、三个起点，P1 和固定模板均达到 45/45。两份 Task A 历史仿真各提取四段前进指令，每 0.5 秒保持一次，P1 在 72 组中全部通过并主动抬腿。相邻片段有重叠，只复用纵向速度，深度和动力学由 Mac 重新仿真。没有重放原始 RGB-D、转向或整条赛道。

主动抬腿要求四轮各自首次碰到台阶之前，轮底离原地面超过 10 mm 持续至少 20 ms，且每条小腿收到大于 0.05 rad 的收腿修正。还须越过、承重并停稳，详见[评测实现](step_eval.py)。固定矩阵仅 27/45 组四轮触阶前的离地峰值都超过 40 mm，部分轮子会碰台沿。数据支持感知和动作时序对这项任务有用，尚未证明学习增益优于固定模板。

[固定矩阵](results/audit.csv) · [额外速度和起点](results/holdout.csv) · [ATEC 速度片段](results/commands.csv) · [训练记录](results/training.json)

## 相机怎样参与控制

复用 [Task A 共享模块](https://github.com/LYHrmer/atec-robotics-projects/blob/9ce01188ea6a403addc67d36392398a8dcbeb1d8/task_a/tools/d1g2_taska_depth.py)。Mac 只模拟前置 RGB-D 的深度通道。按 640×480 针孔内参取 9 列 × 120 行，以 10 Hz 做物理射线测距，投影为光轴 Z 深度，保留机身碰撞体遮挡。光心在机身坐标前方 407.5 mm、上方 100 mm，向下 30°。它只代表虚拟光心，没有实物安装验证。原版 66 束测距跳过前壳遮挡，仅用于预训练和历史基线。

- 跟速网络使用重力校平、轮速里程推算的坡度和路面起伏，加上 8 维本体与指令观测，输出一维轮速修正。
- 台阶网络从多列平台和立面确认高度与距离，至少两帧确认，40 ms 测量延迟。随后用里程计推算近场距离。控制频率 50 Hz，动作延迟 20 ms，伺服 250 Hz，物理 500 Hz。
- 在 [Task A](https://github.com/LYHrmer/atec-robotics-projects/blob/main/task_a/docs/D1_PERCEPTION.md) 中，原导航和 331 维策略不变。可选 P1 分支只对 34–46 mm 单级正向上台提出修正，保留髋关节和 7 个 G2 通道。默认关闭，可先运行 shadow。基础跟速网络只在 Mac 训练与评估。
- 原赛道楼梯为 5–20 cm 高，踏面宽 30 cm。按这些尺寸另建四级上行和下行楼梯，在 48 个静态视点中有 30 个看到了足够台面并正确测得高差，未触发 4 cm 跟踪。20 cm 上行的 6 个视点均未识别。详见[楼梯静态测试](results/stairs.csv)。这项测试没有驱动机器人爬楼。

## 复现

将两个公开仓库并排克隆。在 D1 仓库根目录运行以下命令。已安装依赖的 Mac 可从最后两行开始。若 ATEC 在其他位置，设置环境变量 `ATEC_ROOT` 指向其仓库根目录。

```bash
git clone https://github.com/LYHrmer/atec-robotics-projects.git ../atec-robotics-projects
python3.12 -m venv .venv_mac
.venv_mac/bin/python -m pip install -r d1_mac/requirements.txt
./run_atec.command replay 42
./run_atec.command train 42
```

回放模式直接使用发布的 NumPy 权重。训练模式从头训练并把产物保存到新的 `mac_runs/atec-*` 目录。首次运行时下载并校验原厂模型和 Three.js，生成的离线 HTML 含本地原厂网格，请留在本地。仅用于仿真。

无需重新训练即可运行以下对照。各脚本将结果写入本地评测目录。若需要原始速度片段逐行核验，在 ATEC 仓库完整检出后给 `atec_commands` 加 `--check-source`。

```bash
py=.venv_mac/bin/python
"$py" -m d1_mac.fetch_assets
"$py" -m d1_mac.basic_eval d1_mac/results/basic --dest mac_runs/check/basic
for seed in 41 42 43; do
    "$py" -m d1_mac.atec_bridge mac_runs/check --seed "$seed"
done
"$py" -m d1_mac.atec_commands mac_runs/check
"$py" -m d1_mac.atec_holdout mac_runs/check
"$py" -m d1_mac.atec_terrain mac_runs/check
"$py" -m unittest d1_mac.test_atec d1_mac.test_basic
```

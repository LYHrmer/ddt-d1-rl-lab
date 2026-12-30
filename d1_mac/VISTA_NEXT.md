# D1 Vista 交接

基线为 Cedar 主线 822dc7f，保留原入口及所有历史权重。实验在 Apple Silicon 上运行。先核对 [封存协议](VISTA_PROTOCOL.md)、[原始文件](results/vista/) 和 [实验报告](VISTA.md)。控制器状态只来自原厂 D1 模型的模拟深度、IMU、编码器和其自身指令历史。所有新工作均是仿真实验，没有上真机。

## 先判断模型在做什么

- 第一阶段的固定规则网格、低层参考倍率搜索和起跳前 85 mm 的决策窗口，单独看都不足以说明学到了连续控制。低层搜索在最后 48 条训练路线中，原反馈通过 41，三个新配置通过 40、40、39。保留原反馈。第一阶段只改空间和起跳的策略在开发集为 49/64。原回报允许通过提前停下来回避后续失败，最好的初版也仅 32/64。
- 第二阶段直接删除整组开关。循环网络逐拍决定起跳距离、预压、动作速度、前后腿摆动与屈伸、前后轮速、差速、侧倾修正、渐减速和刹车斜率。允许所有已核验并满足硬保护的起跳时机。空间停车头仍是第一阶段训练的独立网络。保留参考姿态序列、阶段顺序、最迟触发与机械保护。
- 24 轮 PPO 共 768 次仿真、233914 个控制步。预先选择按开发集评分最高的已训练检查点。第 8 轮 53/64，初值 49/64，固定规则 51/64，均严格刹停 32/32。见 [PPO 轨迹](results/vista/ppo.json)、[开发结果](results/vista/ppo_dev.json)。决策头的数据来自 544 条训练路线，693 对提前起跳和 544 对制动干预。
- 旧 224 条回归从 164 到 168，17 胜 13 负。原 13 条预测误停变为 10 条通过、2 条落区保护、1 条未起跳前足撞障。原 16 条未起跳前足撞障变为 5 条通过、10 条同类碰撞和 1 条翻倒。新旧合计未起跳前足撞障仍是 16 条。共同通过 151 条，平均多 5.44 J。不能把修好的旧病例当净收益。
- 原始传感器隔离重放 7/7，旧 Cedar 回归中的短制动录像覆盖不足仍保留。不要同时设置新控制器的 collect 和 record，前者驱动逐拍动作，后者才是训练旁路记录接口。

## 封存后的结论

- 独立常规 95/96，压力 67/128，合计 162/224。新调优固定规则和 Pivot 各 168，直接预测 174，PPO 初值 163。关闭节奏控制为 168，绑定前后轴为 168。未达到替换条件。18 次未起跳前足碰撞和 22 次后足碰撞是主要损失。更早的 1532 条越障回归从 1210 退到 1194，192 次连续制动从 176 退到 172。
- 3,200 个超出旧 85 mm 边界的决策机会没有一次被选中。动作进度的相对倍率中位数只有 1.023，连续减速动作从未触发，停止主要靠空间停车头与既有保护。不要用动作计数论证泛化。
- 在查看常规集之后追加 96 条全新双障诊断，实时反馈 79，按阶段均值 72，全程均值 71，调优固定规则 67。实时与阶段均值为 9 胜 2 负，双侧 p=0.0654。没有把这批路线当作第二次主试验。
- 下一轮首先解决训练分布。原 693 对提前干预都发生在离边界 85 mm 内，PPO 虽能提早起跳，但初值和短时逐拍探索很少走出已有解。应在核验后的完整区间，先采集较早点火、延迟、预减速与保持速度的同起点长程分支，覆盖刹停仍可达与已不可达两侧。在运动相同但障碍反向、传感器漏帧的配对环境上测动作分辨能力。必须保留最迟保护、原始物理指标、去节奏与阶段均值对照。
- 旧基线只有在原控制路径中才能称为稳定。本轮程序能编译进浏览器，不等于通过真实硬件验证。网页对比只用本轮高速试验道，默认导航与旧挑战保持原策略。

## 复现

在项目根目录、已恢复原厂资产的 Mac 虚拟环境里运行。原始环境用单线程数学库，训练与评估 7 或 8 个进程。训练依赖 NumPy、PyTorch 与 MuJoCo，网页验证需要 Node 和 Playwright、Chrome，MP4 需要 Swift 和 AVFoundation。封存目录中只做校验与读数，不重新训练。

```sh
source .venv_mac/bin/activate
export PYTHONPATH="$PWD" ATEC_ROOT="$PWD/../atec-robotics-projects"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m d1_mac.vista_eval lock
python -m unittest d1_mac.test_vista d1_mac.test_vista_sensor
```

在全新的实验副本中创建空的 d1_mac/results/vista 目录。保留其余代的已封存文件。严格按本轮顺序执行，第一阶段调参保留初版和修订版，同一开发选择可整批重放。本轮在完成第一批候选后用 --resume 追加修订版，下面完整命令会一次完成两批。

```sh
python -m d1_mac.vista_train collect
python -m d1_mac.vista_motor
python -m d1_mac.vista_fit
python -m d1_mac.vista_select
python -m d1_mac.vista_ppo train dev
python -m d1_mac.vista_eval lock archive pair_stop test stress brake old_pair_stop old_brake regression report
python -m d1_mac.vista_review
python -m d1_mac.vista_effect
python -m d1_mac.vista_feedback fit probe
```

对照回放、离线驾驶页和原始输出只放本地。指定一个空的输出目录，先构建普通站点再构建 Vista 入口。

```sh
OUT="$PWD/.mac-cache/vista-reproduction"
mkdir -p "$OUT"
python -m d1_mac.drive_build "$OUT/site"
python -m d1_mac.vista_build "$OUT/site" "$OUT/D1-Vista-Drive.html"
node d1_mac/test_vista_web.mjs "$OUT/site"
node d1_mac/test_vista_browser.cjs "$OUT/site" "$OUT"
python -m d1_mac.vista_replay "$OUT"
node d1_mac/vista_frames.cjs "$OUT/D1-Vista.html" "$OUT/frames"
swift d1_mac/span_encode.swift "$OUT/frames" "$OUT/D1-Vista" 20
```

网页发布仅使用 site 子目录。原厂 STL、嵌入网格的离线页面、双机播放器与 MP4 不上传。旧入口已保留。主测试结束前不能用这批测试结果调参。后续研究请把本轮全部场景视为已看过，另封存新种子。

## 页面和回放核验

gh-pages 9b24fb1 发布的 [Vista 试验道](https://lyhrmer.github.io/ddt-d1-rl-lab/vista-start.html?route=nav_hub&challenge=vista&stairPolicy=vista&build=9b24fb1) 已用独立 Chrome 会话重测。网页构建与本地字节相同，全部 22 个原厂挂点就绪。首次从进入页面至模型就绪实测 1127 秒，包含下载超时与自动重试，缓存后 6.588 秒。不要宣称所有网络都能稳定快速加载。完整三跳 7.94 秒共 397 拍，前后膝增量不同 378 拍，主动改变节奏 86 拍，本例提前起跳次数为零。手动制动、首障与越障后自主制动通过，六秒保持另以独立 WASM 录制验证。见 [公网日志](results/vista/public.log)、[回看截图](results/vista/demo.png)。

本地双机回放共 65 对，包括本轮 32 对压力样例、29 对历史事故、2 对平均动作补充实验、2 对双障制动。视频选取其中 15 对，1440×960，20 fps，解码检查 2158 帧，107.9 s。表格与两侧模型共享物理时钟，提前终止的一侧停留在末帧。详见 [素材摘要](results/vista/media.json)。选段用于诊断，不能从选段比例估计总体通过率。

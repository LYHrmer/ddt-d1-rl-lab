# Nova 交接与本机复现

起点为 Apex 的 7853fa3。研究依据见 [论文到实验](NOVA_NOTES.md)，判定和对照见 [封存协议](NOVA_PROTOCOL.md)。默认控制器未换。所有测量为原厂 D1 的 MuJoCo 仿真。D435 是安装在机身上的相机外壳及光学测量模型。需要本机许可资产，保留 [Kite 环境说明](KITE_NEXT.md)。原始 STL 不上传 Pages。

## 已完成的开发判断

384 条训练示范中 Kite 通过 257 条。采集到 116,669 个传感器包。按训练轨迹的示范退出和相对测距学习释放，旧起跳距离作预训练标签，拟合平均绝对误差 3.94 mm。接着进行 56 轮强化学习，配对共 1,568 次运行。每个检查点使用相同的 64 条越障与 32 条制动开发路线。

|轮数|通过|停稳|危险终止|综合分|相对预训练的共同通过耗能差|
|---:|---:|---:|---:|---:|---:|
|0|49|31|10|72.50|0|
|10|47|29|15|64.75|+47.49 J|
|20|53|30|10|75.50|+32.15 J|
|32|49|30|13|69.25|+33.37 J|
|44|51|29|13|70.25|+43.87 J|
|56|50|30|12|71.00|+39.22 J|

选择第 20 轮。与预训练共同通过 48 条，开发时已出现能耗及严格停稳退化。全部保留在[开发逐场记录](results/nova/dev.json)。首个传感回放预检用第 21 轮，指令与扭矩吻合，但测试仍监听旧 record 回调，两个越障用例因记录为空失败。改用新 tap 接口并核对拍数、44 维输入和六路输出。另一个开发快照通过 7 项，封存模型另验。

## 复现

工作目录为仓库根目录。保留随版本发布的结果，在隔离副本使用空的 d1_mac/results/nova 目录重新训练。W 和 OUT 分别为缓存和交付目录。使用已有结论继续优化时，必须换新随机流并重新封存。

```bash
export PATH="$PWD/.venv_mac/bin:$PATH" PYTHONPATH="$PWD"
export ATEC_ROOT="$PWD/../atec-robotics-projects"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export W="$PWD/.mac-cache/nova" OUT="$PWD/.mac-cache/nova/output"
mkdir -p "$W/web/offline" "$OUT" d1_mac/results/nova
python -m d1_mac.nova_collect
python -m d1_mac.nova_fit
python -m d1_mac.nova_train train dev
python -m d1_mac.nova_dynamics sample fit
python -m d1_mac.nova_means
python -m d1_mac.nova_eval lock
python -m d1_mac.nova_eval pair_stop test stress brake archive old_pair_stop old_brake regression report
python -m d1_mac.nova_review
python -m d1_mac.nova_authority
python -m unittest d1_mac.test_nova d1_mac.test_nova_sensor
python -m d1_mac.nova_replay "$OUT"
python -m d1_mac.drive_build "$W/web/site"
python -m d1_mac.nova_build "$W/web/site" "$OUT/D1-Nova-Drive.html"
node d1_mac/test_nova_browser.cjs "$W/web/site" "$W/web/offline" "$OUT/D1-Nova-Drive.html"
node d1_mac/nova_frames.cjs "$OUT/D1-Nova.html" "$W/frames"
swift d1_mac/span_encode.swift "$W/frames" "$OUT/D1-Nova" 20
```

平台验证用 pulse_eval.historic 及 orbit_regression 的原厂 native、circuit、ramps、nav-native、recheck、nav-wasm 与 web，再调用 orbit_report 的 arc 口径。历史回归只检验原车道。离线驾驶与回放含本机可用的模型，公开页通过原有清单加载和校验。

## 封存后的关键发现

新独立 224 条，Nova 170，调优规则 169，Apex 164，直接预测 180，清空跨障记忆 171。首障停稳 48/48，双障 44/48。高速漏触发相对 Apex 减 8，后足首撞增加 6。相同传感器序列下，去除训练读出时 99.12% 的有效控制拍出现超过力矩上限 5% 的通道差异。相反，单独清空跨障隐状态对下一次触发距离的直接影响中位仅 0.0112 mm。

下一轮优先把第一跳扰动与第二跳净空、可触发性配对，直接训练长程循环核心，检查固定提前量能否替代策略。不要把新架构本身当成模型贡献的证据。[短时动作效应配对](NOVA_NOTES.md)只证明了 40 ms 预测改善，100 ms 仍不足以直接优化长程规划。全部评测场景已公开，只供回归。

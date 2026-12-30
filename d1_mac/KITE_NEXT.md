# Kite 交接笔记

基线为 Vista 10e6c50。新增动作网络的实现见 [kite_policy.py](kite_policy.py)，数据和验收边界见 [KITE_PROTOCOL.md](KITE_PROTOCOL.md)。部署不调用 Flux.advance_phase、Pulse 姿态库、Prism 动作表或 Vista 的动作头。保留核验和最迟保护、横向稳定、巡航、紧急停机及制动风险先验。只在越障动作中启用 GRU，每次重新起跳时清空隐状态，跨障主要保留光学历史。说成全程端到端策略会夸大进展。

本机训练示范取 train 384 与 stop_train 160，收集到 933 段，包含失败前缀。控制器 22 维输入，64 维 GRU，六路轮腿目标和一个退出分数。第一阶段 40 轮、1280 条整程分支，重算权重误差小于 6e-17。最后 18 轮 504 条越障中 162 撞，其中 123 次首次碰撞在后足。强化学习前开发集通过 42/64，严格制动 32/32。第二阶段对训练观测的隐层做白化，优化最小净空和落地。所有历史题、开发题都禁止并入独立成绩。

复现从项目根目录运行，使用 .venv_mac 及本机原厂资源，工作缓存 W 默认为 .mac-cache/kite。研究结果封存后请用独立副本和新种子复现实验，不覆盖既有成绩。正式测试和均值替换使用同一控制器、安全约束与底层伺服。

第二阶段 36 轮、864 条分支，按开发分选第一阶段 32 轮加第二阶段 12 轮。封存后共享轴消融报错，旧封存保留为 lock_initial，唯一修正见 tied_fix，只改 tied 的后轴切片。独立常规 93/96、压力 67/128，合计 160/224，匹配隐状态均值 133/224，直接预测 176/224。首障 48/48，第二障 41/48。压力集低速段 20/64，直接预测 33/64，这是优先检查的风险。不得拿已见测试重选参数。已发布网页分支 80863b9。不建议替换稳定版。

## 复核顺序

依赖项目的 .venv_mac，原厂资源设置 ATEC_ROOT。已生成的报告、样本、权重和失败明细见 [results/kite](results/kite)。测试前已锁定的模型不可拿来针对本轮独立题调参。若只做复核，在根目录运行下列命令。

```sh
export PYTHONPATH="$PWD"
export ATEC_ROOT="$PWD/../atec-robotics-projects"
export PATH="$PWD/.venv_mac/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m d1_mac.kite_eval lock
python -m unittest d1_mac.test_kite d1_mac.test_kite_sensor
```

从头复现需用独立工作副本、空白的 results/kite 输出目录、已封存的 Vista 等历史产物。下面按本轮数据流列出，重复跑同一测试种子只能算复现。新一轮需给训练、开发和测试分别换种子，不能覆盖本轮结果。

```sh
export W="$PWD/.mac-cache/kite"
mkdir -p "$W" d1_mac/results/kite
python -m d1_mac.kite_collect
python -m d1_mac.kite_bc distilled 4400 train stop_train
python -m d1_mac.kite_train train dev
python -m d1_mac.kite_audit
python -m d1_mac.kite_refine basis train dev
python -m d1_mac.kite_means
python -m d1_mac.kite_eval lock pair_stop test stress brake archive old_pair_stop old_brake regression report
python -m d1_mac.kite_timing
python -m d1_mac.kite_review
mkdir -p "$W/site" "$W/output"
python -m d1_mac.kite_replay "$W/output"
python -m d1_mac.drive_build "$W/site"
python -m d1_mac.kite_build "$W/site" "$W/output/D1-Kite-Drive.html"
node d1_mac/kite_frames.cjs "$W/output/D1-Kite.html" "$W/frames"
swift d1_mac/span_encode.swift "$W/frames" "$W/output/D1-Kite" 20
```

稳定版复用 orbit_regression 与 orbit_report 的 Arc 全套路径，并用 pulse_eval.historic 逐题检查 Tack 72 条。与 Kite 独立封存分开。传感器回放单独检查 Python 和浏览器，旧 Cedar 的近距离停车依然只有 15 帧，需保留该测试失败。

## 下一轮要避免的误判

* 均值正式对照中，按 24 个隐状态簇替换最有辨识力。不要仅凭全局均值与逐拍均值均为 0 就认定强化学习有效。只学示范的版本已经通过 157 条。
* no_timing 也关闭了 Vault 的提前修正。追加 kite_timing 只清零新增 10 个提前量系数，成败不变，详见 timing.json。不得把 3 条净收益归给新起跳网络。
* 保留原厂 D1 资源摘要和本机回放。公开站点没有上传 11 个原厂网格和原厂 XML。上游冷启动偶有长时间重试，可以直接打开本地 D1-Kite-Drive.html，或从网页选择该离线文件，仅在浏览器内提取并校验所需资源。

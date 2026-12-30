# Apex 交接与复现

基线提交为 df6d39f。冻结上一轮的传感器估计、相机安全门、制动与 GRU。本轮只训练传感状态下的动作价值网络，比较同一状态下的干预和保持。前后轴输出仍由闭环策略每 20 ms 生成。新网络一次越障只选一次截距与耦合系数，不能宣称实现每拍重选起跳方案。

训练集有 384 组、2,688 次运行，361 组到达共同决策点，23 组提前终止。单纯提前蹬伸的第 5 个分支 240/384，保持 293，后腿独立调整 306，轮速与后腿协同的第 7 个分支 311。第 7 个分支的共同过障前后足净空均值分别增加 3.9 和 19.8 mm，共同成功整程多耗 19.2 J。单一动作在开发集没有保持优势。

开发候选 mixed 在 64 条常规开发路线通过 51，24 条低速开发路线通过 20，严格停稳 29/32。固定干预开发胜者 fixed0 为零修正，依次为 48、18、28。它与 Kite 功能重复，仍按预注册保留在 13 项校正比较中。调优固定规则是另一条独立基线。详见 [开发选择](results/apex/selection.json)、[封存协议](APEX_PROTOCOL.md) 和 [锁文件](results/apex/lock.json)。

## 复现顺序

在本机仓库根目录，原厂资产和 Python 依赖沿用 [Kite 指引](KITE_NEXT.md)。已有结果的工作树只读复核。重跑训练时创建隔离副本，给 results/apex 使用空目录，保留上一轮已封存目录。看过的测试集只能用于回归，进一步优化应更换全部新种子并重新封存。

```bash
export PYTHONPATH="$PWD" ATEC_ROOT="$PWD/../atec-robotics-projects"
export PATH="$PWD/.venv_mac/bin:$PATH"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m d1_mac.apex_scan
python -m d1_mac.apex_probe
python -m d1_mac.apex_collect
python -m d1_mac.apex_energy
python -m d1_mac.apex_train
python -m d1_mac.apex_dev
python -m d1_mac.apex_means
python -m d1_mac.apex_eval lock
python -m d1_mac.apex_eval pair_stop test stress brake archive old_pair_stop old_brake regression report
python -m d1_mac.apex_review
mkdir -p "$OUT"
python -m d1_mac.apex_replay "$OUT"
python -m d1_mac.drive_build "$W/web/site"
python -m d1_mac.apex_build "$W/web/site" "$OUT/D1-Apex-Drive.html"
node d1_mac/apex_frames.cjs "$OUT/D1-Apex.html" "$W/frames"
swift d1_mac/span_encode.swift "$W/frames" "$OUT/D1-Apex" 20
```

W、OUT 为本机空缓存及输出目录。历史和平台回归使用 pulse_eval.historic 与 orbit_regression、orbit_report 的原口径。完成历史、平台与同步回放后运行以下复核。

```bash
python -m d1_mac.apex_eval lock
python -m unittest d1_mac.test_apex d1_mac.test_apex_sensor
node d1_mac/test_apex_mesh.cjs
node d1_mac/test_reef_resume.cjs
mkdir -p "$W/browser"
node d1_mac/test_apex_browser.cjs "$W/web/site" "$W/browser" "$OUT/D1-Apex-Drive.html"
```

新版本使用原厂 D1 STL，D435 为示意外壳。网页加载清单按原厂摘要校验，未在 Pages 分支新增原厂 STL。视频、离线驾驶和完整多场回放在本机输出目录，仓库保存生成器、封存结果和文件摘要。

## 实验后检查

封存的 224 条路线在 Apex 上 163、Kite 153、直接预测 172、调优规则 160、Vista 167。低速后足与前足、实际离地和能耗参见 [主报告](APEX.md)。重要限制是价值层从动作开始后中位数五拍才可作出一次决策。以三档速度表蒸馏替换仍为 161 条通过。复盘见 [模型控制权审计](APEX_AUDIT.md)。

第二批完全不同的种子用于检验退出机制，见 [补充协议](APEX_EXIT_PROTOCOL.md)。与主试验成绩不可合并。仅在独立副本的未封存目录重跑训练，已有主试验保持锁定。

```bash
python -m d1_mac.apex_misses
python -m d1_mac.apex_authority
python -m d1_mac.apex_exit_fit train dev
python -m d1_mac.apex_exit_means
python -m d1_mac.apex_exit_eval lock stress test brake pair_stop report
python -m d1_mac.apex_exit_replay "$OUT"
node d1_mac/test_apex_exit_replay.cjs "$OUT/D1-Apex-Exit.html"
python -m unittest d1_mac.test_apex_exit
```

第二批独立测试状态退出 173/224，固定 55 拍上限 178、平均干预 175、原 Apex 164、直接预测 179。两批分列，均已揭盲，不能再用于选模。补充状态退出没有发布为在线策略。下一轮优先处理运动中下一障准入权与恢复交接，固定时限和速度表均应保留作强对照。

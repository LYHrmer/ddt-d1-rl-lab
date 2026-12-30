# Echo 交接与复现

基线 0c28368，稳定车道、Nova 权重和此前评估封存保持原样。[研究问题与失败的价值网络](ECHO_NOTES.md) · [封存协议](ECHO_PROTOCOL.md) · [结果及限制](ECHO.md)。本轮独立随机流在出报告后只能用于回归。继续训练须重新分流。模型资源与依赖沿用 [Kite 本机配置](KITE_NEXT.md)。

## 开发记录

[完整开发试验](results/echo/dev.json)保留每个起点。下表前两列各 64 条，制动 32 条。危险按整条路线去重。平均能耗差只在各自与 Nova 共同成功的越障路线上计算。末层加倍的候选在 tanh 之前放大末层预激活。

|候选|常规|双障压力|制动|危险|得分|能量差 J|
|---|---:|---:|---:|---:|---:|---:|
|Nova|49|46|30|31|101.75|0|
|5|49|47|30|29|104.25|−0.07|
|12|49|44|30|31|99.75|+0.12|
|22 入选|50|46|30|27|105.75|−2.53|
|34|48|48|30|30|103.50|+0.25|
|22 加倍|50|46|29|30|102.50|−3.98|
|34 加倍|49|48|30|30|104.50|−0.86|

[另一项进近实验](echo_approach.py)用传感估计的未来速度误差学习巡航修正。训练 88,905 个窗口，留出 11,022 个窗口，160 ms 均方根误差从持续当前误差的 0.0806 降至 0.0270 m/s。[闭环结果](results/echo/approach_dev.json)却从 50/46/30 退到 48/46/30，危险由 27 增至 29，共同成功能量高 0.92 J。没有进入正式控制器。留出窗口相互重叠，不能当作上万条独立路线。

## 从空目录重建

在独立工作副本操作，保留原始封存和所有早期结果。使用有授权的本机原厂 D1 资源、MuJoCo、PyTorch、Node 和 Chrome。先把副本中已有的 Echo 结果放在另一个目录，下面命令只在本轮结果目录不存在时执行。物理录制的逐拍缓存只在本机保留，Git 中提供重新采集的脚本、成对结果、权重和测试复核数据。锁文件覆盖发布版本，在其他环境重跑应独立留存新锁，不应用新摘要替换已发布证据。

```sh
export PATH="$PWD/.venv_mac/bin:$PATH" PYTHONPATH="$PWD"
export ATEC_ROOT="$PWD/../atec-robotics-projects"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export W="$PWD/.mac-cache/echo-repeat" OUT="$PWD/.mac-cache/echo-repeat/output"
mkdir -p "$W/web/offline" "$OUT"
mkdir d1_mac/results/echo || exit 1
python -m d1_mac.nova_eval lock
python -m d1_mac.echo_collect identify validate train
python -m d1_mac.echo_world fit check
python -m d1_mac.echo_train pilot
python -m d1_mac.echo_collect roll
python -m d1_mac.echo_train full local unmodeled
python -m d1_mac.echo_value
python -m d1_mac.echo_dev
python -m d1_mac.echo_means
python -m d1_mac.echo_approach fit dev
python -m d1_mac.echo_path
python -m d1_mac.echo_eval lock
python -m d1_mac.echo_eval pair_stop test stress brake archive old_pair_stop old_brake regression report
python -m d1_mac.echo_review
python -m d1_mac.echo_risk
python -m d1_mac.echo_misses
python -m d1_mac.echo_authority
python -m unittest d1_mac.test_echo d1_mac.test_echo_sensor
python -m d1_mac.echo_replay "$OUT"
python -m d1_mac.drive_build "$W/web/site"
python -m d1_mac.echo_build "$W/web/site" "$OUT/D1-Echo-Drive.html"
node d1_mac/test_echo_start.cjs "$W/web/site"
node d1_mac/test_echo_browser.cjs "$W/web/site" "$W/web/offline" "$OUT/D1-Echo-Drive.html"
node d1_mac/echo_frames.cjs "$OUT/D1-Echo.html" "$W/frames"
swift d1_mac/span_encode.swift "$W/frames" "$OUT/D1-Echo" 20
```

原厂网格按 [fetch_meshes.py](fetch_meshes.py) 校验。同步回放逐场重新运行两个控制器，校验原始结果与每个共同时刻的横障位置。视频按原机身和关节姿态渲染，普通路段二倍速、关键片段半速。网页首载、热载、传感回放和旧套件记录分别放在 [browser.json](results/echo/browser.json) 与 [verification.json](results/echo/verification.json)。稳定车道历史用 pulse_eval.historic，平台使用 orbit_regression 的 native、circuit、ramps、nav-native、recheck、nav-wasm、web 和 orbit_report 的 arc 口径。

## 下轮先看这些失败

* 只删除新增记忆，对下一障起跳距离的影响中位 0.085 mm。在实际 26,637 个运动拍中，新电机输出使任一通道力矩改变达到限值 5% 的仅 56 拍。去掉可微训练项，独立集反而多过 1 条。要检查预期指令、限幅、延迟、实际伺服与物理效果之间的差距。
* [逐拍记录](results/echo/misses.json)中 3 个速度否决全是慢于指令。应研究落地后何时恢复驱动力及可达速度区间。分开验证未核验、落地否决和安全制动来不及。禁止放松保护判据。
* 低速后足高风险与前足风险一起评估。stress43、125 已见风险转移。新场景重采第一跳有不同后果的成对样本，训练任务价值前先验收它在未见动作上的方向判别和相对零效应误差。继续保留直接预测、固定修正、同状态均值、清空记忆和截断训练。

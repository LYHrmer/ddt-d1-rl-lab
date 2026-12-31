# Forge 复现与交接

实验分支起点为 47972b7。保留所有旧权重、原厂几何、稳定默认入口和原有打分器。[协议](FORGE_PROTOCOL.md)定义入选条件、数据流和消融。硬件资源见 [Kite 配置](KITE_NEXT.md)。所有训练、演示和回归只在原厂 D1 仿真中执行。

## 开发记录

* 旧 Echo 在同包重算中只有 56/26,637 拍达到至少一台电机力矩变化超过或等于该路限值 5% 的门槛。初训直接改变限幅前的轮腿指令。14 个径向基函数从 14,740 拍真实执行时的 GRU 隐状态学习，没有预设顺序或持续时间。三组各 864 次闭环。macOS 矩阵乘曾出现运行时警告，独立重算 108 轮的最大参数误差为 4.44×10⁻¹⁶。基函数另用爱因斯坦求和复算，保存结果字节一致。
* [开发集](results/forge/development.json)中初始对照 84/128，严格制动 32/32。初训 301841 得到 92/128 和 31/32。首撞后足由 21 增至 22，后小腿从 6 降至 4，前足从 7 降至 4。不能据此宣称解决后足碰撞。
* [辨识](results/forge/identification.json)只使用传感估计与自身命令，预测速度差、俯仰正弦、俯仰角速度和制动里程。留出 16,976 个巡航窗，160 ms 后三项均方根误差 0.0375 m/s、0.00708、0.0939 rad/s。沿用当前测量的误差为 0.0734、0.01497、0.2308。停止里程留出 34 次，误差 0.0672 m，训练均值为 0.1902 m。监督用窗口内实际平均轮速修正，在线只假设延续上一拍建议值，离线误差无法代表闭环。制动估计只作特征。保护器仍独立运行。
* 用 38,983 个运动拍把初训指令蒸馏为 6×173 解码矩阵。输入含两组 64 维神经特征、22 个测量与指令、14 个软基函数、4 个路线隐藏量、4 维响应记忆与常量。部署时旧六路读出不参与决策。GRU 表征沿用 Nova，路线记忆 24 维。新增响应记忆为测量的指数平均。复训由整程结果更新速度调制、进近牵引及起跳。清空记忆对照只在释放处清理相应状态，保留光学跟踪、姿态稳定与保护历史。
* [轮速干预](results/forge/impulse.json)只用于提出训练假设。在相同的 60 个慢速单障训练起点，蒸馏对照通过 50 条，仅将进近轮速上调 0.95 rad/s 仍为 50 条，运动段双轮指令加 4.2 rad/s 通过 54 条。后者成功路线构成不同，不能用两组各自成功时的平均能量推断节能。最后一组在共同成功时才比较耗能，学习前后轴各自的轮速反馈。任何一组干预均未固定写入正式动作。

[复训结果](results/forge/selection.json)在开发集选用第 24 轮参数均值。各自末轮得到 84、91、89 条越障通过，严格制动 30、30、31 条。均值通过 91 条，制动 30 条。[轮速训练](results/forge/traction.json)三个种子在开发集越障通过 91、93、94 条，严格制动均为 30 条。选中 816817，相对关闭轮速分配的共同成功路线平均减少 19.41 J。独立测试完整方案为 168/224，初训和复训分别为 177 和 170。保留完整方案作为实验版本，保留旧默认驾驶。不得沿用已揭晓的独立集挑选新权重。

## 复查与复现

在仓库根目录使用本机 .venv_mac 与原有 ATEC_ROOT，限制 BLAS 与 OpenMP 各一线程。已封存目录只做读校验。若要从头复现，用单独工作副本，保留历代结果和模型并创建空的 d1_mac/results/forge。独立测试在本轮揭盲后只能用于回归，新算法需另设分流。

```sh
python -m d1_mac.forge_basis
python -m d1_mac.forge_train 0 1 2
python -m d1_mac.forge_audit
python -m d1_mac.forge_dev
python -m d1_mac.forge_predict
python -m d1_mac.forge_refine
python -m d1_mac.forge_impulse
python -m d1_mac.forge_power
python -m d1_mac.forge_means
python -m d1_mac.forge_eval lock
python -m d1_mac.forge_eval pair_stop test stress brake archive old_pair_stop old_brake regression report
python -m d1_mac.forge_review
python -m d1_mac.forge_risk
python -m d1_mac.forge_misses
python -m d1_mac.forge_authority
python -m d1_mac.forge_link
python -m d1_mac.forge_stability
python -m unittest d1_mac.test_forge d1_mac.test_forge_sensor
python -m d1_mac.forge_replay "$OUT"
python -m d1_mac.drive_build "$SITE"
python -m d1_mac.forge_build "$SITE" "$OUT/D1-Forge-Drive.html"
node d1_mac/test_forge_start.cjs "$SITE"
node d1_mac/test_forge_browser.cjs "$SITE" "$OUT/screens" "$OUT/D1-Forge-Drive.html"
node d1_mac/forge_frames.cjs "$OUT/D1-Forge.html" "$OUT/frames"
swift d1_mac/span_encode.swift "$OUT/frames" "$OUT/D1-Forge" 20
```

公网复测使用独立测试目录，设置 D1_FORGE_PROFILE 指向全新浏览器配置，D1_FORGE_HTTP1=1 时关闭 HTTP/2。先在空缓存下运行，再去掉协议限制保留浏览器自身校验过的缓存复测。两次均加载 22 个原厂挂载点，完成三障、手动制动和两条主动制动断言。首次默认协议冷启动曾遭遇系统网络挂起及超时，整包入口另有超时和中断。详见 [浏览器记录](results/forge/browser.json)。

```sh
mkdir -p "$OUT/public" "$OUT/warm"
export D1_FORGE_PROFILE="$OUT/chrome-forge-check"
D1_FORGE_HTTP1=1 node d1_mac/test_forge_browser.cjs "$SITE" "$OUT/public" public a0800b0
node d1_mac/test_forge_browser.cjs "$SITE" "$OUT/warm" public a0800b0
```

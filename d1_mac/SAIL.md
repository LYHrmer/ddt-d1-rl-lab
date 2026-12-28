# Sail · D1 侧向净空与回切

**历史连续越障 72/72，旧独立回归 64/64。新独立路线 226/296，调优固定规则 213/296。** Sail 的合并优势为 4.39 个百分点，95% 配对区间 [+1.69, +7.09]，按镜像族双侧精确检验 p = 0.00443。外推子集的区间跨零，保留 70 次碰撞，仅作为可选仿真实验。

[在线驾驶，点「试跑」](https://lyhrmer.github.io/ddt-d1-rl-lab/start.html?route=nav_hub&challenge=sail&stairPolicy=sail&build=b55823c) · [权重](results/sail/policy.json) · [冻结清单](results/sail/lock.json) · [独立常规](results/sail/blind.json) · [外推](results/sail/shift.json) · [汇总](results/sail/combined.json) · [检验](results/sail/audit.json) · [全部评估失败](results/sail/failures.json)

## 独立结果

两侧都存在错位侧墙。每个镜像族两条完整三段路线，右列为 Sail 相对各行的配对通过率差，单位为百分点。全部失败均是碰撞。

| 控制器 | 常规 / 200 | 外推 / 96 | 合计 / 296 | 碰撞 | Sail 单赢 / 单输 | 差值及 95% 区间 |
|---|---:|---:|---:|---:|---:|---|
| Sail | 156 | 70 | 226 | 70 | — | — |
| rule 调优固定规则 | 147 | 66 | 213 | 83 | 16 / 3 | +4.39 [1.69, 7.09] |
| matched 规则加学习回正和回程 | 147 | 66 | 213 | 83 | 16 / 3 | +4.39 [1.69, 7.09] |
| prior 原选路加新执行器 | 107 | 43 | 150 | 146 | 77 / 1 | +25.68 [19.26, 32.43] |
| short 短视重训 | 138 | 64 | 202 | 94 | 26 / 2 | +8.11 [4.39, 12.50] |
| Arc 原版 | 111 | 46 | 157 | 139 | 83 / 14 | +23.31 [15.20, 31.08] |

常规组优势 +4.50 个百分点 [1.50, 7.50]，外推 +4.17 [−1.04, 10.42]。148 个成对族中，Sail 有 108 族两条都完成，rule 为 94 族。Sail 每条路线均独立积分，六臂 1776 组中 932 次实际积分，其余逐项核对决策后复用。Sail 实际执行滚行 27、踏越 247、跳跃 210、绕行 293 次。210 次跳跃都记录到主动腾空。整体结果仅支持这类错位侧墙试验的改进，不能外推到任意真实场景。

**事后隔离选侧作用。** [附加对照](results/sail/side_control.json)保留相同的学习动作、纠偏和回程，仅将双侧选路替换为已冻结的折线规则，完成 211/296。Sail 单赢 16、单输 1，差值 +5.07 个百分点 [2.70, 7.77]。逐次决策都能在原六臂找到完全一致的记录，未额外计作新样本。该项为事后诊断。

共同成功的 210 条中，Sail 与 rule 平均用时 34.860 对 35.596 s，差值区间 [−1.111, −0.416] s。平均电耗 2773.0 对 2806.8 J，差值区间 [−61.0, −11.9] J。对 matched 的用时差区间 [−0.545, 0.024] s，电耗差区间 [−32.1, 10.0] J。不能断言学习选侧本身带来稳定节能收益。

## 碰撞诊断与同步回放

对 70 次碰撞逐一重新积分并核对完整结果。首次接触记录中，68 次涉及侧墙，2 次涉及横障。首个记录部件为 D435 的有 45 次，接触列表次序不能用来推断同一物理步中的唯一原因。在完全相同的决策观测下强制换边，只有 shift1L、shift3R、shift8R 三次恢复成功。[反事实轨迹](results/sail/diagnosis.json)仅用于事后分析。其余 67 条说明当前固定绕行幅度、回程速度和后续动作组合的局限，不能据此认定地形物理上不可通过。

规则单赢的三条为 blind39R、shift3R、shift8R。blind39R 两者同样左绕、踏越，第三障 Sail 踏越时左前小腿碰撞，规则改用跳跃通过。blind5L 在第二道出现相反选择，Sail 左绕通过、规则右绕碰撞。blind1L 两边都撞墙。同步回放收录三条历史修复及以上三条常规案例，分别取按生成顺序首个单赢、单输、共同失败。历史左侧为 Arc，新路线左侧为调优规则，右侧全为 Sail。完整 HTML 可选路线和观察角度，MP4 为 39.73 秒同步片段。回放按 20 ms 步对齐，重新积分全轨迹并与冻结记录比较，读取电表造成的求和顺序差容许 1e−7 J。

```sh
python -m d1_mac.sail_diagnose
python -m d1_mac.sail_side_control
python -m d1_mac.orbit_replay .mac-cache/sail/replay --sail test0 test8 test31 blind5L blind39R blind1L
node d1_mac/orbit_replay_frames.cjs .mac-cache/sail/replay/D1-Sail.html .mac-cache/sail/frames --sail
swiftc d1_mac/arc_encode.swift -o .mac-cache/sail/encode
.mac-cache/sail/encode .mac-cache/sail/frames .mac-cache/sail/D1-Sail 15 480 5
```

## 冻结前记录

Arc 原历史 69/72，原独立 64 条自此只用于回归。复跑 test0、test8、test31 及旧四次中止，原厂外观装入训练模型后 Arc 终点全部与归档相同。第一版全程慢回切、IMU 航向保持、按中心高点后缘延长绕行，历史 72/72，旧独立 63/64。hold3R 入场变化后将 98 mm 障碍选为踏越，13.803 m 碰撞。仅在高挡块或双侧受限时保持航向的试验又损失 test2。最终保留航向保持，单侧受限且无中心挡块时交还原回程调速器。所有失败计入。

训练 84 对，每条强制左右两支连续跑到终止。开发 16 对，双支检验 25/32 至少有一支完成，冻结候选选中 24 条，网格调优规则 20 条，短视 20 条。双方共用同一深度轮廓和绕行控制器。以训练集完成数选择规则，固定 2754 组折线净空参数。学习器只拟合训练集，未用旧回归做梯度更新。主比较预先合并全新 100 对同分布和 48 对宽度外推。按镜像对重采样，比较完整路线通过率，记录共同成功时长和能量。难例、两支都失败、相机未见及保护退出均不得剔除。盲测后不再调参。

## 试验方法

- 本机 .venv_mac，原生 MuJoCo 3.12。每条试验道编译原厂 D1 动力学、11 个原厂 STL、22 处装配及 D435，见 [装配清单](results/sail/oem.json)。显示几何质量与接触掩码为零，沿用原厂碰撞体，不把高密度外观三角形当成接触面。原生训练和回放都经过这条编译路径。相机外壳与支架属于加装件。
- 与 Arc 共用以 50 Hz 控制、500 Hz 物理步运行的速度、抬腿与跳跃技能、相机和估力器。策略只使用相机量化深度、IMU、里程计、编码器和模拟电流估力。相机位姿用于模拟光线和消除机身倾转，策略不读取几何编号、横障布局、接触真值、终点或世界坐标。仿真真值供动力学、评估、回放和训练回报使用。IMU、外参与深度理想化，未覆盖真实的遮挡噪声、长期漂移和执行器误差。
- 相对光学横障测量中心挡块可见的最远高点，在两侧各取纵向五段的近远边界和总体最近纵横距离。高点阈值为 IMU 下方 24 cm。回切门限取原 0.86 m 加半障深和可见尾缘加 0.66 m 的较大者，绕行时保持进场直行航向。除无中心挡块的单侧墙复用 Arc 调速外，回程前进分量上限 0.13 m/s。估计尾缘仍可能被遮挡。
- 延续上一轮的分层运控，冻结 Orbit 四动作价值、Arc 单侧决策与进近回正。在两侧均有较宽高点时，左右共享一组七个 12 隐单元 tanh 网络，输入间隙、纵向位置、横障宽深、速度和相机横移等 12 个量。每条训练路线在同一个相机决策点分叉左右，随后继续执行到终止。失败回报 −1，成功回报为 1 加上用时、能耗、峰值倾角和末端偏移四个指数评分的均值，沿用 Arc 的 outcome。新训练限于左右长期动作价值，属于离线蒙特卡洛选项改进。没有重训底层步态或学习任意长度的全局规划。相机、回切与安全保护仍含显式规则。
- 训练、开发和独立种子及路线规模见 [生成器](sail_data.py)。每对共享三道横障、指令和质量、惯量、阻尼扰动，只交换侧墙所在方向。约三分之一把主要选择放在第二道。外推改变宽度与物理参数范围，同源生成器限制了结论范围。
- 主对照 rule 沿用调优直接动作、回正与速度阈值，并按相机净空加回程预计释放的侧距及横移补偿选侧。回程释放量随超过门限的纵向距离线性增加，训练搜索起始延迟、斜率、横移补偿及上限，选出 0.35、1.10、−1、1.20。matched 在固定动作和间隙规则上使用 Arc 学习回正与回速。prior 保留原 Arc 选侧，仅换为本轮执行器。short 用同一训练样本重训，只给到达回切点的二元回报。early 取消尾缘延长，free 取消绕行航向保持。arc 完整复跑上一轮控制器。仅共用执行器且所有回正、动作和回程决定逐项一致时复用轨迹，明细中的 reused 记录来源。
- 判定沿用原保护，落区检查和 9 cm 对准门限不变。碰撞、倾覆、保护中止、连续 125 个控制周期未推进超过 5.5 cm、越横界 2.3 m、超时 78 s 均失败。到达末障后 2.95 m 时要求绝对横向偏移严格小于 29 cm。按左右路线族自助抽样 5000 次，报告 95% 区间。独立主指标为相对 rule 的整程通过率差，另给出按族交换方法标签的双侧精确检验，其他比较只作诊断。
- 首次历史评估结束后，汇总脚本因缺少 numpy 与 Counter 导入报错，未写入结果。补齐两个导入并在任何独立试验开始前重新冻结、完整重跑。[初始清单](results/sail/lock_pre_summary_fix.json) 和 [实际评估清单](results/sail/lock.json) 仅评估脚本一项哈希不同。保留[开发失败](results/sail/prototypes.json)、所有训练分支及逐场景记录。

## 驾驶与复现

[直接试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/sail.html?route=nav_hub&challenge=sail&stairPolicy=sail&build=b55823c) · [分块入口](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=nav_hub&challenge=sail&stairPolicy=sail&build=b55823c)。四段试跑属于演示，不计入独立样本。只在选择 Sail 时使用新控制器，其他驾驶模式、Arc 和 Orbit 继续保留。页面只在校验全部原厂装配后显示 D1，轻量显示需手动选择。Web 相机外壳为示意件。XML 与网格从固定版本的厂商源或镜像取得，每次重读本地缓存都复核 SHA-256。若上游均不可达且尚未有缓存，首次打开仍会失败。未在 GitHub 再发布厂商网格、XML 或嵌入它们的离线页面和视频。

按仓库原有指引准备模型、D435、MuJoCo、Node 和 CPU PyTorch。在单独检出中运行，避免覆盖原始证据。重新训练前将原 results/sail 移出，保留其他轮次，建立空的 results/sail 目录。封存后的版本可以直接运行单元测试。历史开发阶段生成的 prototypes、旧版冻结清单和装配签名为归档文件，重新训练不会重建它们。

```sh
export PYTHONPATH="$PWD" PYTHON="$PWD/.venv_mac/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
source .venv_mac/bin/activate
python -m d1_mac.sail_data train dev
python -m d1_mac.sail_fit
python -m d1_mac.sail_eval lock history legacy dev blind shift
python -m d1_mac.sail_audit
python -m d1_mac.drive_build .mac-cache/sail/site
python -m d1_mac.sail_build .mac-cache/sail/site .mac-cache/sail/D1-Sail-Drive.html
node d1_mac/test_sail_ui.cjs .mac-cache/sail/site .mac-cache/sail
node d1_mac/test_sail_ui.cjs .mac-cache/sail/site .mac-cache/sail .mac-cache/sail/D1-Sail-Drive.html
python -m unittest d1_mac.test_sail d1_mac.test_arc d1_mac.test_orbit
```

## 历史消融

[历史 72 条明细](results/sail/history.json)中 Arc 的全部逐步决策和遥测记录与上轮相同。Sail、rule、matched、prior、short 均为 72/72。early 仅去掉尾缘延长后为 69/72，碰撞 test0、test31、test34。free 仅去掉绕行航向保持后为 70/72，碰撞 test2、test31。由此可将历史改善主要归于执行器，旧场景无法区分新选路价值。test8 在两项单独消融时仍能通过，不能单独归因于其中一项。

| Arc 碰撞路线 | Sail 三次选择 | 第二次回切距离 | 终点横移 | 用时 |
|---|---|---:|---:|---:|
| test0 | 左、左、左 | 1.453 m | +2.04 cm | 69.78 s |
| test8 | 左、左、跳 | 1.488 m | +3.80 cm | 49.26 s |
| test31 | 右、左、踏 | 1.502 m | −4.95 cm | 54.60 s |

test0 原右后小腿擦碰挡块。test8 和 test31 原第二次绕行后漏掉下一横障。按 69 条两者共同成功的历史路线，Sail 相比 Arc 平均 40.389 对 39.791 s，时间差 95% 区间 [0.209, 1.094] s。模拟电耗 2865.9 对 2829.6 J，差值区间 [6.1, 79.5] J。连续越障上增加了时间和能耗。

[Arc 当时的独立 64 条](results/sail/legacy.json)本轮按回归处理，所有参评方法均全过，Arc 原始记录也逐条复现。Sail 平均用时 32.448 s、耗电 2653.4 J，Arc 为 32.470 s、2657.8 J，配对区间均跨零。首版全慢速在 hold3R 的新增碰撞未在最终版重现。

## 加载可靠性

新增 [可恢复入口](https://lyhrmer.github.io/ddt-d1-rl-lab/start.html?route=nav_hub&challenge=sail&stairPolicy=sail&build=b55823c)，先用 32 个按内容校验的分块加载引擎与策略。页面支持从同轮 D1-Sail-Drive.html 中仅解析压缩资源映射，提取 12 个已钉住摘要的模型文件，不执行本地脚本，不上传所选文件。可直接双击离线文件绕过网络。原有整页包在本机公网首次下载超出 400 秒，弱网优先分块。

本机 Chrome 的故障注入覆盖主源 XML 不通、主机身 STL 损坏、镜像修复、禁用厂商网络后缓存复读、引擎单块连续损坏三次后只重取一块、通过本地模型补齐缓存。整页及离线版全程测试均在 61.00 秒完成右绕、踏越、跳跃、左绕，末端横移 4.31 cm，复位正常。浏览器仅按可用存储能力缓存，清理站点数据后需重新加载。相关复现命令如下。

```sh
python -m d1_mac.sail_start .mac-cache/sail/site
node d1_mac/test_sail_start.cjs .mac-cache/sail/site .mac-cache/sail/D1-Sail-Drive.html
```

## 平台回归

本轮重跑独立平台脚本，原生与 WASM 的 [汇总和逐场记录](results/sail/regression.json) 与上一轮 regression.json 逐字节相同。平台测试仍调用原有 Arc 通用驾驶模式及已冻结的低层技能。Sail 是试验道可选决策层，这些数字验证了发布后原能力保持，不能解释为在动态人群中验证了双侧选路头。regression.json 内的版本字段记录实际调用的旧控制器，Sail 试验道另用本轮冻结清单。

| 平台项目 | 原生 | WASM |
|---|---:|---:|
| 固定 40 条 | 39/40 | 40/40 |
| 六组台阶扫速 | 46/48 | 48/48 |
| 直线 5 m/s 指令巡航 | 5.0013 m/s | 5.0013 m/s |
| 人流到达，碰撞 | 100/100，0 | 100/100，0 |
| 11 cm 跳跃 | 182/183 | 24/24 |
| 24 条标称跳跃平均电耗 | 689.53 J | 689.53 J |

标称跳跃 24/24 稳定，平均稳定时间 0.174 s。相对原节能基线 767.22 J 降低 10.13%，平均峰值功率 3459.85 W，降低 29.75%。这些是保留的跳跃收益。原生扰动 leapEval17 失败，固定地形 quad_54123_cross 卡住。原生 8 cm 变速台阶 362/384，四级主动 305 条，8 次卡住、14 次翻倒。混合赛道 46/48。均未放宽标准。

```sh
work=.mac-cache/sail
python -m d1_mac.orbit_regression "$work" recheck --workers 3
for stage in native circuit ramps nav-native nav-wasm web; do
  python -m d1_mac.orbit_regression "$work" "$stage" --arc --workers 3 || exit 1
done
python -m d1_mac.orbit_report "$work" --arc --out d1_mac/results/sail/regression.json
```

## 发布验收

gh-pages 版本 b55823c。旧入口和第一版分块页面都曾在公网冷启动超时，最慢的一件为约 4.93 MB 的 base_link.STL。最终入口给引擎块加独立备用源，对 STL 改为单源流式接收，连续无进度才中断，避免同时下载两个完整副本。重试时仍逐文件校验。最终分块入口已用本机 Chrome 禁用 QUIC 和 HTTP/2，在 HTTP/1.1 下直接访问 GitHub Pages 和厂商上游，未拦截或替换下载。页面与本机构建字节一致，进入 nav_hub / sail，22 处原厂装配完成，首动作右绕，重置后动作记录清空。普通浏览器传输条件、各地区网络和其他浏览器未穷举，不能保证所有公网冷启动成功。完整四段路线通过与复位另由本机在线包故障测试和离线包验证。

31 项单元测试通过。训练、主对照和独立评分代码按清单冻结。事后诊断、渲染、网页传输与报告脚本另行版本管理，未据已启封数据修改策略。

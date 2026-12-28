# Sense 网页实验 · 从模拟电流估计轮载

[试驾 AE81 低附着 8 cm 台阶](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AE81&stairPolicy=sense&v=967788ac7826)　·　[切回 Delta 对照](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AE81&stairPolicy=delta&v=967788ac7826)　·　[试驾 AE198 变附着](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AE198&stairPolicy=sense&v=967788ac7826)　·　[11 cm 相机越障](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=nav_hub&challenge=leap&stairPolicy=sense&v=967788ac7826)

在台阶场景按住 W 复测。切换侧视可以观察轮心越沿，右侧策略列表可复位对比。导航页点击「试跑」。左上角的 Sense 按钮可切换实验策略，桌面版按左前、右前、左后、右后显示估计轮载，单位 N。普通入口保留原有默认控制器。

## 效果

WASM 独立测试的 128 次行程中，Sense 比 [Delta](GRIP_DELTA_WEB.md) 多通过 1 次，四级全主动少 7 次。**低附着和变附着仍有翻倒，不能据此判断已稳定解决。** 网页与原生控制器从不同数据训练，结果分开统计。

| 路面 | 通过 Delta → Sense | 四级全主动 | 通过且平均速度误差不超过 10% |
| --- | ---: | ---: | ---: |
| 正常 | 32 → 32 | 30 → 30 | 32 → 32 |
| 固定低附着 | 31 → 31 | 20 → 18 | 31 → 31 |
| 逐渐变滑 | 31 → 31 | 25 → 22 | 30 → 31 |
| 局部湿滑 | 30 → 31 | 24 → 22 | 29 → 31 |
| 全部 | 124 → 125 | 99 → 92 | 122 → 125 |

[完整配对结果与置信区间](results/grip_sense_web/paired.json)采用 32 条未参与拟合或选择的减速曲线，每条从静止开始，在四种路面分别运行两种策略。起速 0.55–0.64 m/s，减至 0.45–0.54 m/s，减速开始于 2.55–3.75 s，持续 0.78–1.90 s。四级都需四轮在撞沿前满足主动抬轮判据才算全主动，分母包含失败。共同通过的 123 次行程中，瞬时跟速 RMSE 由 0.1396 降到 0.1384 m/s，俯仰峰值均值由 17.37° 降到 17.20°，台沿向上支撑冲量由 163.38 降到 162.27 N·s。双方都主动跨过的 449 级，平均每级支撑冲量由 40.88 降到 40.06 N·s。以整条减速曲线为单位重采样 5000 次，通过率差的 95% 区间为 −1.56 至 +3.91 个百分点，四级全主动为 −12.50 至 +0.78 个百分点。

独立组 #79、#99 由翻倒转为通过，#6、#109 两版均翻倒，#7 为 Sense 新增翻倒。公开试驾的 AE81 和 AE198 是上轮失败样本，已用于训练及选模，单列在 history。两次均从翻倒变为四级全主动通过，峰值俯仰分别从 52.05° 降到 20.52°，从 52.42° 降到 14.98°。

[Chrome 实测](results/grip_sense_web/browser.json)加载本地发布构建和同版 D1 XML。AE81 的 Delta 在 4.84 s 翻倒，Sense 通过。11 cm 试验道取消人工动作指令后，机器人选择跳越并到达 4.8 m 目标附近，无碰撞，记录到 1 次落地，落地俯仰峰值 1.10°，稳定时间 0.174 s。这个单例用于核对页面连通性。

## 从传感器到控制

- [模拟总线与估计器](grip_sense.js)按关节输出扭矩除以假设的等效力矩常数得到模拟电流，量化到 0.01 A。每条腿的髋、大腿、小腿、车轮分别假设 0.75、0.95、0.95、0.22 N·m/A。这里没有实车电流，也未标定摩擦或传动损耗。
- 每 20 ms 取一帧 16 路电流、关节编码器、加速度计、陀螺仪和理想 IMU 姿态。最近 2 ms 的角速度差提供关节与机身角加速度。四腿共用一个 28 → 48 → 32 → 16 → 1 网络，估计各轮在重力坐标系中向上的接触载荷，输出限制在 0–800 N。它无法直接测量切向牵引力或摩擦系数。
- [驾驶器](drive_adapter.js)使用估计轮载驱动原有滑移估计、承重预测、Delta 恢复控制和独立抬腿反馈。轮心相对高度由三关节正运动学与重力方向计算。轮速里程计用轮底点雅可比乘陀螺和关节速度，不读取机身线速度。[独立验证](results/grip_sense_web/kinematics.json)把机器人置于固定原点，只重建关节和 IMU 姿态，3418 拍的最大轴速差小于 10⁻¹⁵ m/s。导航、光学越障和深度帧定位共用惯性积分位置，起点已知，长时间积分可能漂移。
- 训练、评测和碰撞终止仍由物理引擎提供接触数据。独立越阶测试用会直接报错的函数替换控制端的真值轮载读取接口，在预测后另取接触标签做审计。172252 个轮时刻的垂向力 MAE 为 1.20 N，RMSE 为 9.01 N，按 18 N 分界的承重分类准确率为 99.20%。该误差只覆盖上述台阶组，载荷冲击尖峰与空中状态需要单独实测。
- [分层动作选择](train_grip_sense_web.py)保留已有 PPO、深度避障、越阶和着陆专家。新网络融合光学 PPO 分数、落区可见性、轮载支持度、地形与避障建议，选择行驶、抬腿、跳跃、避让或停车。使用历史跃障训练集 288 条光学记录扰动成 24000 条混合样本，监督蒸馏专家选择。本轮没有重新训练底层 PPO。一般低速台阶细节仍由原有高程地图、抬腿专家和 Delta 控制。
- 独立越障试跑允许仅输入三轴速度。控制器累积约 400 ms 光学测量，连续动作期间保留已选技能，并保留落区、对准与速度检查。任意场地直线起步也会尝试光学识别孤立横条。导航器仍负责路径与绕行，连续越障路线保留全局规划器的动作协议，场地也仍决定相机采样配置和可用专家。这个版本不能保证在任意地形或人群中自主跳越。

## 复现

按 [Mac 说明](README.md)准备 D1 XML、Python、NumPy、PyTorch 和 Node，在仓库根目录执行。每阶段的 0、1、2 三个分片可并行。训练集含上轮 128 次独立越阶和另 1 次历史失败，以及 9 种路面各 3 个速度，共 [268524 条轮样本](results/grip_sense_web/training.json)。部分越野观测在不同反馈调用点重复采样。估计器训练种子 23015，动作蒸馏种子 83019。校准阶段用 28 条开发行程和 2 条历史失败，[6 个候选](results/grip_sense_web/selection.json)按通过、主动程度、台沿支撑和姿态选出原尺度、零偏置。独立测试种子 2284101。

```sh
out=.mac-cache/web-sense
site="$out/site"
run=d1_mac/test_grip_sense.mjs
python -m d1_mac.drive_build "$site"
node "$run" "$site" kinematics d1_mac/results/grip_sense_web
node d1_mac/test_nav_cross.mjs "$site" --sense --set=demo --strict
for i in 0 1 2
do
  node "$run" "$site" collect "$out" "$i"
done
python -m d1_mac.train_grip_sense_web "$out"
for i in 0 1 2
do
  node "$run" "$site" rank "$out" "$i"
done
node "$run" "$site" freeze "$out"
cmp "$out/policy.json" d1_mac/results/grip_sense_web/policy.json
for i in 0 1 2
do
  node "$run" "$site" pair "$out" "$i"
done
node "$run" "$site" merge "$out"
```

[Chrome 端到端测试](test_sense_ui.cjs)还需可由 Node 加载的 Playwright 和 Chrome，可用 CHROME 环境变量指定浏览器路径。运行 `node d1_mac/test_sense_ui.cjs "$site" "$out"` 会开启仅监听本机的临时 HTTP 服务，验证 AE81、Delta 对照和 11 cm 越障，并将 3D 页面截图保存到输出目录。

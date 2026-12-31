# DDT D1 · 感知轮足运控与 C++ 实时部署

> **[D1 Forge · 最后一次核心攻关](d1_mac/FORGE.md)** · [验收协议](d1_mac/FORGE_PROTOCOL.md) · [复现与交接](d1_mac/FORGE_NEXT.md) · [原厂模型实验车道](https://lyhrmer.github.io/ddt-d1-rl-lab/forge-start.html?route=nav_hub&challenge=forge&stairPolicy=forge&build=a0800b0)
>
> 新的连续轮腿解码器在 224 条独立路线通过 168 条。规则 167、Echo 165、直接预测 176。与规则共同成功时节能 2.02%，高速漏跳由 6 降到 3，低速后足首撞由 20 降到 14。全组翻倒由 2 增至 9，未达到升级条件。保留稳定默认车道。公网加载依赖原厂上游，网络中断后可继续获取缺块，详细测试见报告。

> **[D1 Echo · 双障联动实验](https://lyhrmer.github.io/ddt-d1-rl-lab/echo-start.html?route=nav_hub&challenge=echo&stairPolicy=echo&build=6f924ac)** · [报告与风险转移](d1_mac/ECHO.md) · [SuperMimic 到 D1](d1_mac/ECHO_NOTES.md) · [本机复现](d1_mac/ECHO_NEXT.md)
>
> 在原厂 D1 仿真中训练短程可微动力学和跨障 GRU。第二障结果能改变第一跳实际力矩，但独立通过率没有提升。Echo 163/224，规则 160，Nova 165，直接预测 175，清空跨障记忆 162。相对 Nova 共同成功路线平均节约 2.81 J，仍有 6 次高速漏跳。默认稳定车道保留。首次联网加载较慢，页面会校验下载内容并补齐缺块。

> **[D1 Nova · 跨障记忆与轮腿控制](https://lyhrmer.github.io/ddt-d1-rl-lab/nova-start.html?route=nav_hub&challenge=nova&stairPolicy=nova&build=018280b)** · [完整实验](d1_mac/NOVA.md) · [廖佬与相关论文](d1_mac/NOVA_NOTES.md) · [本机复现](d1_mac/NOVA_NEXT.md)
>
> 原厂 D1 仿真，取消 Apex 七个预设干预点，50 Hz 连续控制。新独立集 170/224，调优规则 169、Apex 164、直接预测 180。高速未触发碰撞从 Apex 的 14 次降至 6 次，低速后足仍为 16 次。清空跨障记忆通过 171 条，尚未证明长程收益。保留为可选试验车道，默认稳定版不变。首次联网加载原厂网格较慢。

> **[D1 Apex · 起跳时机与后足净空](https://lyhrmer.github.io/ddt-d1-rl-lab/apex-start.html?route=nav_hub&challenge=apex&stairPolicy=apex&build=13801a6)** · [完整实验](d1_mac/APEX.md) · [模型控制权审计](d1_mac/APEX_AUDIT.md) · [复现](d1_mac/APEX_NEXT.md)
>
> 独立低速组从 Kite 的 20/64 到 31/64，共同越过首障的 44 对后足最小净空平均增加 21.1 mm。全程 163/224，速度分档替身 161，直接预测 172。新增网络每跳只选择一次干预，尚未学会自主决定何时发起越障。高速漏跳与耗电退化保留。研究车道可选，默认稳定版不变。

> **[D1 Kite · 连续轮腿与均值替换实验](https://lyhrmer.github.io/ddt-d1-rl-lab/kite-start.html?route=nav_hub&challenge=kite&stairPolicy=kite&build=80863b9)** · [报告](d1_mac/KITE.md) · [协议](d1_mac/KITE_PROTOCOL.md) · [交接](d1_mac/KITE_NEXT.md)
>
> 原厂 D1 仿真，每 20 ms 直接生成前后轴目标。独立越障 160/224，隐状态分组均值 133、调优固定规则 161、Vista 166、直接预测 176。保留为可选研究车道，稳定版不变。首次载入原厂模型可能较慢。

> **[D1 Vista · 连续轮腿控制实验](https://lyhrmer.github.io/ddt-d1-rl-lab/vista-start.html?route=nav_hub&challenge=vista&stairPolicy=vista&build=9b24fb1)** · [实验报告](d1_mac/VISTA.md) · [复现与交接](d1_mac/VISTA_NEXT.md)
>
> 原厂 D1 模型。新独立集 162/224，固定规则与 Pivot 各 168，直接预测 174。模型能改变实际离地与轮腿动作，但未超过基线。保留为可选实验，默认稳定技能不变。

> **[D1 Cedar · 原厂模型逐拍轮腿控制](https://lyhrmer.github.io/ddt-d1-rl-lab/cedar-start.html?route=nav_hub&challenge=cedar&stairPolicy=cedar&build=e7d0c75)** · [单障制动](https://lyhrmer.github.io/ddt-d1-rl-lab/cedar-start.html?route=nav_hub&challenge=cedar_stop&stairPolicy=cedar&build=e7d0c75) · [越一停二](https://lyhrmer.github.io/ddt-d1-rl-lab/cedar-start.html?route=nav_hub&challenge=cedar_pair_stop&stairPolicy=cedar&build=e7d0c75) · [报告](d1_mac/CEDAR.md) · [数据](d1_mac/results/cedar/README.md) · [交接](d1_mac/CEDAR_NEXT.md)
>
> 研究版本，保留原稳定技能。循环 PPO 每 20 ms 重算前后轮腿修正，按指令延迟后的预计力矩余量分配动作。新独立路线 164/224，固定反馈 167、Pivot 174、直接预测 180。相对 Pivot 的净损失集中于起伏四连障，13 次预测停车将窄侧坡当成障碍，另有 16 次漏跳前足碰撞。共同完成路线比 Pivot 多耗 0.91%。原 18 cm 场景停稳，但相机覆盖检查未通过。

> **[D1 Pivot · 原厂模型保持与干预实验](https://lyhrmer.github.io/ddt-d1-rl-lab/pivot-start.html?route=nav_hub&challenge=pivot&stairPolicy=pivot&build=d49fa0c)** · [主动制动](https://lyhrmer.github.io/ddt-d1-rl-lab/pivot-start.html?route=nav_hub&challenge=pivot_stop&stairPolicy=pivot&build=d49fa0c) · [越一停二](https://lyhrmer.github.io/ddt-d1-rl-lab/pivot-start.html?route=nav_hub&challenge=pivot_pair_stop&stairPolicy=pivot&build=d49fa0c) · [实验与回放](d1_mac/PIVOT.md) · [逐条结果](d1_mac/results/pivot/README.md) · [交接](d1_mac/PIVOT_NEXT.md)
>
> Pivot 用带记忆的策略逐拍修正轮腿，独立高速完成 179/224，调优规则 175，Lever 181，直接预测 179，固定动作 180。只有相对初值的提升通过多重比较校正。共同完成路线比调优规则多耗 0.87%。旧集新增 14 条失败。区间内部 884 次决策均未改变开关状态。作为研究入口保留，沿用原稳定技能。

> **[D1 Lever · 原厂轮腿动作比较](https://lyhrmer.github.io/ddt-d1-rl-lab/lever-start.html?route=nav_hub&challenge=lever&stairPolicy=lever&build=51c2d93)** · [主动制动](https://lyhrmer.github.io/ddt-d1-rl-lab/lever-start.html?route=nav_hub&challenge=lever_stop&stairPolicy=lever&build=51c2d93) · [越首障再停](https://lyhrmer.github.io/ddt-d1-rl-lab/lever-start.html?route=nav_hub&challenge=lever_pair_stop&stairPolicy=lever&build=51c2d93) · [实验报告](d1_mac/LEVER.md) · [交接](d1_mac/LEVER_NEXT.md) · [权重和失败案例](d1_mac/results/lever/README.md)　新独立集 Lever 171/224、Span 169、调优规则 173、直接预测和固定动作各 177。后足碰撞减少，前足碰撞增加。共同成功路线比 Span 少耗 0.75%，未全面胜出。原稳定版本保留，仅仿真。

> **[D1 Span · 原厂轮腿跨障与落地决策](https://lyhrmer.github.io/ddt-d1-rl-lab/span-start.html?route=nav_hub&challenge=span&stairPolicy=span&build=80c368c)** · [主动制动](https://lyhrmer.github.io/ddt-d1-rl-lab/span-start.html?route=nav_hub&challenge=span_stop&stairPolicy=span&build=80c368c) · [越首障再停](https://lyhrmer.github.io/ddt-d1-rl-lab/span-start.html?route=nav_hub&challenge=span_pair_stop&stairPolicy=span&build=80c368c) · [报告](d1_mac/SPAN.md) · [交接](d1_mac/SPAN_NEXT.md) · [权重与失败记录](d1_mac/results/span/README.md)　新独立集 174/224，Prism 166，调优固定规则 179，最高消融 180。相比 Prism 未起跳碰撞 19 → 5，共同通过路线平均节能 1.09%，未证明全面领先。保留原稳定版本。仅仿真。

> **[D1 Prism · 原厂轮腿动作对比](https://lyhrmer.github.io/ddt-d1-rl-lab/prism-start.html?route=nav_hub&challenge=prism&stairPolicy=prism&build=6477403)** · **[主动制动](https://lyhrmer.github.io/ddt-d1-rl-lab/prism-start.html?route=nav_hub&challenge=prism_stop&stairPolicy=prism&build=6477403)** · [实验报告](d1_mac/PRISM.md) · [交接](d1_mac/PRISM_NEXT.md)　试跑时可对比十个候选的前后足、小腿净空与落地、电耗预测。新独立集 168/224，调优阈值规则 151，Vault 153，长程训练前初值 168。常规组和翻倒有退化。仅仿真。

> **[D1 Vault · 前后轮净空预测与连续越障](https://lyhrmer.github.io/ddt-d1-rl-lab/vault-start.html?route=nav_hub&challenge=vault&stairPolicy=vault&build=b34cc17)** · **[自主刹停](https://lyhrmer.github.io/ddt-d1-rl-lab/vault-start.html?route=nav_hub&challenge=vault_stop&stairPolicy=vault&build=b34cc17)**　原厂 D1 加载后点「试跑」。新独立集 Vault 151/224、固定规则 148/224、Keel 131/224。相对 Keel 的提升有统计支持，相对规则尚无定论。旧 16 个后足碰撞点越过 10 个，4 条完成全程。保留原稳定控制器。仅仿真。[报告](d1_mac/VAULT.md) · [控制权重](d1_mac/results/vault/actor.json) · [净空模型](d1_mac/results/vault/gap.json) · [失败清单](d1_mac/results/vault/failures.json) · [回放](d1_mac/results/vault/replay.json) · [交接](d1_mac/VAULT_NEXT.md)

> **[D1 Keel · 移动横障三连跳](https://lyhrmer.github.io/ddt-d1-rl-lab/keel-start.html?route=nav_hub&challenge=keel&stairPolicy=keel&build=3398665)** · **[自主制动试验](https://lyhrmer.github.io/ddt-d1-rl-lab/keel-start.html?route=nav_hub&challenge=keel_stop&stairPolicy=keel&build=3398665)**　等待原厂模型加载后点「试跑」。Keel 只从模拟 IMU、编码器和深度扫描估计状态。旧停车 32/32，新停车 48/48，原有 6 次制动碰撞全部消除。新独立越障 Keel 77/112，调优规则 78/112，Flux 75/112，未确认胜出。保留原稳定版本。仅仿真，历史控制器另计。[报告](d1_mac/KEEL.md) · [权重](d1_mac/results/keel/actor.json) · [失败记录](d1_mac/results/keel/failures.json) · [回放指标](d1_mac/results/keel/replay.json) · [交接](d1_mac/KEEL_NEXT.md)

> **[D1 Axis · 原厂轮腿独立控制与制动](https://lyhrmer.github.io/ddt-d1-rl-lab/axis-start.html?route=nav_hub&challenge=axis&stairPolicy=axis&build=4b4ac4a)**　点「试跑」，空格制动。新策略、状态估计和电机伺服只接收传感器数据与指令，可脱离仿真器重放。独立越障 78/96，调优固定增量规则 80/96，主动制动停稳 26/32。保留通用控制器和 Flux。仅仿真，历史版本仍含理想化真值输入。[实验报告](d1_mac/AXIS.md) · [权重](d1_mac/results/axis/actor.json) · [失败记录](d1_mac/results/axis/failures.json) · [回放指标](d1_mac/results/axis/replay.json) · [交接](d1_mac/AXIS_NEXT.md)

> **[D1 Flux · 原厂模型移动横障三连跳](https://lyhrmer.github.io/ddt-d1-rl-lab/flux-start.html?route=nav_hub&challenge=flux&stairPolicy=flux&build=08f11c6)**　点「试跑」。带记忆的轮腿反馈在预压后复测，动作持续 0.86–1.38 秒。独立测试 84/96，原 Pulse 64/96，强制固定时长 72/96。加压移动三连障仍仅 2/8。仿真专用。[报告与复现](d1_mac/FLUX.md) · [权重](d1_mac/results/flux/actor.json) · [失败案例](d1_mac/results/flux/failures.json) · [交接](d1_mac/FLUX_NEXT.md)

> **[D1 Pulse · 原厂模型高速四连跳](https://lyhrmer.github.io/ddt-d1-rl-lab/pulse-start.html?route=nav_hub&challenge=pulse&stairPolicy=pulse&build=8dcb3fa)**　点「试跑」。50 Hz 策略调整轮速、轮腿支撑和姿态。常规高速 59/60，加压 20/30，另测移动横障 15/18。加压四连障仅 2/10，去掉显式重心特征总通过数持平。保留 Tack Trim 通用驾驶。仅供仿真实验。[报告](d1_mac/PULSE.md) · [权重](d1_mac/results/pulse/actor.json) · [失败复核](d1_mac/results/pulse/audit.json) · [下一轮](d1_mac/PULSE_NEXT.md)

> **[D1 Tack Trim · 原厂模型中途复测与制动](https://lyhrmer.github.io/ddt-d1-rl-lab/tack-start.html?route=nav_hub&challenge=tack&stairPolicy=tack&build=97de91a)**　点「试跑」。历史 72/72，旧双墙 292/296，新独立集 182/192。调优规则 175，首次观测锁定动作 185。仍有 7 次 D435 碰墙，未证明稳定超过规则或整体节能。[实验与消融](d1_mac/TACK.md) · [失败明细](d1_mac/results/tack_trim/failures.json) · [交接](d1_mac/TACK_NEXT.md)

> **[D1 Reef Flex · 原厂模型联合绕行](https://lyhrmer.github.io/ddt-d1-rl-lab/reef-start.html?route=nav_hub&challenge=reef&stairPolicy=reef&build=f0e83af)**　点「试跑」查看方向、外移、回切点和速度。历史 72/72，旧 70 次碰撞恢复 63 条，新增 7 条。新独立集 184/192，Sail 102，调优规则 178。相对 Sail 共同完成时节电 9.38%，对规则尚无稳定优势。新集仍有 4 次 D435 首接触。[报告与复现](d1_mac/REEF.md) · [失败](d1_mac/results/reef_flex/failures.json) · [交接](d1_mac/REEF_NEXT.md)

> **[D1 Sail · 原厂模型在线驾驶](https://lyhrmer.github.io/ddt-d1-rl-lab/start.html?route=nav_hub&challenge=sail&stairPolicy=sail&build=b55823c)**　点「试跑」。历史连续越障 72/72，旧独立回归 64/64。新独立 226/296，调优固定规则 213/296，配对优势 4.39 个百分点。仍有 70 次碰撞，历史共同成功路线平均多耗 36.3 J。仅供仿真实验。[报告与回放](d1_mac/SAIL.md) · [权重](d1_mac/results/sail/policy.json) · [失败明细](d1_mac/results/sail/failures.json) · [下一轮](d1_mac/SAIL_NEXT.md)

> **[D1 Arc · 前视选路与主动回正](https://lyhrmer.github.io/ddt-d1-rl-lab/arc.html?route=nav_hub&challenge=arc&stairPolicy=arc&build=a5bc6c8)**　点「试跑」。原厂网格校验后自动显示。独立 64 条与调优前视规则均全过，去掉后继价值只过 52 条。历史 72 条完成 69 条，原四次中止解决，新增三次碰撞。[实验报告与回放说明](d1_mac/ARC.md) · [权重](d1_mac/results/arc/arc.json) · [失败审计](d1_mac/results/arc/failures.json)

> **[本末科技 D1 · 四段自主越障试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=orbit&stairPolicy=orbit&v=e2e69bc36381&build=51716707)**　点「试跑」，只给前进速度，看相机如何引导滚行、抬腿、跳跃和绕行。72 条随机陌生路线中，Orbit 通过 68 条，Sense 通过 59 条。与调参规则通过率持平，共同完成的行程平均快 4.6%，仿真电耗低 6.45%。[实验与失败记录](d1_mac/ORBIT.md)

> **[本末科技 D1 · Sense 估力与自主越障](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AE81&stairPolicy=sense&v=967788ac7826&build=a43471d6)**　[Mac 训练和 3D 回放](d1_mac/STAIR_SENSE.md) · [在线跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=nav_hub&challenge=leap&stairPolicy=sense&v=967788ac7826&build=a43471d6)。只给速度的连续赛道完成 46/48 趟。低附着与变附着台阶通过 362/384，上一轮 360/384。四级全主动减少 6 趟，原生固定地形新增 1 次卡住，保留为可选策略。

> **[本末科技 D1 · 同状态对照与连续轮端控制](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AD60&stairPolicy=delta&v=946b9f7c6bcd&build=93f75de3)**　按住 W 尝试网页 AD60，切换至 Chain 复测。原生 CHL20、CHV46 恢复四级全主动，BL56 再次翻倒。384 条新行程通过 344 → 354，全主动 305 → 300。台沿支撑下降，后轴占比上升。关闭新增动作也能在首批得到相同的通过名单。Delta 保留为实验选项。[训练、消融与 3D 回放](d1_mac/STAIR_DELTA.md) · [网页训练](d1_mac/GRIP_DELTA_WEB.md) · [跨任务回归](d1_mac/DELTA_REGRESSION.md)

> **[本末科技 D1 · 连续多步价值与前后轴驱动](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AC41&stairPolicy=chain&v=d1a6bfb08837&build=a49d66ccd)**　按住 W 试驾 AC41，切换「上轮轻量实验」复测。原生 BL56、BV38 恢复四级全主动通过。384 条新行程通过 361 → 349，四级全主动 306 → 295。后轴推进份额降低，台沿支撑增加。网页通过 125 → 124，全主动 97 → 100。新策略仅供实验，保留原默认控制。[训练、消融与六组 3D 对照](d1_mac/STAIR_CHAIN.md) · [网页实测](d1_mac/GRIP_CHAIN_WEB.md) · [固定回归](d1_mac/CHAIN_REGRESSION.md)

> **[本末科技 D1 · 自适应时长与轮地牵引力](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=AB93&stairPolicy=blend&v=a8e55a4aeb8c&build=c44896d)**　按住 W 试驾低附着 AB93，切换「上轮轻量实验」复测。原生 HL0、HV36 均恢复四级全主动。384 条新工况通过 363 → 359，四级全主动 309 → 316。后轴绝对推进冲量下降，份额上升。网页通过数持平，保留原默认策略。[原生训练、消融和六组 3D 回放](d1_mac/STAIR_BLEND.md) · [网页实测](d1_mac/GRIP_BLEND_WEB.md) · [固定回归](d1_mac/BLEND_REGRESSION.md)

> **[本末科技 D1 · 400 ms、1.2 s 和整程动作估值](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=HZ5&stairPolicy=horizon&v=023b9916ee17)**　按住 W 试驾 HZ5，切换「上轮轻量实验」复测。Mac 原生 L33 从翻倒变为四级全主动，CV64 峰值俯仰下降 9.47°。两批新工况合计通过 356 → 353/384，全主动 300 → 289/384。网页独立通过 119 → 122/128。新版可选，默认设置不变。[原生结果、消融和六组 3D 回放](d1_mac/STAIR_HORIZON.md) · [网页实验](d1_mac/GRIP_HORIZON_WEB.md) · [跨任务回归](d1_mac/HORIZON_REGRESSION.md)

> **[本末科技 D1 · 按髋膝动作分配前后轴推进](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=CQ55&stairPolicy=conditional&v=63de5e34f447)**　按住 W 试驾 CQ55，切换「上轮实验」重跑。原生新工况通过 184/192，上轮 186/192，四级全主动均为 156/192。共同通过时台沿冲量下降 2.8%。网页独立通过 124/128，上轮 125/128。实验策略可选，保留原默认设置。[原生训练、消融与 3D 回放](d1_mac/STAIR_CONDITIONAL.md) · [网页训练](d1_mac/GRIP_CONDITIONAL_WEB.md) · [跨任务回归](d1_mac/CONDITIONAL_REGRESSION.md)

> **[Mac 原生实验 · 分开学习姿态恢复和水平推进](d1_mac/STAIR_SPLIT_VALUE.md)**　从 4,379 个仿真快照分别试跑四种动作。平衡版更容易识别有害的推进补偿，独立确认集通过 174/192，上轮 Effect 通过 180/192。两套新模型可选，默认策略和在线驾驶版保持原样。

> **[本末科技 D1 · 四级 8 cm 台阶恢复效果实验](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=stairs_80&stairRamp=RE96&stairPolicy=effect&v=42507d23b6f2)**　按住 W 复现 RE96，切换「上轮实验」从起点比较。原生策略修复 V12 等 7/8 个历史翻倒，独立通过 181 → 173/192。共同通过时跟速改善，台沿冲量变化不明确。网页版独立通过 123/128 持平，全主动减少。新版可选，原默认策略保留。[训练、消融与 3D 回放](d1_mac/STAIR_EFFECT.md) · [网页实验](d1_mac/GRIP_EFFECT_WEB.md) · [上轮原生](d1_mac/STAIR_SETTLE.md) · [上轮网页](d1_mac/GRIP_SETTLE_WEB.md) · [11 cm 跳跃](https://lyhrmer.github.io/ddt-d1-rl-lab/index.html?route=nav_hub&challenge=leap&v=42507d23b6f2)

> **[11 cm 跳跃功率对照](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapPower&v=f61af14cfc01)**　选择侧视并点「试跑」，切换「11 cm · 早期策略」复跑。24 组标称仿真中，平均瞬时峰值下降 29.7%，全程电耗下降 9.6%，最小净空减少 8.8 mm。[低附着四级 8 cm 台阶](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=stairs_80&stairGrip=low&v=116590763ccb)按住 W 驾驶。原生随机扰动通过率从 53/80 提高到 73/80。[跳跃训练与回放](d1_mac/JUMP_POWER.md) · [楼梯难例与失败边界](d1_mac/GRIP_STAIRS.md)

> **[D1 鲁棒节能试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=linkHub&preference=eco&costMode=robust&navPeriodMs=60&v=f316ecac76d8)**　点「试跑」，切换「低峰值」「平均电耗」「上轮电耗」从同一起点复跑。所有读数均为未标定的仿真估计。[训练、消融与跨域测试](d1_mac/NAV_P0.md) · [电机模型](d1_mac/P0_MOTOR.md) · [上一轮电耗](d1_mac/NAV_ENERGY.md) · [越障动作](d1_mac/NAV_LINKS.md)

> **[相机自主越障 · 11 cm 横条](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leap&v=b70c3d0423c4)**　点「侧视」和「试跑」，观察 D1 测量横条、选择动作并落地。可切换到[旧手工动作](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapManual&v=b70c3d0423c4)或[落区受阻](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=leapBlock&v=b70c3d0423c4)。封闭仿真试验道中，24 组未参与训练的 11 × 4 cm 横条均跳越到达。[训练方法、逐次数据与适用范围](d1_mac/NAV_LEAP.md)

> **[110 × 70 米换乘枢纽](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)**　[5 cm 横条跳越](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=jump&v=4263e307f81e) · [同场绕行](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=detour&v=4263e307f81e) · [13 人前后交汇](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rear&motionSeed=106&localMode=density&v=4263e307f81e) · [仿真结果与适用范围](d1_mac/NAV_MARGIN.md)。在跳越页点「侧视」和「试跑」查看起落。原有 5 cm 标定动作保留作对照。行人场景继续使用避让。

> **[地铁站自主调速 · 12 人交汇 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=peak&motionSeed=106&localMode=density&v=4263e307f81e)**　点「试跑」看 D1 判断前向占用和风险。保留种子，切换「PPO 人流避让」和「PPO 自适应车速」对比。还可以试 [8 人双向横穿](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=dense&motionSeed=42&localMode=density&v=4263e307f81e)。[训练、同场对照与边界](d1_mac/NAV_DENSITY.md)

> **[地铁人流避让 · 高峰 #106](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=rush&motionSeed=106&localMode=people&v=4263e307f81e)**　点「试跑」穿过站厅。关闭「行人避让」可观察 D1 如何应对继续前进的行人。保留种子，切换「PPO 动态避障」和「PPO 人流避让」对比两轮策略。[训练、消融与逐次结果](d1_mac/NAV_PEOPLE.md)

> **[D1 动态避障 · 随机试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=random&motionSeed=42&localMode=motion&v=4263e307f81e)**　点「试跑」看 D1 避让移动搬运车，点「换一组」可重抽车流。也可直接试 [双车交错 #42](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&challenge=traffic&motionSeed=42&localMode=motion&v=4263e307f81e)，切换静态、动态 PPO 对比。[训练与同场评测](d1_mac/NAV_MOTION.md)

> **[D1 相机避障 · PPO 试跑](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&localMode=ppo&challenge=center&v=4263e307f81e)**　点「试跑」绕过全局地图上没有的临时箱。还可以试 [Q-learning 全局选路与 PPO 双箱转弯](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&method=qlearn&localMode=ppo&challenge=transfer&v=4263e307f81e)。[训练、实测与局限](d1_mac/NAV_PPO.md)
>
> **[强化学习导航 · 与 A* 同图对比](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=rl&method=qlearn&v=4263e307f81e)**　点选目的地，切换 Q-learning 和 Expected SARSA，再点「沿所选路线出发」。[训练方法、400 组新起终点和仿真记录](d1_mac/NAV_RL.md)
>
> **[换乘枢纽 · 对比路线](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav_hub&compare=1&v=4263e307f81e)**　110 × 70 米，10 个预设目的地、14 处起伏路面。在同一起点和目标间对比 8 种规划方式，或从「试走路面」选择门槛、盲道、减速带等 7 类地形。[传统规划的 144 次导航记录](d1_mac/results/nav/hub.csv)
>
> **[原站厅点选导航](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=nav&v=418097696234)**　点击地图空地，D1 自动绕行、减速和停车。可先选「A 东厅」，途中再点「C 南厅」换目标。Mac 双击 `run_nav.command` 默认打开新枢纽和原厂外观模型。[原理与仿真验证](d1_mac/NAVIGATION.md)
>
> **越野试驾**　[变速错台 #56123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_56123_split&v=5241b85869e3) · [复合道 #52101 · 0.6075](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6075&v=5241b85869e3) · [0.6175](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6175&v=5241b85869e3) · [0.6325 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_6325&v=5241b85869e3) · [变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)
>
> 在网页保留预设速度，按住 **W**。看第四块松石后的航向和后轴承重，再看错台上最慢一秒的推进距离。[难例训练与独立评估](d1_mac/FLOW.md) · [五组原厂 3D 对照](d1_mac/results/flow/replay/D1-Flow.gif) · 在 Mac 双击 `run_flow.command` 逐帧回放。
>
> **上轮路线**　[复合道 #52101 · 0.58 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_058&v=5241b85869e3) · [0.62 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101_062&v=5241b85869e3) · [错台 #54122](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54122_split&v=5241b85869e3) · [错台 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_split&v=5241b85869e3) · [复合道 #54123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_54123_cross&v=5241b85869e3) · [变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)
>
> 保留预设速度，按住 **W**。#52101 的两次失稳来自 Mac，网页的三次卡点来自 #54122 和 #54123。[跨速度训练与未解决工况](d1_mac/RANGE.md) · [六组原厂 3D 对比动图](d1_mac/results/range/replay/D1-Range.gif) · 双击 `run_range.command` 逐帧查看。
>
> **历史路线**　[复合越野道 #52101](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52101&v=5241b85869e3) · [变速错台 #52124](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_52124&v=5241b85869e3)。保留预设速度，按住 **W**。看第四块松石前的轴间承重变化，再看错台减速后的俯仰峰值。
>
> [连续承重、姿态恢复与配对评估](d1_mac/SUPPORT.md) · [原厂模型 3D 新旧对照](d1_mac/results/support/replay/D1-Support.gif) · 在 Mac 双击 `run_support.command`，逐帧查看三组回放。
>
> **历史路线**　[变速复合道 #50123](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_50123&v=5241b85869e3) · [低速起步错台 #48131](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48131_slow&v=5241b85869e3)。保留预设速度，按住 **W**。两条路线分别从 0.67 和 0.52 m/s 起步，行驶中自动变速。
>
> [变速时机、承重切换与两端评估](d1_mac/TEMPO.md) · [原厂模型 3D 对比动图](d1_mac/results/tempo/replay/D1-Tempo.gif) · 在 Mac 双击 `run_tempo.command`，逐帧比较两次历史卡点。
>
> **历史路线**　[变速错台 #48131](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48131&v=5241b85869e3) · [复合越野道 #48108](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_48108&v=5241b85869e3)。保持预设速度，按住 **W**。错台在 0.68 与 0.52 m/s 之间自动切换，复合道保持 0.60 m/s。
>
> [前轮时机和承重切换训练](d1_mac/STRIDE.md) · [两次卡点的原厂模型 3D 对照](d1_mac/results/stride/replay/D1-Stride.gif) · 双击 `run_stride.command` 在 Mac 回放原生仿真和网页端轨迹。
>
> **试驾 D1**　[复合越野道 #43202](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_43202&v=5241b85869e3)（0.68 m/s） · [低速错台 #43202](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_43202_slow&v=5241b85869e3)（0.52 m/s） · [错台 #44111](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_44111&v=5241b85869e3)（0.60 m/s）。打开后按住 **W**。
>
> [变速与错台训练报告](d1_mac/RELAY.md) · [两版策略 3D 对照动图](d1_mac/results/relay/replay/D1-Relay.gif) · 双击 `run_relay.command` 在 Mac 上切换三组历史失败和一组行驶中变速的回放。
>
> [平地直线 5 m/s](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=flat&v=5241b85869e3) · 前进滑条调到 **5.00**，按住 **W**。松键后约 5.5 m 停稳。仅平地仿真放宽轮电机限幅，高速混合路线维持 2.20 m/s。
>
> [重跑 #44112 复合越野道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_44112&v=5241b85869e3) · 保持 **0.60 m/s**，按住 **W**，观察前轮触地后怎样修正后轮抬腿。[训练和速度实测](d1_mac/TRACTION.md) · [双车 3D 动图](d1_mac/results/traction/replay/D1-Traction.gif) · 双击 `run_traction.command` 在 Mac 上回放。
>
> [驾驶 20.6 m 复合越野道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=quad_cross&v=5241b85869e3) · 保持 0.60 m/s，按住 **W**，观察 D1 四条腿怎样分别应对松散石阵、左右错台和交替横坡。[训练报告](d1_mac/QUAD.md) · [双车 3D 动图](d1_mac/results/quad/replay/D1-Quad.gif) · 双击 `run_quad.command` 在 Mac 上回放。
>
> [在线驾驶本末科技 D1](https://lyhrmer.github.io/ddt-d1-rl-lab/?v=418097696234) · 在 43 个场景里选[碎石波浪道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=fusion_trail&v=418097696234)或[起伏山脊道](https://lyhrmer.github.io/ddt-d1-rl-lab/?route=fusion_ridge&v=418097696234)，按住 **W** 自动绕障、过坡和爬阶。新道长 30.9 m 和 36.9 m，宽 5.6 m。[操作说明](d1_mac/DRIVE_WEB.md)
>
> [四级 8 cm 与长场地训练](d1_mac/SUMMIT.md) · [#30211 双车对照](d1_mac/results/summit/replay/D1-Balance.gif) · 双击 `run_summit.command` 生成三组原厂 3D 回放。#30211 末级后轮有效离地从 2 ms 提高到 100 ms，俯仰峰值从 20.91° 降至 16.37°。
>
> [7 和 8 cm 难例训练](d1_mac/RECOVERY.md) · [#28704 双车动图](d1_mac/results/recovery/replay/D1-Recovery.gif) · 双击 `run_recovery.command` 播放原厂模型。Mac 独立布局 7 cm 全主动 22/32 → 32/32，8 cm 通过 32/32、全主动 31/32。网页轻量版另行评估。
>
> [上一轮统一策略与五组对照](d1_mac/FUSION.md) · [原厂外观双车动图](d1_mac/results/fusion/replay/D1-Fusion.gif) · [5–8 cm 新布局实测](d1_mac/results/fusion/fresh.json) · 双击 `run_fusion.command` 回放。新布局 80 次全程通过，75 次四级全主动，另有两例早期压力测试未完成。
>
> [三轴速度策略与对照试验](d1_mac/VECTOR.md) · [双车动图](d1_mac/results/vector/replay/D1-Vector.gif) · [随机布局数据](d1_mac/results/vector/obstacles.json) · 双击 `run_vector.command` 看五组原厂外观回放。双击 `run_drive_web.command` 启动 Mac 仿真驾驶。

> [四级 8 cm 难例训练与平地侧步](d1_mac/EIGHT.md) · [左右迈步](d1_mac/results/eight/lateral/D1-Side.gif) · [#60 新旧对比](d1_mac/results/eight/replay/D1-Eight.gif) · 双击 `run_eight.command` 查看六组 3D 回放。高速固定进深 24/24 全主动保速，可变进深 14/24。全速台沿支撑仍需改善。

> [上一版地形通过能力评估](d1_mac/TERRAIN_CONTROL.md) · [碎路接 6 cm 双车回放](d1_mac/results/terrain/replay/D1-Curriculum.gif) · 双击 `run_terrain.command` 查看当时的 8 个场景。

> [D1 局部高程图与多地形课程](d1_mac/CURRICULUM.md) · [四级 8 cm 双车动图](d1_mac/results/curriculum/replay/D1-Curriculum.gif) · [配对统计与 ATEC 全部 15 段](d1_mac/results/curriculum/summary.png)。双击 `run_curriculum.command` 查看 8 个场景。

> [D1 跨速度协同与复杂地形](d1_mac/CONTINUOUS.md) · 双击 `run_continuous.command` 查看 [#6758](d1_mac/results/continuous/replay/6758/D1-6758.gif) 和 [#6698](d1_mac/results/continuous/replay/6698/D1-6698.gif) 双车对比及[五条地形回放](d1_mac/results/continuous/replay/terrain/preview.png)。新权重作为仿真候选保留。

> [D1 不规则台阶难例训练与承重切换](d1_mac/HARD.md) · 双击 `run_hard.command` 回放 #6570。查看[双车 3D 动图](d1_mac/results/hard/D1-Hard.gif)和[推进与承重曲线](d1_mac/results/hard/trace/trace6570.png)。

> [Mac 训练提速与四级台阶复测](d1_mac/EFFICIENT.md) · 运行 `./run_efficient.command train 8` 继续训练轮速反馈，查看[耗时与效果对比](d1_mac/results/efficient/efficient.png)。

> [D1 第三级承重切换与车速跟踪](d1_mac/CONFIDENCE.md) · 双击 `run_confidence.command` 回放 #6350。查看[双车 3D 动图](d1_mac/results/confidence/D1-Confidence.gif)、[第三次后轮抬腿时的承重](d1_mac/results/confidence/trace/trace6350.png)、[480 组独立测试](d1_mac/results/confidence/holdout/confidence.png)和[1,014 组回归对比](d1_mac/results/confidence/audit/confidence.png)。

> [D1 台阶进深变化下的推进与承重切换](d1_mac/TRANSFER.md) · 双击 `run_transfer.command` 对比回放 #6082。查看[双车 3D 动图](d1_mac/results/transfer/D1-Transfer.gif)、[承重与推进曲线](d1_mac/results/transfer/trace/trace6082.png)和[968 组配对评测](d1_mac/results/transfer/audit/transfer.png)。

> [D1 感知抗干扰训练](d1_mac/ROBUST.md) · 双击 `run_robust.command` 对比回放 #6193 和 #6101。查看[双车 3D 动图](d1_mac/results/robust/D1-Robust.gif)、[580 组配对评测](d1_mac/results/robust/audit/robust.png)和[不规则台阶失败案例](d1_mac/results/robust/terrain.png)。

> [D1 局部高程地图与强化学习](d1_mac/ELEVATION.md) · 双击 `run_elevation.command` 回放 #5180，查看[相机和动作回放](d1_mac/results/elevation/preview.png)、[单帧地形重建](d1_mac/results/elevation/check/scenes.png)和[三组策略对照](d1_mac/results/elevation/audit/summary.json)。

> [D1 轮速补偿和第二级掉速复盘](d1_mac/DRIVE.md) · 双击 `run_drive.command` 对比 #5180 与低速 #5538。查看[双车 3D 回放](d1_mac/results/drive/drive.gif)、[第二级推进轨迹](d1_mac/results/drive/trace5180.png)、[低速瞬时车速和负载](d1_mac/results/drive/window.png)及[480 组独立测试](d1_mac/results/drive/drive.png)。

> [D1 前后轮负载与瞬时车速](d1_mac/BALANCE.md) · 双击 `run_balance.command` 同步回放低速与中速，或查看[3D 对比](d1_mac/results/balance/balance.gif)、[480 组评测](d1_mac/results/balance/balance.png)和[第二级掉速复盘](d1_mac/results/balance/slowdown.png)。

> [D1 第二级卡阶复盘与低速后轮支撑](d1_mac/ADVANCE.md) · 双击 `run_advance.command` 同步回放 #3353。查看[3D 对比](d1_mac/results/advance/advance.gif)、[推进轨迹](d1_mac/results/advance/trace3353.png)和[480 组测试结果](d1_mac/results/advance/advance.png)。

> [D1 机身姿态、车速波动与过沿净空](d1_mac/SMOOTH.md) · 双击 `run_smooth.command` 同步比较本轮与上轮解耦策略，或查看[独立测试图](d1_mac/results/smooth/smooth.png)和[3D 慢放](d1_mac/results/smooth/smooth.gif)。

> [D1 轮速与抬腿解耦](d1_mac/SPLIT.md) · 双击 `run_split.command` 同步回放低速与高速越阶。查看[360 组车速与支撑受力](d1_mac/results/split/split.png)和[双画面对比](d1_mac/results/split/split.gif)。

> [D1 四级台阶六项消融实验](d1_mac/ABLATION.md) · 双击 `run_ablation.command` 在同一工况切换六组对照，或查看[贡献图](d1_mac/results/ablation/contributions.png)与[三栏 3D 回放](d1_mac/results/ablation/ablation.gif)。

> [D435 连续台阶的车速与台沿受力](d1_mac/PACE.md) · 双击 `run_d435.command` 切换新旧策略，查看四级 5 cm 台阶上的实际车速与过沿前冲量，或直接看[慢动作对比](d1_mac/results/pace/pace.gif)。

> [D435 联合学习抬腿时机与幅度](d1_mac/CLEARANCE.md) · 运行 `./run_d435.command clearance` 对比第二、三级的后轮净空和连续承重，或直接查看[过沿慢放](d1_mac/results/clearance/clearance.gif)。

> [D435 高速第二、三级后轮抬升高度](d1_mac/HEIGHT.md) · 运行 `./run_d435.command height` 对比两版轮腿动作，或直接看[两级慢放](d1_mac/results/height/lift.gif)。

> [D435 高速第二级抬腿训练](d1_mac/FAST.md) · 运行 `./run_d435.command fast` 对比高速第 764 号工况，或直接看[第二级触阶慢放](d1_mac/results/fast/second.gif)。

> [D435 随机起距与速度训练](d1_mac/RANDOMIZED.md) · 运行 `./run_d435.command random` 查看[第三级回放](d1_mac/results/randomized/third.gif)。

> [上版 D435 深度与连续台阶同步回放](d1_mac/D435.md) · 运行 `./run_d435.command replay` 查看上版微调前后对比。

> [PPO 学习收腿时机与第二级卡滞复盘](d1_mac/TIMING.md) · 在配置好的 Mac 上双击 `run_timing.command`，同步比较学习时机与原规则。

> [D1 自主抬腿与 5 cm 连续台阶](d1_mac/MIXED.md) · 在已配置的 Mac 上双击 `run_mixed.command` 查看两条路线，运行 `./run_mixed.command stalled` 复盘卡滞。

> **Apple 芯片 Mac** · [ATEC 前视深度、基础地形训练与 4 cm 越障](d1_mac/TERRAIN.md) · [轻量 CPU 训练和结果说明](d1_mac/README.md) · 在已配置的本地副本运行 `./run_mac.command` 训练，双击 `view_3d.command` 查看原厂三维外观。双击 `run_step4.command` 可训练 P0 与 P1 并回放单级 4 cm 上台。以下为原 GPU 版说明。

DDT D1 是一台 16-DoF 四轮足机器人，50 Hz 全身策略输出 12 路腿关节位置目标和 4 路轮速目标，底层以 250 Hz 更新 PD 与轮速伺服，仿真以 500 Hz 积分。
在本地 RTX 5060 Laptop GPU（8 GB）上，通过 MJLab、MuJoCo Warp 和 RSL-RL 训练带 AME-2 风格因果随动高程图的全身 PPO 策略，冻结权重后进入原生 CPU MuJoCo 3.12.0 闭环。
**r4 在 seed 42 的原生评测中通过 35/35，非轮触地 0 步。** 同一模型完成高速越障与平地驻车。工作站 C++17 端到端 P99 为 **0.491 ms**，实机部署待硬件验证。

![D1 AME-2 对比关键帧](docs/assets/d1_ame2_keyframes.png)

[播放 52.67 秒并排慢放 MP4（2.46 MB）](docs/assets/d1_ame2_perceptive_demo.mp4) · [技术报告与面试底稿](PORTFOLIO.md)

## 硬地形闭环与黑屏反事实

**v3-r4，seed 42。** 三臂在同一组初态完成 105 条轨迹。雷达黑屏复用 r4 的同一份 ONNX。140 mm 台阶开启雷达时 **5/5**，完全遮挡时 **0/5**。

| 通过率与 Wilson 95% 区间 | r3 Blind | r4 AME-2 | r4 同权重黑屏 |
|---|---:|---:|---:|
| 80 / 110 / 140 mm 上台阶 | 0/15（0.0%，0–20.4%） | **15/15（100.0%，79.6–100%）** | 8/15（53.3%，30.1–75.2%） |
| 六种障碍合计 | 9/30（30.0%，16.7–47.9%） | **30/30（100.0%，88.6–100%）** | 21/30（70.0%，52.1–83.3%） |
| 七场景合计，含平地 | 14/35（40.0%，25.6–56.4%） | **35/35（100.0%，90.1–100%）** | 26/35（74.3%，57.9–85.8%） |

平地巡航 **1.463 m/s**，最差停车峰速 **0.0174 m/s**，最大回退 **4.5 mm**。感知组两级楼梯 **5/5**，30 条障碍轨迹全部达到 ≥1.40 m/s 的巡航均速。

| 感知版 | 平地通过 | 平地巡航 | 停车峰速 | 最大回退 | 两级楼梯 | 六种障碍 |
|---|---:|---:|---:|---:|---:|---:|
| r2 | 0/5 | 1.449 m/s | 0.1609 m/s | 41.4 mm | 3/5 | 26/30 |
| r3 | 0/5 | 1.322 m/s | 0.0523 m/s | 17.7 mm | 0/5 | 21/30 |
| r4 | 5/5 | 1.463 m/s | 0.0174 m/s | 4.5 mm | 5/5 | 30/30 |

r3 恢复全车道的驻停窗。r4 沿用该驻停课程，从 r2 恢复 Actor 与 Critic 权重及 Critic 观测统计，并以新的优化器微调。`HARD_LANES` 提前引入楼梯并增加楼梯和最高台阶的采样权重。前 400 轮将探索标准差下限保持在 0.15，给收腿和跨阶动作留出探索空间，之后解除下限，让探索程度随训练调整。本轮同一个模型达到了巡航、停车与越障三类门槛，组合改动的独立贡献仍待消融。[采样权重](d1_gpu_lab/assets/__init__.py) · [训练入口](d1_gpu_lab/train.py) · [r2 回执](d1_gpu_lab/results/v3_seed42_hard_eval_r2_ame2.json) · [r3 回执](d1_gpu_lab/results/v3_seed42_hard_eval_r3.json) · [r4 回执](d1_gpu_lab/results/v3_seed42_hard_eval_r4.json)

## T2–T4 鲁棒性压测

在同一份 r4 权重上完成 **530 条**原生试验。T2 分别改变质量、摩擦与出力，T3 在巡航时施加瞬态外力，T4 独立扫描延迟、固定视场遮挡与测距噪声。[T2–T4 逐轨迹回执](d1_gpu_lab/results/v3_seed42_r4_robustness.json)

![D1 r4 物理扰动、推搡恢复与雷达退化](docs/assets/d1_r4_robustness.png)

- **T2。** 加重 15% 后通过 **20/25**，失败集中在平地回退。摩擦系数 1.20 和出力 ×0.85 档分别为 **24/25** 和 **23/25**。
- **T3。** 200 ms 推搡条件合计 **50/50**，使用原路线和停车门槛。
- **T4。** 总延迟 120 ms 与测距噪声 σ=30 mm 档各 **30/30**。视场遮挡 50% → 75% → 100% 时，障碍通过率为 **30/30 → 27/30 → 21/30**。

当前为 seed 42 的原生仿真与工作站测量，多种子复现（seeds 41/43）和实机验证仍待完成。

## C++17 运行时

使用 r4 同一份 ONNX，在 110 mm 台阶、80 mm 下台阶和 160 mm 沟壑执行 Python / C++ 对齐。627 维本体最大绝对误差 **0**，局部地图 **3.9e-06**，16 维动作 **1.03e-06**。 [C1 数值与延迟回执](d1_gpu_lab/results/phase_c1_cpp_runtime.json)

| 单线程 1,000 拍，50 Hz | P50（µs） | P95（µs） | P99（µs） | Max（µs） |
|---|---:|---:|---:|---:|
| 地图更新 | 8.64 | 19.96 | 25.54 | 32.24 |
| ORT 推理 | 269.72 | 410.58 | 463.18 | 589.27 |
| 全链路 | 284.99 | 434.86 | 490.63 | 621.16 |

看门狗 **10/10** 类注入通过，9 类硬故障零力矩锁存，遥控超时归零并施加阻尼。飞行记录仪保留并导出 1,024 帧。 [看门狗](d1_gpu_lab/runtime_watchdog.hpp) · [C++ 接线与复现](d1_gpu_lab/CPP_DEPLOYMENT.md)

## 系统架构与双引擎门禁

```mermaid
flowchart LR
  lidar["66 束雷达 · 10 Hz · 延迟 40 ms"] --> map["15×7×3 随动高程 / 方差 / 有效位"]
  imu["IMU + 截尾轮速里程计"] --> map
  map --> cnn["三层 CNN"]
  body["IMU / 编码器 / 指令 / 动作历史 · 627D"] --> actor["双分支全身 Actor"]
  cnn --> actor
  actor --> onnx["单输入 942D FP32 ONNX → 16D 动作"]
  onnx --> servo["腿部 PD / 轮速伺服 · 250 Hz"]
```

训练时真线速度、接触和局部地形真值进入 Critic。部署 Actor 使用本体和延迟地图。双引擎对齐在 GPU MuJoCo Warp 3.11.0 与原生 CPU MuJoCo 3.12.0 间验证。[本体契约](d1_gpu_lab/contract.schema.json) · [AME-2 契约](d1_gpu_lab/ame2_contract.schema.json)

| 门禁 | 归档实测 |
|---|---|
| A1 单元测试 | 76 项通过，0 失败。[A1](d1_gpu_lab/results/phase_a_v3_final_a1.json) |
| A2 射线与地图 | 三地形 25 拍最大误差为射线 **1.92 µm**、地图高度 **0.834 µm**，有效掩码差异 0。[A2](d1_gpu_lab/results/phase_a_v3_final_a2.json) |
| A3 轮地物理 | 三地形各 100 个物理步，机身 XYZ 最大分量误差 **0.416 mm**。GPU 最深轮地接触距 **−10.22 mm**，检查到的 EPA 接触违规 0。[A3](d1_gpu_lab/results/phase_a_v3_final_a3.json) |
| A4 并行基准 | RTX 5060 上 512 个环境，约 **30,977 策略步/s**、**309,769 物理步/s**，整卡显存峰值 **0.907 GB**。[A4](d1_gpu_lab/results/phase_a_v3_final_a4.json) |

## 五个工程修复

1. **圆柱轮撞有限路板时误报深穿透。** 在轮缘完全落在路板宽度内时，按圆柱与盒体的 XZ 支撑距离复核异常接触，A3 用下台阶和沟壑同时验收。[接触修复](d1_gpu_lab/road_contact.py)
2. **腿部动作可达空间卡住轮缘抬升。** 硬地形把大腿和小腿动作从 ±0.25 rad 放宽到 ±0.60 rad。回归检查在固定机身下验证两前轮均能抬升至少 180 mm。[运动学回归](d1_gpu_lab/tests/test_phase_b.py)
3. **跨棱边时高度参考跳变。** 以四个轮心高度定义支撑高度，用局部地形高差连续放松边缘的腿姿惩罚和高度终止阈值。[支撑高度与终止](d1_gpu_lab/env/vector.py) · [边缘门控](d1_gpu_lab/env/rewards.py)
4. **左右动作泛化需要显式约束。** 镜像损失同时映射关节、转向和地图横向，MuJoCo 单步回归核对镜像符号。横向漂移的收益留待镜像单变量消融。[镜像实现](d1_gpu_lab/symmetry.py) · [对称动力学回归](d1_gpu_lab/tests/test_phase_b.py)
5. **通用负项钳幅压平了刹车代价。** 硬地形为驻车制动保留单独的惩罚下限，并在 r3 恢复全部车道的驻停曝光。原生评测按巡航、停车峰速和回退逐条核验。[奖励](d1_gpu_lab/env/rewards.py) · [课程](d1_gpu_lab/env/curriculum.py)

## 复现与目录

先准备经校验的厂方 MJCF、ORT SDK、本地已导出的两份 Actor 和相邻验签 JSON。训练依赖通过项目 venv 安装，原生工具使用带 MuJoCo 3.12.0 的系统解释器。以下验收只使用已导出的权重，输出到新路径。[环境搭建](d1_gpu_lab/SETUP.md)

```bash
export D1_MJCF_DIR=/path/to/verified-d1-mjcf
export D1_ORT_CPP_SDK=/path/to/onnxruntime-linux-x64-1.10.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
env -u PYTHONPATH -u PYTHONHOME .venv_gpu/bin/python -B -m pytest -q d1_gpu_lab/tests
/usr/bin/python3 -B -m d1_gpu_lab.eval_hard_cpu \
  --actor d1_gpu_lab/runs/v3-ame2-42-r4/actor.onnx \
  --blind-actor d1_gpu_lab/runs/v3-blind42-r3/actor.onnx \
  --output d1_gpu_lab/runs/checks/hard_eval_r4_replay.json
/usr/bin/python3 -B -m d1_gpu_lab.tests.test_cpp_ame2_runtime \
  --output d1_gpu_lab/runs/checks/c1_r4_replay.json
MUJOCO_GL=egl /usr/bin/python3 -B -m d1_gpu_lab.render_demo_video \
  --c1 d1_gpu_lab/results/phase_c1_cpp_runtime.json --output d1_gpu_lab/runs/demo-r4-replay
/usr/bin/python3 -B -m d1_gpu_lab.eval_robustness_cpu \
  --output d1_gpu_lab/runs/checks/robustness_r4_replay.json
/usr/bin/python3 -B -m d1_gpu_lab.plot_robustness \
  --receipt d1_gpu_lab/runs/checks/robustness_r4_replay.json \
  --output d1_gpu_lab/runs/checks/robustness_r4_replay.png
```

| 路径 | 内容 |
|---|---|
| [d1_gpu_lab/](d1_gpu_lab/) | 当前主线，GPU 训练、原生闭环、ONNX、C++ 组包与安全监督 |
| [d1_gpu_lab/results/](d1_gpu_lab/results/) | 原生评测、T2–T4 压测、C++ 基准与双引擎门禁回执 |
| [docs/assets/](docs/assets/) | 演示视频、关键帧与鲁棒性三联图 |
| [docs/](docs/) · [reports/](reports/) | 早期 CPU 控制、可微世界模型和评测记录，源代码沿原 `tools04`–`tools120` 目录保留 |

模型权重、外部 SDK、厂方原始资产和大体积逐步日志使用本地归档。[MIT License](LICENSE) · [第三方来源](THIRD_PARTY_NOTICES.md) · [GitHub 静态检查](https://github.com/LYHrmer/ddt-d1-rl-lab/actions/workflows/static-checks.yml)

<details>
<summary>开源学习记录与上游索引</summary>

- **直接关联当前链路。** AME-2 的随动局部高程与不确定度、GPU 仿真和部署运行时。[AME-2](https://github.com/leggedrobotics/ame2_minimal) · [本地对读](docs/ame2_learning.md) · [MJLab](https://github.com/mujocolab/mjlab) · [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) · [RSL-RL](https://github.com/leggedrobotics/rsl_rl) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [ONNX Runtime](https://github.com/microsoft/onnxruntime)
- **世界模型与预测。** 驻坡动作响应、时序配对及部署观测审计。[SuperMimic](https://github.com/HybridRobotics/supermimic) · [JEPLO](https://github.com/ASIG-X/JEPLO) · [MBPO](https://github.com/jannerm/mbpo) · [XSoma](https://github.com/nico-bohlinger/xsoma) · [LocoWM](https://github.com/zhaozijie2022/locowm) · [FLORES](https://github.com/ZhichengSong6/FLORES) · [SRU](https://github.com/leggedrobotics/sru-navigation-sim) · [PROOF](https://github.com/syw-robotics/proof-loco) · [TGI](https://github.com/leggedrobotics/terrain-grounded-imagination) · [Open-DiffLoco](https://github.com/MartinOpat/open-diffloco) · [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) · [DiffRL](https://github.com/NVlabs/DiffRL) · [DMO](https://github.com/machines-in-motion/DMO_code) · [本地世界模型盲测](docs/supermimic_late_response99_results.md) · [动作窗口](docs/jeplo_action_window103_results.md)
- **点云、运动补偿和安装。** 对照采集时钟、遮挡、支撑面与外参。[elevation_mapping](https://github.com/ANYbotics/elevation_mapping) · [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) · [Livox ROS Driver 2](https://github.com/Livox-SDK/livox_ros_driver2) · [elevation_mapping_cupy](https://github.com/leggedrobotics/elevation_mapping_cupy) · [PCL](https://github.com/PointCloudLibrary/pcl) · [OctoMap](https://github.com/OctoMap/octomap) · [ANYmal D](https://github.com/ANYbotics/anymal_d_simple_description) · [Unitree ROS](https://github.com/unitreerobotics/unitree_ros) · [Spot SDK](https://github.com/boston-dynamics/spot-sdk) · [运动补偿记录](docs/jeplo_motion_compensation104.md) · [安装核验](docs/d1_sensor_mount107.md)
- **轮腿模型与训练部署。** 对照执行器、速度课程、复现范围与统计口径。[厂方 ddt_ros2_control](https://github.com/DDTRobot/ddt_ros2_control) · [WMP-D1-loco](https://github.com/Rangens/WMP-D1-loco) · [厂方 d1_mjlab](https://github.com/DDTRobot/d1_mjlab) · [quadruped_robot_lab](https://github.com/Taojunfeng123/quadruped_robot_lab) · [XYEGA](https://github.com/chushanxiaodaoshi/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy) · [SCUT sim2sim](https://github.com/scutrobotlab/wheelbipe_ros2_sim2sim) · [SCUT 训练](https://github.com/scutrobotlab/wheeled-legged_RL) · [Wheel-Legged-Gym](https://github.com/clearlab-sustech/Wheel-Legged-Gym) · [robot_lab](https://github.com/fan-ziqi/robot_lab) · [legged_gym](https://github.com/leggedrobotics/legged_gym) · [ddt_rl_isaacgym](https://github.com/DDTRobot/ddt_rl_isaacgym) · [DDT_Lab](https://github.com/DDTRobot/DDT_Lab) · [PACE](https://github.com/leggedrobotics/pace-sim2real) · [ATEC](https://github.com/LYHrmer/atec-robotics-projects) · [rliable](https://github.com/google-research/rliable) · [固定版本对读](docs/upstream_reference_review_20261017.md)
- **其他仿真和部署工具。** 历史工作中的 CPU 接触、导出与接口核对。[MotrixSim](https://github.com/Motphys/motrixsim) · [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) · [mujoco_sim_ros2](https://github.com/rxdu/mujoco_sim_ros2) · [mujoco_ros2_control](https://github.com/rxdu/mujoco_ros2_control) · [nlohmann/json](https://github.com/nlohmann/json) · [Isaac Lab](https://github.com/isaac-sim/IsaacLab) · [Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [C++34 回放](docs/cpp_reference34_usage.md)
- **来自论文和文章的代码入口。** 代码研读待补。[simple_fastlio_localization](https://github.com/kiyoshiiriemon/simple_fastlio_localization) · [RC_Legged_Training_Simulation](https://github.com/wusi321/RC_Legged_Training_Simulation) · [RC_Legged_Control](https://github.com/Dichen33/RC_Legged_Control)
- **同系列项目。** 经典运控与有界残差 RL 的独立实验。[wheel-legged-control-lab](https://github.com/LYHrmer/wheel-legged-control-lab)

</details>

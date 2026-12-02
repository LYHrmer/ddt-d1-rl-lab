# D1 双引擎场景

`d1_gpu_lab.assets.make_model()` 分别读取厂家 `robot.xml` 和 `scene.xml`，检查指纹后在内存中构造场景。首次使用可将 `D1_MJCF_DIR` 指向同时包含两个 XML 的目录。生成的场景只需碰撞件和显式惯量，因此也可以在没有 STL 或桌面渲染器的环境中运行。

| 厂家数据 | SHA-256 |
|---|---|
| robot.xml | `64b7ba2887d011cfaefe22fe589c71596c0fa2ba0c0d64c5533c26fbe7e64757` |
| scene.xml | `6393022ef80837b603ff59a30f5b06e7a7dc9dbd93209a3a2fab46dbee6784a5` |

机器人保留 20 个实体碰撞几何，包括四个半径 87 mm、半宽 20 mm 的圆柱轮。地面取自原场景的 `floor`，重建的路线有平地、4/6/8° 上下坡、20/40/60 mm 台阶与固定种子的微起伏。单条 `compound` 路线有 4° 上下坡和覆盖 x=2.50～3.30 m 的 30 mm 台阶。四轮起始姿态由当前轮轴计算圆柱最低点，再设置最小离地间隙 2 mm。

两端共享 2 ms Euler、椭圆摩擦锥、`impratio=100`、Newton 求解器以及厂家的 1 mm 几何接触余量。原生 CPU 采用单点接触和 MuJoCo 自带的 GJK 算法。上传至 MJWarp 的模型副本还需关闭 `nativeccd` 标志，Warp 会在 GPU 上运行自己的 GJK/EPA 核。可运行 `check_step_edge.py` 分别比较原生单点 GJK、厂家未改的多点设置和 Warp 的轮阶接触位置、距离和法向力。[MuJoCo Warp 官方兼容性检查](https://github.com/google-deepmind/mujoco_warp/blob/v3.11.0/mujoco_warp/_src/io.py#L687-L754)

测距使用机身固定的两个安装点，各发两束光。机身坐标中的安装点为 (0.36, ±0.165, 0.035) m，光束相对前向水平面向下 55° 或 37°。返回值为光程米数，量程 1.5 m。最近命中机器人时，该束标记为无有效地形回波。原生 CPU 用 `mj_ray`，GPU 用相同几何和自遮挡规则的 `mujoco_warp.rays`。单独的地面高度检查只供 Critic 和评测使用。

混合课程将当前车道与机器人一起平移到各世界的局部原点。官方 Warp 的 `contactfilter` 在接触候选生成后、约束组装前运行。对位于道路宽度内的轮子，坡面与圆柱在每个箱面法向上的支撑间距给出了几何下界。当求解器返回的距离比这个下界还小 50 µm 以上时，模块根据有限坡面边缘和实际轮轴姿态重算有符号距离、法向与作用位置。原生 MuJoCo 的接触摩擦、刚度、阻尼和力矩限幅继续决定法向力和运动。每次修正均计数，运行时另外记录实际最深穿透和缓冲使用量。[几何计算](../road_contact.py) · [原始坡面坏帧](ramp_edge_regression.json) · [局部坐标坏帧](ramp_local_edge_regression.json)

另有等高的三角高度场可供复现失败。其坡面和起伏的设计高程在原生射线验证中精确到 2.50×10⁻⁹ m，GPU 却在 256 世界测试中给出了超过 17 cm 的错误接触。默认使用前述实体坡面。另一个团队在圆柱和箱体的 CUDA EPA 中也记录过对坐标敏感的接触错误；其案例的见证点异常，本项目独立测得的是有符号距离和轮载异常。[高度场构造](terrain_surface.py) · [上游复现](https://github.com/google-deepmind/mujoco_warp/issues/1782)

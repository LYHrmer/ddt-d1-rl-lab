# D1 GPU 环境与复验

在仓库根目录运行。工作站使用 CPython 3.10.12。训练和 PyTorch 导出使用本项目的虚拟环境，原生部署评测允许选择装有 MuJoCo、PyTorch 和 ONNX Runtime 的另一解释器。

```bash
uv venv --python /usr/bin/python3.10 .venv_gpu
uv pip install --python .venv_gpu/bin/python --index-url https://pypi.org/simple -r d1_gpu_lab/requirements.txt
uv pip check --python .venv_gpu/bin/python
export D1_MJCF_DIR=/home/lyh/ddt_ros2_ws/src/ddt_ros2_control/urdfs/d1_description/mujoco
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv_gpu/bin/python -B -m pytest -q -p no:cacheprovider d1_gpu_lab/tests
```

场景构造程序核对厂商 `robot.xml` 和 `scene.xml` 的 SHA-256，再从模型中去掉视觉网格。动力学使用原惯量、关节轴、碰撞体、摩擦、执行器和 2 ms 积分周期。MJLab 用 MuJoCo Warp 完成物理推进，rsl-rl 执行非对称 PPO。项目的 JSON schema 固定了动作、电机次序和输入字段。环境约束与复现依赖分别可查。[场景适配](assets/__init__.py) · [接口规格](env/INTERFACE.md) · [mjlab 官方包](https://pypi.org/project/mjlab/1.6.1/) · [MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp/) · [rsl-rl](https://github.com/leggedrobotics/rsl_rl)

本机可通过 `python -m d1_gpu_lab.guarded_stage <阶段> <新尝试名>` 启动一个串行 systemd 用户单元。它使用工作站已有的内存监督程序；其他路径可用 `D1_PRESSURE_SUPERVISOR` 指定。各阶段的 Python 入口也可独立运行。每次使用新的输出文件或目录，便于追溯。工程结果和正式运行命令见[实测清单](PRETRAIN_CHECKLIST.md)。

本机 venv 关闭了 system site-packages。为复用已经验证过的 CUDA 13.0 PyTorch 及依赖，在环境内建了同版本的私有副本，随后由 uv 安装并核对整套依赖，149 个包通过一致性检查。若站点另有 PyTorch 镜像，安装后应从这份 venv 实际运行 `torch.cuda.is_available()` 与一个 CUDA 张量运算。Warp 1.19.0 对 Python 3.10 提示未来弃用，此处锁定已在本机运行的版本。

新检出在恢复厂家 XML 后可从以下命令复验。每次选一个新的尝试名。训练阶段读取压测、物理和传感器核验的合格收据。在本机，512 环境是已完整通过 PPO 与主机资源约束的上限。

```bash
set -e
p=.venv_gpu/bin/python
id=verify1
for stage in bench256 bench512 bench1024 parity edge sensors fixture localfixture; do
  "$p" -B -m d1_gpu_lab.guarded_stage "$stage" "$id" || exit 1
done
r=d1_gpu_lab/runs
"$p" -B -m d1_gpu_lab.qualification physics \
  --bench "$r/sizes/256-$id.json" "$r/sizes/512-$id.json" "$r/sizes/1024-$id.json" \
  --parity "$r/checks/parity-$id.json" --edge "$r/checks/edge-$id.json" \
  --sensors "$r/checks/sensors-$id.json" --fixtures "$r/checks/fixture-$id.json" "$r/checks/localfixture-$id.json"
"$p" -B -m d1_gpu_lab.guarded_stage warmup "$id" --num-envs 512
"$p" -B -m d1_gpu_lab.guarded_stage smoke "$id" --num-envs 512
"$p" -B -m d1_gpu_lab.guarded_stage export "$id"
"$p" -B -m d1_gpu_lab.guarded_stage native "$id"
"$p" -B -m d1_gpu_lab.qualification complete "$r/smoke-$id"
```

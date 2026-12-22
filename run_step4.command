#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py=.venv_mac/bin/python
if [[ ! -x "$py" ]]; then
  echo "请先按 d1_mac/README.md 配好轻量版 Python 环境。"
  exit 1
fi
"$py" -m d1_mac.fetch_assets
"$py" -m d1_mac.fetch_meshes
seed=${1:-42}
out="mac_runs/step4-$(date +%Y%m%d-%H%M%S)-s${seed}"
echo "P0 · 速度估计、平地训练与停车"
"$py" -m d1_mac.step_train p0 "${out}-a" --steps 16384 --seed "$seed"
echo "P1 · 训练六维腿轮修正"
"$py" -m d1_mac.step_train p1 "${out}-a" --steps 32768 --seed "$seed"
echo "P1 · 加强触阶前抬腿反馈"
"$py" -m d1_mac.step_train p1 "$out" --steps 32768 --seed "$seed" --resume "${out}-a" --focus
"$py" -m d1_mac.step_eval "$out"
"$py" -m d1_mac.step_eval "$out" --extra
"$py" -m d1_mac.step_view "$out/trace.json" "$out/replay.html"
echo "结果保存在 $out"
open "$out/replay.html"

#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py=.venv_mac/bin/python
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR="$PWD/.mac-cache"
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_depth.py" ]]; then
  echo '请按 d1_mac/README.md 配置 Python 并将 atec-robotics-projects 放到相邻目录，或设置 ATEC_ROOT。'
  exit 1
fi
out="mac_runs/atec-$(date +%Y%m%d-%H%M%S)-$$"
seed=${2:-42}
"$py" -m d1_mac.fetch_assets
"$py" -m d1_mac.fetch_meshes
case "${1:-replay}" in
  replay)
    "$py" -m d1_mac.atec_bridge "$out" --seed "$seed" --trace-only
    ;;
  train)
    echo '混合训练平地、起伏路和上下坡'
    "$py" -m d1_mac.basic "$out/basic" --seed "$seed"
    "$py" -m d1_mac.basic_eval "$out/basic"
    echo '训练 P0 与 P1，并用 ATEC 相机深度续训'
    "$py" -m d1_mac.step_train p0 "$out/warm" --steps 16384 --seed "$seed"
    "$py" -m d1_mac.step_train p1 "$out/warm" --steps 32768 --seed "$seed"
    "$py" -m d1_mac.step_train p1 "$out/lift" --steps 32768 --seed "$seed" --resume "$out/warm" --focus
    "$py" -m d1_mac.atec_train "$out/depth" --seed "$seed" --run "$out/lift"
    "$py" -m d1_mac.atec_bridge "$out" --seed "$seed" --run "$out/depth"
    ;;
  *) echo '可选参数为 replay 或 train，第二个参数为种子号。'; exit 2 ;;
esac
"$py" -m d1_mac.atec_view "$out/trace-$seed.json" "$out/replay.html"
echo "结果保存在 $out"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay.html"; fi

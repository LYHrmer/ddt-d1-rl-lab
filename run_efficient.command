#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py="${D1_PYTHON:-.venv_mac/bin/python}"
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export MPLCONFIGDIR="$PWD/.mac-cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_timing.py" ]]; then
  echo '请按 d1_mac/D435.md 配置 Mac 环境与 ATEC_ROOT。'
  exit 1
fi
mode="${1:-train}"
jobs="${2:-8}"
out="mac_runs/efficient-$(date +%Y%m%d-%H%M%S)-$$"
case "$mode" in
  train|benchmark|audit|audit-full) ;;
  *) echo '用法 ./run_efficient.command [train|benchmark|audit|audit-full] [进程数]'; exit 2 ;;
esac
"$py" -m d1_mac.fetch_assets
mkdir -p "$out"
echo "D1 本轮输出 $out"
if [[ "$mode" == benchmark ]]; then
  "$py" -m d1_mac.efficient_baseline "$out" --jobs "$jobs"
  "$py" -m d1_mac.efficient_bench "$out" --jobs "$jobs"
  "$py" -W error::RuntimeWarning -m d1_mac.efficient_refit "$out" --jobs "$jobs"
fi
extra=()
if [[ "$mode" == audit || "$mode" == audit-full ]]; then
  mkdir "$out/fit"
  cp d1_mac/results/efficient/fit/{fit.json,final.npz} "$out/fit/"
  if [[ "$mode" == audit-full ]]; then extra+=(--rerun-baseline); fi
else
  "$py" -W error::RuntimeWarning -m d1_mac.efficient_train "$out/fit" --jobs "$jobs"
fi
"$py" -W error::RuntimeWarning -m d1_mac.efficient_audit "$out" --jobs "$jobs" "${extra[@]}"
if [[ "$mode" == train || "$mode" == benchmark ]]; then
  "$py" -m d1_mac.efficient_report "$out"
fi
if [[ "$mode" == benchmark ]]; then
  "$py" -m d1_mac.efficient_plot "$out"
  echo "耗时与效果对比图 $out/efficient.png"
fi
echo "本轮评估用时见 $out/audit.json，配对结果见 $out/{common,fresh,history}/summary.json"

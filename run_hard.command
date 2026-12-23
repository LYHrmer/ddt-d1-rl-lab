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
mode="${1:-replay}"
jobs="${2:-8}"
out="mac_runs/hard-$(date +%Y%m%d-%H%M%S)-$$"
weights="d1_mac/results/hard/fit/final.npz"
case "$mode" in
  train|audit|audit-full|replay|gif) ;;
  *) echo '用法 ./run_hard.command [replay|train|audit|audit-full|gif] [进程数]'; exit 2 ;;
esac
"$py" -m d1_mac.fetch_assets
mkdir -p "$out"
echo "D1 #6570 输出目录 $out"
if [[ "$mode" == train ]]; then
  "$py" -W error::RuntimeWarning -m d1_mac.hard_train "$out/fit" --jobs "$jobs"
  weights="$out/fit/final.npz"
fi
if [[ "$mode" == train || "$mode" == audit || "$mode" == audit-full ]]; then
  flags=()
  if [[ "$mode" == audit-full ]]; then flags+=(--rerun-baseline); fi
  "$py" -W error::RuntimeWarning -m d1_mac.hard_trace "$out/trace" --weights "$weights"
  "$py" -W error::RuntimeWarning -m d1_mac.hard_audit "$out/audit" --jobs "$jobs" --weights "$weights" "${flags[@]}"
  "$py" -m d1_mac.hard_report "$out/audit"
  echo "承重与推进曲线保存在 $out/trace，配对评估保存在 $out/audit"
  if [[ "$mode" != train ]]; then exit 0; fi
fi
"$py" -m d1_mac.fetch_meshes
replay_args=()
if [[ "$mode" != gif ]]; then replay_args+=(--html-only); fi
"$py" -m d1_mac.hard_replay "$out/replay" --weights "$weights" "${replay_args[@]}"
echo "双车 3D 回放保存在 $out/replay/D1-Hard.html"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Hard.html"; fi

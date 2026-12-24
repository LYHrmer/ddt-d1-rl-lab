#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py="${D1_PYTHON:-.venv_mac/bin/python}"
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export MPLCONFIGDIR="$PWD/.mac-cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mode="${1:-replay}"
jobs="${2:-8}"
case "$mode" in
  train|audit|replay|gif) ;;
  *) echo '用法 ./run_terrain.command [replay|train|audit|gif] [进程数]'; exit 2 ;;
esac
if [[ "$jobs" != [1-8] ]]; then echo '进程数应为 1 至 8'; exit 2; fi
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_timing.py" ]]; then
  echo '请按 d1_mac/D435.md 配置 Mac 环境与 ATEC_ROOT。'
  exit 1
fi
"$py" -m d1_mac.fetch_assets
out="mac_runs/terrain-$(date +%Y%m%d-%H%M%S)-$$"
src="d1_mac/results/terrain"
mkdir -p "$out"
echo "D1 结果目录 $out"
if [[ "$mode" == train ]]; then
  src="$out"
  "$py" -W error::RuntimeWarning -m d1_mac.terrain_train "$out/fit" --jobs "$jobs"
  "$py" -W error::RuntimeWarning -m d1_mac.terrain_refine "$out/refine" --source "$out/fit/final.npz" --jobs "$jobs"
  "$py" -m d1_mac.terrain_policy "$out/refine/final.npz" "$out/final.npz"
fi
if [[ "$mode" == train || "$mode" == audit ]]; then
  "$py" -W error::RuntimeWarning -m d1_mac.terrain_audit "$out/audit" --weights "$src/final.npz" --jobs "$jobs"
  if [[ "$mode" == audit ]]; then exit 0; fi
fi
"$py" -m d1_mac.fetch_meshes
args=()
if [[ "$mode" != gif ]]; then args+=(--html-only); fi
"$py" -W error::RuntimeWarning -m d1_mac.curriculum_replay "$out/replay" --atec \
  --weights "$src/final.npz" --baseline d1_mac/results/curriculum/refine/final.npz \
  --audit "$src/audit/terrain" "${args[@]}"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Curriculum.html"; fi

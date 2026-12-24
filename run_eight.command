#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py="${D1_PYTHON:-.venv_mac/bin/python}"
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export MPLCONFIGDIR="$PWD/.mac-cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mode="${1:-replay}"
jobs="${2:-6}"
case "$mode" in
  train|audit|replay|gif|side) ;;
  *) echo '用法 ./run_eight.command [replay|train|audit|gif|side] [进程数]'; exit 2 ;;
esac
if [[ "$jobs" != [1-8] ]]; then echo '进程数应为 1 至 8'; exit 2; fi
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_timing.py" ]]; then
  echo '请按 d1_mac/D435.md 配置 Mac 环境与 ATEC_ROOT。'
  exit 1
fi
"$py" -m d1_mac.fetch_assets
out="mac_runs/eight-$(date +%Y%m%d-%H%M%S)-$$"
src="d1_mac/results/eight"
mkdir -p "$out"
echo "D1 四级 8 cm 台阶实验结果目录 $out"
if [[ "$mode" == train ]]; then
  src="$out"
  "$py" -W error::RuntimeWarning -m d1_mac.eight_train "$out/fit" --jobs "$jobs"
  "$py" -W error::RuntimeWarning -m d1_mac.eight_refine "$out/fit" --jobs "$jobs"
fi
if [[ "$mode" == train || "$mode" == audit ]]; then
  "$py" -W error::RuntimeWarning -m d1_mac.eight_audit "$out/audit" --weights "$src/fit/refined.npz" --jobs "$jobs"
  if [[ "$mode" == audit ]]; then exit 0; fi
fi
"$py" -m d1_mac.fetch_meshes
if [[ "$mode" == side ]]; then
  "$py" -m d1_mac.side_replay "$out/lateral" --html-only
  if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/lateral/D1-Side.html"; fi
  exit 0
fi
args=()
if [[ "$mode" != gif ]]; then
  args+=(--html-only)
elif [[ -z "${NODE_PATH:-}" && -d "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright" ]]; then
  export NODE_PATH="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
fi
"$py" -W error::RuntimeWarning -m d1_mac.eight_replay "$out/replay" \
  --weights "$src/fit/refined.npz" --audit "$src/audit" "${args[@]}"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Eight.html"; fi

#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py=.venv_mac/bin/python
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export MPLCONFIGDIR="$PWD/.mac-cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_timing.py" ]]; then
  echo '请按 d1_mac/TIMING.md 配置 Python，并更新相邻的 atec-robotics-projects。'
  exit 1
fi
out="mac_runs/timing-$(date +%Y%m%d-%H%M%S)-$$"
weights="d1_mac/results/timing/timing.npz"
"$py" -m d1_mac.fetch_assets
case "${1:-replay}" in
  train)
    "$py" -m d1_mac.timing_train "$out" --jobs "${2:-6}"
    weights="$out/initial_selection.npz"
    "$py" -m d1_mac.timing_check "$out/validation.csv" "$out/initial.npz" "$out"/policy-*.npz \
           --jobs "${2:-6}" --chosen "$weights"
    "$py" -m d1_mac.timing_train "$out/slow" --slow-from "$weights" --seed 75 --batch 32 \
           --updates 25 --jobs "${2:-6}"
    weights="$out/selected.npz"
    "$py" -m d1_mac.timing_check "$out/slow-validation.csv" "$out"/slow/policy-*.npz \
           --jobs "${2:-6}" --chosen "$weights" --slow
    ;;
  audit)
    "$py" -m d1_mac.timing_eval "$out" --weights "${3:-$weights}" --jobs "${2:-4}"
    "$py" -m d1_mac.timing_extra "$out" --weights "${3:-$weights}" --jobs "${2:-4}"
    echo "评测数据位于 $out"
    exit 0 ;;
  replay) ;;
  *) echo '可选参数为 replay、train 或 audit。'; exit 2 ;;
esac
"$py" -m d1_mac.fetch_meshes
"$py" -m d1_mac.timing_demo "$out" --weights "$weights"
"$py" -m d1_mac.mixed_view "$out/trace.json" "$out/D1.html"
echo "3D 回放位于 $out/D1.html"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/D1.html"; fi

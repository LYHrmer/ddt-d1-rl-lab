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
out="mac_runs/d435-$(date +%Y%m%d-%H%M%S)-$$"
jobs="${2:-4}"
weights="d1_mac/results/d435/timing.npz"
mode="${1:-fast}"
demo_args=()
"$py" -m d1_mac.fetch_assets
case "$mode" in
  fast|train-fast|audit-fast)
    demo_args=(--fast)
    weights="${3:-d1_mac/results/fast/timing.npz}"
    if [[ "$mode" == train-fast ]]; then
      "$py" -m d1_mac.timing_train "$out/train" --fast-from d1_mac/results/randomized/timing.npz \
        --seed 76421 --updates 40 --batch 30 --jobs "$jobs"
      "$py" -m d1_mac.fast_select "$out" --jobs "$jobs"
      "$py" -m d1_mac.fast_audit "$out/timing-stage" --weights "$out/ppo.npz" --jobs "$jobs"
      "$py" -m d1_mac.fast_gain "$out" --jobs "$jobs"
      weights="$out/timing.npz"
    fi
    if [[ "$mode" != fast ]]; then
      "$py" -m d1_mac.fast_audit "$out" --weights "$weights" --jobs "$jobs" --confirm
      echo "高速及中低速配对记录位于 $out"
      if [[ "$mode" == audit-fast ]]; then exit 0; fi
    fi
    ;;
  random|train-random|audit-random)
    demo_args=(--randomized)
    if [[ "$mode" == train-random ]]; then
      "$py" -m d1_mac.timing_train "$out/train" --random-from "$weights" \
        --seed 6157 --updates 60 --batch 32 --jobs "$jobs"
      "$py" -m d1_mac.random_select "$out" --jobs "$jobs"
      "$py" -m d1_mac.random_gain "$out" --jobs "$jobs"
      weights="$out/timing.npz"
    else
      weights="${3:-d1_mac/results/randomized/timing.npz}"
    fi
    if [[ "$mode" != random ]]; then
      "$py" -m d1_mac.random_audit "$out" --weights "$weights" --jobs "$jobs" --confirm
      echo "随机工况配对记录位于 $out"
      if [[ "$mode" == audit-random ]]; then exit 0; fi
    fi
    ;;
  train)
    "$py" -m d1_mac.timing_train "$out/train" --slow-from d1_mac/results/timing/timing.npz \
      --d435 --seed 435 --updates 20 --batch 24 --jobs "$jobs"
    weights="$out/timing.npz"
    "$py" -m d1_mac.timing_check "$out/validation.csv" "$out/train/initial.npz" \
      "$out"/train/policy-*.npz --slow --d435 --chosen "$weights" --jobs "$jobs"
    "$py" -m d1_mac.d435_run audit "$out" --weights "$weights" --jobs "$jobs"
    ;;
  audit)
    "$py" -m d1_mac.d435_run audit "$out" --weights "${3:-$weights}" --jobs "$jobs"
    echo "配对记录位于 $out"
    exit 0 ;;
  replay) ;;
  *) echo '可选参数为 fast、train-fast、audit-fast、random、train-random、audit-random、replay、train 或 audit。'; exit 2 ;;
esac
"$py" -m d1_mac.fetch_meshes
"$py" -m d1_mac.d435_run demo "$out" --weights "$weights" "${demo_args[@]}"
"$py" -m d1_mac.mixed_view "$out/trace.json" "$out/D1-D435.html"
echo "D435 深度与三维回放位于 $out/D1-D435.html"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/D1-D435.html"; fi

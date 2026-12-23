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
out="mac_runs/curriculum-$(date +%Y%m%d-%H%M%S)-$$"
source_dir="d1_mac/results/curriculum"
case "$mode" in
  train|audit|replay|gif) ;;
  *) echo '用法 ./run_curriculum.command [replay|train|audit|gif] [进程数]'; exit 2 ;;
esac
if [[ "$jobs" != [1-8] ]]; then echo '进程数应为 1 至 8'; exit 2; fi
"$py" -m d1_mac.fetch_assets
mkdir -p "$out"
echo "D1 地形课程输出目录 $out"
if [[ "$mode" == train ]]; then
  source_dir="$out"
  "$py" -W error::RuntimeWarning -m d1_mac.curriculum_train "$out/fit" --jobs "$jobs"
  "$py" -W error::RuntimeWarning -m d1_mac.curriculum_roads "$out/fit" --jobs "$jobs"
  "$py" -W error::RuntimeWarning -m d1_mac.curriculum_refine "$out/refine" --source "$out/fit/final.npz" --jobs "$jobs"
fi
weights="$source_dir/refine/final.npz"
if [[ "$mode" == train || "$mode" == audit ]]; then
  for step in audit atec verify; do
    "$py" -W error::RuntimeWarning -m "d1_mac.curriculum_${step}" "$out/$step" --weights "$weights" --jobs "$jobs"
  done
  "$py" -m d1_mac.curriculum_plot "$out"
  if [[ "$mode" == audit ]]; then exit 0; fi
fi
"$py" -m d1_mac.fetch_meshes
replay_args=()
if [[ "$mode" != gif ]]; then replay_args+=(--html-only); fi
"$py" -W error::RuntimeWarning -m d1_mac.curriculum_replay "$out/replay" --atec --weights "$weights" --audit "$source_dir/audit/terrain" "${replay_args[@]}"
echo "双车 3D 回放与高程图保存在 $out/replay/D1-Curriculum.html"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then
  open "$out/replay/D1-Curriculum.html"
fi

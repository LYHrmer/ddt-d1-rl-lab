#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py=.venv_mac/bin/python
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export MPLCONFIGDIR="$PWD/.mac-cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_sequence.py" ]]; then
  echo '请按 d1_mac/MIXED.md 安装运行环境并更新相邻的 atec-robotics-projects 仓库。'
  exit 1
fi
out="mac_runs/mixed-$(date +%Y%m%d-%H%M%S)-$$"
"$py" -m d1_mac.fetch_assets
case "${1:-replay}" in
  audit)
    "$py" -m d1_mac.mixed_eval "$out" --jobs "${2:-4}"
    echo "评测报告位于 $out/summary.json"
    exit 0 ;;
  replay) flags=() ;;
  stalled) flags=(--stalled) ;;
  *) echo '可选参数为 replay、stalled 或 audit。'; exit 2 ;;
esac
"$py" -m d1_mac.fetch_meshes
"$py" -m d1_mac.mixed "$out" "${flags[@]}"
"$py" -m d1_mac.mixed_view "$out/trace.json" "$out/D1.html"
echo "3D 回放位于 $out/D1.html"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/D1.html"; fi

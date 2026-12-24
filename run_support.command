#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py="${D1_PYTHON:-.venv_mac/bin/python}"
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export MPLCONFIGDIR="$PWD/.mac-cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mode="${1:-replay}"
jobs="${2:-6}"
case "$mode" in
  train|audit|replay|gif) ;;
  *) echo '用法 ./run_support.command [replay|train|audit|gif] [进程数]'; exit 2 ;;
esac
if [[ "$jobs" != [1-8] ]]; then echo '进程数应为 1 至 8'; exit 2; fi
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_timing.py" ]]; then
  echo '请按 d1_mac/D435.md 配置 Mac 环境与 ATEC_ROOT。'
  exit 1
fi
"$py" -m d1_mac.fetch_assets
out="$PWD/mac_runs/support-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$out"
echo "D1 承重切换与姿态恢复试验输出目录 $out"
if ! command -v node >/dev/null 2>&1; then
  echo '复现网页端轨迹需要 Node.js 22.18 或更新版本，请参阅 d1_mac/SUPPORT.md。'
  exit 1
fi
site="$out/site"
"$py" -m d1_mac.drive_build "$site"
if [[ "$mode" == train ]]; then
  "$py" -m d1_mac.support_train "$out/fit" --jobs "$jobs"
  export D1_SUPPORT_POLICY="$out/fit/policy.json"
fi
if [[ "$mode" == train || "$mode" == audit ]]; then
  "$py" -m d1_mac.sprint_audit "$out/sprint.json"
  "$py" -m d1_mac.support_audit "$out/audit.json" --jobs "$jobs"
  node d1_mac/test_drive_sprint.mjs "$site" > "$out/web-speed.json"
  "$py" -m d1_mac.web_support "$site" --jobs 3 --out "$out/web.json"
  "$py" -m d1_mac.support_speed "$site" "$out/approach.json" --jobs "$jobs"
  if [[ "$mode" == audit ]]; then exit 0; fi
fi
"$py" -m d1_mac.fetch_meshes
args=()
if [[ "$mode" != gif ]]; then
  args+=(--html-only)
elif [[ -z "${NODE_PATH:-}" && -d "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright" ]]; then
  export NODE_PATH="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
fi
"$py" -m d1_mac.support_replay "$out/replay" --site "$site" "${args[@]}"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Support.html"; fi

#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
py="${D1_PYTHON:-.venv_mac/bin/python}"
export ATEC_ROOT="${ATEC_ROOT:-$PWD/../atec-robotics-projects}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -x "$py" || ! -f "$ATEC_ROOT/task_a/tools/d1g2_taska_timing.py" ]]; then
  echo '请按 d1_mac/DRIVE_WEB.md 配置 Mac 环境与 ATEC_ROOT。'
  exit 1
fi
"$py" -m d1_mac.fetch_assets
"$py" -m d1_mac.fetch_meshes
args=()
if [[ -n "${D1_DRIVE_ROUTE:-}" ]]; then
  args+=(--route "$D1_DRIVE_ROUTE")
fi
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then
  args+=(--open)
fi
echo '等待 D1 驾驶页载入，按 Ctrl+C 退出服务。'
exec "$py" -m d1_mac.drive_server --port "${D1_DRIVE_PORT:-7860}" "${args[@]}"

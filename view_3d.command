#!/bin/zsh
set -eu
cd "$(dirname "$0")"
dest=${1:-}
if [[ -z "$dest" ]]; then
  for candidate in mac_runs/*/summary.json(Nom); do
    if [[ -f "${candidate:h}/after.zip" && -f "${candidate:h}/before.zip" ]]; then
      dest="${candidate:h}"
      break
    fi
  done
fi
if [[ ! -x .venv_mac/bin/python ]]; then
  echo '缺少 .venv_mac 环境。请查看 d1_mac/README.md。'
  exit 1
fi
if [[ ! -f "$dest/summary.json" ]]; then
  echo '请先运行 run_mac.command，并将该次本地结果目录作为参数传入。'
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv_mac/bin/python -m d1_mac.fetch_assets
.venv_mac/bin/python -m d1_mac.fetch_meshes
.venv_mac/bin/python -m d1_mac.view3d "$dest"
open "$dest/replay3d.html"

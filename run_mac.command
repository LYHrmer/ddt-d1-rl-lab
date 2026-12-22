#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv_mac/bin/python ]]; then
  echo '缺少 .venv_mac 环境。请按 d1_mac/README.md 的说明创建。'
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mac-cache"
.venv_mac/bin/python -m d1_mac.fetch_assets
exec .venv_mac/bin/python -u -m d1_mac.train "$@"

#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
exec ./run_d435.command confidence

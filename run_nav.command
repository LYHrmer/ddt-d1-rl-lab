#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
export D1_DRIVE_ROUTE=nav D1_DRIVE_PORT="${D1_DRIVE_PORT:-0}"
exec ./run_drive_web.command

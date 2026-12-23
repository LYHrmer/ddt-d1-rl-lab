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
mode="${1:-pace}"
demo_args=()
"$py" -m d1_mac.fetch_assets
case "$mode" in
  confidence|audit-confidence|train-confidence)
    weights="${3:-d1_mac/results/confidence/fit/final.npz}"
    if [[ "$mode" == train-confidence ]]; then
      "$py" -W error::RuntimeWarning -m d1_mac.confidence_train "$out/fit" --jobs "$jobs"
      "$py" -m d1_mac.confidence_select "$out/fit" --jobs "$jobs"
      weights="$out/fit/final.npz"
    fi
    if [[ "$mode" != confidence ]]; then
      "$py" -m d1_mac.confidence_holdout "$out/holdout" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.confidence_audit "$out/audit" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.confidence_plot "$out/audit"
      "$py" -m d1_mac.confidence_plot "$out/holdout"
      "$py" -m d1_mac.confidence_trace "$out/trace" --weights "$weights"
      "$py" -m d1_mac.confidence_controls "$out/trace" --weights "$weights" --jobs "$jobs"
      echo "前后轴承重、净空和推进测量位于 $out"
      if [[ "$mode" == audit-confidence ]]; then exit 0; fi
    fi
    "$py" -m d1_mac.fetch_meshes
    "$py" -m d1_mac.confidence_replay "$out/replay" --weights "$weights"
    echo "D1 新旧策略 #6350 双车回放位于 $out/replay/D1-Confidence.html"
    if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Confidence.html"; fi
    exit 0 ;;
  transfer|audit-transfer|train-transfer)
    weights="${3:-d1_mac/results/transfer/fit/final.npz}"
    if [[ "$mode" == train-transfer ]]; then
      "$py" -W error::RuntimeWarning -m d1_mac.transfer_train "$out/fit" --jobs "$jobs"
      "$py" -W error::RuntimeWarning -m d1_mac.transfer_select "$out/fit" --jobs "$jobs"
      weights="$out/fit/final.npz"
    fi
    if [[ "$mode" != transfer ]]; then
      "$py" -m d1_mac.transfer_audit "$out/audit" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.transfer_plot "$out/audit"
      "$py" -m d1_mac.transfer_trace "$out/trace" --weights "$weights"
      "$py" -m d1_mac.transfer_controls "$out/trace" --weights "$weights" --jobs "$jobs"
      echo "前后轴承重、净空和推进测量位于 $out"
      if [[ "$mode" == audit-transfer ]]; then exit 0; fi
    fi
    "$py" -m d1_mac.fetch_meshes
    "$py" -m d1_mac.transfer_replay "$out/replay" --weights "$weights"
    echo "D1 新旧策略 #6082 双车回放位于 $out/replay/D1-Transfer.html"
    if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Transfer.html"; fi
    exit 0 ;;
  robust|robust-regression|audit-robust|train-robust)
    weights="${3:-d1_mac/results/robust/fit/final.npz}"
    if [[ "$mode" == train-robust ]]; then
      "$py" -W error::RuntimeWarning -m d1_mac.robust_train "$out/fit" --jobs "$jobs"
      "$py" -W error::RuntimeWarning -m d1_mac.robust_select "$out/fit" --jobs "$jobs"
      weights="$out/fit/final.npz"
    fi
    if [[ "$mode" == robust-regression ]]; then
      demo_args=(--cases d1_mac/results/robust/regression.json)
    elif [[ "$mode" != robust ]]; then
      "$py" -m d1_mac.robust_audit "$out/audit" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.robust_control "$out/audit" --jobs "$jobs"
      "$py" -m d1_mac.robust_plot "$out/audit"
      echo "配对评估、控制组和统计图位于 $out/audit"
      if [[ "$mode" == audit-robust ]]; then exit 0; fi
    fi
    "$py" -m d1_mac.fetch_meshes
    "$py" -m d1_mac.robust_replay "$out/replay" --weights "$weights" "${demo_args[@]}"
    echo "抗干扰训练和上轮高程策略的双车回放位于 $out/replay/D1-Robust.html"
    if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Robust.html"; fi
    exit 0 ;;
  elevation|audit-elevation|train-elevation)
    weights="${3:-d1_mac/results/elevation/fit/elevation.npz}"
    if [[ "$mode" == train-elevation ]]; then
      "$py" -m d1_mac.elevation_train "$out/fit" --jobs "$jobs"
      weights="$out/fit/elevation.npz"
    fi
    if [[ "$mode" != elevation ]]; then
      "$py" -m d1_mac.elevation_check "$out/check"
      "$py" -m d1_mac.elevation_plot "$out/check"
      "$py" -m d1_mac.elevation_audit "$out/audit" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.elevation_local "$out/audit" --weights "$weights" --jobs "$jobs"
      echo "感知校验和三组策略对比位于 $out"
      if [[ "$mode" == audit-elevation ]]; then exit 0; fi
    fi
    "$py" -m d1_mac.elevation_view "$out/replay" --weights "$weights"
    echo "局部高程地图和动作回放位于 $out/replay/D1-Elevation.html"
    if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/replay/D1-Elevation.html"; fi
    exit 0 ;;
  drive|audit-drive|train-drive)
    weights="${3:-d1_mac/results/drive/drive.npz}"
    cases="${4:-d1_mac/results/drive/cases.json}"
    if [[ "$mode" == train-drive ]]; then
      "$py" -m d1_mac.drive_train "$out/train" --jobs "$jobs"
      "$py" -m d1_mac.drive_select "$out" --jobs "$jobs"
      weights="$out/drive.npz"
    fi
    if [[ "$mode" != drive ]]; then
      "$py" -m d1_mac.drive_diagnose "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.drive_audit "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.drive_plot "$out"
      "$py" -m d1_mac.drive_speed "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.balance_load "$out" --drive --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.drive_window "$out"
      "$py" -m d1_mac.drive_audit "$out/regression" --regression --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.drive_stall "$out" --weights "$weights" --jobs "$jobs"
      cases="$out/cases.json"
      echo "轮速、承重、推进轨迹和历史回归位于 $out"
      if [[ "$mode" == audit-drive ]]; then exit 0; fi
    fi
    demo_args=(--drive "$cases")
    ;;
  balance|balance-slowdown|audit-balance|train-balance)
    weights="${3:-d1_mac/results/balance/balance.npz}"
    cases="d1_mac/results/balance/cases.json"
    if [[ "$mode" == train-balance ]]; then
      "$py" -m d1_mac.balance_train "$out/train" --jobs "$jobs"
      "$py" -m d1_mac.balance_select "$out" --jobs "$jobs"
      weights="$out/balance.npz"
    fi
    if [[ "$mode" == balance-slowdown ]]; then
      cases="d1_mac/results/balance/slowdown.json"
    elif [[ "$mode" != balance ]]; then
      baseline=d1_mac/results/advance/advance.npz
      "$py" -m d1_mac.advance_diagnose "$out/neighborhood.csv" --baseline "$baseline" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.advance_diagnose "$out/exact.csv" --exact --baseline "$baseline" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.balance_audit "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.balance_diagnose "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.balance_plot "$out"
      "$py" -m d1_mac.balance_load "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.balance_audit "$out/regression" --regression --weights "$weights" --jobs "$jobs"
      cases="$out/cases.json"
      echo "前后轮支撑、速度波动、俯仰与历史回归位于 $out"
      if [[ "$mode" == audit-balance ]]; then exit 0; fi
    fi
    demo_args=(--balance "$cases")
    ;;
  advance|audit-advance|train-advance)
    weights="${3:-d1_mac/results/advance/advance.npz}"
    if [[ "$mode" == train-advance ]]; then
      "$py" -m d1_mac.advance_train "$out/train" --jobs "$jobs"
      "$py" -m d1_mac.advance_select "$out" --jobs "$jobs"
      weights="$out/advance.npz"
    fi
    if [[ "$mode" != advance ]]; then
      "$py" -m d1_mac.advance_diagnose "$out/neighborhood.csv" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.advance_diagnose "$out/exact.csv" --exact --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.advance_audit "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.advance_plot "$out"
      "$py" -m d1_mac.advance_audit "$out/regression" --regression --weights "$weights" --jobs "$jobs"
      echo "水平位移、低速支撑、独立测速与历史回归位于 $out"
      if [[ "$mode" == audit-advance ]]; then exit 0; fi
    fi
    demo_args=(--advance)
    ;;
  smooth|audit-smooth|train-smooth)
    weights="${3:-d1_mac/results/smooth/smooth.npz}"
    cases="d1_mac/results/smooth/cases.json"
    if [[ "$mode" == train-smooth ]]; then
      "$py" -m d1_mac.smooth_train "$out/train" --jobs "$jobs"
      "$py" -m d1_mac.smooth_select "$out" --jobs "$jobs"
      weights="$out/smooth.npz"
    fi
    if [[ "$mode" != smooth ]]; then
      "$py" -m d1_mac.smooth_audit "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.smooth_audit "$out/regression" --regression --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.smooth_plot "$out"
      cases="$out/cases.json"
      echo "俯仰、车速波动与后轮过沿净空对测位于 $out"
      if [[ "$mode" == audit-smooth ]]; then exit 0; fi
    fi
    demo_args=(--smooth "$cases")
    ;;
  split|audit-split|train-split)
    weights="${3:-d1_mac/results/split/guard/split.npz}"
    cases="d1_mac/results/split/cases.json"
    if [[ "$mode" == train-split ]]; then
      "$py" -m d1_mac.split_train "$out/train" --jobs "$jobs"
      "$py" -m d1_mac.split_select "$out" --jobs "$jobs"
      "$py" -m d1_mac.split_guard "$out" --jobs "$jobs"
      weights="$out/guard/split.npz"
    fi
    if [[ "$mode" != split ]]; then
      "$py" -m d1_mac.split_audit "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.split_audit "$out/regression" --regression --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.split_plot "$out"
      cases="$out/cases.json"
      echo "分速段评测、竖直支撑冲量和历史回归位于 $out"
      if [[ "$mode" == audit-split ]]; then exit 0; fi
    fi
    demo_args=(--split "$cases")
    ;;
  ablation|audit-ablation|train-ablation)
    source_dir="${3:-d1_mac/results/ablation}"
    if [[ "$mode" == train-ablation ]]; then
      "$py" -m d1_mac.ablation_train "$out/train" --jobs "$jobs"
      "$py" -m d1_mac.ablation_eval "$out" --jobs "$jobs"
      source_dir="$out"
    elif [[ "$mode" == audit-ablation ]]; then
      mkdir -p "$out"
      cp -R "$source_dir/weights" "$source_dir/selection.json" "$out/"
      "$py" -m d1_mac.ablation_eval "$out" --jobs "$jobs" --mode audit
      echo "六项消融的独立评测位于 $out"
      exit 0
    fi
    demo_args=(--ablation "$source_dir/replay.json")
    ;;
  pace|audit-pace|train-pace)
    demo_args=(--pace)
    weights="${3:-d1_mac/results/pace/pace.npz}"
    if [[ "$mode" == train-pace ]]; then
      "$py" -m d1_mac.pace_train "$out/train" --jobs "$jobs" --updates 80
      "$py" -m d1_mac.pace_select "$out" --jobs "$jobs"
      "$py" -m d1_mac.pace_train "$out/refine/train" --jobs "$jobs" --updates 56 --resume "$out/train/policy-080.npz"
      "$py" -m d1_mac.pace_select "$out/refine" --jobs "$jobs"
      "$py" -m d1_mac.pace_freeze "$out" --jobs "$jobs"
      weights="$out/pace.npz"
    fi
    if [[ "$mode" != pace ]]; then
      "$py" -m d1_mac.pace_audit "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.pace_audit "$out/regression" --regression --weights "$weights" --jobs "$jobs"
      echo "速度跟踪、主动抬腿和过沿前冲量配对评测位于 $out"
      if [[ "$mode" == audit-pace ]]; then exit 0; fi
    fi
    ;;
  clearance|audit-clearance|train-clearance)
    demo_args=(--clearance)
    weights="${3:-d1_mac/results/clearance/joint.npz}"
    if [[ "$mode" == train-clearance ]]; then
      "$py" -m d1_mac.clear_train "$out/train" --jobs "$jobs"
      "$py" -m d1_mac.clear_select "$out" --jobs "$jobs"
      weights="$out/joint.npz"
    fi
    if [[ "$mode" != clearance ]]; then
      "$py" -m d1_mac.clear_audit "$out/regression" --regression --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.clear_audit "$out" --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.clear_ablation "$out" --weights "$weights" --jobs "$jobs"
      echo "台沿净空、承重与姿态配对记录位于 $out"
      if [[ "$mode" == audit-clearance ]]; then exit 0; fi
    fi
    ;;
  control-height)
    if [[ -z "${3:-}" || ! -f "$3/selection.json" ]]; then
      echo '第三个参数需要指定已有的 train-height 运行目录。'
      exit 2
    fi
    out="$3"
    if [[ ! -f "$out/control/training.json" ]]; then
      "$py" -m d1_mac.timing_train "$out/control" --fast-from d1_mac/results/fast/timing.npz \
        --seed 83501 --updates 40 --batch 30 --jobs "$jobs"
    fi
    "$py" -m d1_mac.height_ablation "$out" --jobs "$jobs"
    echo "同种子奖励对照记录位于 $out/ablation.json"
    exit 0 ;;
  height|train-height|audit-height)
    demo_args=(--height)
    weights="${3:-d1_mac/results/height/timing.npz}"
    if [[ "$mode" == train-height ]]; then
      "$py" -m d1_mac.timing_train "$out/train" --height-from d1_mac/results/fast/timing.npz \
        --seed 83501 --updates 40 --batch 30 --jobs "$jobs"
      "$py" -m d1_mac.height_select "$out" --jobs "$jobs"
      "$py" -m d1_mac.height_gain "$out" --jobs "$jobs"
      weights="$out/timing.npz"
    fi
    if [[ "$mode" != height ]]; then
      "$py" -m d1_mac.height_audit "$out/history" --history-only --weights "$weights" --jobs "$jobs"
      "$py" -m d1_mac.height_audit "$out" --fresh-only --weights "$weights" --jobs "$jobs"
      echo "第二、三级后轮抬升高度配对记录位于 $out"
      if [[ "$mode" == audit-height ]]; then exit 0; fi
    fi
    ;;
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
  *) echo '可选参数为 confidence、train-confidence、audit-confidence、transfer、train-transfer、audit-transfer、robust、robust-regression、train-robust、audit-robust、elevation、train-elevation、audit-elevation、drive、train-drive、audit-drive、balance、balance-slowdown、train-balance、audit-balance、advance、train-advance、audit-advance、smooth、train-smooth、audit-smooth、split、train-split、audit-split、ablation、train-ablation、audit-ablation、pace、train-pace、audit-pace、clearance、train-clearance、audit-clearance、height、train-height、audit-height、control-height、fast、train-fast、audit-fast、random、train-random、audit-random、replay、train 或 audit。'; exit 2 ;;
esac
"$py" -m d1_mac.fetch_meshes
if [[ "$mode" != ablation && "$mode" != train-ablation ]]; then
  demo_args+=(--weights "$weights")
fi
"$py" -m d1_mac.d435_run demo "$out" "${demo_args[@]}"
"$py" -m d1_mac.mixed_view "$out/trace.json" "$out/D1-D435.html"
echo "D435 深度与三维回放位于 $out/D1-D435.html"
if [[ "${D1_NO_OPEN:-0}" != 1 ]]; then open "$out/D1-D435.html"; fi

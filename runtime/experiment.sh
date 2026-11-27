#!/usr/bin/env bash
# 按发布版训练转笔和方块，各自评估官方权重与本次自训权重。
set -euo pipefail
source "$(dirname "$0")/environment.sh"
: "${CUDA_VISIBLE_DEVICES:?请指定一张 CUDA 卡}"
if [[ ! -x "$repro_python" ]] ||
   [[ ! -s "$repro_data/setup/locked-environment.ready" ]]; then
  printf '请先按 README 准备数据、下载权重并安装依赖。\n' >&2
  exit 1
fi

workflow="$repro_data/workflow"
mkdir -p "$workflow"
exec 9>"$workflow/experiment.lock"
flock -n 9 || { echo "复现实验已在运行" >&2; exit 1; }
printf '%s\n' "$$" > "$workflow/pid"
stage=initializing
trap 'code=$?; printf "%s\t%s\t%s\n" "$(date -Is)" "$stage" "$code" > "$workflow/exit.tsv"' EXIT

run_stage() {
  stage="$1"
  shift
  printf '%s\t%s\tstart\n' "$(date -Is)" "$stage" >> "$workflow/stages.tsv"
  local code
  if "$@" > "$workflow/$stage.log" 2>&1; then
    printf '%s\t%s\tcomplete\n' "$(date -Is)" "$stage" >> "$workflow/stages.tsv"
  else
    code=$?
    printf '%s\t%s\tfailed %s\n' "$(date -Is)" "$stage" "$code" >> "$workflow/stages.tsv"
    return "$code"
  fi
}

status=0
for task in hand2-pen-spin hand2-reorient; do
  configure_task "$task"
  out="$repro_data/runs/$task"
  result="$repro_data/results/$task"
  if ! run_stage "smoke-$task" bash "$repro_code/runtime/run.sh" "$task" "$repro_data/smoke/$task" --smoke ||
     ! run_stage "official-$task" bash "$repro_code/evaluation/run.sh" "$task" official \
       "$repro_data/official-checkpoints/$task.pt" "$result/official" ||
     ! run_stage "train-$task" bash "$repro_code/runtime/run.sh" "$task" "$out" ||
     ! run_stage "retrained-$task" bash "$repro_code/evaluation/run.sh" "$task" retrained \
       "$out/model_final.pt" "$result/retrained" ||
     ! run_stage "compare-$task" "$repro_python" "$repro_code/evaluation/compare.py" \
       --official "$result/official" --retrained "$result/retrained" --output "$result/comparison"; then
    status=1
  fi
done
if [[ $status -ne 0 ]]; then
  stage=training-or-evaluation-failed
  exit "$status"
fi
for task in hand2-pen-spin hand2-reorient; do
  result="$repro_data/results/$task"
  run_stage "render-$task" "$repro_python" "$repro_code/evaluation/render_pair.py" \
    --official "$result/official" --retrained "$result/retrained" --output "$result/replay"
done
run_stage report "$repro_python" "$repro_code/report/build_report.py" --markdown-only \
  --root "$repro_data" --output "$repro_data/report"
stage=complete

#!/usr/bin/env bash
# 运行一项任务。CUDA_VISIBLE_DEVICES 在 launcher 外指定。
set -euo pipefail
source "$(dirname "$0")/environment.sh"
task=${1:?请指定任务}
out=${2:?请指定新输出目录}
shift 2
: "${CUDA_VISIBLE_DEVICES:?请指定一张 CUDA 卡}"
configure_task "$task"
official="$repro_data/official-checkpoints/$task.pt"
if [[ "$task" == hand2-reorient ]]; then
  official="$repro_data/official-checkpoints/hand2-reorient-v1.pt"
fi
"$repro_python" "$repro_code/runtime/train.py" --task "$task" \
  --output "$out" --official "$official" \
  --clips "$clips_root" --source-commit "$source_commit" "$@"

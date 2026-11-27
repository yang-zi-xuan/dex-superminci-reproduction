#!/usr/bin/env bash
# 用同一套发布源码和锁定依赖，单独重载一项任务的一种策略。
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/../runtime/environment.sh"
task="${1:?hand2-reorient or hand2-pen-spin}"
label="${2:?official or retrained}"
checkpoint="${3:?path to trusted checkpoint}"
output="${4:?new evaluation output directory}"
: "${CUDA_VISIBLE_DEVICES:?select a single GPU}"
configure_task "$task"
exec "$repro_python" "$here/evaluate.py" --task "$task" --label "$label" --checkpoint "$checkpoint" \
  --clips "$clips_root" --output "$output" --record

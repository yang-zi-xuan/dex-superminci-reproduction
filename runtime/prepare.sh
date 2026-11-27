#!/usr/bin/env bash
# 从公开上游获取固定版本，并在同一份可执行源码中加入课程中文注释。
set -euo pipefail
source "$(dirname "$0")/environment.sh"
exec python3 "$repro_code/runtime/prepare_inputs.py" --destination "$repro_data" --clips "$clips_root"

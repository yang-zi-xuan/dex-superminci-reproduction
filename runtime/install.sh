#!/usr/bin/env bash
# uv 使用仓库锁文件解析依赖，不改写原工程环境。
set -euo pipefail
source "$(dirname "$0")/environment.sh"
: "${UV:=uv}"
source="$repro_data/source/9d70d455"
if [[ ! -f "$source/uv.lock" ]]; then
  printf '请先运行 bash runtime/prepare.sh 准备转笔源码和数据。\n' >&2
  exit 1
fi
export UV_CACHE_DIR="$repro_data/cache/uv" UV_PROJECT_ENVIRONMENT="$repro_data/env"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=12
mkdir -p "$repro_data/setup" "$UV_CACHE_DIR"
trap 'code=$?; if [[ $code -ne 0 ]]; then printf "%s\t%s\n" "$(date -Is)" "$code" > "$repro_data/setup/locked-environment.failed"; fi' EXIT
cd "$source"
"$UV" sync --frozen --python "${REPRO_BASE_PYTHON:-3.11}"
"$repro_python" -c 'import torch,numpy,tensordict,mjlab,mujoco,warp; print(torch.__version__,numpy.__version__,tensordict.__version__,mujoco.__version__,warp.__version__)'
"$UV" pip freeze --python "$repro_python" > "$repro_data/setup/packages.txt"
date -Is > "$repro_data/setup/locked-environment.ready"

#!/usr/bin/env bash
# 训练和评估共用发布版锁定依赖，导入各任务实际对应的发布源码。
set -euo pipefail

repro_code=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
repro_data=${REPRO_DATA:-$repro_code/.work}
repro_python="$repro_data/env/bin/python"
clips_root=${PEN_CLIPS:-$repro_data/assets/clips}

configure_task() {
  local source
  case "$1" in
    hand2-reorient)
      source_commit=1fe2d744892debd05f6eb8034509cb5873f14ff1
      source="$repro_code/source/1fe2d744"
      ;;
    hand2-pen-spin)
      source_commit=9d70d45501b82ddf0a2d715c05e1d2f3db271979
      source="$repro_data/source/9d70d455"
      ;;
    *) echo "未知任务 $1" >&2; return 2 ;;
  esac
  if [[ ! -d "$source/src/dex_supermimic" ]]; then
    printf '源码目录缺失 %s，请按 README 准备复现环境。\n' "$source" >&2
    return 1
  fi
  export PYTHONPATH="$source/src:$source/packages/wuji-description/src"
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  export MUJOCO_GL=egl WANDB_MODE=disabled OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4
  export XDG_CACHE_HOME="$repro_data/cache" WARP_CACHE_PATH="$repro_data/cache/warp"
  export TORCHINDUCTOR_CACHE_DIR="$repro_data/cache/inductor" TRITON_CACHE_DIR="$repro_data/cache/triton"
  export CUDA_CACHE_PATH="$repro_data/cache/cuda" MPLCONFIGDIR="$repro_data/cache/matplotlib"
  mkdir -p "$repro_data/cache"
}

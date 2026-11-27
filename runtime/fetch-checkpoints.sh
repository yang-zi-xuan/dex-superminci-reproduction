#!/usr/bin/env bash
# 下载上游发布文件；下载中断不会覆盖已可用的文件。
set -euo pipefail
source "$(dirname "$0")/environment.sh"
weights="$repro_data/official-checkpoints"
mkdir -p "$weights"
release=https://github.com/CumulusAlpha/Dex-Supermimic/releases/download

fetch() {
  local expected=$1 target="$weights/$2" url="$release/$3"
  if [[ -f "$target" ]] && printf '%s  %s\n' "$expected" "$target" | sha256sum -c --status; then
    return
  fi
  curl --fail --location --retry 3 "$url" -o "$target.part"
  printf '%s  %s\n' "$expected" "$target.part" | sha256sum -c
  mv "$target.part" "$target"
}

fetch 1a057c321872e6c73b62a92ee62f6f5d2c447fa2b7685d89e1129c348be61fdc \
  hand2-reorient-v1.pt pretrained-wuji-v1/model_8000.pt
fetch 269144cc63858d04730f89a856ccadbc9a8a9a7a7961a21f993ff5aee03f1497 \
  hand2-reorient.pt pretrained-wuji-v2/model_hand2_reorient_8000.pt
fetch 195dfd8aad944cd2c61e26fae7b899ce1c8a1a6db7231af127dc83084d5c8d7a \
  hand2-pen-spin.pt pretrained-wuji-v2/model_hand2_pen_spin_8000.pt

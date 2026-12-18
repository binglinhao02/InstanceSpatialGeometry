#!/usr/bin/env bash
# Evaluate an existing segmentation checkpoint on one physical GPU.
set -euo pipefail

usage() {
  echo "Usage: $0 CONFIG CHECKPOINT [VISUALIZATION_DIR]" >&2
  echo "Set GPU_ID (default: 0) to select a physical GPU." >&2
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage
  exit 2
fi

caller_dir=$(pwd)
repository_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Normalize separators, expand a leading ~/, and strip trailing slashes
# (preserving the root path "/").
normalize_path() {
  local p=$1
  p=${p//\\//}
  if [[ "$p" == "~" ]]; then
    p=$HOME
  elif [[ "$p" == "~/"* ]]; then
    p="$HOME/${p#\~/}"
  fi
  while [[ "$p" == */ && "$p" != "/" ]]; do
    p=${p%/}
  done
  printf '%s' "$p"
}

resolve_file() {
  local raw=$1
  local label=$2
  local p
  p=$(normalize_path "$raw")

  if [[ -z "$p" ]]; then
    echo "$label path is empty." >&2
    exit 2
  fi

  if [[ "$p" != /* ]]; then
    if [[ -e "$caller_dir/$p" ]]; then
      p="$caller_dir/$p"
    elif [[ -e "$repository_dir/$p" ]]; then
      p="$repository_dir/$p"
    fi
  fi

  if [[ -d "$p" ]]; then
    echo "$label must be a file, got directory: $p" >&2
    exit 2
  fi
  if [[ ! -f "$p" ]]; then
    echo "$label not found: $raw" >&2
    exit 2
  fi

  printf '%s' "$p"
}

config_path=$(resolve_file "$1" "Config")
checkpoint_path=$(resolve_file "$2" "Checkpoint")
gpu_id=${GPU_ID:-0}

test_command=(python tools/test.py "$config_path" "$checkpoint_path" --eval mIoU)

if [[ $# -eq 3 ]]; then
  vis_dir=$(normalize_path "$3")
  if [[ -z "$vis_dir" ]]; then
    echo "Visualization directory path is empty." >&2
    exit 2
  fi
  if [[ "$vis_dir" != /* ]]; then
    vis_dir="$caller_dir/$vis_dir"
  fi
  test_command+=(--show-dir "$vis_dir")
fi

cd "$repository_dir"
CUDA_VISIBLE_DEVICES="$gpu_id" "${test_command[@]}"

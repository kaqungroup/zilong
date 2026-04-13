#!/usr/bin/env bash

set -euo pipefail

# models
# - /mnt/data/gguf/Qwen3-235B-A22B-Q4_K_M.gguf
# - /mnt/data/gguf/Qwen3-Next-80B-A3B-Instruct-Q8_0.gguf

export ZILONG_DEBUG=1

model="/mnt/data/gguf/Qwen3-Next-80B-A3B-Instruct-Q8_0.gguf"

zilong --model $model \
    --seed 0 \
    --ctx-size 4096 \
    --api-key sk-1234

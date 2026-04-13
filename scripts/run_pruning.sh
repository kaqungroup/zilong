#!/bin/bash
set -e

MODEL_NAME="Qwen3-235B-A22B-Q4_K_M"
MODEL_IN="/mnt/data/gguf/${MODEL_NAME}.gguf"
TYPE="code"
REPORT_DIR="benchmark/prune/profiling_reports/Qwen3-235B-A22B/${TYPE}"

coverages=(95 90 85 80)

for cov in "${coverages[@]}"; do
    echo "Pruning with coverage ${cov}%..."
    uv run python -m zilong.pruner "$MODEL_IN" \
        --report-dir "$REPORT_DIR" \
        --coverage "$cov" \
        --output "/mnt/data/gguf/${MODEL_NAME}-pruned_${TYPE}_cov${cov}.gguf"
    echo "----------------------------------------"
done

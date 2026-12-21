#!/usr/bin/env bash
# Preserve the original single-dataset example and its smaller batch sizes.
set -euo pipefail
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
export TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-32}"
export CHRONOS_BATCH_SIZE="${CHRONOS_BATCH_SIZE:-128}"
export ADAPTER_BATCH_SIZE="${ADAPTER_BATCH_SIZE:-4}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/train.sh" ETTh2 "$@"

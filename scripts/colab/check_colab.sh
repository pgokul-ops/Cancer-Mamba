#!/usr/bin/env bash
# Non-billable Colab CLI status check (version, auth, compute-unit balance, active sessions).
set -euo pipefail
AUTH="${COLAB_AUTH:-adc}"
echo "=== Colab CLI Version ==="
colab version
echo "=== Compute-Unit Balance ==="
colab --auth "${AUTH}" usage
echo "=== Active Sessions ==="
colab --auth "${AUTH}" sessions


#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================"
echo "Running SefMIC pipeline: train -> test -> export"
echo "============================================================"

bash "${SCRIPT_DIR}/01_train.sh"
bash "${SCRIPT_DIR}/02_test.sh"
bash "${SCRIPT_DIR}/03_export.sh"

echo "============================================================"
echo "The complete SefMIC pipeline finished successfully."
echo "============================================================"

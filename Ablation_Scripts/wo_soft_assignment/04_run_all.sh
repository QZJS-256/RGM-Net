#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${SCRIPT_DIR}/01_train.sh"
bash "${SCRIPT_DIR}/02_test.sh"
bash "${SCRIPT_DIR}/03_export.sh"
echo "[OK] Complete ablation pipeline finished."

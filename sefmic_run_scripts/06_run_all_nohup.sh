#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

prepare_output_dirs
RUN_ID="$(timestamp)"
LAUNCHER_LOG="${LOG_ROOT}/pipeline_launcher_${RUN_ID}.log"
PID_FILE="${LOG_ROOT}/pipeline_${RUN_ID}.pid"

nohup bash "${SCRIPT_DIR}/04_run_all.sh" > "${LAUNCHER_LOG}" 2>&1 &
PID=$!
echo "${PID}" > "${PID_FILE}"

echo "SefMIC pipeline started in the background."
echo "PID          : ${PID}"
echo "Launcher log : ${LAUNCHER_LOG}"
echo "PID file     : ${PID_FILE}"
echo
echo "Monitor with:"
echo "  tail -f ${LAUNCHER_LOG}"
echo
echo "Stop with:"
echo "  kill ${PID}"

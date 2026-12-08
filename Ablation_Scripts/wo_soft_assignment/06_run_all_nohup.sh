#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

prepare_output_dirs
RUN_ID="$(timestamp)"
LAUNCHER_LOG="${LOG_ROOT}/pipeline_launcher_${RUN_ID}.log"
PID_FILE="${LOG_ROOT}/pipeline_${RUN_ID}.pid"

nohup bash "${SCRIPT_DIR}/04_run_all.sh" > "${LAUNCHER_LOG}" 2>&1 &
PID=$!
echo "${PID}" > "${PID_FILE}"

echo "Ablation pipeline started in the background."
echo "Experiment    : ${ABLATION_NAME}"
echo "PID           : ${PID}"
echo "Launcher log  : ${LAUNCHER_LOG}"
echo "PID file      : ${PID_FILE}"
echo
echo "Real-time log is shown below."
echo "Press Ctrl+C to stop viewing the log; the background experiment continues."
echo

for _ in {1..30}; do
    [[ -f "${LAUNCHER_LOG}" ]] && break
    sleep 1
done

trap 'echo; echo "Stopped viewing log. Background experiment is still running."; exit 0' INT TERM
tail -n 50 -F "${LAUNCHER_LOG}"

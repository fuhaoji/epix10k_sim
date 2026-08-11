#!/bin/bash
#SBATCH --account=lcls:prjuedepix26
#SBATCH --partition=milano
#SBATCH --qos=normal
#
#SBATCH --job-name=ePix_sims
#SBATCH --output=logs/sim-%A_%a.out
#SBATCH --error=logs/sim-%A_%a.err
#
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20          # ← up from 1
#SBATCH --mem-per-cpu=2g            # 2g × 20 = 40g per task; adjust if sims need more/less
#
#SBATCH --time=0-08:00:00
#SBATCH --array=0-99                # 100 tasks × 20 sub-workers = 2000 parallel sims
#
##SBATCH --constraint=OS_VER:8.6

set -uo pipefail

# ---------------------------------------------------------------------------
N_CONFIGS="${N_CONFIGS:-1840}"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-450}"
WORKERS_PER_TASK="${WORKERS_PER_TASK:-20}"   # ← must match --cpus-per-task
# ---------------------------------------------------------------------------

export SCRATCH_DIR="${SCRATCH_DIR:-/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv}"
export PROJECT_DIR="${PROJECT_DIR:-$HOME/SULI2026/ePix_Simulation/Data_Generation}"
export BUILD_DIR="${BUILD_DIR:-${PROJECT_DIR}/build}"
export OUTPUT_DIR="${OUTPUT_DIR:-${SCRATCH_DIR}/outputs/08072026-dense}"
export META_DIR="${META_DIR:-${OUTPUT_DIR}}"
export SHOT_DIR="${SHOT_DIR:-${OUTPUT_DIR}/shots}"
export MACRO_DIR="${MACRO_DIR:-${OUTPUT_DIR}/macros}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p logs "${SHOT_DIR}" "${MACRO_DIR}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
DEADLINE=$(( $(date +%s) + TIME_BUDGET_MIN * 60 ))

echo "task ${TASK} on $(hostname): spawning ${WORKERS_PER_TASK} sub-workers," \
     "budget ${TIME_BUDGET_MIN} min, start $(date -Is)"

# ---------------------------------------------------------------------------
# Sub-worker function.
#   GLOBAL_ID : unique index across ALL tasks × sub-workers
#               (task * WORKERS_PER_TASK + w), used only to spread queue offsets
#   TMPFILE   : where this worker writes its final config count (for summing)
#
# The atomic claiming inside run_config.sh guarantees no two sub-workers
# (within this task OR across tasks) double-run the same config.
# ---------------------------------------------------------------------------
run_worker() {
    local GLOBAL_ID=$1
    local TMPFILE=$2
    local OFFSET=$(( (GLOBAL_ID * 7919) % N_CONFIGS ))
    local DONE=0

    echo "  [w${GLOBAL_ID}] start, queue offset ${OFFSET}/${N_CONFIGS}"

    for K in $(seq 0 $(( N_CONFIGS - 1 ))); do
        if [ "$(date +%s)" -ge "${DEADLINE}" ]; then
            echo "  [w${GLOBAL_ID}] time budget reached, stopping cleanly"
            break
        fi
        CID=$(( (OFFSET + K) % N_CONFIGS ))
        if "${PROJECT_DIR}/scripts/run_config.sh" "${CID}"; then
            DONE=$(( DONE + 1 ))
        else
            echo "  [w${GLOBAL_ID}] [warn] config ${CID} exited non-zero; continuing" >&2
        fi
    done

    echo "  [w${GLOBAL_ID}] finished, ran ${DONE} config(s)"
    echo "${DONE}" > "${TMPFILE}"
}

# ---------------------------------------------------------------------------
# Spawn WORKERS_PER_TASK sub-workers in parallel
# ---------------------------------------------------------------------------
PIDS=()
TMPFILES=()
for W in $(seq 0 $(( WORKERS_PER_TASK - 1 ))); do
    GLOBAL_ID=$(( TASK * WORKERS_PER_TASK + W ))
    TMPFILE=$(mktemp)
    TMPFILES+=("${TMPFILE}")
    run_worker "${GLOBAL_ID}" "${TMPFILE}" &
    PIDS+=($!)
done

# Wait for every sub-worker to finish
for PID in "${PIDS[@]}"; do
    wait "${PID}"
done

# Sum configs touched across all sub-workers
TOTAL=0
for F in "${TMPFILES[@]}"; do
    TOTAL=$(( TOTAL + $(<"${F}") ))
    rm -f "${F}"
done

echo "task ${TASK}: all ${WORKERS_PER_TASK} sub-workers done," \
     "total configs run = ${TOTAL}, $(date -Is)"
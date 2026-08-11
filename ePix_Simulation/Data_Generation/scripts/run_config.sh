#!/bin/bash
# Run one config: claim it, generate its macro (skipping shots already
# written), launch PixelSim, release the claim.
#
#   ./run_config.sh <config_id>
#
# Exit codes:
#   0  did the work, or nothing to do, or another worker owns it
#   >0 PixelSim itself failed
#
# The claim is an atomically-created lock directory next to the output file.
# It exists so that overlapping submissions -- two arrays, or a resubmit while
# the previous array is still draining -- can never have two processes
# appending to the same .h5 at once. That would corrupt the file.
#
# Environment (all optional):
#   PROJECT_DIR     path containing build/ and outputs/
#   META_DIR        directory with configs.csv + dataset_meta.json
#   SHOT_DIR        where per-config .h5 files land
#   LOCK_STALE_MIN  age (minutes) at which a lock with no live job is reaped

set -euo pipefail

CONFIG_ID="${1:?usage: run_config.sh <config_id>}"

SCRATCH_DIR="${SCRATCH_DIR:-/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv}"
PROJECT_DIR="${PROJECT_DIR:-$HOME/SULI2026/ePix_Simulation/Data_Generation}"
BUILD_DIR="${BUILD_DIR:-${PROJECT_DIR}/build}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRATCH_DIR}/outputs/08072026-dense}"
META_DIR="${META_DIR:-${OUTPUT_DIR}}"
SHOT_DIR="${SHOT_DIR:-${OUTPUT_DIR}/shots}"
MACRO_DIR="${MACRO_DIR:-${OUTPUT_DIR}/macros}"
LOCK_STALE_MIN="${LOCK_STALE_MIN:-360}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PADDED=$(printf "%06d" "${CONFIG_ID}")
OUT_H5="${SHOT_DIR}/config_${PADDED}.h5"
MACRO="${MACRO_DIR}/config_${PADDED}.mac"
LOCK="${SHOT_DIR}/config_${PADDED}.lock"

mkdir -p "${SHOT_DIR}" "${MACRO_DIR}"

# --- claim -----------------------------------------------------------------
# mkdir is atomic on POSIX and on Lustre, so exactly one worker wins.
claim() {
    if mkdir "${LOCK}" 2>/dev/null; then
        printf '%s\n%s\n%s\n' "${SLURM_JOB_ID:-$$}" "$(hostname)" "$(date -Is)" \
            > "${LOCK}/owner"
        return 0
    fi
    return 1
}

if ! claim; then
    # Is the holder still alive? A preempted job leaves its lock behind.
    #
    # Reap ONLY on positive evidence that the owner is gone. An inconclusive
    # check (squeue missing, unreadable owner file, squeue erroring) must fall
    # through to "assume alive" -- guessing the other way lets two processes
    # append to the same .h5 and corrupts it.
    OWNER=$(head -1 "${LOCK}/owner" 2>/dev/null || echo "")
    OWNER_CONFIRMED_GONE=0
    if [ -n "${OWNER}" ] && command -v squeue >/dev/null 2>&1; then
        if ALIVE=$(squeue -h -j "${OWNER%%_*}" -o "%i" 2>/dev/null); then
            [ -z "${ALIVE}" ] && OWNER_CONFIRMED_GONE=1
        fi
    fi
    STALE_BY_AGE=$(find "${LOCK}" -maxdepth 0 -mmin "+${LOCK_STALE_MIN}" 2>/dev/null || true)

    if [ "${OWNER_CONFIRMED_GONE}" -eq 1 ] || [ -n "${STALE_BY_AGE}" ]; then
        echo "[config ${CONFIG_ID}] reaping stale lock (owner=${OWNER:-unknown})"
        rm -rf "${LOCK}"
        claim || { echo "[config ${CONFIG_ID}] lost the race, skipping"; exit 0; }
    else
        echo "[config ${CONFIG_ID}] held by job ${OWNER}, skipping"
        exit 0
    fi
fi

# Release on normal exit AND on preemption (SLURM sends SIGTERM first).
trap 'rm -rf "${LOCK}"' EXIT TERM INT

# --- work ------------------------------------------------------------------
N_TO_RUN=$(python3 "${SCRIPT_DIR}/write_macro.py" \
    --meta-dir "${META_DIR}" \
    --config-id "${CONFIG_ID}" \
    --output-h5 "${OUT_H5}" \
    --macro-out "${MACRO}")

if [ "${N_TO_RUN}" -eq 0 ]; then
    echo "[config ${CONFIG_ID}] already complete, skipping"
    exit 0
fi

echo "[config ${CONFIG_ID}] running ${N_TO_RUN} shot(s) -> ${OUT_H5}"
cd "${BUILD_DIR}"
# Deliberately not `exec`: that would replace the shell and the EXIT trap
# would never fire, leaking the lock.
./PixelSim "${MACRO}"

#!/bin/bash
#SBATCH --job-name=merge_augment
#SBATCH --account=lcls:prjuedepix26
#SBATCH --partition=milano
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/merge_augment_%j.out
#SBATCH --error=logs/merge_augment_%j.err
#SBATCH --requeue

# Usage:
#   sbatch run_merge_augment.sh 08052026
#   sbatch run_merge_augment.sh 08052026 /custom/base/dir
#
# The date argument is the folder name inside $BASE that contains the shots/
# subdirectory. Output lands at $BASE/$DATE/epix_sim_data_$DATE.h5

set -eo pipefail

# ── env ──────────────────────────────────────────────────────────────
# psconda.sh sources conda activation scripts (e.g. binutils_linux-64) that
# reference variables like ADDR2LINE without setting them first, which trips
# `set -u`. Disable nounset just for the source, then restore it.
export ADDR2LINE=""
set +u
source /sdf/group/lcls/ds/ana/sw/conda1/manage/bin/psconda.sh
set -u

# ── args ─────────────────────────────────────────────────────────────
DATE=${1:?"USAGE: sbatch run_merge_augment.sh <DATE> [BASE]"}
BASE=${2:-/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/outputs/}
DATE_DIR="$BASE/$DATE"
SCRIPT_DIR=/sdf/home/d/dhruvshr/SULI2026/ePix_Simulation/Data_Generation/scripts
PYTHON=/sdf/home/d/dhruvshr/miniconda3/bin/python

mkdir -p logs

echo "=============================="
echo " Job:      $SLURM_JOB_ID"
echo " Node:     $(hostname)"
echo " Date:     $DATE"
echo " DateDir:  $DATE_DIR"
echo " Start:    $(date)"
echo "=============================="

"$PYTHON" "$SCRIPT_DIR/merge_augment.py" \
    --date-dir      "$DATE_DIR"  \
    --shift         6.9790       \
    --noise-width   9.9109       \
    --shift-delta   0.5          \
    --noise-delta   1.5          \
    --config-mode   file         \
    --exact-seed    42           \
    --varied-seed   7            \
    --force

echo "Finished at $(date)"
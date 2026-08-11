#!/bin/bash
#------------------------------------------------------------
# SLURM batch script — merge ePix simulation shots (copy mode)
#------------------------------------------------------------
#SBATCH --job-name=merge_epix_shots
#SBATCH --account=lcls:ued1015999          # S3DF account / repo
#SBATCH --partition=milano                 # CPU partition at S3DF
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4                  # h5py/gzip can use a few threads
#SBATCH --mem=64G                          # headroom for HDF5 chunk buffering
#SBATCH --time=24:00:00                    # 24 h wall-clock; adjust if needed
#SBATCH --output=/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/logs/merge_shots_%j.out
#SBATCH --error=/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/logs/merge_shots_%j.err

# ── Paths ────────────────────────────────────────────────────
SHOTS_DIR=/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/outputs/08052026-dense/shots/
OUTPUT_FILE=/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/data/epix_sim_dataset_08052026-dense.h5
SCRIPT=/sdf/home/d/dhruvshr/SULI2026/ePix_Simulation/Data_Generation/scripts/merge_shots.py

# ── Safety checks ────────────────────────────────────────────
mkdir -p "$(dirname "$OUTPUT_FILE")"
mkdir -p "$(dirname "${SBATCH_OUTPUT:-/dev/null}")"   # create logs dir

echo "=============================="
echo "Job ID      : $SLURM_JOB_ID"
echo "Node        : $SLURMD_NODENAME"
echo "Start time  : $(date)"
echo "Shots dir   : $SHOTS_DIR"
echo "Output file : $OUTPUT_FILE"
echo "=============================="

# ── Run ──────────────────────────────────────────────────────
/sdf/home/d/dhruvshr/miniconda3/bin/python "$SCRIPT" \
    --inputs  "$SHOTS_DIR" \
    --output  "$OUTPUT_FILE" \
    --mode    copy

EXIT_CODE=$?
echo "=============================="
echo "End time  : $(date)"
echo "Exit code : $EXIT_CODE"
echo "=============================="
exit $EXIT_CODE
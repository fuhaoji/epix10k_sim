#!/bin/bash
#SBATCH --account=lcls:prjuedepix26
#SBATCH --partition=ampere
#SBATCH --qos=normal
#SBATCH --job-name=unet_epix
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/unet_epix_%j.out
#SBATCH --error=logs/unet_epix_%j.err

mkdir -p logs

# --- environment setup ---
# Adjust to however you manage envs on S3DF (conda/mamba/venv/module)
source /path/to/conda/etc/profile.d/conda.sh
 conda activate /sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/miniconda3/envs/epix_unet # env with torch, h5py, matplotlib, numpy

# Optional: confirm GPU visibility
nvidia-smi

cd /sdf/home/d/dhruvshr/SULI2026/Model

/sdf/home/d/dhruvshr/miniconda3/bin/python train.py \
    --h5_path /sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/data/epix_sim_dataset.h5 \
    --epochs 40 \
    --batch_size 32 \
    --lr 1e-3 \
    --num_workers 16 \
    --loss mse \
    --base_ch 32 \
    --out_dir ./runs/unet_epix_$SLURM_JOB_ID
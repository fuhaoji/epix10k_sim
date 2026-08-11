#!/bin/bash
#SBATCH --account=lcls:default
#SBATCH --partition=milano
#SBATCH --qos=preemptable
#SBATCH --constraint=OS_VER:8.6
#
#SBATCH --job-name=ePix_Simulations
#SBATCH --output=ePix_Simulations-%j.out
#SBATCH --error=ePix_Simulations-%j.txt
#
#SBATCH --ntasks=20
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=6g
#
#SBATCH --time=0-00:30:00

# One growing training file across every submission. Override to start a new one.
export MERGED_H5="${MERGED_H5:-$HOME/SULI2026/ePix_Simulation/Examples/PixelSim_ePix_Data_Gen-Copy1/outputs/epix_training_data.h5}"

# Pin this to make a submission byte-for-byte reproducible; leave unset for
# a fresh seed base derived from the job ID.
# export SEED_BASE=42000000

./sparse_sims.sh

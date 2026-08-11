#!/bin/bash
cd ~/SULI2026/ePix_Simulation/Examples/PixelSim_ePix_Data_Gen-Copy1/build

OUTPUT_DIR="../outputs"
SHOT_DIR="${OUTPUT_DIR}/shots"          # transient per-shot .h5 files
MERGED_H5="${MERGED_H5:-${OUTPUT_DIR}/epix_training_data.h5}"
MERGE_SCRIPT="../merge_shots.py"

N_RUNS=20
# --- Configurable electron range ---
ELECS_MIN=0
ELECS_MAX=10000
ELECS_STEP=500

# Seed base: unique per submission, but reproducible if you pin SEED_BASE.
SEED_BASE="${SEED_BASE:-$(( (${SLURM_JOB_ID:-$$} % 100000) * 1000000 ))}"

mkdir -p "${SHOT_DIR}" "./macros"

N_STEPS=$(( (ELECS_MAX - ELECS_MIN) / ELECS_STEP + 1 ))
TOTAL_JOBS=$(( N_STEPS * N_RUNS ))
echo "============================================="
echo " Electron range: ${ELECS_MIN} to ${ELECS_MAX} (step ${ELECS_STEP})"
echo " Runs per step:  ${N_RUNS}"
echo " Total shots:    ${TOTAL_JOBS}"
echo " Seed base:      ${SEED_BASE}"
echo " Merged output:  ${MERGED_H5}"
echo "============================================="

COUNTER=0
for ELECS in $(seq ${ELECS_MIN} ${ELECS_STEP} ${ELECS_MAX}); do
    for i in $(seq 1 ${N_RUNS}); do
        COUNTER=$(( COUNTER + 1 ))
        SEED1=$(( SEED_BASE + COUNTER * 2 ))
        SEED2=$(( SEED_BASE + COUNTER * 2 + 1 ))

        RUN_MACRO="./macros/run_${ELECS}_e-_${i}.mac"
        OUTPUT_NAME="shot_${ELECS}_e-_$(printf "%04d" ${COUNTER})"

        cat > "${RUN_MACRO}" << EOF
/run/initialize
/run/setCut 1 um
/random/setSeeds ${SEED1} ${SEED2}
/h5/fileName ${SHOT_DIR}/${OUTPUT_NAME}.h5
/h5/label ${ELECS}
/h5/storeEvents false
/run/beamOn ${ELECS}
EOF
        srun --ntasks=1 --exclusive ./PixelSim "${RUN_MACRO}" &
    done
done

# Wait for ALL background processes to finish
wait

echo "============================================="
echo " All runs complete. Per-shot files: $(ls ${SHOT_DIR}/*.h5 2>/dev/null | wc -l)"
echo " Merging into ${MERGED_H5} ..."
python3 "${MERGE_SCRIPT}" --inputs "${SHOT_DIR}" --output "${MERGED_H5}" --delete
echo "============================================="
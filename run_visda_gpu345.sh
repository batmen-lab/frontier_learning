#!/bin/bash

SCRIPT=src/analysis_neuronensemble_visda_painting_zsyhat.py
OUT_ROOT=visda_painting_10seed_results_new

mkdir -p ${OUT_ROOT}
mkdir -p logs

# =========================================================
# GPU 3 : seed 0 1
# =========================================================
(
python -u ${SCRIPT} \
    --gpu_id 3 \
    --seed 1 \
    --out_dir ${OUT_ROOT}/seed_0 \
    > logs/seed_0.log 2>&1

python -u ${SCRIPT} \
    --gpu_id 3 \
    --seed 0 \
    --out_dir ${OUT_ROOT}/seed_1 \
    > logs/seed_1.log 2>&1
) &


# =========================================================
# GPU 4 : seed 2 3
# =========================================================
(
python -u ${SCRIPT} \
    --gpu_id 4 \
    --seed 3 \
    --out_dir ${OUT_ROOT}/seed_2 \
    > logs/seed_2.log 2>&1

python -u ${SCRIPT} \
    --gpu_id 4 \
    --seed 2 \
    --out_dir ${OUT_ROOT}/seed_3 \
    > logs/seed_3.log 2>&1
) &


# =========================================================
# GPU 5 : seed 4 5
# =========================================================
(
python -u ${SCRIPT} \
    --gpu_id 5 \
    --seed 5 \
    --out_dir ${OUT_ROOT}/seed_4 \
    > logs/seed_4.log 2>&1

python -u ${SCRIPT} \
    --gpu_id 5 \
    --seed 4 \
    --out_dir ${OUT_ROOT}/seed_5 \
    > logs/seed_5.log 2>&1
) &


# =========================================================
# GPU 6 : seed 6 7
# =========================================================
(
python -u ${SCRIPT} \
    --gpu_id 6 \
    --seed 7 \
    --out_dir ${OUT_ROOT}/seed_6 \
    > logs/seed_6.log 2>&1

python -u ${SCRIPT} \
    --gpu_id 6 \
    --seed 6 \
    --out_dir ${OUT_ROOT}/seed_7 \
    > logs/seed_7.log 2>&1
) &


# =========================================================
# GPU 7 : seed 8 9
# =========================================================
(
python -u ${SCRIPT} \
    --gpu_id 7 \
    --seed 9 \
    --out_dir ${OUT_ROOT}/seed_8 \
    > logs/seed_8.log 2>&1

python -u ${SCRIPT} \
    --gpu_id 7 \
    --seed 8 \
    --out_dir ${OUT_ROOT}/seed_9 \
    > logs/seed_9.log 2>&1
) &


wait

echo "All 10 seeds finished."
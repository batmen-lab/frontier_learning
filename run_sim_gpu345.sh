#!/bin/bash

run_group () {
    GPU_ID=$1
    shift
    SEEDS=("$@")

    for SEED in "${SEEDS[@]}"
    do
        echo "======================================="
        echo "GPU=${GPU_ID} | SEED=${SEED}"
        echo "======================================="

        python src/data_generation_sim.py \
            --seed ${SEED} \
            --generate_func_tag sqmulsum \
            --eta 0.0 \
            --shift_coefficient 1.0 \
            --out_dir Datasets/sim_rep/rep_${SEED}
#change outdir
        CUDA_VISIBLE_DEVICES=${GPU_ID} python src/analysis_neuronensemble_mlp_sim_zsyhat.py \
            --gpu_id 0 \
            --data_dir Datasets/sim_rep/rep_${SEED} \
            --seed ${SEED} \
            --out_dir results_rep/rep_${SEED}
            #change outdir
    done
}

run_group 3 $(seq 0 33)   > log_gpu3.out 2>&1 &

run_group 4 $(seq 34 67)  > log_gpu4.out 2>&1 &

run_group 5 $(seq 68 99)  > log_gpu5.out 2>&1 &

wait

echo "ALL REPLICATIONS FINISHED"

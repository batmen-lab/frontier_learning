#!/bin/bash
set -e

GPU_ID=5
DATA_ROOT="Datasets/mimiciv_icu_domains_with_notes"
BASE_SOURCE_CACHE="results_clinicalbert_chunk_source"

for seed in 6 7 8 9
do
    REP_ROOT="results_rep/seed_${seed}"
    SOURCE_ROOT="${REP_ROOT}/source"
    FINETUNE_ROOT="${REP_ROOT}/finetune"
    DIRECT_ROOT="${REP_ROOT}/direct"
    ENSEMBLE_DIR="${REP_ROOT}/ensemble"

    mkdir -p ${SOURCE_ROOT}

    for domain in MICU SICU CCU CVICU
    do
        mkdir -p ${SOURCE_ROOT}/${domain}

        ln -sf $(realpath ${BASE_SOURCE_CACHE}/${domain}/clinicalbert_chunks_maxC8_L512.pt) \
              ${SOURCE_ROOT}/${domain}/clinicalbert_chunks_maxC8_L512.pt

        python src/analysis_neuronensemble_mimiciv_sources.py \
            --data_root ${DATA_ROOT} \
            --out_root ${SOURCE_ROOT} \
            --source_domain ${domain} \
            --seed ${seed} \
            --gpu_id ${GPU_ID}
    done

    python src/analysis_neuronensemble_mimicNotes_micu_cvicu.py \
        --source_root ${SOURCE_ROOT} \
        --finetune_root ${FINETUNE_ROOT} \
        --direct_root ${DIRECT_ROOT} \
        --out_dir ${ENSEMBLE_DIR} \
        --target_domain CVICU \
        --seed ${seed} \
        --gpu_id ${GPU_ID}
done
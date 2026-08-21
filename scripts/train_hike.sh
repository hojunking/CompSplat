#!/bin/bash
# CompSplat on the Hike dataset of CoRe-NVS.
#
#   METHOD=ours     bash scripts/train_hike.sh      # CompSplat
#   METHOD=baseline bash scripts/train_hike.sh      # LongSplat
#
# Override CODEC / QP / SCENES / DATA_ROOT from the environment, e.g.
#   CODEC=vvc QP=qp27 SCENES="forest1 indoor" bash scripts/train_hike.sh

set -u

METHOD=${METHOD:-ours}                                   # ours | baseline
CODEC=${CODEC:-h265}                                     # h264 | h265 | vvc
QP=${QP:-qp37}                                           # qp27 | qp37 | qp47 | ...
SCENES=${SCENES:-"forest1 forest2 forest3 garden1 garden2 garden3 indoor playground university1 university2 university3 university4"}

DATA_ROOT=${DATA_ROOT:-./data}
COMPRESSED_DATA=${COMPRESSED_DATA:-${DATA_ROOT}/core_nvs/hike/${CODEC}/${QP}}
ORIGINAL_DATA=${ORIGINAL_DATA:-${DATA_ROOT}/hike}
# Hike originals ship at quarter resolution under images_4/.
ORIGINAL_IMAGES=${ORIGINAL_IMAGES:-images_4}
COMP_LOG_DIR=${COMP_LOG_DIR:-./comp_log/hike/${CODEC}}
OUTPUT_BASE=${OUTPUT_BASE:-outputs/hike_${CODEC}_${QP}_${METHOD}}

# Number of training iterations per stage; overridable for smoke tests.
INIT_ITER=${INIT_ITER:-3000}
LOCAL_ITER=${LOCAL_ITER:-400}
GLOBAL_ITER=${GLOBAL_ITER:-900}
POST_ITER=${POST_ITER:-10000}

# CompSplat hyper-parameters (Sec. 5.1.3 of the paper).
MIN_OPACITY=${MIN_OPACITY:-0.007}                        # omega_0, ours
DENSIFY_GRAD_THRESHOLD=${DENSIFY_GRAD_THRESHOLD:-0.0002} # theta_0
CONF_MOMENTUM=${CONF_MOMENTUM:-0.95}                     # beta   (Eq. 4)
LAMBDA_Q=${LAMBDA_Q:-1.0}                                # lambda^q (Eq. 3)
LAMBDA_B=${LAMBDA_B:-0.5}                                # lambda^b (Eq. 3)
ETA=${ETA:-0.5}                                          # eta    (Eq. 10)

if [ "${METHOD}" = "baseline" ]; then
    MIN_OPACITY=${MIN_OPACITY_BASELINE:-0.005}
fi

ulimit -n 4096

for SCENE in ${SCENES}; do
    SOURCE_PATH="${COMPRESSED_DATA}/${SCENE}"
    MODEL_PATH="${OUTPUT_BASE}/${SCENE}"

    echo "=========================================="
    echo "[${METHOD}] hike/${CODEC}/${QP}/${SCENE} -> ${MODEL_PATH}"
    echo "=========================================="

    COMP_ARGS=""
    if [ "${METHOD}" = "ours" ]; then
        COMP_ARGS="--compression_aware \
            --comp_log_dir ${COMP_LOG_DIR} \
            --scene_name ${SCENE} \
            --qp_level ${QP} \
            --lambda_q ${LAMBDA_Q} \
            --lambda_b ${LAMBDA_B} \
            --conf_momentum ${CONF_MOMENTUM} \
            --eta ${ETA}"
    fi

    python train.py --eval \
        -s "${SOURCE_PATH}" \
        -m "${MODEL_PATH}" \
        -r 4 \
        --mode hike \
        --port $((12345 + RANDOM % 1000)) \
        --init_iteraion ${INIT_ITER} \
        --local_iter ${LOCAL_ITER} \
        --global_iter ${GLOBAL_ITER} \
        --post_iter ${POST_ITER} \
        --densify_grad_threshold ${DENSIFY_GRAD_THRESHOLD} \
        --min_opacity ${MIN_OPACITY} \
        ${COMP_ARGS} || true

    # train.py can segfault while tearing down CUDA state after the results are
    # written; check for the artefacts render.py needs, not the exit code.
    if ! ls "${MODEL_PATH}"/point_cloud/iteration_* >/dev/null 2>&1 \
       || [ ! -f "${MODEL_PATH}/cameras_all_train.json" ]; then
        echo "Training failed for ${SCENE}, skipping."
        continue
    fi

    # Evaluate against the *uncompressed* frames, as in the paper.
    python render.py \
        -m "${MODEL_PATH}" \
        --original_images_path "${ORIGINAL_DATA}/${SCENE}/${ORIGINAL_IMAGES}" \
        || { echo "Rendering failed for ${SCENE}, skipping."; continue; }

    python metrics.py -m "${MODEL_PATH}" \
        || { echo "Metrics failed for ${SCENE}, skipping."; continue; }

    echo "Finished ${SCENE}"
done

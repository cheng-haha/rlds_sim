#!/bin/bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:?Please export ROOT_DIR before running this script}"
DATA_ROOT="${ROOT_DIR}/datasets/cobot_aloha/raw_data"
OUTPUT_DIR="${DATA_ROOT}/tfds"
BUILDER_SCRIPT_PATH="aloha_realworld/aloha_realworld_w_ins_dataset_builder.py"

ROBOT_TYPE="aloha-realworld"
EPISODE_NUM="50"

TASK_NAMES=(
    "bowl_stack_and_shelf"
    "bottle_cleanup"
    "sync_pick2plate"
)

for TASK_NAME in "${TASK_NAMES[@]}"; do
    echo "Processing task: ${TASK_NAME}"
    DATA_PATH="${DATA_ROOT}/${TASK_NAME}"

    # source activate rlds_env
    mkdir -p "${OUTPUT_DIR}"

    export ALOHA_REALWORLD_DATA_PATH="${DATA_PATH}"
    export TASK_NAME="${TASK_NAME}"
    export ROBOT_TYPE="${ROBOT_TYPE}"
    export EPISODE_NUM="${EPISODE_NUM}"

    tfds build "${BUILDER_SCRIPT_PATH}" --data_dir="${OUTPUT_DIR}"
    echo "Finished dataset generation for ${TASK_NAME}"
done

echo "All ALOHA real-world tasks processed."

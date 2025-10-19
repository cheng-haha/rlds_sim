#!/bin/bash

# This script tests the dataset builder for the dual_bottles_pick_hard_D435_20 dataset.

# Get the absolute path of the directory containing this script.
# SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

# The name of the dataset builder to run.
TASK_NAME="beat_block_hammer"

DEMO_TYPE="Aloha-AgileX"

# # The number of episodes to collect.
EPISODE_NUM=50

RAW_DATA_PATH="/inspire/hdd/ws-f4d69b29-e0a5-44e6-bd92-acf4de9990f0/public-project/chengdongzhou-240108390137/datasets/TianxingChen/RoboTwin2.0/dataset/aloha-agilex/${TASK_NAME}/${DEMO_TYPE}"

# source activate RoboTwin
# python aloha_robotwin/process_data.py ${TASK_NAME} ${DEMO_TYPE} ${EPISODE_NUM} ${RAW_DATA_PATH}


source activate rlds_env
# The absolute path to the builder script file.
BUILDER_SCRIPT_PATH="aloha_robotwin/robotwin_dataset_builder.py"

ROOT_DIR="/inspire/hdd/ws-f4d69b29-e0a5-44e6-bd92-acf4de9990f0/public-project/chengdongzhou-240108390137"

DATA_PATH="${ROOT_DIR}/vla_projects/rlds_dataset_builder/processed_data/${TASK_NAME}-${DEMO_TYPE}-${EPISODE_NUM}"

# The directory where the generated dataset will be stored.
OUTPUT_DIR="${ROOT_DIR}/datasets/TianxingChen/RoboTwin2.0/tfds"

echo "Creating output directory if it doesn't exist: ${OUTPUT_DIR}"
mkdir -p ${OUTPUT_DIR}
# mkdir -p ${BUILDER_DATA_DIR}

echo "Starting dataset generation..."

# Export configuration as environment variables
export ROBOTWIN_DATA_PATH="${DATA_PATH}"
# export BUILDER_DATA_DIR="${BUILDER_DATA_DIR}"
export TASK_NAME="${TASK_NAME}"
export DEMO_TYPE="${DEMO_TYPE}"
export EPISODE_NUM="${EPISODE_NUM}"

# Run the tfds build command.
# We pass the absolute path to the builder script directly.
tfds build ${BUILDER_SCRIPT_PATH} --data_dir=${OUTPUT_DIR}

# mv "${OUTPUT_DIR}/aloha_robotwin/1.0.0" "${OUTPUT_DIR}/1.0.0"
# rm -rf "${OUTPUT_DIR}/aloha_robotwin"
echo "Dataset generation finished." 
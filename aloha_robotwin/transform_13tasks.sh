#!/bin/bash

# Demo type and number of episodes
ROBOT_TYPE="aloha-agilex"
DEMO_TYPE="clean"
EPISODE_NUM=50

# Base directory paths
ROOT_DIR="/inspire/hdd/global_user/chengdongzhou-240108390137"
BUILDER_SCRIPT_PATH="aloha_robotwin/robotwin_dataset_builder.py"


# List of task names in snake_case format
TASK_NAMES=(
    "place_shoe"
    # "handover_mic"
    # "lift_pot"
    # "move_can_pot"
    # "open_laptop"
    # "pick_dual_bottles"
    # "place_object_basket"
    # "place_dual_shoes"
    # "place_phone_stand"
    # "put_bottles_dustbin"
    # "put_object_cabinet"
    # "stack_blocks_two"
    # "stack_bowls_two"
)

# Loop through each task and process its dataset
for TASK_NAME in "${TASK_NAMES[@]}"
do
    # source activate RoboTwin
    # RAW_DATA_PATH="${ROOT_DIR}/datasets/TianxingChen/RoboTwin2.0/dataset/aloha-agilex/${TASK_NAME}/${DEMO_TYPE}"
    # python aloha_robotwin/process_data.py ${TASK_NAME} ${DEMO_TYPE} ${EPISODE_NUM} ${RAW_DATA_PATH}

    # Activate the required conda environment
    source activate rlds_env
    echo "Processing task: ${TASK_NAME}"

    # Define data path and output path for the current task
    DATA_PATH="${ROOT_DIR}/vla_projects/rlds_dataset_builder/processed_data/${TASK_NAME}-${ROBOT_TYPE}-${EPISODE_NUM}"
    OUTPUT_DIR="${ROOT_DIR}/datasets/TianxingChen/RoboTwin2.0/tfds"

    echo "Creating output directory if it doesn't exist: ${OUTPUT_DIR}"
    mkdir -p ${OUTPUT_DIR}
    # mkdir -p ${BUILDER_DATA_DIR}

    echo "Starting dataset generation..."

    # Export configuration as environment variables
    export ROBOTWIN_DATA_PATH="${DATA_PATH}"
    # export BUILDER_DATA_DIR="${BUILDER_DATA_DIR}"
    export TASK_NAME="${TASK_NAME}"
    export ROBOT_TYPE="${ROBOT_TYPE}"
    export EPISODE_NUM="${EPISODE_NUM}"

    # Run the tfds build command.
    # We pass the absolute path to the builder script directly.
    tfds build ${BUILDER_SCRIPT_PATH} --data_dir=${OUTPUT_DIR}

    # mv "${OUTPUT_DIR}/aloha_robotwin/1.0.0" "${OUTPUT_DIR}/1.0.0"
    # rm -rf "${OUTPUT_DIR}/aloha_robotwin"
    echo "Dataset generation finished." 

done

# Print final completion message
echo "All tasks processed successfully."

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
    RAW_DATA_PATH="${ROOT_DIR}/datasets/TianxingChen/RoboTwin2.0/dataset/${TASK_NAME}/${ROBOT_TYPE}_${DEMO_TYPE}_${EPISODE_NUM}"
    python aloha_robotwin/process_data.py ${TASK_NAME} ${ROBOT_TYPE} ${EPISODE_NUM} ${RAW_DATA_PATH}

    # Activate the required conda environment

done

# Print final completion message
echo "All tasks processed successfully."

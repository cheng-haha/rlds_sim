#!/bin/bash

# Demo type and number of episodes
ROBOT_TYPE="aloha-agilex"
DEMO_TYPE="clean"
EPISODE_NUM=50

# Base directory paths
ROOT_DIR="${ROOT_DIR:?Please export ROOT_DIR before running this script}"
BUILDER_SCRIPT_PATH="aloha_robotwin/robotwin_dataset_builder.py"


# List of task names in snake_case format
TASK_NAMES=(
    # "adjust_bottle"
    # "beat_block_hammer"
    # "blocks_ranking_rgb"
    "blocks_ranking_size"
    # "click_alarmclock"
    "click_bell"
    # "dump_bin_bigbin"
    "grab_roller"
    "handover_block"
    # "handover_mic"
    # "hanging_mug"
    # "lift_pot"
    # "move_can_pot"
    # "move_pillbottle_pad"
    # "move_playingcard_away"
    # "move_stapler_pad"
    # "open_laptop"
    # "open_microwave"
    # "pick_diverse_bottles"
    # "pick_dual_bottles"
    # "place_a2b_left"
    "place_a2b_right"
    "place_bread_basket"
    # "place_bread_skillet"
    # "place_burger_fries"
    # "place_can_basket"
    # "place_cans_plasticbox"
    # "place_container_plate"
    # "place_dual_shoes"
    # "place_empty_cup"
    # "place_fan"
    # "place_mouse_pad"
    # "place_object_basket"
    # "place_object_scale"
    # "place_object_stand"
    "place_phone_stand"
    "place_shoe"
    # "press_stapler"
    "put_bottles_dustbin"
    # "put_object_cabinet"
    # "rotate_qrcode"
    # "scan_object"
    # "shake_bottle"
    # "shake_bottle_horizontally"
    # "stack_blocks_three"
    "stack_blocks_two"
    # "stack_bowls_three"
    # "stack_bowls_two"
    # "stamp_seal"
    # "turn_switch"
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

#!/bin/bash
# Quick test script for processing a single task

set -e  # Exit on error

# Configuration
TASK_NAME="${1:-move_can_pot}"
ROBOT_TYPE="${2:-aloha-agilex}"
EPISODE_NUM="${3:-5}"
RAW_DATA_DIR="${4:-/path/to/raw/data}"
OUTPUT_DIR="${5:-./test_output}"

echo "================================"
echo "RoboTwin Data Processing Test"
echo "================================"
echo "Task:         ${TASK_NAME}"
echo "Robot Type:   ${ROBOT_TYPE}"
echo "Episodes:     ${EPISODE_NUM}"
echo "Raw Data:     ${RAW_DATA_DIR}"
echo "Output:       ${OUTPUT_DIR}"
echo "================================"
echo

# Step 1: Preprocess raw data
echo "[1/3] Preprocessing raw data..."
python aloha_robotwin/process_data.py \
    "${TASK_NAME}" \
    "${ROBOT_TYPE}" \
    "${EPISODE_NUM}" \
    "${RAW_DATA_DIR}"

PROCESSED_DIR="processed_data/${TASK_NAME}-${ROBOT_TYPE}-${EPISODE_NUM}"

if [ ! -d "${PROCESSED_DIR}" ]; then
    echo "❌ Error: Processed directory not found: ${PROCESSED_DIR}"
    exit 1
fi

echo "✓ Preprocessing complete"
echo

# Step 2: Validate processed data
echo "[2/3] Validating processed data..."
python aloha_robotwin/validate_processed_data.py "${PROCESSED_DIR}" --verbose

if [ $? -ne 0 ]; then
    echo "❌ Validation failed! Please check the errors above."
    exit 1
fi

echo "✓ Validation passed"
echo

# Step 3: Build TFDS dataset
echo "[3/3] Building TFDS dataset..."

export ROBOTWIN_DATA_PATH="$(pwd)/${PROCESSED_DIR}"
export TASK_NAME="${TASK_NAME}"
export DEMO_TYPE="clean"
export EPISODE_NUM="${EPISODE_NUM}"

mkdir -p "${OUTPUT_DIR}"

tfds build aloha_robotwin/robotwin_dataset_builder.py \
    --data_dir="${OUTPUT_DIR}"

if [ $? -ne 0 ]; then
    echo "❌ TFDS build failed!"
    exit 1
fi

echo "✓ TFDS build complete"
echo

# Success
echo "================================"
echo "✅ Pipeline completed successfully!"
echo "================================"
echo "Processed data: ${PROCESSED_DIR}"
echo "TFDS dataset:   ${OUTPUT_DIR}/${TASK_NAME}_clean_${EPISODE_NUM}"
echo
echo "To load the dataset in Python:"
echo "  import tensorflow_datasets as tfds"
echo "  ds = tfds.load('${TASK_NAME}_clean_${EPISODE_NUM}', data_dir='${OUTPUT_DIR}')"
echo



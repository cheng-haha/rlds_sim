ROOT_DIR="${ROOT_DIR:?Please export ROOT_DIR before running this script}"
BUILDER_SCRIPT_PATH="metaworld_dataset_dataset_builder.py"
OUTPUT_DIR="${ROOT_DIR}/datasets/metaworld"
tfds build ${BUILDER_SCRIPT_PATH} --data_dir=${OUTPUT_DIR}
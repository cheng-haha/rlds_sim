ROOT_DIR=/inspire/hdd/ws-f4d69b29-e0a5-44e6-bd92-acf4de9990f0/public-project/chengdongzhou-240108390137
BUILDER_SCRIPT_PATH="metaworld_dataset_dataset_builder.py"
OUTPUT_DIR="${ROOT_DIR}/datasets/metaworld"
tfds build ${BUILDER_SCRIPT_PATH} --data_dir=${OUTPUT_DIR}
# ALOHA Real-World RLDS Dataset Builder

Converts real-world ALOHA robot demonstration data (HDF5 format) into RLDS/TFDS format for VLA-Adapter training.

## Directory Structure

```
aloha_realworld/
├── aloha_realworld_dataset_builder.py       # TFDS builder (language instruction auto-generated from task name)
├── aloha_realworld_w_ins_dataset_builder.py # TFDS builder (language instruction loaded from instructions.json)
├── conversion_utils.py                      # Multi-threaded TFDS builder base class
├── transform_realworld.sh                   # Batch build script (without instruction file)
├── transform_realworld_w_ins.sh             # Batch build script (with instruction file)
├── CITATIONS.bib
└── README.md
```

## Input Data Format

Real-world HDF5 demonstration files, one file per episode:

```
datasets/cobot_aloha/{task_name}/
├── episode_0.hdf5
├── episode_1.hdf5
├── ...
└── instructions.json   # Optional, required by the w_ins builder
```

Each HDF5 file structure:
- `/action` — (T, 14) float32, joint actions
- `/observations/qpos` — (T, 14) float32, joint states
- `/observations/images/cam_high` — (T, 480, 640, 3) uint8, head camera
- `/observations/images/cam_left_wrist` — (T, 480, 640, 3) uint8, left wrist camera
- `/observations/images/cam_right_wrist` — (T, 480, 640, 3) uint8, right wrist camera

Example (episode_0):
```
qpos shape: (900, 14)
action shape: (900, 14)
cam_high: 900 frames of 480x640x3
cam_left_wrist: 900 frames of 480x640x3
cam_right_wrist: 900 frames of 480x640x3
```

## Two Builders Compared

| | `aloha_realworld_dataset_builder.py` | `aloha_realworld_w_ins_dataset_builder.py` |
|---|---|---|
| Instruction source | Auto-generated from task name (e.g., `bowl_stack_and_shelf` → `"bowl stack and shelf"`) | Loaded from `instructions.json` by episode ID |
| Use case | Tasks without instruction files | Tasks with human-annotated instructions |
| Build script | `transform_realworld.sh` | `transform_realworld_w_ins.sh` |

## Usage

```bash
conda activate rlds_env

# Option 1: Without instruction file
bash aloha_realworld/transform_realworld.sh

# Option 2: With instruction file
bash aloha_realworld/transform_realworld_w_ins.sh
```

Single-task manual build:

```bash
export ALOHA_REALWORLD_DATA_PATH="/path/to/datasets/cobot_aloha/{task_name}"
export TASK_NAME="bowl_stack_and_shelf"
export ROBOT_TYPE="aloha-realworld"
export EPISODE_NUM=50

tfds build aloha_realworld/aloha_realworld_w_ins_dataset_builder.py \
  --data_dir=/path/to/output/tfds
```

## Output RLDS Dataset Structure

All images are resized to 256x256 during processing. Each step contains:

| Field | Shape | Type | Description |
|-------|-------|------|-------------|
| `observation/image` | (256, 256, 3) | uint8 | Head camera |
| `observation/left_wrist_image` | (256, 256, 3) | uint8 | Left wrist camera |
| `observation/right_wrist_image` | (256, 256, 3) | uint8 | Right wrist camera |
| `observation/state` | (14,) | float32 | Joint state |
| `action` | (14,) | float32 | Joint action |
| `reward` | scalar | float32 | 1.0 on the final step |
| `language_instruction` | text | string | Language instruction |

## Key Configuration

- **Dataset naming**: `{task_name}_{robot_type}_{episode_num}` (e.g., `bowl_stack_and_shelf_aloha_realworld_50`), controlled by environment variables
- **Parallelism**: `N_WORKERS=40`, `MAX_PATHS_IN_MEMORY=80`
- **Image size**: 480x640 → 256x256 (INTER_AREA interpolation)
- **Action dimension**: 14D = left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1)

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `TASK_NAME` | Task name | `open_the_box` |
| `ROBOT_TYPE` | Robot type | `aloha-realworld` |
| `EPISODE_NUM` | Number of episodes | `10` |
| `ALOHA_REALWORLD_DATA_PATH` | HDF5 data directory | `{DATA_ROOT}/{TASK_NAME}` |
| `ALOHA_REALWORLD_DATA_ROOT` | Data root directory | `${ROOT_DIR}/datasets/cobot_aloha` |

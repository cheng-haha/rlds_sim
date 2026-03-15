# ALOHA RoboTwin RLDS Dataset Builder

Converts RoboTwin 2.0 simulation data (HDF5 format) into RLDS/TFDS format for OpenVLA / VLA-Adapter training.

## Directory Structure

```
aloha_robotwin/
├── process_data.py                  # Step 1: Raw HDF5 → Intermediate HDF5
├── robotwin_dataset_builder.py      # Step 2: Intermediate HDF5 → RLDS/TFDS dataset (tfds build entry point)
├── conversion_utils.py              # Multi-threaded TFDS builder base class
├── 10tasks_process.sh               # Batch Step 1: Preprocess 10 tasks
├── transform_10tasks.sh             # Batch Step 2: Build TFDS for 10 tasks
├── transform_alltasks.sh            # Batch Step 2: Build TFDS for all 40+ tasks
├── robotwin_tfds_dataset_builder.sh # Single-task Step 2 example script
├── CITATIONS.bib
└── README.md
```

## Data Processing Pipeline

The pipeline consists of two steps: **Raw Data Preprocessing** → **TFDS Building**.

### Step 1: Raw Data Preprocessing

Converts raw RoboTwin HDF5 data into a unified intermediate format.

**Input Format** (RoboTwin raw):
```
dataset/{task_name}/{robot_type}_{demo_type}_{num}/
├── data/
│   ├── episode0.hdf5
│   ├── episode1.hdf5
│   └── ...
└── instructions/
    ├── episode0.json    # {"seen": [...], "unseen": [...]}
    └── ...
```

Each raw HDF5 file contains:
- `/joint_action/left_arm` — Left arm joint angles (T, 6)
- `/joint_action/left_gripper` — Left gripper state (T,)
- `/joint_action/right_arm` — Right arm joint angles (T, 6)
- `/joint_action/right_gripper` — Right gripper state (T,)
- `/observation/{camera_name}/rgb` — Camera images (JPEG encoded)

**Usage:**

```bash
# Single task
python aloha_robotwin/process_data.py <task_name> <robot_type> <episode_num> <raw_data_path>

# Example
python aloha_robotwin/process_data.py beat_block_hammer aloha-agilex 50 \
  /path/to/dataset/beat_block_hammer/aloha-agilex_clean_50

# Batch (10 tasks by default; uncomment other tasks in the script for full preprocessing)
bash aloha_robotwin/10tasks_process.sh
```

**Output Format** (Intermediate HDF5):
```
processed_data/{task_name}-{robot_type}-{num}/
├── episode_0/
│   ├── episode_0.hdf5
│   └── instructions.json
├── episode_1/
│   └── ...
```

Intermediate HDF5 structure:
- `/action` — (T-1, 14) float32, absolute joint positions [left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1)]
- `/observations/qpos` — (T-1, 14) float32, current joint state
- `/observations/images/cam_high` — Head camera 256x256 (JPEG encoded)
- `/observations/images/cam_left_wrist` — Left wrist camera 256x256
- `/observations/images/cam_right_wrist` — Right wrist camera 256x256

### Step 2: TFDS Building

Converts intermediate HDF5 into RLDS/TFDS format (TFRecord).

**Usage:**

```bash
# Activate environment
conda activate rlds_env

# Set environment variables
export ROBOTWIN_DATA_PATH="processed_data/{task_name}-{robot_type}-{num}"
export TASK_NAME="beat_block_hammer"
export ROBOT_TYPE="aloha-agilex"
export EPISODE_NUM=50

# Build
tfds build aloha_robotwin/robotwin_dataset_builder.py --data_dir=/path/to/output/tfds

# Or use batch scripts
bash aloha_robotwin/transform_10tasks.sh      # 10 tasks
bash aloha_robotwin/transform_alltasks.sh     # All tasks
```

**Output** RLDS dataset structure (per step):

| Field | Shape | Type | Description |
|-------|-------|------|-------------|
| `observation/image` | (256, 256, 3) | uint8 | Head camera |
| `observation/left_wrist_image` | (256, 256, 3) | uint8 | Left wrist camera |
| `observation/right_wrist_image` | (256, 256, 3) | uint8 | Right wrist camera |
| `observation/state` | (14,) | float32 | Joint state |
| `action` | (14,) | float32 | Joint action |
| `reward` | scalar | float32 | 1.0 on the final step |
| `language_instruction` | text | string | Randomly sampled language instruction |

## Key Configuration

- **Dataset naming**: `{task_name}_{robot_type}_{episode_num}` (e.g., `beat_block_hammer_aloha_agilex_50`), controlled by environment variables
- **Parallelism**: `N_WORKERS=40`, `MAX_PATHS_IN_MEMORY=80` (in `robotwin_dataset_builder.py`)
- **Image size**: Resized to 256x256
- **Action dimension**: 14D = left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1)

## Full Example

```bash
# 1. Preprocess raw data
conda activate RoboTwin
python aloha_robotwin/process_data.py \
  beat_block_hammer aloha-agilex 50 \
  /path/to/RoboTwin2.0/dataset/beat_block_hammer/aloha-agilex_clean_50

# 2. Build TFDS
conda activate rlds_env
export ROBOTWIN_DATA_PATH="processed_data/beat_block_hammer-aloha-agilex-50"
export TASK_NAME="beat_block_hammer"
export ROBOT_TYPE="aloha-agilex"
export EPISODE_NUM=50

tfds build aloha_robotwin/robotwin_dataset_builder.py \
  --data_dir=/path/to/datasets/tfds
```

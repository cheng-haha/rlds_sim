# ALOHA RoboTwin RLDS Dataset Builder

将 RoboTwin 2.0 仿真数据（HDF5 格式）转换为 RLDS/TFDS 格式，供 OpenVLA / VLA-Adapter 训练使用。

## 目录结构

```
aloha_robotwin/
├── process_data.py                  # Step 1: 原始 HDF5 → 中间 HDF5
├── robotwin_dataset_builder.py      # Step 2: 中间 HDF5 → RLDS/TFDS 数据集（tfds build 入口）
├── conversion_utils.py              # 多线程 TFDS 构建基类
├── 10tasks_process.sh               # 批量 Step 1: 处理 10 个任务的原始数据
├── transform_10tasks.sh             # 批量 Step 2: 构建 10 个任务的 TFDS 数据集
├── transform_alltasks.sh            # 批量 Step 2: 构建全部 40+ 任务的 TFDS 数据集
├── robotwin_tfds_dataset_builder.sh # 单任务 Step 2 示例脚本
├── CITATIONS.bib
└── README.md
```

## 数据处理流程

整个流程分两步：**原始数据预处理** → **TFDS 构建**。

### Step 1: 原始数据预处理

将 RoboTwin 原始 HDF5 数据转换为统一的中间格式。

**输入格式**（RoboTwin 原始）:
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

每个原始 HDF5 包含:
- `/joint_action/left_arm` — 左臂关节角 (T, 6)
- `/joint_action/left_gripper` — 左夹爪 (T,)
- `/joint_action/right_arm` — 右臂关节角 (T, 6)
- `/joint_action/right_gripper` — 右夹爪 (T,)
- `/observation/{camera_name}/rgb` — 相机图像（JPEG 编码）

**运行方式:**

```bash
# 单任务
python aloha_robotwin/process_data.py <task_name> <robot_type> <episode_num> <raw_data_path>

# 示例
python aloha_robotwin/process_data.py beat_block_hammer aloha-agilex 50 \
  /path/to/dataset/beat_block_hammer/aloha-agilex_clean_50

# 或者执行批量脚本（默认10 个任务，放开其它任务的注释解锁全部任务预处理）
bash aloha_robotwin/10tasks_process.sh
```

**输出格式**（中间 HDF5）:
```
processed_data/{task_name}-{robot_type}-{num}/
├── episode_0/
│   ├── episode_0.hdf5
│   └── instructions.json
├── episode_1/
│   └── ...
```

中间 HDF5 结构:
- `/action` — (T-1, 14) float32，绝对关节位置 [left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1)]
- `/observations/qpos` — (T-1, 14) float32，当前关节状态
- `/observations/images/cam_high` — 头部相机 256x256 (JPEG 编码)
- `/observations/images/cam_left_wrist` — 左腕相机 256x256
- `/observations/images/cam_right_wrist` — 右腕相机 256x256

### Step 2: TFDS 构建

将中间 HDF5 转换为 RLDS/TFDS 格式（TFRecord）。

**运行方式:**

```bash
# 激活环境
conda activate rlds_env

# 设置环境变量
export ROBOTWIN_DATA_PATH="processed_data/{task_name}-{robot_type}-{num}"
export TASK_NAME="beat_block_hammer"
export ROBOT_TYPE="aloha-agilex"
export EPISODE_NUM=50

# 构建
tfds build aloha_robotwin/robotwin_dataset_builder.py --data_dir=/path/to/output/tfds

# 或使用批量脚本
bash aloha_robotwin/transform_10tasks.sh      # 10 个任务
bash aloha_robotwin/transform_alltasks.sh     # 全部任务
```

**输出** RLDS 数据集结构（每个 step）:

| 字段 | Shape | 类型 | 说明 |
|------|-------|------|------|
| `observation/image` | (256, 256, 3) | uint8 | 头部相机 |
| `observation/left_wrist_image` | (256, 256, 3) | uint8 | 左腕相机 |
| `observation/right_wrist_image` | (256, 256, 3) | uint8 | 右腕相机 |
| `observation/state` | (14,) | float32 | 关节状态 |
| `action` | (14,) | float32 | 关节动作 |
| `reward` | scalar | float32 | 最后一步为 1.0 |
| `language_instruction` | text | string | 随机采样的语言指令 |

## 关键配置

- **数据集命名**: `{task_name}_{robot_type}_{episode_num}`（如 `beat_block_hammer_aloha_agilex_50`），由环境变量控制
- **并行度**: `N_WORKERS=40`, `MAX_PATHS_IN_MEMORY=80`（在 `robotwin_dataset_builder.py` 中）
- **图像尺寸**: 统一 resize 到 256x256
- **动作维度**: 14D = left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1)

## 完整示例

```bash
# 1. 预处理原始数据
conda activate RoboTwin
python aloha_robotwin/process_data.py \
  beat_block_hammer aloha-agilex 50 \
  /path/to/RoboTwin2.0/dataset/beat_block_hammer/aloha-agilex_clean_50

# 2. 构建 TFDS
conda activate rlds_env
export ROBOTWIN_DATA_PATH="processed_data/beat_block_hammer-aloha-agilex-50"
export TASK_NAME="beat_block_hammer"
export ROBOT_TYPE="aloha-agilex"
export EPISODE_NUM=50

tfds build aloha_robotwin/robotwin_dataset_builder.py \
  --data_dir=/path/to/datasets/tfds
```

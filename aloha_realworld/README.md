# ALOHA Real-World RLDS Dataset Builder

将真机 ALOHA 采集的 HDF5 数据转换为 RLDS/TFDS 格式，供 VLA-Adapter 训练使用。

## 目录结构

```
aloha_realworld/
├── aloha_realworld_dataset_builder.py       # TFDS builder（语言指令从 task name 生成）
├── aloha_realworld_w_ins_dataset_builder.py # TFDS builder（语言指令从 instructions.json 读取）
├── conversion_utils.py                      # 多线程 TFDS 构建基类
├── transform_realworld.sh                   # 批量构建脚本（无 instruction 文件）
├── transform_realworld_w_ins.sh             # 批量构建脚本（有 instruction 文件）
├── CITATIONS.bib
└── README.md
```

## 输入数据格式

真机采集的 HDF5 文件，每个 episode 一个文件：

```
datasets/cobot_aloha/{task_name}/
├── episode_0.hdf5
├── episode_1.hdf5
├── ...
└── instructions.json   # 可选，w_ins 版本需要
```

每个 HDF5 文件结构：
- `/action` — (T, 14) float32，关节动作
- `/observations/qpos` — (T, 14) float32，关节状态
- `/observations/images/cam_high` — (T, 480, 640, 3) uint8，头部相机
- `/observations/images/cam_left_wrist` — (T, 480, 640, 3) uint8，左腕相机
- `/observations/images/cam_right_wrist` — (T, 480, 640, 3) uint8，右腕相机

样例（episode_0）：
```
qpos shape: (900, 14)
action shape: (900, 14)
cam_high: 900 frames of 480x640x3
cam_left_wrist: 900 frames of 480x640x3
cam_right_wrist: 900 frames of 480x640x3
```

## 两个 Builder 的区别

| | `aloha_realworld_dataset_builder.py` | `aloha_realworld_w_ins_dataset_builder.py` |
|---|---|---|
| 语言指令来源 | task name 自动生成（如 `bowl_stack_and_shelf` → `"bowl stack and shelf"`） | 从 `instructions.json` 按 episode id 查找英文指令 |
| 适用场景 | 无 instruction 文件的任务 | 有人工标注指令的任务 |
| 构建脚本 | `transform_realworld.sh` | `transform_realworld_w_ins.sh` |

## 使用方法

```bash
conda activate rlds_env

# 方式一：无 instruction 文件
bash aloha_realworld/transform_realworld.sh

# 方式二：有 instruction 文件
bash aloha_realworld/transform_realworld_w_ins.sh
```

单任务手动构建：

```bash
export ALOHA_REALWORLD_DATA_PATH="/path/to/datasets/cobot_aloha/{task_name}"
export TASK_NAME="bowl_stack_and_shelf"
export ROBOT_TYPE="aloha-realworld"
export EPISODE_NUM=50

tfds build aloha_realworld/aloha_realworld_w_ins_dataset_builder.py \
  --data_dir=/path/to/output/tfds
```

## 输出 RLDS 数据集结构

处理时所有图像 resize 到 256x256。每个 step 包含：

| 字段 | Shape | 类型 | 说明 |
|------|-------|------|------|
| `observation/image` | (256, 256, 3) | uint8 | 头部相机 |
| `observation/left_wrist_image` | (256, 256, 3) | uint8 | 左腕相机 |
| `observation/right_wrist_image` | (256, 256, 3) | uint8 | 右腕相机 |
| `observation/state` | (14,) | float32 | 关节状态 |
| `action` | (14,) | float32 | 关节动作 |
| `reward` | scalar | float32 | 最后一步为 1.0 |
| `language_instruction` | text | string | 语言指令 |

## 关键配置

- **数据集命名**: `{task_name}_{robot_type}_{episode_num}`（如 `bowl_stack_and_shelf_aloha_realworld_50`），由环境变量控制
- **并行度**: `N_WORKERS=40`, `MAX_PATHS_IN_MEMORY=80`
- **图像尺寸**: 480x640 → 256x256（INTER_AREA 缩放）
- **动作维度**: 14D = left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1)

## 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `TASK_NAME` | 任务名称 | `open_the_box` |
| `ROBOT_TYPE` | 机器人类型 | `aloha-realworld` |
| `EPISODE_NUM` | Episode 数量 | `10` |
| `ALOHA_REALWORLD_DATA_PATH` | HDF5 数据目录 | `{DATA_ROOT}/{TASK_NAME}` |
| `ALOHA_REALWORLD_DATA_ROOT` | 数据根目录 | `${ROOT_DIR}/datasets/cobot_aloha` |

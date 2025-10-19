# RoboTwin RLDS Dataset Builder

Efficient and robust data processing pipeline for converting RoboTwin demonstrations into TFDS format for vision-language-action model training.

## Features

✅ **Multi-camera support** - All 4 cameras (head, left wrist, right wrist, front)  
✅ **Optimized image processing** - Single-stage resizing for better quality  
✅ **Flexible instructions** - Supports both seen and unseen task descriptions  
✅ **Robust error handling** - Graceful failures with informative logging  
✅ **Parallel processing** - Multi-threaded TFDS conversion  
✅ **Validation tools** - Built-in data integrity checks

## Pipeline Overview

```
Raw RoboTwin Data
    ↓
[process_data.py]  ← Preprocess episodes
    ↓
Intermediate HDF5 (256×256 images, numpy arrays)
    ↓
[robotwin_dataset_builder.py]  ← Build TFDS dataset
    ↓
TFDS Format (ready for training)
```

## Quick Start

### Step 1: Preprocess Raw Data

```bash
python aloha_robotwin/process_data.py \
    <task_name> \
    <robot_setting> \
    <num_episodes> \
    <raw_data_path>
```

**Example:**
```bash
python aloha_robotwin/process_data.py \
    move_can_pot \
    aloha-agilex \
    50 \
    /path/to/raw/robotwin/data
```

This will create: `processed_data/move_can_pot-aloha-agilex-50/`

### Step 2: Validate Processed Data (Optional)

```bash
python aloha_robotwin/validate_processed_data.py \
    processed_data/move_can_pot-aloha-agilex-50 \
    --verbose
```

### Step 3: Build TFDS Dataset

```bash
export ROBOTWIN_DATA_PATH="$(pwd)/processed_data/move_can_pot-aloha-agilex-50"
export TASK_NAME="move_can_pot"
export DEMO_TYPE="clean"
export EPISODE_NUM="50"

tfds build aloha_robotwin/robotwin_dataset_builder.py \
    --data_dir=/path/to/tfds/output
```

### Batch Processing Multiple Tasks

```bash
bash transform_alltasks.sh
```

Edit `transform_alltasks.sh` to configure:
- Task names
- Robot type
- Number of episodes
- Input/output paths

## Data Format

### Input (Raw RoboTwin)
```
raw_data/
├── data/
│   ├── episode0.hdf5  (joint_action, observations)
│   ├── episode1.hdf5
│   └── ...
└── instructions/
    ├── episode0.json  (seen, unseen instructions)
    ├── episode1.json
    └── ...
```

### Output (Processed)
```
processed_data/task-setting-num/
├── episode_0/
│   ├── episode_0.hdf5  (actions, observations/qpos, observations/images)
│   └── instructions.json
├── episode_1/
│   └── ...
```

### TFDS Features

```python
{
  'steps': Dataset({
    'observation': {
      'image': Image(256, 256, 3),           # Head camera
      'left_wrist_image': Image(256, 256, 3),
      'right_wrist_image': Image(256, 256, 3),
      'low_cam_image': Image(256, 256, 3),   # Front camera (optional)
      'state': Tensor(14,),                  # Joint positions
    },
    'action': Tensor(14,),                   # Target joint positions
    'reward': Scalar(float32),
    'discount': Scalar(float32),
    'is_first': Scalar(bool),
    'is_last': Scalar(bool),
    'is_terminal': Scalar(bool),
    'language_instruction': Text,
  }),
  'episode_metadata': {
    'file_path': Text,
  }
}
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `ROBOTWIN_DATA_PATH` | Path to processed data | (required) |
| `TASK_NAME` | Task identifier | `handover_mic` |
| `DEMO_TYPE` | Demo setting | `clean` |
| `EPISODE_NUM` | Number of episodes | `50` |

### Processing Parameters

**process_data.py:**
- Image size: 256×256 (hardcoded for consistency)
- Cameras: Auto-detected from raw data
- Action: Absolute joint positions (14D)

**robotwin_dataset_builder.py:**
- Workers: 40 (adjust based on available CPU)
- Memory buffer: 80 episodes
- Image encoding: JPEG (handled by TFDS)

## Troubleshooting

### Issue: Missing cameras in output
**Solution:** Check if raw data contains all camera keys. The pipeline auto-detects available cameras.

### Issue: Shape mismatch errors
**Solution:** Run validation script to identify specific issues:
```bash
python validate_processed_data.py processed_data/task-name-num/
```

### Issue: Memory errors during TFDS build
**Solution:** Reduce `N_WORKERS` or `MAX_PATHS_IN_MEMORY` in `robotwin_dataset_builder.py`

### Issue: No episodes found
**Solution:** Verify `ROBOTWIN_DATA_PATH` is correct and contains `episode_*/episode_*.hdf5` files

## Code Quality

- **Type hints** for better IDE support
- **Comprehensive docstrings** following Google style
- **Error handling** with informative messages
- **Progress bars** for long-running operations
- **Logging** for debugging and monitoring

## Citation

If you use this dataset builder, please cite the RoboTwin project:

```bibtex
@article{robotwin2024,
  title={RoboTwin: Dual-Arm Robot Benchmark with Generative Digital Twins},
  author={Your Name and Others},
  journal={arXiv preprint},
  year={2024}
}
```

## License

See LICENSE file in the repository root.

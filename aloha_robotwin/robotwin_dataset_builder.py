"""
TFDS Dataset Builder for RoboTwin demonstrations.

This builder converts preprocessed RoboTwin episodes into TFDS format
for efficient training with vision-language-action models.
"""

from typing import Iterator, Tuple, Any
import os
import h5py
import glob
import numpy as np
import tensorflow_datasets as tfds
import json
from conversion_utils import MultiThreadedDatasetBuilder


def _generate_examples(paths) -> Iterator[Tuple[str, Any]]:
    """Generate RLDS episodes from preprocessed HDF5 files.
    
    Args:
        paths: List of paths to episode HDF5 files
        
    Yields:
        Tuple of (episode_path, episode_dict) for each episode
    """
    
    def _parse_episode(episode_path):
        """Parse a single episode from HDF5 file.
        
        Args:
            episode_path: Path to episode HDF5 file
            
        Returns:
            Tuple of (episode_path, sample_dict) or None if parsing fails
        """
        try:
            # Load episode data
            with h5py.File(episode_path, "r") as f:
                actions = f["/action"][()]
                states = f["/observations/qpos"][()]
                
                # Load all available camera views
                images = {}
                img_group = f["/observations/images"]
                for cam_name in img_group.keys():
                    images[cam_name] = img_group[cam_name][()]
            
            # Load language instructions
            episode_dir = os.path.dirname(episode_path)
            instruction_path = os.path.join(episode_dir, "instructions.json")
            
            with open(instruction_path, "r") as f:
                instruction_data = json.load(f)
            
            # Combine seen and unseen instructions for sampling
            all_instructions = instruction_data.get("seen", []) + instruction_data.get("unseen", [])
            
            if not all_instructions:
                print(f"[WARNING] No instructions found for {episode_path}")
                return None
            
            # Randomly sample one instruction for this episode
            instruction = np.random.choice(all_instructions)
            
            # Validate data dimensions
            T = actions.shape[0]
            if not all(imgs.shape[0] == T for imgs in images.values()):
                print(f"[ERROR] Timestep mismatch in {episode_path}")
                return None
            
            # Build episode steps
            steps = []
            for t in range(T):
                # Construct observation dict with all available cameras
                observation = {
                    "state": states[t].astype(np.float32)
                }
                
                # Map camera names to expected observation keys
                camera_map = {
                    "cam_high": "image",
                    "cam_left_wrist": "left_wrist_image",
                    "cam_right_wrist": "right_wrist_image",
                    "cam_low": "low_cam_image"
                }
                
                for cam_key, obs_key in camera_map.items():
                    if cam_key in images:
                        observation[obs_key] = images[cam_key][t]
                
                # Create step dictionary
                step = {
                    "observation": observation,
                    "action": actions[t].astype(np.float32),
                    "discount": np.float32(1.0),
                    "reward": np.float32(1.0 if t == T - 1 else 0.0),
                    "is_first": t == 0,
                    "is_last": t == T - 1,
                    "is_terminal": t == T - 1,
                    "language_instruction": instruction,
                }
                steps.append(step)
            
            # Create episode sample
            sample = {
                "steps": steps,
                "episode_metadata": {
                    "file_path": episode_path
                }
            }
            
            return episode_path, sample
            
        except Exception as e:
            print(f"[ERROR] Failed to parse {episode_path}: {e}")
            return None
    
    # Parse all episodes
    for episode_path in paths:
        result = _parse_episode(episode_path)
        if result is not None:
            yield result


def get_dataset_name():
    """Generate dataset name from environment variables.
    
    Returns:
        Dataset name string in format: {task}_{demo_type}_{num_episodes}
    """
    task_name = os.environ.get("TASK_NAME", "handover_mic")
    demo_type = os.environ.get("DEMO_TYPE", "clean").replace("-", "_").lower()
    episode_num = os.environ.get("EPISODE_NUM", "50")
    return f"{task_name}_{demo_type}_{episode_num}"


class RobotwinDatasetBuilder(MultiThreadedDatasetBuilder):
    """TFDS DatasetBuilder for RoboTwin demonstrations."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {
        "1.0.0": "Initial release with multi-camera support.",
    }
    
    N_WORKERS = 40  # Parallel workers for data conversion
    MAX_PATHS_IN_MEMORY = 80  # Episodes to buffer in memory
    PARSE_FCN = _generate_examples
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def name(self) -> str:
        """Dynamic dataset name based on task."""
        return get_dataset_name()

    def _info(self) -> tfds.core.DatasetInfo:
        """Dataset metadata and feature specifications."""
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "image": tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format="jpeg",
                            doc="Primary camera (head/top-down view).",
                        ),
                        "left_wrist_image": tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format="jpeg",
                            doc="Left wrist camera view.",
                        ),
                        "right_wrist_image": tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format="jpeg",
                            doc="Right wrist camera view.",
                        ),
                        "low_cam_image": tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format="jpeg",
                            doc="Low/front camera view (optional).",
                        ),
                        "state": tfds.features.Tensor(
                            shape=(14,),
                            dtype=np.float32,
                            doc="Robot joint state: [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)].",
                        ),
                    }),
                    "action": tfds.features.Tensor(
                        shape=(14,),
                        dtype=np.float32,
                        doc="Target joint positions (absolute, not relative).",
                    ),
                    "discount": tfds.features.Scalar(
                        dtype=np.float32,
                        doc="Discount factor (always 1.0 for demonstrations)."
                    ),
                    "reward": tfds.features.Scalar(
                        dtype=np.float32,
                        doc="Reward signal (1.0 at episode end, 0.0 otherwise)."
                    ),
                    "is_first": tfds.features.Scalar(
                        dtype=np.bool_,
                        doc="True on first step of episode."
                    ),
                    "is_last": tfds.features.Scalar(
                        dtype=np.bool_,
                        doc="True on last step of episode."
                    ),
                    "is_terminal": tfds.features.Scalar(
                        dtype=np.bool_,
                        doc="True on terminal step (always True for demonstrations)."
                    ),
                    "language_instruction": tfds.features.Text(
                        doc="Natural language task instruction."
                    ),
                }),
                "episode_metadata": tfds.features.FeaturesDict({
                    "file_path": tfds.features.Text(
                        doc="Path to source HDF5 file."
                    ),
                }),
            })
        )

    def _split_paths(self):
        """Define file paths for data splits.
        
        Returns:
            Dictionary mapping split names to file paths
        """
        data_path = os.environ.get(
            "ROBOTWIN_DATA_PATH",
            "/home/ubuntu/projects/vla_projects/new_robotwin/RoboTwin/rlds_dataset_builder/aloha_robotwin/processed_data"
        )

        # Search for all episode HDF5 files recursively
        search_pattern = os.path.join(data_path, "**", "*.hdf5")
        train_paths = sorted(glob.glob(search_pattern, recursive=True))

        if not train_paths:
            raise ValueError(f"No episodes found at {search_pattern}")

        print(f"[INFO] Found {len(train_paths)} episodes in {data_path}")

        return {
            "train": train_paths,
        }

from typing import Iterator, Tuple, Any
import os
import h5py
import glob
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import json
from conversion_utils import MultiThreadedDatasetBuilder


def _generate_examples(paths) -> Iterator[Tuple[str, Any]]:
    """Yields episodes for list of data paths."""
    
    
    def _parse_example(episode_path):

        
        # derive task path from episode path
        # episode_path is like .../processed_data/{task_name}-{demo_type}-{episode_num}/episode_{i}/episode_{i}.hdf5
        task_path = os.path.dirname(episode_path)

        print(episode_path)
            # Load raw data
        with h5py.File(episode_path, "r") as F:
            actions = F["/action"][()]
            states = F["/observations/qpos"][()]
            images = F["/observations/images/cam_high"][()]  # Primary camera (top-down view)
            left_wrist_images = F["/observations/images/cam_left_wrist"][()]  # Left wrist camera
            right_wrist_images = F["/observations/images/cam_right_wrist"][()]  # Right wrist camera

        # Get language instruction
        episode_id_str = os.path.basename(episode_path).split('_')[-1].split('.')[0] # episode_0.hdf5 -> 0
        episode_id = int(episode_id_str)
        instruction_data_path = os.path.join(task_path, "instructions.json")
        with open(instruction_data_path, 'r') as f:
            instructions_data = json.load(f)
        # random choice from seen or unseen instructions
        command = np.random.choice(instructions_data["instructions"])
        print(instructions_data["instructions"])
        # Assemble episode: here we're assuming demos so we set reward to 1 at the end
        episode = []
        for i in range(actions.shape[0]):
            episode.append({
                'observation': {
                    'image': images[i],
                    'left_wrist_image': left_wrist_images[i],
                    'right_wrist_image': right_wrist_images[i],
                    'state': np.asarray(states[i], np.float32),
                },
                'action': np.asarray(actions[i], dtype=np.float32),
                'discount': 1.0,
                'reward': float(i == (actions.shape[0] - 1)),
                'is_first': i == 0,
                'is_last': i == (actions.shape[0] - 1),
                'is_terminal': i == (actions.shape[0] - 1),
                'language_instruction': command,
            })

        # Create output data sample
        sample = {
            'steps': episode,
            'episode_metadata': {
                'file_path': episode_path
            }
        }

        # If you want to skip an example for whatever reason, simply return None
        return episode_path, sample

    # For smallish datasets, use single-thread parsing
    for sample in paths:
        ret = _parse_example(sample)
        yield ret


def get_dataset_name():
    task_name = os.environ.get('TASK_NAME', 'handover_mic')
    robot_type = os.environ.get('ROBOT_TYPE', 'aloha-aligex').replace("-", "_").lower()
    episode_num = os.environ.get('EPISODE_NUM', '50')
    return f"{task_name}_{robot_type}_{episode_num}"

class RobotwinDatasetBuilder(MultiThreadedDatasetBuilder):
    """DatasetBuilder for robotwin dataset."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
      '1.0.0': 'Initial release.',
    }
    N_WORKERS = 40             # number of parallel workers for data conversion
    MAX_PATHS_IN_MEMORY = 80   # number of paths converted & stored in memory before writing to disk
                               # -> the higher the faster / more parallel conversion, adjust based on avilable RAM
                               # note that one path may yield multiple episodes and adjust accordingly
    PARSE_FCN = _generate_examples      # handle to parse function from file paths to RLDS episodes
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def name(self) -> str:
        return get_dataset_name()

    def _info(self) -> tfds.core.DatasetInfo:
        """Dataset metadata (homepage, citation,...)."""
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format='jpeg',
                            doc='Main camera RGB observation.',
                        ),
                        'left_wrist_image': tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format='jpeg',
                            doc='Left wrist camera RGB observation.',
                        ),
                        'right_wrist_image': tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format='jpeg',
                            doc='Right wrist camera RGB observation.',
                        ),
                        'state': tfds.features.Tensor(
                            shape=(14,),
                            dtype=np.float32,
                            doc='Robot joint state (7D left arm + 7D right arm).',
                        ),
                    }),
                    'action': tfds.features.Tensor(
                        shape=(14,),
                        dtype=np.float32,
                        doc='Robot arm action.',
                    ),
                    'discount': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Discount if provided, default to 1.'
                    ),
                    'reward': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Reward if provided, 1 on final step for demos.'
                    ),
                    'is_first': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on first step of the episode.'
                    ),
                    'is_last': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode.'
                    ),
                    'is_terminal': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode if it is a terminal step, True for demos.'
                    ),
                    'language_instruction': tfds.features.Text(
                        doc='Language Instruction.'
                    ),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(
                        doc='Path to the original data file.'
                    ),
                }),
            }))

    def _split_paths(self):
        """Define filepaths for data splits."""
        # Read configuration from environment variables
        data_path = os.environ.get('ROBOTWIN_DATA_PATH', '/home/ubuntu/projects/vla_projects/new_robotwin/RoboTwin/rlds_dataset_builder/aloha_robotwin/processed_data')

        search_path = os.path.join(data_path, "**", "*.hdf5")
        # print(search_path)
        train_paths = sorted(glob.glob(search_path, recursive=True))

        if not train_paths:
            raise ValueError(f"No episodes found at {search_path}")

        return {
            "train": train_paths,
        } 
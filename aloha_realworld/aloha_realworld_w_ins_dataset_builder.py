from typing import Iterator, Tuple, Any, Dict, Optional

import glob
import os
import json

import h5py
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import cv2

from aloha_realworld.conversion_utils import MultiThreadedDatasetBuilder


DEFAULT_DATA_ROOT = os.path.join(os.environ.get("ROOT_DIR", ""), "datasets", "cobot_aloha")
TARGET_IMAGE_SHAPE = (256, 256)  # (H, W)
_INSTRUCTION_CACHE: Dict[str, Dict[int, str]] = {}


def _instruction_dirs_to_check(episode_path: str) -> Iterator[str]:
    """Return candidate directories that might house instructions.json."""
    seen = set()
    env_path = os.environ.get('ALOHA_REALWORLD_DATA_PATH')
    if env_path:
        abs_env_path = os.path.abspath(env_path)
        if abs_env_path not in seen:
            seen.add(abs_env_path)
            yield abs_env_path

    current_dir = os.path.dirname(os.path.abspath(episode_path))
    if current_dir not in seen:
        seen.add(current_dir)
        yield current_dir


def _load_instruction_map(directory: str) -> Dict[int, str]:
    """Load instructions for a specific dataset directory if available."""
    abs_dir = os.path.abspath(directory)
    if abs_dir in _INSTRUCTION_CACHE:
        return _INSTRUCTION_CACHE[abs_dir]

    instruction_file = os.path.join(abs_dir, "instructions.json")
    if not os.path.exists(instruction_file):
        _INSTRUCTION_CACHE[abs_dir] = {}
        return {}

    try:
        with open(instruction_file, "r") as f:
            instruction_data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Failed to load instructions from {instruction_file}: {exc}")
        _INSTRUCTION_CACHE[abs_dir] = {}
        return {}

    mapping = {}
    for item in instruction_data.get("instructions", []):
        idx = item.get("id")
        text = item.get("en") or item.get("instruction") or item.get("text")
        if idx is None or not text:
            continue
        try:
            mapping[int(idx)] = text
        except (TypeError, ValueError):
            continue

    _INSTRUCTION_CACHE[abs_dir] = mapping
    return mapping


def _extract_episode_id(episode_path: str) -> Optional[int]:
    """Parse the numeric id from filenames like episode_42.hdf5."""
    base_name = os.path.splitext(os.path.basename(episode_path))[0]
    for part in reversed(base_name.split("_")):
        if part.isdigit():
            return int(part)
    return None


def _lookup_instruction(episode_path: str, fallback: str) -> str:
    """Return language instruction for the episode if possible."""
    episode_id = _extract_episode_id(episode_path)
    if episode_id is None:
        return fallback

    for directory in _instruction_dirs_to_check(episode_path):
        instruction_map = _load_instruction_map(directory)
        if episode_id in instruction_map:
            return instruction_map[episode_id]
    return fallback


def _generate_examples(paths) -> Iterator[Tuple[str, Any]]:
    """Yields RLDS examples for a list of episode files."""

    def _parse_example(episode_path: str):
        task_name = os.path.basename(os.path.dirname(episode_path))
        command = _lookup_instruction(episode_path, task_name.replace("_", " "))
        print(f"Parsing episode: {episode_path}")

        with h5py.File(episode_path, "r") as F:
            actions = F["/action"][()]
            states = F["/observations/qpos"][()]
            images = _resize_frames(F["/observations/images/cam_high"][()])
            left_wrist_images = _resize_frames(F["/observations/images/cam_left_wrist"][()])
            right_wrist_images = _resize_frames(F["/observations/images/cam_right_wrist"][()])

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

        sample = {
            'steps': episode,
            'episode_metadata': {
                'file_path': episode_path
            }
        }
        return episode_path, sample

    for sample in paths:
        yield _parse_example(sample)


def _resize_frames(frames: np.ndarray) -> np.ndarray:
    """Resize frames to 256x256 (matching Robotwin preprocessing)."""
    if frames.shape[1:3] == TARGET_IMAGE_SHAPE:
        return frames
    width_height = (TARGET_IMAGE_SHAPE[1], TARGET_IMAGE_SHAPE[0])
    resized = [cv2.resize(frame, width_height, interpolation=cv2.INTER_AREA) for frame in frames]
    return np.asarray(resized, dtype=np.uint8)


def get_dataset_name() -> str:
    task_name = os.environ.get('TASK_NAME', 'open_the_box')
    robot_type = os.environ.get('ROBOT_TYPE', 'aloha-realworld').replace("-", "_").lower()
    episode_num = os.environ.get('EPISODE_NUM', '10')
    return f"{task_name}_{robot_type}_{episode_num}"


class AlohaRealworldDatasetBuilder(MultiThreadedDatasetBuilder):
    """General dataset builder for real-world ALOHA tasks."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
        '1.0.0': 'Initial release.',
    }
    N_WORKERS = 40
    MAX_PATHS_IN_MEMORY = 80
    PARSE_FCN = _generate_examples

    @property
    def name(self) -> str:
        return get_dataset_name()

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(
                            shape=(256, 256, 3),
                            dtype=np.uint8,
                            encoding_format='jpeg',
                            doc='Top camera RGB observation.',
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
                        doc='Discount, defaults to 1.',
                    ),
                    'reward': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Reward, 1.0 on the final step for demos.',
                    ),
                    'is_first': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on the first step of an episode.',
                    ),
                    'is_last': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on the final step of an episode.',
                    ),
                    'is_terminal': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on terminal episode steps (final step for demos).',
                    ),
                    'language_instruction': tfds.features.Text(
                        doc='Language instruction built from the task name.',
                    ),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(
                        doc='Path to the original data file.',
                    ),
                }),
            }))

    def _split_paths(self):
        task_name = os.environ.get('TASK_NAME', 'open_the_box')
        base_data_root = os.environ.get('ALOHA_REALWORLD_DATA_ROOT', DEFAULT_DATA_ROOT)
        task_data_path = os.environ.get(
            'ALOHA_REALWORLD_DATA_PATH',
            os.path.join(base_data_root, task_name)
        )
        search_path = os.path.join(task_data_path, "**", "*.hdf5")
        train_paths = sorted(glob.glob(search_path, recursive=True))

        if not train_paths:
            raise ValueError(f"No episodes found at {search_path}")

        return {"train": train_paths}

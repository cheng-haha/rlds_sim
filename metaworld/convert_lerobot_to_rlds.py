#!/usr/bin/env python3
"""
Convert LeRobot dataset to RLDS format and save it as HDF5 files.

This script processes LeRobot datasets and converts them into a structured HDF5 format,
ensuring all camera images are resized to 256x256 and language instructions are preserved.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import logging
import multiprocessing as mp

import numpy as np
import torch
import h5py
import cv2
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Constants
TARGET_IMAGE_SIZE = (256, 256)
# HDF5 compression settings (lossless)
HDF5_COMPRESSION = "gzip"  # or "lzf" for faster but larger files
HDF5_COMPRESSION_OPTS = 4   # 0-9 for gzip, trade-off between speed and ratio
DEFAULT_REPO_ID = 'lerobot/metaworld_mt50'
DEFAULT_OUTPUT_DIR = "/inspire/hdd/ws-f4d69b29-e0a5-44e6-bd92-acf4de9990f0/public-project/chengdongzhou-240108390137/datasets/lerobot/hdf5/metaworld"
DEFAULT_ROOT_DIR = "/inspire/hdd/ws-f4d69b29-e0a5-44e6-bd92-acf4de9990f0/public-project/chengdongzhou-240108390137/datasets/lerobot/metaworld_mt50"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class EpisodeSampler(torch.utils.data.Sampler):
    """Sampler for extracting specific episode frames from a LeRobot dataset."""
    
    def __init__(self, dataset: LeRobotDataset, episode_index: int):
        """Initialize sampler for a specific episode.
        
        Args:
            dataset: The LeRobot dataset
            episode_index: Index of the episode to sample
        """
        from_idx = dataset.episode_data_index["from"][episode_index].item()
        to_idx = dataset.episode_data_index["to"][episode_index].item()
        self.frame_ids = range(from_idx, to_idx)
        
    def __iter__(self):
        return iter(self.frame_ids)
        
    def __len__(self):
        return len(self.frame_ids)


class ImageProcessor:
    """Handles image processing operations."""
    
    @staticmethod
    def convert_and_resize_image(
        image_tensor: torch.Tensor, 
        target_size: Tuple[int, int] = TARGET_IMAGE_SIZE
    ) -> np.ndarray:
        """Convert CHW float32 tensor to HWC uint8 numpy array and resize.
        
        Args:
            image_tensor: Input image tensor in CHW format
            target_size: Target size as (width, height)
            
        Returns:
            Resized image as numpy array in HWC format
            
        Raises:
            ValueError: If input tensor format is not supported
        """
        if not (image_tensor.dtype == torch.float32 and image_tensor.ndim == 3):
            return image_tensor.numpy()
            
        c, h, w = image_tensor.shape
        if c != 3:
            return image_tensor.numpy()
            
        # Convert CHW float32 -> HWC uint8
        hwc_uint8 = (image_tensor * 255).type(torch.uint8).permute(1, 2, 0).numpy()
        
        # Resize using OpenCV with high-quality interpolation
        resized_image = cv2.resize(hwc_uint8, target_size, interpolation=cv2.INTER_LINEAR)
        
        return resized_image


class FrameProcessor:
    """Processes individual frames from the dataset."""
    
    def __init__(self, camera_keys: List[str]):
        """Initialize frame processor.
        
        Args:
            camera_keys: List of camera key names in the dataset
        """
        self.camera_keys = camera_keys
        self.image_processor = ImageProcessor()
    
    def process_batch(self, batch: Dict[str, Any], episode_idx: int, frame_idx: int = 0) -> Dict[str, Any]:
        """Process a single batch into a frame dictionary.
        
        Args:
            batch: Batch data from the dataloader
            episode_idx: Episode index for error reporting
            frame_idx: Frame index within the episode
            
        Returns:
            Processed frame dictionary
            
        Raises:
            ValueError: If required fields are missing or invalid
        """
        frame = {}
        
        # Process observation state
        if 'observation.state' in batch:
            frame['state'] = batch['observation.state'][0].numpy()
        
        # Process actions
        if 'action' in batch:
            frame['action'] = batch['action'][0].numpy()
        
        # Process rewards
        if 'next.reward' in batch:
            frame['reward'] = batch['next.reward'][0].item()
        
        # Process camera images
        self._process_camera_images(batch, frame)
        
        if frame_idx == 0: # Matters! we only need one instruction of the episode
            # Process language instruction (required)
            self._process_language_instruction(batch, frame, episode_idx, frame_idx)
        
        return frame
    
    def _process_camera_images(self, batch: Dict[str, Any], frame: Dict[str, Any]) -> None:
        """Process camera images in the batch."""
        for key in self.camera_keys:
            if key in batch:
                processed_key = key.replace('.', '_')
                frame[processed_key] = self.image_processor.convert_and_resize_image(batch[key][0])
    
    def _process_language_instruction(
        self, 
        batch: Dict[str, Any], 
        frame: Dict[str, Any], 
        episode_idx: int,
        frame_idx: int = 0
    ) -> None:
        """Process and validate language instruction."""
        if 'task' not in batch:
            raise ValueError(
                f"Missing 'task' field in batch for episode {episode_idx}. "
                "Language instruction is required."
            )
        
        task_value = batch['task'][0] if isinstance(batch['task'], list) else batch['task'][0]

        # 如果是 bytes 先解码
        if isinstance(task_value, (bytes, bytearray)):
            try:
                task_value = task_value.decode("utf-8")
            except Exception:
                task_value = str(task_value)
        
        # Only print task instruction for the first frame of each episode
        print(f"Episode {episode_idx}: {task_value}")
            
        if task_value is None or str(task_value).strip() == "":
            raise ValueError(
                f"Empty or None language instruction found in episode {episode_idx}. "
                "Language instruction is required."
            )
        
        frame['language_instruction'] = str(task_value)


# -----------------------------------------------------------------------------
# HDF5 WRITER
# -----------------------------------------------------------------------------

class HDF5Writer:
    """Handles writing episode data to HDF5 files."""
    
    @staticmethod
    def save_episode(
        episode_data: List[Dict[str, Any]], 
        episode_idx: int, 
        output_dir: str,
        camera_keys: Optional[List[str]] = None
    ) -> None:
        """Save episode data to HDF5 file.
        
        Args:
            episode_data: List of frame dictionaries
            episode_idx: Episode index
            output_dir: Output directory path
            camera_keys: List of camera keys for metadata
        """
        if not episode_data:
            raise ValueError(f"Episode {episode_idx} has no frames")
        
        # Ensure output directory exists
        output_path = Path(output_dir) / "train"
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save to HDF5
        filepath = output_path / f"episode_{episode_idx:06d}.h5"
        
        with h5py.File(filepath, 'w') as f:
            # 将 language_instruction 保存为文件属性 (episode 级别)
            if episode_data and "language_instruction" in episode_data[0]:
                f.attrs["language_instruction"] = str(episode_data[0]["language_instruction"])
                # 从帧数据中删除该字段，避免创建多余的数据集
                for frame in episode_data:
                    if "language_instruction" in frame:
                        del frame["language_instruction"]

            HDF5Writer._write_metadata(f, episode_idx, camera_keys)
            HDF5Writer._write_frames_data(f, episode_data)
    
    @staticmethod
    def _write_metadata(
        file_handle: h5py.File, 
        episode_idx: int, 
        camera_keys: Optional[List[str]]
    ) -> None:
        """Write metadata to HDF5 file."""
        file_handle.attrs['file_path'] = f"episode_{episode_idx:06d}"
        file_handle.attrs['episode_index'] = episode_idx
        
        if camera_keys:
            processed_camera_keys = [key.replace('.', '_') for key in camera_keys]
            file_handle.attrs['camera_keys'] = np.array(
                processed_camera_keys, 
                dtype=h5py.special_dtype(vlen=str)
            )
    
    @staticmethod
    def _write_frames_data(file_handle: h5py.File, episode_data: List[Dict[str, Any]]) -> None:
        """Write frames data to HDF5 file."""
        frames_group = file_handle.create_group('frames')
        num_frames = len(episode_data)
        first_frame = episode_data[0]
        
        # Create datasets based on first frame structure
        for key, value in first_frame.items():
            # Skip unsupported types silently
            dset_kwargs = {}
            if isinstance(value, np.ndarray):
                dset_kwargs = {
                    "shape": (num_frames, *value.shape),
                    "dtype": value.dtype,
                    "compression": HDF5_COMPRESSION,
                    "compression_opts": HDF5_COMPRESSION_OPTS,
                    "chunks": True,
                }
            elif isinstance(value, (int, float)):
                dtype = np.float32 if isinstance(value, float) else np.int32
                dset_kwargs = {
                    "shape": (num_frames,),
                    "dtype": dtype,
                    "compression": HDF5_COMPRESSION,
                    "compression_opts": HDF5_COMPRESSION_OPTS,
                    "chunks": True,
                }
            elif isinstance(value, str):
                # h5py doesn't support compression for variable-length str dtype
                dset_kwargs = {
                    "shape": (num_frames,),
                    "dtype": h5py.special_dtype(vlen=str),
                }

            if dset_kwargs:
                frames_group.create_dataset(key, **dset_kwargs)
        
        # Fill datasets with frame data
        for frame_idx, frame in enumerate(episode_data):
            for key, value in frame.items():
                if key in frames_group:
                    frames_group[key][frame_idx] = value if isinstance(value, (np.ndarray, int, float, str)) else str(value)


# -----------------------------------------------------------------------------
# WORKER FUNCTION (module-level, picklable)
# -----------------------------------------------------------------------------


def process_episode_worker(args_tuple):
    """Module-level worker for multiprocessing (must be picklable).

    Args:
        args_tuple: (ep_idx, repo_id, root, output_dir, num_workers)
    """
    ep_idx, repo_id, root, output_dir, num_workers = args_tuple
    conv = LeRobotConverter(repo_id=repo_id, root=root, num_workers=num_workers)
    episode_data = conv._process_episode(ep_idx)
    HDF5Writer.save_episode(episode_data, ep_idx, output_dir, conv.dataset.meta.camera_keys)


# -----------------------------------------------------------------------------
# CONVERTER
# -----------------------------------------------------------------------------
class LeRobotConverter:
    """Main converter class for LeRobot to RLDS format conversion."""
    
    def __init__(self, repo_id: str, root: Optional[str] = None, num_workers: int = 0):
        """Initialize the converter.
        
        Args:
            repo_id: Repository ID of the dataset
            root: Root directory for local dataset
        """
        self.repo_id = repo_id
        self.num_workers = num_workers
        self.dataset = LeRobotDataset(repo_id, root=root)
        self.frame_processor = FrameProcessor(self.dataset.meta.camera_keys)
        
        logger.info(f"Loaded dataset: {repo_id}")
        logger.info(f"Total episodes: {len(self.dataset.episode_data_index['from'])}")
        logger.info(f"Camera keys: {self.dataset.meta.camera_keys}")
    
    def convert_and_save(self, output_dir: str) -> None:
        """Convert dataset and save to output directory.
        
        Args:
            output_dir: Directory to save the converted dataset
        """
        num_episodes = len(self.dataset.episode_data_index["from"])
        
        logger.info(f"Starting conversion of {num_episodes} episodes...")
        
        for episode_idx in tqdm(range(num_episodes), desc="Converting episodes"):
            episode_data = self._process_episode(episode_idx)
            HDF5Writer.save_episode(
                episode_data, 
                episode_idx, 
                output_dir, 
                self.dataset.meta.camera_keys
            )
        
        logger.info(f"Successfully converted {num_episodes} episodes to {output_dir}")
    
    def _process_episode(self, episode_idx: int) -> List[Dict[str, Any]]:
        """Process a single episode and return frame data.
        
        Args:
            episode_idx: Index of the episode to process
            
        Returns:
            List of processed frame dictionaries
        """
        sampler = EpisodeSampler(self.dataset, episode_idx)
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=self.num_workers,
        )
        
        episode_frames = []
        for frame_idx, batch in enumerate(dataloader):
            frame = self.frame_processor.process_batch(batch, episode_idx, frame_idx)
            episode_frames.append(frame)
        
        return episode_frames


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description="Convert LeRobot dataset to RLDS format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help="Name of HuggingFace repository containing a LeRobotDataset"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save the processed dataset"
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=os.cpu_count() or 1,
        help="并行处理 episode 的进程数 (≥1)。",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader 的子进程数，每个 episode 内部读取用。",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=DEFAULT_ROOT_DIR,
        help="Root directory for the dataset stored locally"
    )
    
    return parser


def main() -> None:
    """Main entry point."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    logger.info("LeRobot to RLDS Converter")
    logger.info("=" * 50)
    logger.info(f"Repository ID: {args.repo_id}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Root directory: {args.root}")
    logger.info("=" * 50)
    
    # 计算 episode 总数一次即可，避免重复初始化
    total_eps = LeRobotDataset(args.repo_id, root=args.root).num_episodes

    with mp.get_context("spawn").Pool(processes=args.num_processes) as pool:
        tasks = (
            (ep_idx, args.repo_id, args.root, args.output_dir, args.num_workers)
            for ep_idx in range(total_eps)
        )

        list(
            tqdm(
                pool.imap_unordered(process_episode_worker, tasks),
                total=total_eps,
                desc="Parallel conversion",
            )
        )
    
    logger.info("Conversion completed successfully! 🎉")


if __name__ == "__main__":
    main() 
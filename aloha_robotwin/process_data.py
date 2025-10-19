"""
Preprocess RoboTwin raw HDF5 data into RLDS-compatible format.

This script converts raw RoboTwin demonstrations into an intermediate format
that can be consumed by the TFDS dataset builder.
"""

import os
import h5py
import numpy as np
import cv2
import argparse
import json
from tqdm import tqdm


def load_episode(dataset_path):
    """Load a single episode from HDF5 file.
    
    Args:
        dataset_path: Path to the episode HDF5 file
        
    Returns:
        Tuple of (left_gripper, left_arm, right_gripper, right_arm, image_dict)
    """
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"Dataset does not exist at {dataset_path}")

    with h5py.File(dataset_path, "r") as root:
        left_gripper = root["/joint_action/left_gripper"][()]
        left_arm = root["/joint_action/left_arm"][()]
        right_gripper = root["/joint_action/right_gripper"][()]
        right_arm = root["/joint_action/right_arm"][()]
        
        # Load all available cameras
        image_dict = {}
        for cam_name in root["/observation/"].keys():
            image_dict[cam_name] = root[f"/observation/{cam_name}/rgb"][()]

    return left_gripper, left_arm, right_gripper, right_arm, image_dict


def decode_and_resize_image(image_bytes, size=256):
    """Decode JPEG bytes and resize to target size.
    
    Args:
        image_bytes: JPEG encoded image bytes
        size: Target image size (will be square)
        
    Returns:
        Resized RGB image as numpy array (size, size, 3)
    """
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    img_resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img_resized


def process_episode(episode_idx, raw_data_path, save_path, img_size=256):
    """Process a single episode and save to HDF5.
    
    Args:
        episode_idx: Episode index
        raw_data_path: Path to raw data directory
        save_path: Path to save processed episode
        img_size: Target image size (default: 256)
    """
    # Load instruction data
    instruction_path = os.path.join(raw_data_path, "instructions", f"episode{episode_idx}.json")
    with open(instruction_path, "r") as f:
        instruction_dict = json.load(f)
    
    # Store both seen and unseen instructions for flexible sampling later
    instructions_json = {
        "seen": instruction_dict.get("seen", []),
        "unseen": instruction_dict.get("unseen", [])
    }
    
    # Create episode directory
    episode_dir = os.path.join(save_path, f"episode_{episode_idx}")
    os.makedirs(episode_dir, exist_ok=True)
    
    # Save instructions
    with open(os.path.join(episode_dir, "instructions.json"), "w") as f:
        json.dump(instructions_json, f, indent=2)
    
    # Load episode data
    episode_path = os.path.join(raw_data_path, "data", f"episode{episode_idx}.hdf5")
    left_gripper_all, left_arm_all, right_gripper_all, right_arm_all, image_dict = load_episode(episode_path)
    
    # Check which cameras are available
    available_cameras = list(image_dict.keys())
    camera_mapping = {
        "head_camera": "cam_high",
        "left_camera": "cam_left_wrist", 
        "right_camera": "cam_right_wrist",
        "front_camera": "cam_low"  # Additional camera if available
    }
    
    T = left_gripper_all.shape[0]
    
    # Prepare data containers
    qpos = []  # Current state
    actions = []  # Next state (target joint positions)
    images = {camera_mapping[cam]: [] for cam in available_cameras if cam in camera_mapping}
    
    # Process each timestep
    for t in range(T):
        # Construct joint state: [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)] = 14D
        state = np.concatenate([
            left_arm_all[t],
            [left_gripper_all[t]],
            right_arm_all[t],
            [right_gripper_all[t]]
        ]).astype(np.float32)
        
        # Skip the last timestep for observations (no next action)
        if t < T - 1:
            qpos.append(state)
            
            # Decode and resize images
            for cam_name, cam_key in camera_mapping.items():
                if cam_name in available_cameras:
                    img_bytes = image_dict[cam_name][t]
                    img = decode_and_resize_image(img_bytes, size=img_size)
                    images[cam_key].append(img)
        
        # Action is the next state (skip first timestep)
        if t > 0:
            actions.append(state)
    
    # Save processed data to HDF5
    hdf5_path = os.path.join(episode_dir, f"episode_{episode_idx}.hdf5")
    with h5py.File(hdf5_path, "w") as f:
        # Save actions and states
        f.create_dataset("action", data=np.array(actions), dtype=np.float32)
        
        obs_group = f.create_group("observations")
        obs_group.create_dataset("qpos", data=np.array(qpos), dtype=np.float32)
        
        # Save images (as raw numpy arrays, TFDS will handle JPEG encoding)
        img_group = obs_group.create_group("images")
        for cam_key, img_list in images.items():
            img_array = np.array(img_list, dtype=np.uint8)
            img_group.create_dataset(cam_key, data=img_array, dtype=np.uint8)


def main(args):
    """Main processing function."""
    raw_data_path = args.load_dir
    save_path = f"processed_data/{args.task_name}-{args.setting}-{args.expert_data_num}"
    
    print(f"Processing {args.expert_data_num} episodes from: {raw_data_path}")
    print(f"Output directory: {save_path}")
    
    os.makedirs(save_path, exist_ok=True)
    
    # Process all episodes with progress bar
    for episode_idx in tqdm(range(args.expert_data_num), desc="Processing episodes"):
        try:
            process_episode(
                episode_idx=episode_idx,
                raw_data_path=raw_data_path,
                save_path=save_path,
                img_size=256
            )
        except Exception as e:
            print(f"\n[ERROR] Failed to process episode {episode_idx}: {e}")
            continue
    
    print(f"\n✓ Successfully processed {args.expert_data_num} episodes")
    print(f"  Output saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess RoboTwin episodes for TFDS conversion"
    )
    parser.add_argument(
        "task_name",
        type=str,
        help="Task name (e.g., move_can_pot)"
    )
    parser.add_argument(
        "setting",
        type=str,
        help="Robot setting (e.g., aloha-agilex)"
    )
    parser.add_argument(
        "expert_data_num",
        type=int,
        help="Number of episodes to process"
    )
    parser.add_argument(
        "load_dir",
        type=str,
        help="Path to raw data directory"
    )
    
    args = parser.parse_args()
    main(args)

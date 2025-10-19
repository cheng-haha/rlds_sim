"""
Validation script to verify processed data integrity.

Run this after process_data.py to ensure data is correctly formatted.
"""

import os
import h5py
import json
import argparse
from pathlib import Path


def validate_episode(episode_path):
    """Validate a single episode's data structure and content.
    
    Args:
        episode_path: Path to episode HDF5 file
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check file exists
    if not os.path.exists(episode_path):
        return False, [f"File not found: {episode_path}"]
    
    episode_dir = os.path.dirname(episode_path)
    
    # Validate HDF5 structure
    try:
        with h5py.File(episode_path, "r") as f:
            # Check required datasets
            required_keys = [
                "/action",
                "/observations/qpos",
                "/observations/images"
            ]
            
            for key in required_keys:
                if key not in f:
                    errors.append(f"Missing required dataset: {key}")
            
            # Validate shapes and data types
            if "/action" in f and "/observations/qpos" in f:
                action_shape = f["/action"].shape
                qpos_shape = f["/observations/qpos"].shape
                
                # Check if shapes match (T-1, 14)
                if action_shape != qpos_shape:
                    errors.append(
                        f"Shape mismatch: action {action_shape} vs qpos {qpos_shape}"
                    )
                
                if action_shape[1] != 14:
                    errors.append(f"Invalid action dimension: {action_shape[1]}, expected 14")
            
            # Check camera images
            if "/observations/images" in f:
                img_group = f["/observations/images"]
                expected_cameras = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
                
                available_cameras = list(img_group.keys())
                missing_cameras = set(expected_cameras) - set(available_cameras)
                
                if missing_cameras:
                    errors.append(f"Missing cameras: {missing_cameras}")
                
                # Validate image shapes
                for cam_name in available_cameras:
                    img_array = img_group[cam_name]
                    expected_shape = (None, 256, 256, 3)  # (T, H, W, C)
                    
                    if len(img_array.shape) != 4:
                        errors.append(
                            f"{cam_name}: Invalid shape {img_array.shape}, expected 4D array"
                        )
                    elif img_array.shape[1:] != (256, 256, 3):
                        errors.append(
                            f"{cam_name}: Invalid image size {img_array.shape[1:]}, expected (256, 256, 3)"
                        )
                    
                    if img_array.dtype != 'uint8':
                        errors.append(f"{cam_name}: Invalid dtype {img_array.dtype}, expected uint8")
    
    except Exception as e:
        errors.append(f"Failed to read HDF5: {e}")
    
    # Validate instruction JSON
    instruction_path = os.path.join(episode_dir, "instructions.json")
    
    if not os.path.exists(instruction_path):
        errors.append(f"Missing instructions.json in {episode_dir}")
    else:
        try:
            with open(instruction_path, "r") as f:
                instruction_data = json.load(f)
            
            # Check for seen/unseen keys
            if "seen" not in instruction_data and "unseen" not in instruction_data:
                errors.append("instructions.json must contain 'seen' or 'unseen' key")
            
            # Check if instructions are non-empty
            all_instructions = instruction_data.get("seen", []) + instruction_data.get("unseen", [])
            if not all_instructions:
                errors.append("No instructions found in instructions.json")
        
        except Exception as e:
            errors.append(f"Failed to parse instructions.json: {e}")
    
    return len(errors) == 0, errors


def main(args):
    """Main validation function."""
    processed_dir = args.processed_dir
    
    if not os.path.exists(processed_dir):
        print(f"❌ Directory not found: {processed_dir}")
        return
    
    # Find all episode HDF5 files
    episode_files = sorted(Path(processed_dir).glob("episode_*/episode_*.hdf5"))
    
    if not episode_files:
        print(f"❌ No episode files found in {processed_dir}")
        return
    
    print(f"Found {len(episode_files)} episodes to validate\n")
    
    valid_count = 0
    invalid_count = 0
    
    for episode_file in episode_files:
        is_valid, errors = validate_episode(str(episode_file))
        
        if is_valid:
            valid_count += 1
            if args.verbose:
                print(f"✓ {episode_file.name}")
        else:
            invalid_count += 1
            print(f"✗ {episode_file.name}")
            for error in errors:
                print(f"  - {error}")
    
    print(f"\n{'='*60}")
    print(f"Validation Results:")
    print(f"  ✓ Valid:   {valid_count}/{len(episode_files)}")
    print(f"  ✗ Invalid: {invalid_count}/{len(episode_files)}")
    
    if invalid_count == 0:
        print(f"\n✅ All episodes are valid!")
    else:
        print(f"\n⚠️  {invalid_count} episodes have issues")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate processed RoboTwin episode data"
    )
    parser.add_argument(
        "processed_dir",
        type=str,
        help="Path to processed data directory (e.g., processed_data/move_can_pot-aloha-agilex-50)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print validation result for each episode"
    )
    
    args = parser.parse_args()
    main(args)


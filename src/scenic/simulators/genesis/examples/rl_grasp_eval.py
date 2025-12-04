"""Evaluation script for Scenic RL grasp policies.

Load and visualize trained policies from the RL training runs.

Usage:
    python rl_grasp_eval.py --exp_name scenic_grasp --file rl_grasp.scenic
    python rl_grasp_eval.py --exp_name scenic_grasp --num_envs 10 --file rl_grasp.scenic
    python rl_grasp_eval.py --checkpoint 200 --file rl_grasp.scenic  # Load specific checkpoint
    python rl_grasp_eval.py --record --file rl_grasp.scenic  # Record video during evaluation
"""

import argparse
import math
import os

# Set GPU device BEFORE any CUDA imports (Genesis, PyTorch, etc.)
# Change this value to use a different GPU
GPU_ID = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = GPU_ID

import re
import pickle
from datetime import datetime
from importlib import metadata
from pathlib import Path

import torch

try:
    try:
        if metadata.version("rsl-rl"):
            raise ImportError
    except metadata.PackageNotFoundError:
        if metadata.version("rsl-rl-lib") != "2.2.4":
            raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError("Please uninstall 'rsl_rl' and install 'rsl-rl-lib==2.2.4'.") from e

from rsl_rl.runners import OnPolicyRunner

import genesis as gs
import scenic

from scenic.simulators.genesis.examples.rl_grasp_env import ScenicRLGraspEnv


def load_rl_policy(env, train_cfg, log_dir, checkpoint=None):
    """Load reinforcement learning policy from checkpoint.
    
    Args:
        env: The environment
        train_cfg: Training configuration
        log_dir: Directory containing checkpoints
        checkpoint: Specific checkpoint number to load (None = latest)
        
    Returns:
        Policy in inference mode
    """
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    # Find checkpoint files
    checkpoint_files = [f for f in log_dir.iterdir() if re.match(r"model_\d+\.pt", f.name)]
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint files found in {log_dir}")

    # Select checkpoint
    if checkpoint is not None:
        # Load specific checkpoint
        ckpt_path = log_dir / f"model_{checkpoint}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint {ckpt_path} not found")
        last_ckpt = ckpt_path
    else:
        # Load latest checkpoint
        try:
            *_, last_ckpt = sorted(checkpoint_files)
        except ValueError as e:
            raise FileNotFoundError(f"No checkpoint files found in {log_dir}") from e
    
    runner.load(last_ckpt)
    print(f"Loaded RL checkpoint from {last_ckpt}")
    
    return runner.get_inference_policy(device=gs.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="scenic_grasp",
                       help="Experiment name (default: scenic_grasp)")
    parser.add_argument("-B", "--num_envs", type=int, default=4,
                       help="Number of parallel environments to visualize (default: 4)")
    parser.add_argument("--checkpoint", type=int, default=None,
                       help="Specific checkpoint number to load (default: latest)")
    parser.add_argument("--max_steps", type=int, default=300,
                       help="Maximum steps per episode (default: 300)")
    parser.add_argument("--record", action="store_true",
                       help="Record video during evaluation")
    parser.add_argument("--file", type=str, default="rl_grasp.scenic",
                       help="Scenic file to evaluate (default: rl_grasp.scenic)")
    parser.add_argument("--env_spacing", type=float, nargs=2, default=None,
                       metavar=('X', 'Y'),
                       help="Spacing between parallel environments in X and Y (default: overlapping)")
    parser.add_argument("--camera_height", type=float, default=None,
                       help="Camera height for viewing spaced environments (default: auto-calculated when env_spacing is set)")
    args = parser.parse_args()

    # Set PyTorch default dtype to float32 for better performance
    torch.set_default_dtype(torch.float32)

    gs.init(backend=gs.gpu, logging_level="warning", precision="32")

    # Load configurations from training
    log_dir = Path("logs") / f"{args.exp_name}_rl"
    if not log_dir.exists():
        raise FileNotFoundError(f"Log directory {log_dir} not found. Have you run training?")
    
    print(f"\nLoading from: {log_dir}")
    
    # Load saved configurations
    cfgs_path = log_dir / "cfgs.pkl"
    if not cfgs_path.exists():
        raise FileNotFoundError(f"Configuration file {cfgs_path} not found")
    
    env_cfg, reward_cfg, robot_cfg, rl_train_cfg = pickle.load(open(cfgs_path, "rb"))
    
    # Override config for evaluation
    env_cfg["num_envs"] = args.num_envs
    env_cfg["box_collision"] = True  # Enable collision for more realistic behavior
    env_cfg["box_fixed"] = False  # Allow box to move
    env_cfg["visualize_camera"] = args.record  # Enable camera for video recording
    env_cfg["max_rendered_envs"] = args.num_envs  # Render all environments
    
    # Space out parallel environments if requested
    if args.env_spacing is not None:
        env_cfg["env_spacing"] = tuple(args.env_spacing)
        env_cfg["top_down_camera"] = True  # Use top-down view for spaced environments
        
        # Calculate grid layout for camera positioning
        n_envs_per_row = math.ceil(math.sqrt(args.num_envs))
        n_rows = math.ceil(args.num_envs / n_envs_per_row)
        
        # Grid center: environments are placed from (0,0) to ((n_rows-1)*spacing_x, (n_cols-1)*spacing_y)
        grid_center_x = (n_rows - 1) * args.env_spacing[0] / 2.0
        grid_center_y = (n_envs_per_row - 1) * args.env_spacing[1] / 2.0
        env_cfg["grid_center"] = (grid_center_x, grid_center_y)
        
        # Auto-calculate camera height if not specified
        if args.camera_height is None:
            grid_extent = max(args.env_spacing[0] * n_rows, args.env_spacing[1] * n_envs_per_row)
            args.camera_height = max(2.5, grid_extent * 1.2)  # At least 2.5m, or 1.2x grid extent
    
    if args.camera_height is not None:
        env_cfg["camera_height"] = args.camera_height
    
    # Load Scenic scenario
    if os.path.isabs(args.file):
        scenario_path = args.file
    else:
        # Look relative to parent directory (genesis/)
        scenario_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.file)
    
    if not os.path.exists(scenario_path):
        raise FileNotFoundError(f"Scenic file not found: {scenario_path}")
    
    print(f"Loading Scenic scenario from: {scenario_path}")
    scenario = scenic.scenarioFromFile(scenario_path)
    
    # Create environment with viewer
    print(f"Creating evaluation environment with {args.num_envs} parallel envs...")
    env = ScenicRLGraspEnv(
        scenario=scenario,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        robot_cfg=robot_cfg,
        show_viewer=False,  # Always show viewer for evaluation
    )
    
    # Load trained policy
    policy = load_rl_policy(env, rl_train_cfg, log_dir, args.checkpoint)
    
    print(f"\n{'='*60}")
    print(f"Starting evaluation:")
    print(f"  Environments: {args.num_envs}")
    print(f"  Environment spacing: {args.env_spacing if args.env_spacing else 'overlapping (default)'}")
    if args.env_spacing:
        print(f"  Grid center: ({env_cfg['grid_center'][0]:.1f}, {env_cfg['grid_center'][1]:.1f})")
    if args.camera_height:
        print(f"  Camera height: {args.camera_height:.1f}m")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Experiment: {args.exp_name}")
    print(f"{'='*60}\n")
    
    # Reset environment
    obs, _ = env.reset()
    
    # Run evaluation
    total_reward = torch.zeros(env.num_envs, device=gs.device)
    episode_lengths = torch.zeros(env.num_envs, device=gs.device)
    
    with torch.no_grad():
        if args.record:
            print("Recording video...")
            env.vis_cam.start_recording()
        for step in range(args.max_steps):
            # Get action from policy
            actions = policy(obs)
            
            # Render camera frame if recording
            if args.record:
                env.vis_cam.render()
            
            # Step environment
            obs, rewards, dones, infos = env.step(actions)
            
            # Accumulate rewards
            total_reward += rewards
            episode_lengths += 1
            
            # Print progress every 50 steps
            if (step + 1) % 50 == 0:
                avg_reward = total_reward.mean().item() / episode_lengths.mean().item()
                print(f"Step {step+1:3d}/{args.max_steps} | Avg reward: {avg_reward:.4f}")
            
            # Handle resets
            if dones.any():
                reset_envs = dones.nonzero(as_tuple=False).squeeze(-1)
                for env_idx in reset_envs:
                    env_idx_val = env_idx.item()
                    ep_reward = total_reward[env_idx].item()
                    ep_length = episode_lengths[env_idx].item()
                    print(f"Env {env_idx_val} finished: reward={ep_reward:.4f}, length={ep_length:.0f}")
                    total_reward[env_idx] = 0
                    episode_lengths[env_idx] = 0
    
    # Final statistics
    print(f"\n{'='*60}")
    print(f"Evaluation complete!")
    print(f"  Total steps: {args.max_steps}")
    print(f"  Average reward per step: {(total_reward / episode_lengths).mean().item():.4f}")
    print(f"{'='*60}\n")
    
    if args.record:
        print("Stopping video recording...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_filename = f"scenic_grasp_eval_{timestamp}.mp4"
        env.vis_cam.stop_recording(save_to_filename=video_filename, fps=60)
        print(f"Video saved to: {video_filename}")


if __name__ == "__main__":
    main()



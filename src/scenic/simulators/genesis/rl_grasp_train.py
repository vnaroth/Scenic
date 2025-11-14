"""RL training script for grasp task using Scenic for scene initialization.

Adapted from Genesis examples/manipulation/grasp_train.py to use Scenic's
batched simulation for randomized scene initialization.

Usage:
    python rl_grasp_train.py --num_envs 4 --max_iterations 300 --vis
"""

import argparse
import os
import re
import pickle
from importlib import metadata
from pathlib import Path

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

from rl_grasp_env import ScenicRLGraspEnv


def get_train_cfg(exp_name, max_iterations):
    """Get training configuration (copied from Genesis grasp_train.py)."""
    # PPO configuration
    rl_cfg_dict = {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.0003,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "init_member_classes": {},
        "policy": {
            "activation": "relu",
            "actor_hidden_dims": [256, 256, 128],
            "critic_hidden_dims": [256, 256, 128],
            "init_noise_std": 1.0,
            "class_name": "ActorCritic",
        },
        "runner": {
            "checkpoint": -1,
            "experiment_name": exp_name,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": max_iterations,
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
        },
        "runner_class_name": "OnPolicyRunner",
        "num_steps_per_env": 48,  # Reduced from 128 for faster training iterations
        "save_interval": 100,
        "empirical_normalization": None,
        "seed": 1,
    }
    
    return rl_cfg_dict


def get_task_cfgs():
    """Get task configuration (copied from Genesis grasp_train.py)."""
    env_cfg = {
        "num_envs": 10,
        "num_obs": 14,
        "num_actions": 6,
        # Restore faster action scales from Genesis
        "action_scales": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05], 
        "episode_length_s": 4.0,  
        "ctrl_dt": 0.01,
        "hover_offset_z": 0.15,  # Target position: 15cm above the cube
        # Note: box properties (size, collision, color) now defined in rl_grasp.scenic
    }
    reward_scales = {
        "keypoints": 1.0,
    }
    # Panda robot specific
    robot_cfg = {
        "ee_link_name": "hand",
        "gripper_link_names": ["left_finger", "right_finger"],
        "default_arm_dof": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        "default_gripper_dof": [0.04, 0.04],
        "ik_method": "dls_ik",
    }
    return env_cfg, reward_scales, robot_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="scenic_grasp")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=4)
    parser.add_argument("--max_iterations", type=int, default=300)
    args = parser.parse_args()
    
    # Use CPU backend for macOS compatibility
    gs.init(backend=gs.cpu, logging_level="warning", precision="32")
    
    # === Task configs and training configs ===
    env_cfg, reward_scales, robot_cfg = get_task_cfgs()
    rl_train_cfg = get_train_cfg(args.exp_name, args.max_iterations)
    
    # === Log dir ===
    log_dir = Path("logs") / f"{args.exp_name}_rl"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    with open(log_dir / "cfgs.pkl", "wb") as f:
        pickle.dump((env_cfg, reward_scales, robot_cfg, rl_train_cfg), f)
    
    # === Load Scenic scenario ===
    scenario_path = os.path.join(os.path.dirname(__file__), "rl_grasp.scenic")
    print(f"Loading Scenic scenario from: {scenario_path}")
    scenario = scenic.scenarioFromFile(scenario_path)
    
    # === Create Scenic-based environment ===
    env_cfg["num_envs"] = args.num_envs
    env = ScenicRLGraspEnv(
        scenario=scenario,
        env_cfg=env_cfg,
        reward_cfg=reward_scales,
        robot_cfg=robot_cfg,
        show_viewer=args.vis,
    )
    
    print(f"\n{'='*60}")
    print(f"Training configuration:")
    print(f"  Experiment: {args.exp_name}")
    print(f"  Num envs: {args.num_envs}")
    print(f"  Max iterations: {args.max_iterations}")
    print(f"  Show viewer: {args.vis}")
    print(f"  Log dir: {log_dir}")
    print(f"{'='*60}\n")
    
    # === Create PPO runner ===
    runner = OnPolicyRunner(env, rl_train_cfg, log_dir, device=gs.device)
    
    # === Train ===
    print("Starting training...")
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    
    print(f"\nTraining complete! Logs saved to: {log_dir}")


if __name__ == "__main__":
    main()


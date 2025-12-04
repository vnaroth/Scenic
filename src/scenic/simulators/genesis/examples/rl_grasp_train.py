"""RL training script for grasp task using Scenic for scene initialization.

Adapted from Genesis examples/manipulation/grasp_train.py to use Scenic's
batched simulation for randomized scene initialization.

Usage:
    python rl_grasp_train.py --file thin_ring.scenic --num_envs 4 --max_iterations 300 --vis
"""

import argparse
import os

# Set GPU device BEFORE any CUDA imports (Genesis, PyTorch, etc.)
# Change this value to use a different GPU
GPU_ID = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = GPU_ID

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

from scenic.simulators.genesis.examples.rl_grasp_env import ScenicRLGraspEnv
from scenic.simulators.genesis.examples.rl_configs import get_task_cfgs, get_train_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True,
                       help="Scenic file to use for training")
    parser.add_argument("-e", "--exp_name", type=str, default="scenic_grasp")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=4)
    parser.add_argument("--max_iterations", type=int, default=300)
    args = parser.parse_args()
    
    gs.init(backend=gs.gpu, logging_level="warning", precision="32")
    
    # === Task configs and training configs ===
    env_cfg, reward_scales, robot_cfg = get_task_cfgs()
    rl_train_cfg = get_train_cfg(args.exp_name, args.max_iterations)
    
    # === Log dir ===
    log_dir = Path("logs") / f"{args.exp_name}_rl"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    with open(log_dir / "cfgs.pkl", "wb") as f:
        pickle.dump((env_cfg, reward_scales, robot_cfg, rl_train_cfg), f)
    
    # === Load Scenic scenario ===
    # Handle both absolute and relative paths
    if os.path.isabs(args.file):
        scenario_path = args.file
    else:
        # Look relative to parent directory (genesis/)
        scenario_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.file)
    
    if not os.path.exists(scenario_path):
        raise FileNotFoundError(f"Scenic file not found: {scenario_path}")
    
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


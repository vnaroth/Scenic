"""Benchmark throughput comparison: Pure Genesis vs Scenic-Genesis.

Measures samples/second at various num_envs to quantify Scenic overhead.

Usage:
    python benchmark_throughput.py --mode genesis
    python benchmark_throughput.py --mode scenic --file thin_ring.scenic
    python benchmark_throughput.py --mode both --file thin_ring.scenic
"""

import argparse
import os
import sys
import time
import csv
from datetime import datetime

# Set GPU device BEFORE any CUDA imports
GPU_ID = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = GPU_ID

import torch


def benchmark_genesis(num_envs: int, num_steps: int = 1000, reset_interval: int = 100) -> dict:
    """Benchmark pure Genesis GraspEnv."""
    import genesis as gs
    
    # Add Genesis examples to path
    genesis_examples = os.path.expanduser("~/Genesis/examples/manipulation")
    if genesis_examples not in sys.path:
        sys.path.insert(0, genesis_examples)
    
    from grasp_env import GraspEnv
    
    # Minimal config
    env_cfg = {
        "num_envs": num_envs,
        "num_obs": 14,
        "num_actions": 6,
        "action_scales": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        "episode_length_s": 3.0,
        "ctrl_dt": 0.01,
        "box_size": [0.08, 0.03, 0.06],
        "box_collision": False,
        "box_fixed": False,
        "visualize_camera": False,
    }
    reward_cfg = {"keypoints": 1.0}
    robot_cfg = {
        "ee_link_name": "hand",
        "gripper_link_names": ["left_finger", "right_finger"],
        "default_arm_dof": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        "default_gripper_dof": [0.04, 0.04],
        "ik_method": "dls_ik",
    }
    
    # Create environment (time init separately)
    init_start = time.perf_counter()
    env = GraspEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, robot_cfg=robot_cfg, show_viewer=False)
    init_time = time.perf_counter() - init_start
    
    # Reset and prepare
    obs, _ = env.reset()
    torch.cuda.synchronize()
    
    # Benchmark stepping
    step_start = time.perf_counter()
    total_resets = 0
    
    for step in range(num_steps):
        # Random actions
        actions = torch.randn(num_envs, 6, device=gs.device) * 0.1
        obs, rewards, dones, infos = env.step(actions)
        
        # Force reset every reset_interval steps to measure reset overhead
        if (step + 1) % reset_interval == 0:
            env.reset()
            total_resets += 1
    
    torch.cuda.synchronize()
    step_time = time.perf_counter() - step_start
    
    total_samples = num_steps * num_envs
    samples_per_sec = total_samples / step_time
    
    return {
        "num_envs": num_envs,
        "num_steps": num_steps,
        "total_samples": total_samples,
        "init_time": init_time,
        "step_time": step_time,
        "samples_per_sec": samples_per_sec,
        "total_resets": total_resets,
        "time_per_step": step_time / num_steps,
    }


def benchmark_scenic(num_envs: int, scenic_file: str, num_steps: int = 1000, reset_interval: int = 100) -> dict:
    """Benchmark Scenic-Genesis ScenicRLGraspEnv."""
    import genesis as gs
    import scenic
    from scenic.simulators.genesis.examples.rl_grasp_env import ScenicRLGraspEnv
    
    # Minimal config
    env_cfg = {
        "num_envs": num_envs,
        "num_obs": 14,
        "num_actions": 6,
        "action_scales": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        "episode_length_s": 3.0,
        "ctrl_dt": 0.01,
        "box_collision": False,
        "box_fixed": False,
        "visualize_camera": False,
    }
    reward_cfg = {"keypoints": 1.0}
    robot_cfg = {
        "ee_link_name": "hand",
        "gripper_link_names": ["left_finger", "right_finger"],
        "default_arm_dof": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        "default_gripper_dof": [0.04, 0.04],
        "ik_method": "dls_ik",
    }
    
    # Load Scenic scenario
    if not os.path.isabs(scenic_file):
        # First try relative to current file's directory (examples/)
        scenic_file_path = os.path.join(os.path.dirname(__file__), scenic_file)
        if not os.path.exists(scenic_file_path):
            # Then try relative to parent directory (genesis/)
            scenic_file_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), scenic_file)
        scenic_file = scenic_file_path
    
    scenario = scenic.scenarioFromFile(scenic_file)
    
    # Create environment (time init separately)
    init_start = time.perf_counter()
    env = ScenicRLGraspEnv(
        scenario=scenario,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        robot_cfg=robot_cfg,
        show_viewer=False,
    )
    init_time = time.perf_counter() - init_start
    
    # Reset and prepare
    obs, _ = env.reset()
    torch.cuda.synchronize()
    
    # Benchmark stepping
    step_start = time.perf_counter()
    total_resets = 0
    
    for step in range(num_steps):
        # Random actions
        actions = torch.randn(num_envs, 6, device=gs.device) * 0.1
        obs, rewards, dones, infos = env.step(actions)
        
        # Force reset every reset_interval steps to measure reset overhead
        if (step + 1) % reset_interval == 0:
            env.reset()
            total_resets += 1
    
    torch.cuda.synchronize()
    step_time = time.perf_counter() - step_start
    
    total_samples = num_steps * num_envs
    samples_per_sec = total_samples / step_time
    
    return {
        "num_envs": num_envs,
        "num_steps": num_steps,
        "total_samples": total_samples,
        "init_time": init_time,
        "step_time": step_time,
        "samples_per_sec": samples_per_sec,
        "total_resets": total_resets,
        "time_per_step": step_time / num_steps,
    }


def run_benchmark(mode: str, scenic_file: str = None, num_steps: int = 1000, reset_interval: int = 100, min_envs: int = None, max_envs: int = None):
    """Run benchmark across multiple num_envs values."""
    import genesis as gs
    
    # Initialize Genesis once
    gs.init(backend=gs.gpu, logging_level="warning", precision="32")
    
    # Test various num_envs (powers of 2)
    env_counts = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    if min_envs is not None:
        env_counts = [n for n in env_counts if n >= min_envs]
    if max_envs is not None:
        env_counts = [n for n in env_counts if n <= max_envs]
    
    results = {"genesis": [], "scenic": []}
    
    print(f"\n{'='*70}")
    print(f"Throughput Benchmark: {mode.upper()}")
    print(f"Steps per test: {num_steps}, Reset interval: {reset_interval}")
    print(f"{'='*70}\n")
    
    if mode in ("genesis", "both"):
        print("Benchmarking Pure Genesis...")
        print("-" * 50)
        for num_envs in env_counts:
            print(f"  num_envs={num_envs:4d} ... ", end="", flush=True)
            try:
                result = benchmark_genesis(num_envs, num_steps, reset_interval)
                results["genesis"].append(result)
                print(f"{result['samples_per_sec']:,.0f} samples/sec "
                      f"({result['step_time']:.2f}s for {num_steps} steps)")
            except Exception as e:
                print(f"FAILED: {e}")
                results["genesis"].append({"num_envs": num_envs, "error": str(e)})
        print()
    
    if mode in ("scenic", "both"):
        if scenic_file is None:
            print("ERROR: --file required for scenic mode")
            return results
        
        print(f"Benchmarking Scenic-Genesis ({scenic_file})...")
        print("-" * 50)
        for num_envs in env_counts:
            print(f"  num_envs={num_envs:4d} ... ", end="", flush=True)
            try:
                result = benchmark_scenic(num_envs, scenic_file, num_steps, reset_interval)
                results["scenic"].append(result)
                print(f"{result['samples_per_sec']:,.0f} samples/sec "
                      f"({result['step_time']:.2f}s for {num_steps} steps)")
            except Exception as e:
                print(f"FAILED: {e}")
                results["scenic"].append({"num_envs": num_envs, "error": str(e)})
        print()
    
    return results


def save_results(results: dict, output_file: str):
    """Save results to CSV for plotting."""
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["implementation", "num_envs", "samples_per_sec", "step_time", "time_per_step"])
        
        for impl, data in results.items():
            for r in data:
                if "error" not in r:
                    writer.writerow([impl, r["num_envs"], r["samples_per_sec"], 
                                   r["step_time"], r["time_per_step"]])
    
    print(f"Results saved to: {output_file}")


def print_summary(results: dict):
    """Print comparison summary."""
    if results["genesis"] and results["scenic"]:
        print(f"\n{'='*70}")
        print("COMPARISON SUMMARY")
        print(f"{'='*70}")
        print(f"{'num_envs':>10} | {'Genesis (s/s)':>15} | {'Scenic (s/s)':>15} | {'Overhead':>10}")
        print("-" * 60)
        
        genesis_dict = {r["num_envs"]: r for r in results["genesis"] if "error" not in r}
        scenic_dict = {r["num_envs"]: r for r in results["scenic"] if "error" not in r}
        
        for num_envs in sorted(set(genesis_dict.keys()) & set(scenic_dict.keys())):
            g = genesis_dict[num_envs]["samples_per_sec"]
            s = scenic_dict[num_envs]["samples_per_sec"]
            overhead = (g - s) / g * 100 if g > 0 else 0
            print(f"{num_envs:>10} | {g:>15,.0f} | {s:>15,.0f} | {overhead:>9.1f}%")
        
        print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["genesis", "scenic", "both"], 
                       default="both", help="Which implementation to benchmark")
    parser.add_argument("--file", type=str, default=None,
                       help="Scenic file (required for scenic/both modes)")
    parser.add_argument("--num_steps", type=int, default=500,
                       help="Number of steps per benchmark (default: 500)")
    parser.add_argument("--reset_interval", type=int, default=50,
                       help="Force reset every N steps (default: 50)")
    parser.add_argument("--output", type=str, default=None,
                       help="Output CSV file (default: benchmark_TIMESTAMP.csv)")
    parser.add_argument("--min_envs", type=int, default=None,
                       help="Minimum num_envs to test (default: 2)")
    parser.add_argument("--max_envs", type=int, default=None,
                       help="Maximum num_envs to test (default: 2048)")
    args = parser.parse_args()
    
    if args.mode in ("scenic", "both") and args.file is None:
        parser.error("--file is required for scenic/both modes")
    
    results = run_benchmark(args.mode, args.file, args.num_steps, args.reset_interval, args.min_envs, args.max_envs)
    
    # Print summary if comparing both
    if args.mode == "both":
        print_summary(results)
    
    # Save results
    if args.output:
        output_file = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"benchmark_{timestamp}.csv"
    
    save_results(results, output_file)


if __name__ == "__main__":
    main()


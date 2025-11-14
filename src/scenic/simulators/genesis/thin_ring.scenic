"""RL Grasp Training Scenario

This scenario defines a randomized grasping task with:
- Franka robot at origin (fixed position)
- Cubes only spawning along a thin ring with randomized orientation

Run with batching for parallel RL training:
  python rl_grasp_eval.py --exp_name scenic_grasp --num_envs 30 --max_steps 400 --file thin_ring.scenic --record
"""
import math
model scenic.simulators.genesis.model


box_workspace = CircularRegion((0.0, 0.0, 0.0), radius=0.8)

box = new GenesisBox on box_workspace,
    with width 0.08,           
    with length 0.03,
    with height 0.06,
    with yaw Normal(-180 deg, 180 deg),    
    #with pitch Range(-45 deg, 45 deg),    
    #with roll Range(-45 deg, 45 deg),     
    #with color (Range(0.3, 1.0), Range(0.3, 1.0), Range(0.3, 1.0)),  # Only changes from training to training, not per episode
    with friction 0.5,                # Material property
    with collision False,             # No collision (box is just a visual target)
    with fixed True                   # Fixed in place (doesn't move during episode)

require math.sqrt(box.position.x * box.position.x + box.position.y * box.position.y) > 0.7 # ensure box is at least 0.25m from origin
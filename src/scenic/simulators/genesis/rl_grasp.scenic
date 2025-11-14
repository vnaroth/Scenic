"""RL Grasp Training Scenario for Genesis.

This scenario defines a randomized grasping task with:
- Franka robot at origin (fixed position)
- Box with randomized position and orientation
- Ground plane

Run with batching for parallel RL training:
  scenic rl_grasp.scenic --simulate --param batch_size 4
"""
import math
model scenic.simulators.genesis.model

circle_workspace = CircularRegion((0.0, 0.0, 0.0), radius=0.8)

# ground plane defined in rl_grasp_env.py

box = new GenesisBox on circle_workspace,
    with width 0.08,           # Physical dimensions (fixed for consistent task)
    with length 0.03,
    with height 0.06,
    with yaw Normal(-180 deg, 180 deg),    
    #with pitch Range(-45 deg, 45 deg),    
    #with roll Range(-45 deg, 45 deg),     
    #with color (Range(0.3, 1.0), Range(0.3, 1.0), Range(0.3, 1.0)),  # Only changes from training to training, not per episode
    with friction 0.5,                # Material property
    with collision False,             # No collision (box is just a visual target)
    with fixed True                   # Fixed in place (doesn't move during episode)

require math.sqrt(box.position.x * box.position.x + box.position.y * box.position.y) > 0.4 # ensure box is at least 0.25m from origin
"""RL Grasp Training Scenario - Thin Ring

This scenario defines a randomized grasping task with:
- Franka Panda robot at origin with target configuration
- Cubes only spawning along a thin ring with randomized orientation

Run with RL training:
  scenic thin_ring.scenic
  
Override parameters from CLI:
  scenic thin_ring.scenic --param num_envs 128 --param max_iterations 400

Run evaluation:
  python rl_grasp_eval.py --exp_name thin_ring --num_envs 30 --max_steps 400 --file thin_ring.scenic --record
"""

# Training configuration parameters
param train = True
param num_envs = 6
param max_iterations = 400
param vis = False
param exp_name = "thin_ring"

import math
model scenic.simulators.genesis.model


box_workspace = CircularRegion((0.0, 0.0, 0.0), radius=0.8)

# Define target object
box = new GenesisBox in box_workspace,
    with width 0.08,           
    with length 0.03,
    with height 0.06,
    with yaw Normal(-180 deg, 180 deg),    
    with friction 0.5,
    with collision False,
    with fixed True

# Define robot with target
robot = new GenesisPanda at (0, 0, 0),
    with target_object box,
    with target_offset Vector(0, 0, 0.15)  # 15cm hover above box

require distance from robot to box > 0.6  # ensure box is at least 0.7m from origin
"""RL Grasp Training Scenario - 3D Box Region

This scenario defines a randomized grasping task with:
- Franka Panda robot at origin with target configuration
- Box spawning within a 3D box region (allowing varying heights)
- Randomized position and orientation in 3D space

Run with RL training:
  scenic box_3d_region.scenic
  
Override parameters from CLI:
  scenic box_3d_region.scenic --param num_envs 128 --param max_iterations 400
"""

# Training configuration parameters
param train = True
param num_envs = 6
param max_iterations = 400
param vis = False
param exp_name = "box_3d_region"

import math

# box_3d_region.scenic
model scenic.simulators.genesis.model

# Define a 3D box workspace that allows cubes to spawn at varying heights
# BoxRegion(dimensions=(width, length, height), position=(x, y, z))
box_workspace = BoxRegion(
    dimensions=(1.3, 1.3, 1.4),    # 1.3m x 1.3m x 1.4m box
    position=(0.0, 0.0, 0.2)       # centered at origin, lifted 0.2m up
)

# Define target object
box = new GenesisBox in box_workspace,
    with width 0.08,           
    with length 0.03,
    with height 0.06,
    with yaw Normal(-180 deg, 180 deg),    
    with pitch Range(-30 deg, 30 deg),     # Allow some pitch variation
    with friction 0.5,            
    with collision False,
    with fixed True                        # Stationary 

# Define robot (box target defined in rl_grasp_env.py)
robot = new GenesisPanda at (0, 0, 0),
    with target_offset Vector(0, 0, 0.15)  # 15cm hover above box

# Ensure box is at reasonable distance from origin (not too close to robot base)
require distance from robot to box > 0.6  # ensure box is at least 0.7m from origin

"""RL Grasp Training Scenario - Rectangular Region

This scenario defines a randomized grasping task with:
- Franka Panda robot at origin with target configuration
- Box spawning within a rectangular region with randomized orientation
- Ground plane (defined in rl_grasp_env.py)

Run with RL training:
  scenic rectangular_region.scenic
  
Override parameters from CLI:
  scenic rectangular_region.scenic --param num_envs 128 --param max_iterations 400
"""

# Training configuration parameters
#param train = True
param eval = True
param num_envs = 6
param max_iterations = 400
param vis = False
param exp_name = "rectangular_region"

import math
model scenic.simulators.genesis.model

# Define rectangular workspace
box_workspace = RectangularRegion(
    (0.5, 0.0, 0.0),      # center position - shifted forward in front of robot
    0,                     # heading (0 = aligned with axes)
    1.0,                   # width (y-axis) - narrower side-to-side
    0.8                    # length (x-axis) - depth extending forward
)

# Define target object
box = new GenesisBox on box_workspace,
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

require box.position.x > 0.25  # At least 0.25m forward
require math.sqrt(box.position.x ** 2 + box.position.y ** 2) < 0.8  # Not too far away


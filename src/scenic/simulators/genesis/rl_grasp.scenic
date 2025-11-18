"""RL Grasp Training/Evaluation Scenario for Genesis.

This scenario defines a randomized grasping task with:
- Franka Panda robot at origin with target configuration
- Box with randomized position and orientation
- Ground plane (defined in rl_grasp_env.py)

Run with RL training:
  scenic rl_grasp.scenic
  
Override training parameters:
  scenic rl_grasp.scenic --param num_envs 128 --param max_iterations 400

Run evaluation (after training):
  scenic rl_grasp.scenic --param train False --param eval True --param vis True
  
Evaluate on different scenario:
  scenic thin_ring.scenic --param train False --param eval True --param exp_name rl_grasp
"""

# Training configuration parameters
param train = True
param eval = False
param num_envs = 6
param max_iterations = 400
param max_steps = 300
param vis = False
param record = False
param exp_name = "rl_grasp"
param checkpoint = None

import math
model scenic.simulators.genesis.model

# Define workspace
circle_workspace = CircularRegion((0.0, 0.0, 0.0), radius=0.8)

# Define target object
box = new GenesisBox on circle_workspace,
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

require math.sqrt(box.position.x ** 2 + box.position.y ** 2) > 0.4
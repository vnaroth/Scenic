"""RL Grasp Training Scenario - Thin Ring

This scenario defines a randomized grasping task with:
- Franka Panda robot at origin with target configuration
- Cubes only spawning along a thin ring with randomized orientation

Run evaluation:
  python rl_grasp_eval.py --exp_name thin_ring --num_envs 15 --max_steps 400 --file thin_ring.scenic
"""

# Training configuration parameters
param train = True
param num_envs = 6
param max_iterations = 400
param vis = False
param exp_name = "thin_ring"

# thin_ring.scenic

model scenic.simulators.genesis.model
box_workspace = CircularRegion((0.0, 0.0, 0.0), radius=0.8)

# For RL Training, ground plane is defined in rl_grasp_env.py

# Define target object
box = new GenesisBox in box_workspace,
    with width 0.08,           
    with length 0.03,
    with height 0.06,
    with yaw Normal(-180 deg, 180 deg),    
    with pitch Range(-30 deg, 30 deg),
    with friction 0.5,
    with collision False,
    with fixed True

# Define robot (box target defined in rl_grasp_env.py)
robot = new GenesisPanda at (0, 0, 0),
    with target_offset Vector(0, 0, 0.15)  # 15cm hover above box

require distance from robot to box > 0.6  # ensure box is at least 0.6m from origin


"""Pick-and-place scenario using Genesis IK and motion planning.

This scenario loads a Franka arm and a small cube, then performs a simple
pick-and-place using inverse_kinematics and plan_path as documented in the
Genesis user guide (IK & Motion Planning).
"""

# Import the Genesis world model
model scenic.simulators.genesis.model

# Use existing IK/motion behaviors
from behaviors import *

# Simulation parameters
param backend = gs.gpu
param show_viewer = True

# World
ground = new GenesisPlane at (0, 0, 0)

# Small cube to grasp (4cm per side), placed in front of the robot
cube = new GenesisBox at (0.65, 0.0, 0.02),
    with width 0.04,
    with length 0.04,
    with height 0.04

#cube2 = new GenesisBox at (2.65, 2.0, 0.02),
#    with width 0.04,
#    with length 0.04,
#    with height 0.04

# Robot
robot = new GenesisRobot at (0e, 0, 0),
    with robot_file "xml/franka_emika_panda/panda.xml",
    with behavior PickAndRotate(pick_pos=[cube.position.x, cube.position.y, cube.position.z])

# robot2 = new GenesisRobot at (2, 2, 0),
#    with robot_file "xml/franka_emika_panda/panda.xml",
#    with behavior PickAndRotate(pick_pos=[cube2.position.x, cube2.position.y, cube2.position.z])
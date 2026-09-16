"""pick a cube and move it using plan_path with a held object.

This demonstrates using MoveHeldObjectTo, which plans with the held object
attached to the end-effector for collision-aware motion.
"""

model scenic.simulators.genesis.model
from behaviors import *

# Parameters
param backend = gs.gpu
param show_viewer = True

# World
ground = new GenesisPlane at (0, 0, 0)

# Robot at origin
robot = new GenesisRobot at (0, 0, 0),
    with robot_file "xml/franka_emika_panda/panda.xml"

# Place a small cube in front of the robot
cube = new GenesisBox on (0.45, 0.0, 0.00),
    with width 0.04,
    with length 0.04,
    with height 0.04

# Target where we want the cube to end up
target_pos = (-0.45, 0.25, 0.4)

behavior PickAndMoveCube():
    do SetupRobot()
    do Pickup([cube.position.x, cube.position.y, cube.position.z])
    do Lift(0.20)
    # Move end-effector so that the cube is carried to target_pos using
    # OMPL with ignore_collision=True to bypass collision checking while holding
    do MoveToPosition([target_pos[0], target_pos[1], target_pos[2]], use_path_planning=True, ignore_collision=True)
    do Drop()

# Assign behavior to the robot
robot.behavior = PickAndMoveCube()


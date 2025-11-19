"""Probabilistic pick-and-place scenario using Genesis IK and motion planning.

This scenario loads a Franka arm and randomly places a small cube within the
robot's reachable workspace, then performs pick-and-place using the cube's
actual position. This demonstrates Scenic's probabilistic features.
"""

# Import the Genesis world model
model scenic.simulators.genesis.model

# Use existing IK/motion behaviors
from scenic.simulators.genesis.behaviors import *

# Simulation parameters
param backend = gs.gpu
param show_viewer = True

# World
ground = new GenesisPlane at (0, 0, 0)

# Define the robot's reachable workspace as a circular region
# Franka arm has roughly 0.85m reach, so we use 0.7m for safe manipulation
robot_base = (0, 0, 0)
reachable_workspace = CircularRegion(robot_base, radius=0.7)

# Small cube to grasp (4cm per side), randomly placed within reachable workspace
# Scenic will automatically sample a position within the circular region
cube_position = new Point in reachable_workspace
cube = new GenesisBox on reachable_workspace,
    with width 0.04,
    with length 0.04,
    with height 0.04

# cube2 = new GenesisBox at (0.58, 0.58, 0.02),
#    with width 0.04,
#    with length 0.04,
#    with height 0.04

# Composite behavior using the new modular components
behavior PickAndRotate(pick_pos=None, pre_grasp_offset=0.23, reach_offset=0.11, lift_offset=0.26, drop_center=[0.0, 0.0], drop_angle_deg=90.0):
    """
    Pick-and-place behavior that combines these basic behaviors:
    - Setup robot configuration
    - Pick up object at specified position
    - Lift object
    - Rotate about center point
    - Drop object
    
    Args:
        pick_pos: [x, y, z] position of object to pick up
        pre_grasp_offset: Height above object for pre-grasp (default: 0.23m)
        reach_offset: Height above object surface for grasping (default: 0.11m) 
        lift_offset: How high to lift after grasping (default: 0.26m)
        drop_center: [x, y] center point for rotation (default: [0.0, 0.0])
        drop_angle_deg: Rotation angle in degrees (default: 90.0)

    Requires a valid pick_pos and a Franka arm.
    """
    # Ensure pick_pos provided
    if pick_pos is None:
        abort("PickAndRotate requires pick_pos=[x, y, z]")

    # Setup robot with appropriate gains and limits
    do SetupRobot()
    
    # Pick up the object
    do Pickup(pick_pos, pre_grasp_offset, reach_offset)
    
    # Lift the object
    do Lift(lift_offset)
    
    # Rotate about the center point
    do RotateAboutCenter(drop_center, drop_angle_deg)
    
    # Drop the object
    do Drop()


# Robot - position automatically adapts to cube's randomly sampled position
robot = new GenesisRobot at robot_base,
    with robot_file "xml/franka_emika_panda/panda.xml",  
    #with robot_file "xml/universal_robots_ur5e/ur5e.xml",
    with behavior PickAndRotate(pick_pos=[cube.position.x, cube.position.y, cube.position.z])


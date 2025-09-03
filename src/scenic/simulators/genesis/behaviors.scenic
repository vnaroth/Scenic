"""Behaviors for controlling Genesis robotic arms in Scenic scenarios."""

import numpy as np
from actions import *  # Import our custom actions
try:
    import torch  # type: ignore
except Exception:
    torch = None

 


behavior ControlGripper(gripper_state, force=1.0):
    """
    Control the robot gripper.
    
    Args:
        gripper_state: "open", "close", or a specific position value (0.0 = closed, 0.04 = open)
        force: Force to apply when closing (default 1.0N)
    """
    
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")
    
    entity = self.genesis_entity
    
    # Assume gripper DOFs are the last 2 DOFs (like Franka)
    total_dofs = entity.n_dofs
    gripper_dofs = np.arange(total_dofs - 2, total_dofs)
    
    if gripper_state == "open":
        # Open gripper to default open position
        take SetDOFPositionAction(np.array([0.04, 0.04]), gripper_dofs)
    elif gripper_state == "close":
        # Close gripper with force control
        take SetDOFForceAction(np.array([-force, -force]), gripper_dofs)
    else:
        # Specific position
        position = float(gripper_state)
        take SetDOFPositionAction(np.array([position, position]), gripper_dofs)
    
    # Give time for gripper to move
    for _ in range(20):
        wait


 


behavior HomePosition():
    """Move robot to a safe home position."""
    
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")
    
    # Default home joint positions (similar to Franka examples)
    home_joints = np.array([0, 0, 0, 0, 0, 0, 0])  # 7 DOF arm
    motor_dofs = np.arange(7)
    
    take SetDOFPositionAction(home_joints, motor_dofs)
    
    # Wait for robot to reach home position
    for _ in range(100):
        wait

# TODO: Break up this behavior into basic blocks: Pickup, rotate, drop, etc
# picks up a block at a given coordinate, rotates 90 degrees CC, and drops block
behavior PickAndRotate(pick_pos=None, pre_grasp_offset=0.23, reach_offset=0.11, lift_offset=0.26, drop_center=[0.0, 0.0], drop_angle_deg=90.0):
    """
    Minimal pick-and-place following the Genesis IK tutorial:
    - Pre-grasp via inverse_kinematics + plan_path
    - Reach down
    - Force-close gripper
    - Lift

    Requires a valid pick_pos and a Franka arm.
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    entity = self.genesis_entity

    # Get end-effector link (Franka)
    end_effector = entity.get_link('hand')

    # Dofs
    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)

    # Gains from Genesis tutorial (Franka specific)
    # Per-DOF proportional gains for the low-level PD controller
    # High values result in aggressive movement
    entity.set_dofs_kp(
        np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100])
    )
    # Per-DOF derivative (damping) gains
    entity.set_dofs_kv(
        np.array([450, 450, 350, 350, 200, 200, 200, 10, 10])
    )
    # Per-DOF minimum and maximum actuator effort limits
    entity.set_dofs_force_range(
        np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
        np.array([ 87,  87,  87,  87,  12,  12,  12,  100,  100]),
    )

    # Ensure pick_pos provided
    if pick_pos is None:
        abort("DocPickAndPlace requires pick_pos=[x, y, z]")

    # Compute poses from target pick position
    px = float(pick_pos[0])
    py = float(pick_pos[1])
    pz = float(pick_pos[2])
    pre_grasp_z = pz + float(pre_grasp_offset)
    reach_z = pz + float(reach_offset)
    lift_z = pz + float(lift_offset)

    # Pre-grasp pose
    # qpos stores IK path, each index is a join
    qpos = entity.inverse_kinematics(
        link=end_effector,
        pos=np.array([px, py, pre_grasp_z]),
        quat=np.array([0, 1, 0, 0]),
    )
    # Open gripper
    # try:
    #     qpos[-2:] = 0.04
    # except:
    #     pass
    # Plan and execute pre-grasp path
    # uses ompl to calculate robotic arm path to goal
    path = entity.plan_path(qpos_goal=qpos, num_waypoints=200)
    for waypoint in path:
        entity.control_dofs_position(waypoint)
        wait
    # Allow robot to reach last waypoint
    for _ in range(100):
        wait

    # Reach down
    qpos = entity.inverse_kinematics(
        link=end_effector,
        pos=np.array([px, py, reach_z]),
        quat=np.array([0, 1, 0, 0]),
    )
    entity.control_dofs_position(qpos[:-2], motors_dof)
    for _ in range(50):
        wait

    # Grasp with force control
    entity.control_dofs_position(qpos[:-2], motors_dof)
    entity.control_dofs_force(np.array([-0.8, -0.8]), fingers_dof)
    for _ in range(50):
        wait

    # Lift
    qpos = entity.inverse_kinematics(
        link=end_effector,
        pos=np.array([px, py, lift_z]),
        quat=np.array([0, 1, 0, 0]),
    )
    entity.control_dofs_position(qpos[:-2], motors_dof)
    for _ in range(50):
        wait

    # Move along a quarter circle about drop_center by drop_angle_deg, then drop
    cx = float(drop_center[0])
    cy = float(drop_center[1])
    dx = px - cx
    dy = py - cy
    ang = float(drop_angle_deg) * np.pi / 180.0
    cos_a = np.cos(ang)
    sin_a = np.sin(ang)
    rx = cos_a * dx - sin_a * dy
    ry = sin_a * dx + cos_a * dy
    drop_x = cx + rx
    drop_y = cy + ry

    # Call IK again to find how to rotate xyz degrees
    qpos = entity.inverse_kinematics(
        link=end_effector,
        pos=np.array([drop_x, drop_y, lift_z]),
        quat=np.array([0, 1, 0, 0]),
    )
    entity.control_dofs_position(qpos[:-2], motors_dof)
    for _ in range(50):
        wait

    # Open gripper to release (drop)
    entity.control_dofs_position(np.array([0.04, 0.04]), fingers_dof)
    for _ in range(50):
        wait

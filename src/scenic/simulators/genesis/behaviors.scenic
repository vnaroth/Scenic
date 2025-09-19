import numpy as np
from actions import *  # Import our custom actions
try:
    import torch  # type: ignore
except Exception:
    torch = None

# TODO: Break up behaviors even more (Pickup should use a separate grasp behavior)
# Note: Path planning fails when holding objects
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
    
    # Gripper DOFs are the last 2 DOFs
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
        # Convert gripper_state to float if it's a string, should add more error checking
        position = float(gripper_state)
        take SetDOFPositionAction(np.array([position, position]), gripper_dofs)
    
    # Give time for gripper to move
    for _ in range(20):
        wait

# behavior HomePosition():
#     """Move robot to a safe home position."""
    
#     if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
#         abort("Agent does not have a Genesis entity")
    
#     # Default home joint positions (similar to Franka examples)
#     home_joints = np.array([0, 0, 0, 0, 0, 0, 0])  # 7 DOF arm
#     motor_dofs = np.arange(7)
    
#     take SetDOFPositionAction(home_joints, motor_dofs)
    
#     # Wait for robot to reach home position
#     for _ in range(100):
#         wait

behavior SetupRobot():
    """
    Setup robot with appropriate control gains and force limits.
    Should be called before performing any manipulation tasks.
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    entity = self.genesis_entity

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
    
    # Wait one timestep to ensure settings are applied
    wait


behavior MoveToPosition(target_pos, target_quat=None, use_path_planning=True, num_waypoints=50, position_tolerance=0.01, settle_tolerance=0.001, settle_steps=8):
    """
    Move the robot end-effector to a target position and orientation.
    
    Args:
        target_pos: [x, y, z] position for the end-effector
        target_quat: [w, x, y, z] quaternion orientation (default: [0, 1, 0, 0])
        use_path_planning: Whether to use OMPL path planning (default: True)
        num_waypoints: Number of waypoints for path planning (default: 200)
        position_tolerance: Distance tolerance to consider goal reached (meters)
        settle_tolerance: Per-step displacement threshold to consider motion settled (meters/step)
        settle_steps: Consecutive settled steps required to finish
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    entity = self.genesis_entity
    
    # Get end-effector link (Franka)
    end_effector = entity.get_link('hand')
    motors_dof = np.arange(7)
    
    # Default orientation if not provided
    if target_quat is None:
        target_quat = np.array([0, 1, 0, 0])
    
    # Compute inverse kinematics
    qpos = entity.inverse_kinematics(
        link=end_effector,
        pos=np.array(target_pos),
        quat=np.array(target_quat),
    )
    # Follow planned waypoints using direct control and settle at each, then
    # finish by enforcing goal position and settling tolerances to avoid
    # hardcoded pauses.
    if use_path_planning:
        # Plan using OMPL but drive with direct position control
        path = entity.plan_path(qpos_goal=qpos, num_waypoints=num_waypoints)
        for waypoint in path:
            entity.control_dofs_position(waypoint)
            # Advance one simulation step so the controller tracks the new waypoint
            wait
                
    else:
        # Direct movement to target joint configuration
        entity.control_dofs_position(qpos[:-2], motors_dof)
    # decided to go with post action checking instead of waypoint to waypoint checking
    # because waypoint to waypoint was highly sensitive to tolerances
    # and also because this implementation worked well off the bat

    # Final goal check: within position tolerance and settled for N steps
    # TODO: try using velocity methods instead of comparing last position
    prev_pos = None
    within_tol_once = False
    settled = 0
    for _ in range(2000):
        curr = end_effector.get_pos()
        if hasattr(curr, 'cpu'):
            curr = curr.cpu().numpy()
        # Distance to goal position
        dist = np.linalg.norm(curr - np.array(target_pos))
        if dist <= float(position_tolerance):
            within_tol_once = True
        if prev_pos is not None:
            step_disp = np.linalg.norm(curr - prev_pos)
            if within_tol_once and step_disp <= float(settle_tolerance):
                settled += 1
            else:
                settled = 0
        prev_pos = curr
        if within_tol_once and settled >= int(settle_steps):
            break
        wait


behavior Pickup(pick_pos, pre_grasp_offset=0.23, reach_offset=0.11, grasp_force=0.8):
    """
    Pick up an object at the specified position.
    
    Args:
        pick_pos: [x, y, z] position of the object to pick up
        pre_grasp_offset: How high above the object to start (default: 0.23m)
        reach_offset: How close to the object surface to reach (default: 0.11m)  
        grasp_force: Force to apply when grasping (default: 0.8N)
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    entity = self.genesis_entity
    # Create joint indices followed by gripper indices
    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)
    
    # Seperate pick position into x, y, z
    px = float(pick_pos[0])
    py = float(pick_pos[1])
    pz = float(pick_pos[2])
    
    # Move to pre-grasp position
    pre_grasp_pos = [px, py, pz + float(pre_grasp_offset)]
    do MoveToPosition(pre_grasp_pos, use_path_planning=True)
    
    do ControlGripper("open")
    # Reach down to grasp position
    reach_pos = [px, py, pz + float(reach_offset)]
    do MoveToPosition(reach_pos, use_path_planning=False)
    
    # Close gripper with force control
    #entity.control_dofs_force(np.array([-float(grasp_force), -float(grasp_force)]), fingers_dof)
    do ControlGripper("close")
    wait
    #for _ in range(20):
        #wait


behavior Lift(lift_offset=0.26):
    """
    Lift the currently grasped object by the specified offset.
    
    Args:
        lift_offset: How high to lift the object (default: 0.26m)
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    entity = self.genesis_entity
    end_effector = entity.get_link('hand')
    
    # Get current end-effector position and convert to CPU if it's a tensor
    current_pos = end_effector.get_pos()
    if hasattr(current_pos, 'cpu'):
        current_pos = current_pos.cpu().numpy()
    
    # Lift to new position
    lift_pos = [current_pos[0], current_pos[1], current_pos[2] + float(lift_offset)]
    # Skip end-of-move settling to allow immediate follow-up actions (e.g., rotate)
    do MoveToPosition(lift_pos, use_path_planning=False, position_tolerance=0.015, settle_steps=0)


behavior RotateAboutCenter(center_pos, angle_deg=90.0):
    """
    Rotate the end-effector about a center point by the specified angle.
    
    Args:
        center_pos: [x, y] center point to rotate around
        angle_deg: Angle to rotate in degrees (default: 90.0)
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    entity = self.genesis_entity
    end_effector = entity.get_link('hand')
    
    # Get current position and convert to CPU if it's a tensor
    # This solves tensor errors when accessing position
    current_pos = end_effector.get_pos()
    if hasattr(current_pos, 'cpu'):
        current_pos = current_pos.cpu().numpy()
    
    # x,y center coordinates
    cx = float(center_pos[0])
    cy = float(center_pos[1])
    
    # Calculate rotation
    # TODO: use built-in Scenic conversion tools
    dx = current_pos[0] - cx
    dy = current_pos[1] - cy
    ang = float(angle_deg) * np.pi / 180.0
    cos_a = np.cos(ang)
    sin_a = np.sin(ang)
    rx = cos_a * dx - sin_a * dy
    ry = sin_a * dx + cos_a * dy
    
    # New position after rotation
    new_pos = [cx + rx, cy + ry, current_pos[2]]
    # Rotations are typically part of a larger sequence; speed up by skipping settle
    do MoveToPosition(new_pos, use_path_planning=False, position_tolerance=0.02, settle_steps=0)


behavior Drop():
    """
    Drop the currently grasped object by opening the gripper.
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    entity = self.genesis_entity
    fingers_dof = np.arange(7, 9)
    
    # Open gripper to release object
    entity.control_dofs_position(np.array([0.04, 0.04]), fingers_dof)
    for _ in range(20):
        wait




behavior MoveHeldObjectTo(held_obj, target_pos, num_waypoints=50):
    """
    Move an already held object to a new target position using motion planning
    that accounts for the object's geometry as attached to the end-effector.
    
    Args:
        held_obj: Scenic object whose `genesis_entity` is the grasped object
        target_pos: [x, y, z] target world position for the object's origin
        num_waypoints: number of interpolated waypoints for the planned path
    """
    if not hasattr(self, 'genesis_entity') or self.genesis_entity is None:
        abort("Agent does not have a Genesis entity")

    if not hasattr(held_obj, 'genesis_entity') or held_obj.genesis_entity is None:
        abort("held_obj is not a Genesis object with a genesis_entity")

    entity = self.genesis_entity
    held_entity = held_obj.genesis_entity

    # End-effector link on the Franka
    end_effector = entity.get_link('hand')

    # Current EE pose
    ee_pos = end_effector.get_pos()
    if hasattr(ee_pos, 'cpu'):
        ee_pos = ee_pos.cpu().numpy()
    ee_quat = end_effector.get_quat()
    if hasattr(ee_quat, 'cpu'):
        ee_quat = ee_quat.cpu().numpy()

    # Current held object position
    obj_pos = held_entity.get_pos()
    if hasattr(obj_pos, 'cpu'):
        obj_pos = obj_pos.cpu().numpy()

    # Keep current relative translation between EE and object
    offset = obj_pos - ee_pos

    # Desired EE position so that the object reaches target_pos with same offset
    target_pos = np.asarray(target_pos, dtype=float)
    target_ee_pos = target_pos - offset

    # Compute goal joint configuration for the EE target (keep current EE orientation)
    qpos_goal = entity.inverse_kinematics(
        link=end_effector,
        pos=np.array(target_ee_pos),
        quat=np.array(ee_quat),
    )
    # do ControlGripper("close")
    # Plan while treating the object as attached to the EE for collision checking
    path = entity.plan_path(
        qpos_goal=qpos_goal,
        num_waypoints=num_waypoints,
        ee_link_name="hand",
        with_entity=held_entity,
    )
    # Execute the planned path
    for waypoint in path:
        entity.control_dofs_position(waypoint)
        wait

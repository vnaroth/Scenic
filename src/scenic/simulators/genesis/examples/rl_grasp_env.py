"""Vectorized RL environment for grasp training using Scenic for scene initialization.

This environment mimics Genesis's GraspEnv interface but uses Scenic to sample
initial object poses. Compatible with rsl-rl's OnPolicyRunner.
"""

import torch
import math
from typing import Literal

import genesis as gs
from genesis.utils.geom import (
    xyz_to_quat,
    transform_quat_by_quat,
    transform_by_quat,
)
from scenic.simulators.genesis.utils.utils import euler_zyx_to_quat


class ScenicRLGraspEnv:
    """Vectorized grasp environment using Scenic for initial pose sampling.
    
    This environment is compatible with rsl-rl's OnPolicyRunner and mimics
    Genesis's GraspEnv interface. Scenic is used only to sample initial object
    poses, then we build and manage the Genesis scene directly.
    """
    
    def __init__(
        self,
        scenario,
        env_cfg: dict,
        reward_cfg: dict,
        robot_cfg: dict,
        show_viewer: bool = False,
    ) -> None:
        self.num_envs = env_cfg["num_envs"]
        self.num_obs = env_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.device = gs.device
        
        self.ctrl_dt = env_cfg["ctrl_dt"]
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.ctrl_dt)
        
        # Store configs and scenario
        self.env_cfg = env_cfg
        self.reward_scales = reward_cfg
        self.robot_cfg = robot_cfg
        self.scenario = scenario
        self.action_scales = torch.tensor(env_cfg["action_scales"], device=self.device)
        self.verbosity = 1  # For debugging output (set to 2 to see Scenic sampling details)
        
        # Sample one scene to extract robot configuration
        initial_scene, _ = self.scenario.generate()
        self.robot_config_from_scenic = self._extract_robot_config(initial_scene)
        self.target_offset_from_scenic = self._extract_target_offset(initial_scene)
        self.robot_position_from_scenic = self._extract_robot_position(initial_scene)
        
        # Hover offset: target position is this many meters above the cube
        self.hover_offset_z = env_cfg.get("hover_offset_z", 0.0)  # Default: 0 (grasp cube directly)
        
        # Override hover_offset_z with Scenic-defined value
        # TODO: hover_offset_z is from original rl implementation, should be removed later
        if self.target_offset_from_scenic is not None:
            self.hover_offset_z = self.target_offset_from_scenic.z
        
        # Build Genesis scene
        # Note: BatchRenderer removed for Genesis 0.3.7 compatibility
        self._visualize_camera = env_cfg.get("visualize_camera", False)
        
        # Camera position: use configurable height for viewing spaced environments
        camera_height = env_cfg.get("camera_height", 2.5)
        top_down_view = env_cfg.get("top_down_camera", False)
        grid_center = env_cfg.get("grid_center", (0.0, 0.0))
        
        if top_down_view:
            # Top-down view: camera directly above grid center, looking straight down
            camera_pos = (grid_center[0], grid_center[1], camera_height)
            camera_lookat = (grid_center[0], grid_center[1], 0.0)
            camera_fov = 60  # Wider FOV to capture more of the plane
        else:
            # Default angled view
            camera_pos = (camera_height * 0.8, 0.0, camera_height)
            camera_lookat = (0.0, 0.0, 0.5)
            camera_fov = 40
        
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.ctrl_dt, substeps=2),
            rigid_options=gs.options.RigidOptions(
                dt=self.ctrl_dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=list(range(min(env_cfg.get("max_rendered_envs", 10), self.num_envs)))
            ),
            viewer_options=gs.options.ViewerOptions(
                res=(1280, 720),
                camera_pos=camera_pos,
                camera_lookat=camera_lookat,
                camera_fov=camera_fov,
            ),
            show_viewer=show_viewer,
        )
        
        # Add ground
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
        
        # Add robot with position from Scenic (if available)
        material = gs.materials.Rigid()
        robot_pos = self.robot_position_from_scenic if self.robot_position_from_scenic else (0.0, 0.0, 0.0)
        morph = gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=robot_pos,
            quat=(1.0, 0.0, 0.0, 0.0),
        )
        self.robot_entity = self.scene.add_entity(material=material, morph=morph)
        
        if self.verbosity >= 1 and self.robot_position_from_scenic:
            print(f"Robot position from Scenic: {robot_pos}")
        
        # Add object (box) from Scenic definition
        self.object_entity = self._create_scenic_object()
        
        # Add visualization camera if recording is enabled
        if self._visualize_camera:
            # Use same camera settings as viewer for consistency
            self.vis_cam = self.scene.add_camera(
                res=(1280, 720),
                pos=camera_pos,
                lookat=camera_lookat,
                fov=camera_fov,
                GUI=True,
            )
        
        # Build scene with parallel environments
        env_spacing = env_cfg.get("env_spacing", (0.0, 0.0))  # Default: no spacing (all envs overlap)
        self.scene.build(n_envs=env_cfg["num_envs"], env_spacing=env_spacing)
        
        # Setup robot control (must be called after scene.build)
        self._setup_robot()
        
        # Prepare reward functions
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.ctrl_dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        
        self.keypoints_offset = self.get_keypoint_offsets(batch_size=self.num_envs, device=self.device, unit_length=0.04)
        
        # Initialize buffers
        self._init_buffers()
        
        # Initial reset
        self.reset()
    
    def _create_scenic_object(self):
        """Create Genesis entity from Scenic object definition.
        
        This is called ONCE during initialization to create the entity structure.
        The entity's pose will be updated on every reset via _sample_scenic_poses().
        
        Returns:
            Genesis entity for the manipulatable object
        """
        # Generate ONE Scenic scene to get object definitions
        scene, _ = self.scenario.generate()
        
        # Find the GenesisBox object in the scene
        box_obj = None
        for obj in scene.objects:
            if obj.__class__.__name__ == 'GenesisBox':
                box_obj = obj
                break
        
        if box_obj is None:
            raise ValueError("No GenesisBox found in .scenic file")
        
        # Create Genesis morph directly (matching Genesis grasp_env.py)
        # Use env_cfg overrides for collision/fixed if available
        box_collision = self.env_cfg.get("box_collision", getattr(box_obj, 'collision', True))
        box_fixed = self.env_cfg.get("box_fixed", getattr(box_obj, 'fixed', False))
        
        morph = gs.morphs.Box(
            size=(box_obj.width, box_obj.length, box_obj.height),
            pos=(float(box_obj.position.x), float(box_obj.position.y), float(box_obj.position.z)),
            fixed=box_fixed,
            collision=box_collision,
        )
        
        if self.verbosity >= 1:
            print(f"Box collision={box_collision}, fixed={box_fixed}")
        
        # Create surface with color (matching Genesis grasp_env.py)
        surface = gs.surfaces.Rough(
            diffuse_texture=gs.textures.ColorTexture(
                color=tuple(getattr(box_obj, 'color', (1.0, 0.0, 0.0)))  # Default red like Genesis
            ),
        )
        
        # Add entity to Genesis scene (no custom material, matching Genesis)
        entity = self.scene.add_entity(
            morph=morph,
            # material commented out to match Genesis grasp_env.py
            surface=surface,
        )
        
        if self.verbosity >= 1:
            print(f"Created object entity from Scenic:")
            print(f"  Size: ({box_obj.width}, {box_obj.length}, {box_obj.height})")
            print(f"  Color: {getattr(box_obj, 'color', (1.0, 0.0, 0.0))}")
        
        return entity
    
    def _setup_robot(self):
        """Setup robot control parameters (copied from Genesis Manipulator class)."""
        # Update robot_cfg with Scenic-extracted config if available
        if self.robot_config_from_scenic:
            self.robot_cfg.update(self.robot_config_from_scenic)
        
        # Get robot configuration
        self._arm_dof_dim = self.robot_entity.n_dofs - 2  # 7 arm DOFs
        self._gripper_dim = 2  # 2 gripper DOFs
        
        self._arm_dof_idx = torch.arange(self._arm_dof_dim, device=self.device)
        self._fingers_dof = torch.arange(
            self._arm_dof_dim,
            self._arm_dof_dim + self._gripper_dim,
            device=self.device,
        )
        
        self._gripper_open_dof = 0.04
        self._gripper_close_dof = 0.00
        
        # Get important links
        self._ee_link = self.robot_entity.get_link(self.robot_cfg["ee_link_name"])
        self._left_finger_link = self.robot_entity.get_link(self.robot_cfg["gripper_link_names"][0])
        self._right_finger_link = self.robot_entity.get_link(self.robot_cfg["gripper_link_names"][1])
        
        self._default_joint_angles = self.robot_cfg["default_arm_dof"]
        if self.robot_cfg["default_gripper_dof"] is not None:
            self._default_joint_angles += self.robot_cfg["default_gripper_dof"]
        
        self._ik_method = self.robot_cfg["ik_method"]
        
        # Set PD gains (must be called after scene.build)
        self.robot_entity.set_dofs_kp(
            torch.tensor([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
        )
        self.robot_entity.set_dofs_kv(
            torch.tensor([450, 450, 350, 350, 200, 200, 200, 10, 10]),
        )
        self.robot_entity.set_dofs_force_range(
            torch.tensor([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
            torch.tensor([87, 87, 87, 87, 12, 12, 12, 100, 100]),
        )
    
    def _init_buffers(self) -> None:
        """Initialize episode tracking buffers."""
        self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=gs.device)
        self.goal_pose = torch.zeros(self.num_envs, 7, device=gs.device)
        self.target_pos = torch.zeros(self.num_envs, 3, device=gs.device)  # Target position (with hover offset)
        self.extras = dict()
        self.extras["observations"] = dict()
    
    def _sample_scenic_poses(self, num_samples):
        """Sample object poses from Scenic scenario.
        
        Returns:
            positions: torch.Tensor of shape (num_samples, 3)
            quaternions: torch.Tensor of shape (num_samples, 4)
        """
        positions = []
        quaternions = []
        
        for i in range(num_samples):
            # Generate a scene from the scenario
            scene, _ = self.scenario.generate()
            
            # Find the box object in the scene
            box_obj = None
            for obj in scene.objects:
                if obj.__class__.__name__ == 'GenesisBox':
                    box_obj = obj
                    break
            
            if box_obj is not None:
                # Extract position
                pos = (float(box_obj.position.x), float(box_obj.position.y), float(box_obj.position.z))
                positions.append(pos)
                
                # Extract orientation (convert from yaw/pitch/roll to quaternion)
                yaw = float(getattr(box_obj, 'yaw', 0.0))
                pitch = float(getattr(box_obj, 'pitch', 0.0))
                roll = float(getattr(box_obj, 'roll', 0.0))
                
                if self.verbosity >= 2:
                    print(f"Sampled position: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), yaw: {yaw:.3f} rad")
                
                # Convert Euler angles to quaternion (ZYX order)
                # Using Genesis's convention for downward-facing box
                w, x, y, z = euler_zyx_to_quat(yaw, pitch, roll)
                quaternions.append((w, x, y, z))

        
        # Convert to tensors
        positions_tensor = torch.tensor(positions, device=self.device, dtype=gs.tc_float)
        quaternions_tensor = torch.tensor(quaternions, device=self.device, dtype=gs.tc_float)
        
        return positions_tensor, quaternions_tensor
    
    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        """Reset specific environments by sampling new object poses from Scenic."""
        if len(envs_idx) == 0:
            return
        
        self.episode_length_buf[envs_idx] = 0
        
        # Reset robot to default pose
        default_joint_angles = torch.tensor(
            self._default_joint_angles, dtype=torch.float32, device=self.device
        ).repeat(len(envs_idx), 1)
        self.robot_entity.set_qpos(default_joint_angles, envs_idx=envs_idx, zero_velocity=True)
        

        full_qpos = self.robot_entity.get_qpos()
        self.robot_entity.control_dofs_position(position=full_qpos)
        
        # Sample new object poses from Scenic for these environments
        num_reset = len(envs_idx)
        positions, quaternions = self._sample_scenic_poses(num_reset)
        
        # Set object poses
        self.goal_pose[envs_idx] = torch.cat([positions, quaternions], dim=-1)
        self.object_entity.set_pos(positions, envs_idx=envs_idx, zero_velocity=True)
        self.object_entity.set_quat(quaternions, envs_idx=envs_idx)
        
        # Compute target position: cube position + hover offset in Z
        hover_offset = torch.tensor([0.0, 0.0, self.hover_offset_z], device=self.device)
        self.target_pos[envs_idx] = positions + hover_offset
        
        # Fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][envs_idx] = 0.0
    
    def reset(self) -> tuple[torch.Tensor, dict]:
        """Reset all environments."""
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=gs.device))
        
        obs, self.extras = self.get_observations()
        return obs, self.extras
    
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step all environments with given actions."""
        # Update time
        self.episode_length_buf += 1
        
        # Apply action
        actions = self.rescale_action(actions)
        self.apply_action(actions, open_gripper=True)
        self.scene.step()
        
        # Check termination
        env_reset_idx = self.is_episode_complete()
        if len(env_reset_idx) > 0:
            self.reset_idx(env_reset_idx)
        
        # Compute rewards
        reward = torch.zeros_like(self.reset_buf, device=gs.device, dtype=gs.tc_float)
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            reward += rew
            self.episode_sums[name] += rew
        
        # Get observations
        obs, self.extras = self.get_observations()
        
        return obs, reward, self.reset_buf, self.extras
    
    def get_observations(self) -> tuple[torch.Tensor, dict]:
        """Compute observations (copied from Genesis GraspEnv)."""
        # Current end-effector pose
        finger_pos, finger_quat = (
            self.center_finger_pose[:, :3],
            self.center_finger_pose[:, 3:7],
        )
        obj_pos, obj_quat = self.object_entity.get_pos(), self.object_entity.get_quat()
        
        # Target position includes hover offset
        target_pos = self.target_pos
        
        obs_components = [
            finger_pos - target_pos,  # 3D position difference to TARGET (not cube)
            finger_quat,  # current orientation (w, x, y, z)
            target_pos,  # goal position (cube + hover offset)
            obj_quat,  # goal orientation (w, x, y, z)
        ]
        obs_tensor = torch.cat(obs_components, dim=-1)
        self.extras["observations"]["critic"] = obs_tensor
        return obs_tensor, self.extras
    
    def is_episode_complete(self) -> torch.Tensor:
        """Check which episodes are complete."""
        time_out_buf = self.episode_length_buf > self.max_episode_length
        
        # Check for success (distance threshold)
        finger_pos = self.center_finger_pose[:, :3]
        obj_pos = self.object_entity.get_pos()
        dist_to_goal = torch.norm(finger_pos - obj_pos, dim=-1)
        success_buf = dist_to_goal < 0.03  # 3cm success threshold
        
        self.reset_buf = time_out_buf | success_buf  # End on timeout OR success
        
        # Track successes for logging
        success_idx = success_buf.nonzero(as_tuple=False).reshape((-1,))
        self.extras["successes"] = torch.zeros_like(self.reset_buf, dtype=gs.tc_float)
        self.extras["successes"][success_idx] = 1.0
        
        # Fill time out buffer for reward/value bootstrapping (only true timeouts, not successes)
        time_out_idx = (time_out_buf & ~success_buf).nonzero(as_tuple=False).reshape((-1,))
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0
        
        # DEBUG: Print episode termination info (enable for first few episodes)
        if self.verbosity >= 2 and self.reset_buf.any():
            for i in self.reset_buf.nonzero(as_tuple=True)[0]:
                ep_len = self.episode_length_buf[i].item()
                dist = dist_to_goal[i].item()
                reason = "SUCCESS" if success_buf[i] else "TIMEOUT"
                print(f"  Env {i}: Episode ended at step {ep_len}/200 ({reason}), distance={dist:.4f}m")
        
        return self.reset_buf.nonzero(as_tuple=True)[0]
    
    def rescale_action(self, action: torch.Tensor) -> torch.Tensor:
        """Rescale actions by configured scales."""

        # TEST: Clip actions to [-1, 1] before scaling (standard practice)
        action_clipped = torch.clamp(action, -1.0, 1.0)

        rescaled_action = action_clipped * self.action_scales
        return rescaled_action
    
    # def apply_action(self, action: torch.Tensor, open_gripper: bool) -> None:
    #     """Apply action to robot (copied from Genesis Manipulator)."""
    #     q_pos = self.robot_entity.get_qpos()
    #     if self._ik_method == "gs_ik":
    #         q_pos = self._gs_ik(action)
    #     elif self._ik_method == "dls_ik":
    #         q_pos = self._dls_ik(action)
    #     else:
    #         raise ValueError(f"Invalid control mode: {self._ik_method}")
        
    #     # Set gripper
    #     if open_gripper:
    #         q_pos[:, self._fingers_dof] = self._gripper_open_dof
    #     else:
    #         q_pos[:, self._fingers_dof] = self._gripper_close_dof
    #     self.robot_entity.control_dofs_position(position=q_pos)
    
    # TESTING ARRAY INDEXES
    def apply_action(self, action: torch.Tensor, open_gripper: bool) -> None:
        """Apply action to robot (copied from Genesis Manipulator)."""
        # Get current full joint state
        q_pos = self.robot_entity.get_qpos().clone()
        
        if self._ik_method == "gs_ik":
            q_pos[:, :self._arm_dof_dim] = self._gs_ik(action)[:, :self._arm_dof_dim]  # Only update arm DOFs
        elif self._ik_method == "dls_ik":
            q_pos[:, :self._arm_dof_dim] = self._dls_ik(action)[:, :self._arm_dof_dim]  # Only update arm DOFs
        else:
            raise ValueError(f"Invalid control mode: {self._ik_method}")
        
        # Set gripper
        if open_gripper:
            q_pos[:, self._fingers_dof] = self._gripper_open_dof
        else:
            q_pos[:, self._fingers_dof] = self._gripper_close_dof
        
        self.robot_entity.control_dofs_position(position=q_pos)

    def _gs_ik(self, action: torch.Tensor) -> torch.Tensor:
        """Genesis inverse kinematics (copied from Genesis)."""
        delta_position = action[:, :3]
        delta_orientation = action[:, 3:6]
        
        # Compute target pose
        target_position = delta_position + self._ee_link.get_pos()
        quat_rel = xyz_to_quat(delta_orientation, rpy=True, degrees=False)
        target_orientation = transform_quat_by_quat(quat_rel, self._ee_link.get_quat())
        q_pos = self.robot_entity.inverse_kinematics(
            link=self._ee_link,
            pos=target_position,
            quat=target_orientation,
            dofs_idx_local=self._arm_dof_idx,
        )
        return q_pos
    
    def _dls_ik(self, action: torch.Tensor) -> torch.Tensor:
        """Damped least squares inverse kinematics (copied from Genesis)."""
        delta_pose = action[:, :6]
        lambda_val = 0.2
        jacobian = self.robot_entity.get_jacobian(link=self._ee_link)
        jacobian_T = jacobian.transpose(1, 2)
        lambda_matrix = (lambda_val**2) * torch.eye(n=jacobian.shape[1], device=self.device)
        delta_joint_pos = (
            jacobian_T @ torch.inverse(jacobian @ jacobian_T + lambda_matrix) @ delta_pose.unsqueeze(-1)
        ).squeeze(-1)
        return self.robot_entity.get_qpos() + delta_joint_pos
    
    # ============ Reward Functions (copied from Genesis) ============
    
    def _reward_keypoints(self) -> torch.Tensor:
        """Keypoint-based reward (rewards proximity to target hover position)."""
        keypoints_offset = self.keypoints_offset
        # Offset between finger tip and finger base frame
        finger_tip_z_offset = torch.tensor(
            [0.0, 0.0, -0.06],
            device=self.device,
            dtype=gs.tc_float,
        ).repeat(self.num_envs, 1)
        finger_pos_keypoints = self._to_world_frame(
            self.center_finger_pose[:, :3] + finger_tip_z_offset,
            self.center_finger_pose[:, 3:7],
            keypoints_offset,
        )
        # Use target position (with hover offset) instead of cube position
        target_pos_keypoints = self._to_world_frame(
            self.target_pos,
            self.object_entity.get_quat(),
            keypoints_offset
        )
        dist = torch.norm(finger_pos_keypoints - target_pos_keypoints, p=2, dim=-1).sum(-1)
        return torch.exp(-dist)
    
    def _reward_success(self) -> torch.Tensor:
        """Sparse reward for reaching the hover target (encourages fast completion)."""
        finger_pos = self.center_finger_pose[:, :3]
        target_pos = self.target_pos
        dist_to_goal = torch.norm(finger_pos - target_pos, dim=-1)
        # Return 1.0 if within 3cm, 0.0 otherwise
        return (dist_to_goal < 0.03).float()
    
    def _to_world_frame(
        self,
        position: torch.Tensor,  # [B, 3]
        quaternion: torch.Tensor,  # [B, 4]
        keypoints_offset: torch.Tensor,  # [B, 7, 3]
    ) -> torch.Tensor:
        """Transform keypoints to world frame (copied from Genesis)."""
        world = torch.zeros_like(keypoints_offset)
        for k in range(keypoints_offset.shape[1]):
            world[:, k] = position + transform_by_quat(keypoints_offset[:, k], quaternion)
        return world
    
    @staticmethod
    def get_keypoint_offsets(batch_size: int, device: str, unit_length: float = 0.5) -> torch.Tensor:
        """Get uniformly-spaced keypoints (copied from Genesis)."""
        keypoint_offsets = (
            torch.tensor(
                [
                    [0, 0, 0],  # origin
                    [-1.0, 0, 0],  # x-negative
                    [1.0, 0, 0],  # x-positive
                    [0, -1.0, 0],  # y-negative
                    [0, 1.0, 0],  # y-positive
                    [0, 0, -1.0],  # z-negative
                    [0, 0, 1.0],  # z-positive
                ],
                device=device,
                dtype=torch.float32,
            )
            * unit_length
        )
        return keypoint_offsets.unsqueeze(0).repeat(batch_size, 1, 1)
    
    # ============ Robot Properties (copied from Genesis Manipulator) ============
    
    @property
    def center_finger_pose(self) -> torch.Tensor:
        """Center finger pose (average of left and right fingers)."""
        left_finger_pos = self._left_finger_link.get_pos()
        left_finger_quat = self._left_finger_link.get_quat()
        right_finger_pos = self._right_finger_link.get_pos()
        
        center_finger_pos = (left_finger_pos + right_finger_pos) / 2
        center_finger_quat = left_finger_quat
        return torch.cat([center_finger_pos, center_finger_quat], dim=-1)
    
    def _extract_robot_config(self, scene):
        """Extract GenesisPanda robot config from Scenic scene."""
        for obj in scene.objects:
            if obj.__class__.__name__ == 'GenesisPanda':
                return {
                    'ee_link_name': obj.ee_link_name,
                    'gripper_link_names': obj.gripper_link_names,
                    'default_arm_dof': obj.default_arm_dof,
                    'default_gripper_dof': obj.default_gripper_dof,
                    'ik_method': obj.ik_method,
                }
        return None  # Fall back to hardcoded config
    
    def _extract_target_offset(self, scene):
        """Extract target offset from robot definition."""
        for obj in scene.objects:
            if obj.__class__.__name__ == 'GenesisPanda':
                if hasattr(obj, 'target_offset'):
                    return obj.target_offset
        return None
    
    def _extract_robot_position(self, scene):
        """Extract robot position from Scenic scene."""
        for obj in scene.objects:
            if obj.__class__.__name__ == 'GenesisPanda':
                if hasattr(obj, 'position'):
                    pos = obj.position
                    return (float(pos.x), float(pos.y), float(pos.z))
        return None

"""Simulator interface for Genesis.

Provides `GenesisSimulator` and `GenesisSimulation`, implementing Scenic's
`Simulator`/`Simulation` APIs to run dynamic scenarios using the Genesis
physics engine. Uses a default timestep of 0.01 seconds unless overridden.
"""

import genesis as gs
import torch
from scenic.simulators.genesis.utils.utils import euler_zyx_to_quat
import ast
from scenic.core.simulators import Simulator, Simulation
from scenic.core.scenarios import Scenario
from scenic.core.vectors import Vector
import numpy as np
import scenic.core.dynamics as dynamics 

class GenesisSimulator(Simulator):
    """Scenic simulator interface for Genesis."""
    
    def __init__(self, **genesis_options):
        super().__init__()
        # Accept optional batch-related options:
        # - batch_size: int number of parallel environments (0/None -> single env)
        # - env_spacing: tuple(float, float) visualization offsets between envs
        # - rendered_envs_idx: list[int] subset of envs to render
        self.genesis_options = genesis_options
        
    def createSimulation(self, scene, **kwargs):
        return GenesisSimulation(scene, self.genesis_options, **kwargs)

    def simulateFromScenario(
        self,
        scenario: Scenario,
        *,
        maxSteps=None,
        maxIterations=1,
        timestep=None,
        verbosity=None,
        raiseGuardViolations=False,
        replay=None,
        enableReplay=True,
        enableDivergenceCheck=False,
        divergenceTolerance=0,
        continueAfterDivergence=False,
        allowPickle=False,
    ):
        """Batched scene sampling support for Genesis.

        If `batch_size>0` is provided in simulator options, sample that many
        scenes via Scenario.generateBatch and initialize a single Genesis
        scene with n_envs=batch_size. Otherwise, fall back to single-scene.
        """
        if verbosity is None:
            verbosity = 0
        batch_size = int(self.genesis_options.get('batch_size', 0) or 0)
        if batch_size <= 0:
            # simulate as usual with single scene, no batching 
            return super().simulateFromScenario(
                scenario,
                maxSteps=maxSteps,
                maxIterations=maxIterations,
                timestep=timestep,
                verbosity=verbosity,
                raiseGuardViolations=raiseGuardViolations,
                replay=replay,
                enableReplay=enableReplay,
                enableDivergenceCheck=enableDivergenceCheck,
                divergenceTolerance=divergenceTolerance,
                continueAfterDivergence=continueAfterDivergence,
                allowPickle=allowPickle,
            )

        # Sample B scenes using Scenic (preserving Scenic randomness per env), 
        # also calls the rest of the Scenario generation code
        scenes, _ = scenario.generateBatch(batch_size, verbosity=verbosity)

        # Create a synthetic aggregator scene that holds the first scene's dynamicScenario
        # and objects just to satisfy Simulation constructor; actual per-env initial
        # states will be set inside GenesisSimulation.setup using the sampled scenes.
        # We pass the first scene here; GenesisSimulation will read the extra scenes
        # via a private attribute.
        self._batched_initial_scenes = scenes

        sim = self.createSimulation(
            scenes[0],
            maxSteps=maxSteps,
            name=1,
            timestep=timestep,
            verbosity=verbosity,
            batched_initial_scenes=scenes,
        )
        return sim
    
    def train(
        self,
        scenario,
        num_envs=4,
        max_iterations=300,
        exp_name="scenic_rl",
        show_viewer=False,
        verbosity=1
    ):
        """Train RL agent using Scenic scenario for scene initialization.
        
        Args:
            scenario: Scenic scenario to train on
            num_envs: Number of parallel environments
            max_iterations: Maximum training iterations
            exp_name: Experiment name for logging
            show_viewer: Whether to show Genesis viewer during training
            verbosity: Verbosity level for logging
        """
        from pathlib import Path
        import pickle
        try:
            from rsl_rl.runners import OnPolicyRunner
        except ImportError:
            raise ImportError(
                "RL training requires rsl-rl-lib==2.2.4. "
                "Install with: pip install rsl-rl-lib==2.2.4"
            )
        
        # Initialize Genesis before anything else
        if not gs._initialized:
            gs.init(backend=gs.cpu, logging_level="warning", precision="32")
        
        from scenic.simulators.genesis.rl_grasp_env import ScenicRLGraspEnv
        from scenic.simulators.genesis.rl_configs import get_task_cfgs, get_train_cfg
        
        # Get configurations
        env_cfg, reward_scales, robot_cfg = get_task_cfgs()
        rl_train_cfg = get_train_cfg(exp_name, max_iterations)
        
        # Override with CLI args
        env_cfg["num_envs"] = num_envs
        
        # Setup logging
        log_dir = Path("logs") / f"{exp_name}_rl"
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "cfgs.pkl", "wb") as f:
            pickle.dump((env_cfg, reward_scales, robot_cfg, rl_train_cfg), f)
        
        # Create environment (will extract robot config from scenario)
        env = ScenicRLGraspEnv(
            scenario=scenario,
            env_cfg=env_cfg,
            reward_cfg=reward_scales,
            robot_cfg=robot_cfg,
            show_viewer=show_viewer,
        )
        
        if verbosity >= 1:
            print(f"Training: {exp_name} | Envs: {num_envs} | Iterations: {max_iterations}")
        
        # Create and run PPO trainer
        runner = OnPolicyRunner(env, rl_train_cfg, log_dir, device=gs.device)
        runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)
        
        if verbosity >= 1:
            print(f"Training complete! Logs saved to: {log_dir}")
    
    def evaluate(
        self,
        scenario,
        num_envs=4,
        max_steps=300,
        exp_name="scenic_rl",
        checkpoint=None,
        show_viewer=True,
        record=False,
        verbosity=1
    ):
        """Evaluate trained RL policy using Scenic scenario.
        
        Args:
            scenario: Scenic scenario to evaluate on
            num_envs: Number of parallel environments
            max_steps: Maximum steps per episode
            exp_name: Experiment name to load policy from
            checkpoint: Specific checkpoint to load (None = latest)
            show_viewer: Whether to show Genesis viewer
            record: Whether to record video
            verbosity: Verbosity level for logging
        """
        from pathlib import Path
        import pickle
        import re
        import torch
        from datetime import datetime
        
        try:
            from rsl_rl.runners import OnPolicyRunner
        except ImportError:
            raise ImportError(
                "RL evaluation requires rsl-rl-lib==2.2.4. "
                "Install with: pip install rsl-rl-lib==2.2.4"
            )
        
        # Initialize Genesis before anything else
        if not gs._initialized:
            gs.init(backend=gs.cpu, logging_level="warning", precision="32")
        
        from scenic.simulators.genesis.rl_grasp_env import ScenicRLGraspEnv
        
        # Load configurations from training
        log_dir = Path("logs") / f"{exp_name}_rl"
        if not log_dir.exists():
            raise FileNotFoundError(
                f"Log directory {log_dir} not found. "
                f"Have you run training with --param exp_name {exp_name}?"
            )
        
        if verbosity >= 1:
            print(f"Loading from: {log_dir}")
        
        # Load saved configurations
        cfgs_path = log_dir / "cfgs.pkl"
        if not cfgs_path.exists():
            raise FileNotFoundError(f"Configuration file {cfgs_path} not found")
        
        env_cfg, reward_cfg, robot_cfg, rl_train_cfg = pickle.load(open(cfgs_path, "rb"))
        
        # Override config for evaluation
        env_cfg["num_envs"] = num_envs
        env_cfg["visualize_camera"] = record
        
        # Create environment with viewer
        if verbosity >= 1:
            print(f"Creating evaluation environment with {num_envs} parallel envs...")
        env = ScenicRLGraspEnv(
            scenario=scenario,
            env_cfg=env_cfg,
            reward_cfg=reward_cfg,
            robot_cfg=robot_cfg,
            show_viewer=show_viewer,
        )
        
        # Load trained policy
        runner = OnPolicyRunner(env, rl_train_cfg, log_dir, device=gs.device)
        
        # Find checkpoint files
        checkpoint_files = [f for f in log_dir.iterdir() if re.match(r"model_\d+\.pt", f.name)]
        if not checkpoint_files:
            raise FileNotFoundError(f"No checkpoint files found in {log_dir}")
        
        # Select checkpoint
        if checkpoint is not None:
            ckpt_path = log_dir / f"model_{checkpoint}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint {ckpt_path} not found")
            last_ckpt = ckpt_path
        else:
            # Load latest checkpoint
            *_, last_ckpt = sorted(checkpoint_files)
        
        runner.load(last_ckpt)
        if verbosity >= 1:
            print(f"Loaded checkpoint: {last_ckpt}")
        
        policy = runner.get_inference_policy(device=gs.device)
        
        if verbosity >= 1:
            print(f"\n{'='*60}")
            print(f"Starting evaluation:")
            print(f"  Experiment: {exp_name}")
            print(f"  Environments: {num_envs}")
            print(f"  Max steps: {max_steps}")
            print(f"  Show viewer: {show_viewer}")
            print(f"  Record: {record}")
            print(f"{'='*60}\n")
        
        # Start recording if requested
        if record and env_cfg.get("visualize_camera", False):
            if verbosity >= 1:
                print("Starting video recording...")
            env.vis_cam.start_recording()
        
        # Reset environment
        obs, _ = env.reset()
        
        # Run evaluation
        total_reward = torch.zeros(env.num_envs, device=gs.device)
        episode_lengths = torch.zeros(env.num_envs, device=gs.device)
        num_successes = 0
        num_episodes = 0
        
        with torch.no_grad():
            for step in range(max_steps):
                # Get action from policy
                actions = policy(obs)
                
                # Render camera frame if recording
                if record and env_cfg.get("visualize_camera", False):
                    env.vis_cam.render()
                
                # Step environment
                obs, rewards, dones, infos = env.step(actions)
                
                # Accumulate rewards
                total_reward += rewards
                episode_lengths += 1
                
                # Print progress periodically
                if verbosity >= 1 and (step + 1) % 50 == 0:
                    avg_reward = total_reward.mean().item() / max(episode_lengths.mean().item(), 1)
                    print(f"Step {step+1:3d}/{max_steps} | Avg reward: {avg_reward:.4f}")
                
                # Handle resets
                if dones.any():
                    reset_envs = dones.nonzero(as_tuple=False).squeeze(-1)
                    for env_idx in reset_envs:
                        env_idx_val = env_idx.item()
                        ep_reward = total_reward[env_idx].item()
                        ep_length = episode_lengths[env_idx].item()
                        success = infos.get("successes", torch.zeros_like(dones))[env_idx].item()
                        
                        if verbosity >= 1:
                            status = "SUCCESS" if success > 0 else "TIMEOUT"
                            print(f"Env {env_idx_val}: {status} | reward={ep_reward:.4f}, length={ep_length:.0f}")
                        
                        num_successes += int(success)
                        num_episodes += 1
                        total_reward[env_idx] = 0
                        episode_lengths[env_idx] = 0
        
        # Stop recording if active
        if record and env_cfg.get("visualize_camera", False):
            if verbosity >= 1:
                print("Stopping video recording...")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_filename = f"{exp_name}_eval_{timestamp}.mp4"
            env.vis_cam.stop_recording(save_to_filename=video_filename, fps=60)
            if verbosity >= 1:
                print(f"Video saved to: {video_filename}")
        
        # Final statistics
        if verbosity >= 1:
            success_rate = (num_successes / num_episodes * 100) if num_episodes > 0 else 0
            print(f"\n{'='*60}")
            print(f"Evaluation complete!")
            print(f"  Total steps: {max_steps}")
            print(f"  Episodes completed: {num_episodes}")
            print(f"  Success rate: {success_rate:.1f}%")
            print(f"{'='*60}\n")

class GenesisSimulation(Simulation):
    """Scenic simulation implementation for Genesis."""
    
    def __init__(self, scene, genesis_options, **kwargs):
        # Get timestep with proper default
        timestep = kwargs.pop('timestep', 0.01)
        if timestep is None:
            timestep = 0.01
            # TODO: look into making timestep larger
        # Store Genesis options for later use
        self.genesis_options = genesis_options
        self.genesis_timestep = timestep
        # Optional batched initial scenes provided by simulator override
        self._batched_initial_scenes = kwargs.pop('batched_initial_scenes', None)
        
        # Initialize agents list before calling parent constructor
        self.agents = []
        
        # Call parent constructor
        super().__init__(scene, timestep=timestep, **kwargs)

        # Cached entities for gym-style control/observations
        self.robot_entity = None
        self.object_entity = None
        self.end_effector_link = None
        # Last computed values for info/reward
        self._last_distance = None

    def setup(self):
        """Build the Genesis scene after all objects are created."""
        # Initialize Genesis here, before creating any morphs
        init_options = {k: v for k, v in self.genesis_options.items() 
                       if k in ['backend', 'precision', 'debug', 'logging_level']}
        scene_options = {k: v for k, v in self.genesis_options.items() 
                        if k not in init_options}
        
        # Initialize Genesis if not already initialized
        if not gs._initialized:
            gs.init(**init_options)
            
        # Configure physics simulation options
        gravity = scene_options.get('gravity', (0.0, 0.0, -9.81))
        floor_height = scene_options.get('floor_height', 0.0)
        
        # Batch-related options (defaults)
        batch_size = int(scene_options.get('batch_size', 0) or 0)
        env_spacing = scene_options.get('env_spacing', (5.0, 5.0))
        rendered_envs_idx = scene_options.get('rendered_envs_idx', None)

        # Sanitize CLI-provided strings into proper Python types

        if isinstance(env_spacing, str):
            try:
                parsed = ast.literal_eval(env_spacing)
                if isinstance(parsed, (list, tuple)) and len(parsed) == 2:
                    env_spacing = tuple(float(x) for x in parsed)
            except Exception:
                pass  # keep default or previously-set value

        if isinstance(rendered_envs_idx, str):
            try:
                parsed = ast.literal_eval(rendered_envs_idx)
                if isinstance(parsed, (list, tuple)):
                    rendered_envs_idx = [int(x) for x in parsed]
                elif isinstance(parsed, (int,)):
                    rendered_envs_idx = [int(parsed)]
            except Exception:
                # Fallback: try comma-separated string like "0,1,2"
                try:
                    rendered_envs_idx = [int(s.strip()) for s in rendered_envs_idx.split(',') if s.strip()]
                except Exception:
                    rendered_envs_idx = None

        # Create Genesis scene with proper physics settings
        profile_show_fps = bool(scene_options.get('show_FPS', False))
        self.gs_scene = gs.Scene(
            viewer_options=gs.options.ViewerOptions(
            res=(1280, 720),
            camera_pos=(5, 0.0, 5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=rendered_envs_idx
            ),
            profiling_options=gs.options.ProfilingOptions(
                show_FPS=profile_show_fps
            ),
            sim_options=gs.options.SimOptions(
                dt=self.genesis_timestep,
                gravity=gravity,
                floor_height=floor_height,
                substeps=scene_options.get('substeps', 1)
            ),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=scene_options.get('constraint_solver', gs.constraint_solver.Newton),
                integrator=scene_options.get('integrator', gs.integrator.Euler)
            ),
            show_viewer=scene_options.get('show_viewer', True)
        )
        
        # If the simulator requested batched initialization, we will create entities once
        # and then apply per-env initial states from the sampled scenes.
        batched_scenes = getattr(self, '_batched_initial_scenes', None)

        # Call parent setup to create objects (creates entities)
        super().setup()
        
        # Build the Genesis scene after all objects are added
        if batch_size > 0:
            self.gs_scene.build(n_envs=batch_size, env_spacing=env_spacing)
        else:
            self.gs_scene.build()

        # Apply Scenic initial states to each of the Genesis envs
        if batch_size > 0 and batched_scenes:
            # For each Scenic object in the primary scene, there should be a corresponding
            # object in every other sampled scene at the same index.
            # loop through all objects in scene
            for obj_index, obj in enumerate(self.scene.objects):
                entity = getattr(obj, 'genesis_entity', None)
                if entity is None:
                    continue
                # Collect per-env initial positions and Euler angles from each scene
                poss = []
                frictions = []
                eulers = []  # (yaw, pitch, roll)
                for sc in batched_scenes:
                    sobj = sc.objects[obj_index]
                    pos = (float(sobj.position.x), float(sobj.position.y), float(sobj.position.z))
                    # Scenic uses yaw/pitch/roll, but our model stores quaternion on entity; set pos only.
                    poss.append(pos)
                    # Optional: per-env friction if specified on Scenic object
                    fr = getattr(sobj, 'friction', None)
                    try:
                        frictions.append(float(fr) if fr is not None else None)
                    except Exception:
                        frictions.append(None)
                    # Euler angles captured from Scenic object (assumed radians)
                    yaw = float(getattr(sobj, 'yaw', 0.0))
                    pitch = float(getattr(sobj, 'pitch', 0.0))
                    roll = float(getattr(sobj, 'roll', 0.0))
                    eulers.append((yaw, pitch, roll))
                # Apply positions per env
                for env_idx, pos in enumerate(poss):
                    # Set initial pose per env (base link)
                    entity.set_pos(pos, envs_idx=[env_idx], zero_velocity=True)

                # Apply per-env orientation via quaternion from yaw/pitch/roll (ZYX)
                for env_idx, (yaw, pitch, roll) in enumerate(eulers):
                    w, x, y, z = euler_zyx_to_quat(yaw, pitch, roll)
                    entity.set_quat((w, x, y, z), envs_idx=[env_idx], zero_velocity=True)

                # API set_friction_ratio requires a tensor of shape (envs, n_links) and applys all at once
                # so we create that tensor here
                if any(f is not None for f in frictions):
                    B = batch_size
                    # a box is a single link entity, this may need to change later for multi link entities
                    n_links = getattr(entity, 'n_links', 1)
                    # Default baseline friction if not provided for some envs
                    default_f = 0.5
                    fr_tensor = torch.full((B, n_links), default_f, dtype=gs.tc_float, device=gs.device)
                    for b in range(B):
                        # frictions[b] is the friction for the b-th environment
                        if b < len(frictions) and frictions[b] is not None:
                            # fr_tensor[b, :] selects the entire row b (all links in env b) and assigns friction
                            fr_tensor[b, :] = float(frictions[b])
                    # Apply to all envs at once
                    entity.set_friction_ratio(fr_tensor)
    # TODO: raise exception if called after scene has been built  
    def createObjectInSimulator(self, obj):
        """Create a Scenic object in Genesis."""
        if self.verbosity >= 3:
            print(f"    Creating object {obj} of type {obj.__class__.__name__}")
        
        # Check if this is a Genesis object by looking for the makeMorph method
        if not hasattr(obj, 'makeMorph'):
            if self.verbosity >= 3:
                print(f"    Skipping object {obj} - not a Genesis object type")
            return  # Skip objects that aren't Genesis objects
            
        # Create Genesis morph using the object's makeMorph method
        try:
            morph = obj.makeMorph()
        except Exception as e:
            if self.verbosity >= 1:
                print(f"    Error creating morph for {obj}: {e}")
            return  # Skip objects that can't create morphs
        
        if morph is None:
            if self.verbosity >= 3:
                print(f"    Object {obj} returned None morph")
            return  # Skip objects that don't have Genesis morphs
        
        # Create Genesis material
        # TODO: remove hardcoded density and friction, add to models.scenic
        density = getattr(obj, 'density', 200.0)
        friction = getattr(obj, 'friction', 1.0)
        material = gs.materials.Rigid(rho=density, friction=friction)
        
        # Create surface with color if specified
        surface = None
        if hasattr(obj, 'color') and obj.color is not None:
            surface = gs.surfaces.Rough(
                diffuse_texture=gs.textures.ColorTexture(
                    color=tuple(obj.color)
                ),
            )
        
        # Create and add Genesis entity to scene
        if surface is not None:
            entity = self.gs_scene.add_entity(
                morph=morph,
                material=material,
                surface=surface
            )
        else:
            entity = self.gs_scene.add_entity(
                morph=morph,
                material=material
            )
        
        if self.verbosity >= 3:
            print(f"    Created Genesis entity: {entity}")
        
        # Store reference to Genesis entity
        obj.genesis_entity = entity
        
        if self.verbosity >= 3:
            print(f"    Stored entity in object {obj}: {obj.genesis_entity}")
    
    # SCENIC GYM SUPPORT
    def _setup_robot_for_gym_actions(self):
        """Auto-detect robot entity and setup arm for actions via IK.
        
        This method finds the robot by looking for an entity with a 'hand' link,
        then sets up arm for applying gym actions via IK.
        Only runs once.
        """
        # Check if already set up
        if hasattr(self, '_arm_dof_indices') and self._arm_dof_indices is not None:
            return
        
        # Find and set robot_entity, which we later use to setup arm
        if self.robot_entity is None and hasattr(self, 'scene'):
            for obj in self.scene.objects:
                entity = getattr(obj, 'genesis_entity', None)
                if entity is None:
                    continue
                try:
                    hand_link = entity.get_link('hand')
                except Exception:
                    # no robot found
                    hand_link = None
                if hand_link is not None:
                    self.robot_entity = entity
                    break
        
        # Get the end-effector link from robot entity
        if self.robot_entity is not None:
            try:
                self._ee_link = self.robot_entity.get_link('hand')
            except Exception:
                print("  Warning: Could not find 'hand' link on robot entity")
                return
            
            # of joints in arm
            n_dofs = self.robot_entity.n_dofs
            # 7 Arm DOFs, 2 Gripper DOFs
            self._arm_dof_indices = torch.arange(n_dofs - 2, device=gs.device)
            # Gripper DOFs are the last 2
            self._gripper_dof_indices = torch.arange(n_dofs - 2, n_dofs, device=gs.device)
            # Gripper open position
            self._gripper_open_dof = 0.04
            
            # Set PD gains for proper robot control
            # These values are tuned for Franka arm from Genesis examples
            self.robot_entity.set_dofs_kp(
                torch.tensor([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100], device=gs.device)
            )
            self.robot_entity.set_dofs_kv(
                torch.tensor([450, 450, 350, 350, 200, 200, 200, 10, 10], device=gs.device)
            )
            self.robot_entity.set_dofs_force_range(
                torch.tensor([-87, -87, -87, -87, -12, -12, -12, -100, -100], device=gs.device),
                torch.tensor([87, 87, 87, 87, 12, 12, 12, 100, 100], device=gs.device),
            )
            

            print(f"  Robot setup for gym actions: {n_dofs} DOFs ({len(self._arm_dof_indices)} arm + {len(self._gripper_dof_indices)} gripper)")
    
    def _apply_gym_action(self, action):
        """Apply an action to the robot in gym env using IK.
                
        Args:
            action: 6D numpy array or tensor [dx, dy, dz, droll, dpitch, dyaw]
                    representing delta position (m) and delta orientation (radians)
        """
        from genesis.utils.geom import xyz_to_quat, transform_quat_by_quat
        import numpy as np
        
        # Convert action to tensor if needed, solves tensor TypeError
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action).float().to(gs.device)
        else:
            action = action.to(gs.device)
        
        # Extract delta position and orientation (expecting 1D action)
        delta_position = action[:3]
        delta_orientation = action[3:6]
        # delta_orientation not used yet, just an array of 0s, will use when we add grasp support
        
        # Get current end-effector pose (1D tensors for single environment)
        current_pos = self._ee_link.get_pos()
        current_quat = self._ee_link.get_quat()
        
        # Code below is based off of genesis/examples/manipulation/grasp_env.py
        # Compute target position (current + delta)
        target_position = current_pos + delta_position
        
        # Compute target orientation 
        # xyz_to_quat, transform_quat_by_quat) expect batched parallelized inputs (shape [B, 3] or [B, 4]) 
        # so we unsqueeze and squeeze to add a batch dimension to make it work for single environment
        # TODO: create util functions for this in utils.py to convert single env inputs
        quat_delta = xyz_to_quat(delta_orientation.unsqueeze(0), rpy=True, degrees=False).squeeze(0)
        # Compose: new_quat = quat_delta * current_quat
        target_quat = transform_quat_by_quat(quat_delta.unsqueeze(0), current_quat.unsqueeze(0)).squeeze(0)
        
        # Use Genesis IK to compute joint positions
        q_pos = self.robot_entity.inverse_kinematics(
            link=self._ee_link,
            pos=target_position,
            quat=target_quat,
            dofs_idx_local=self._arm_dof_indices,
        )
        
        # Set gripper to open position
        q_pos[self._gripper_dof_indices] = self._gripper_open_dof
        
        # Apply the computed joint positions
        self.robot_entity.control_dofs_position(position=q_pos)
    
    def step(self):
        """Step the Genesis simulation, applying gym actions if present."""
        # Apply gym actions if provided
        if hasattr(self, 'actions') and self.actions is not None:
            # Set up robot for actions if not already done
            if self.robot_entity is None or not hasattr(self, '_arm_dof_indices'):
                self._setup_robot_for_gym_actions()
            
            # Apply action if robot found
            if self.robot_entity is not None:
                self._apply_gym_action(self.actions)
        
        # Step physics
        self.gs_scene.step()
    
    # SCENIC GYM SUPPORT

    def getProperties(self, obj, properties):
        """Read object properties from Genesis.
        
        Args:
            obj: Scenic object to read properties from
            properties: Set of property names to read
            
        Returns:
            Dict mapping each requested property to its current value
        """
        # Debug: Print what's being requested
        if self.verbosity >= 3:
            print(f"    getProperties called for {obj} with properties: {properties}")
            
        # If object has no Genesis entity, return static properties
        if not hasattr(obj, 'genesis_entity') or obj.genesis_entity is None:
            if self.verbosity >= 3:
                print(f"    Object {obj} has no Genesis entity, returning static properties")
            return {prop: getattr(obj, prop, None) for prop in properties}
            
        entity = obj.genesis_entity
        values = {}
        
        if self.verbosity >= 3:
            print(f"    Reading properties from Genesis entity: {entity}")
        
        # Read current state from Genesis entity
        try:
            # Get current position (base link position)
            if any(prop in properties for prop in ['position', 'elevation']):
                pos_tensor = entity.get_pos()
                if pos_tensor is not None:
                    # Convert to numpy and extract first environment if multi-env
                    pos_array = pos_tensor.detach().cpu().numpy()
                    if pos_array.ndim > 1:
                        pos_array = pos_array[0]
                    position = Vector(float(pos_array[0]), float(pos_array[1]), float(pos_array[2]))
                else:
                    position = getattr(obj, 'position', Vector(0, 0, 0))
            
            # Get current velocity
            if any(prop in properties for prop in ['velocity', 'speed']):
                vel_tensor = entity.get_vel()
                if vel_tensor is not None:
                    vel_array = vel_tensor.detach().cpu().numpy()
                    if vel_array.ndim > 1:
                        vel_array = vel_array[0]
                    velocity = Vector(float(vel_array[0]), float(vel_array[1]), float(vel_array[2]))
                    speed = float(velocity.norm())
                else:
                    velocity = Vector(0, 0, 0)
                    speed = 0.0
            
            # Get current angular velocity
            if any(prop in properties for prop in ['angularVelocity', 'angularSpeed']):
                ang_tensor = entity.get_ang()
                if ang_tensor is not None:
                    ang_array = ang_tensor.detach().cpu().numpy()
                    if ang_array.ndim > 1:
                        ang_array = ang_array[0]
                    angularVelocity = Vector(float(ang_array[0]), float(ang_array[1]), float(ang_array[2]))
                    angularSpeed = float(angularVelocity.norm())
                else:
                    angularVelocity = Vector(0, 0, 0)
                    angularSpeed = 0.0
            
            # Get current orientation (quaternion -> Euler angles)
            if any(prop in properties for prop in ['yaw', 'pitch', 'roll']):
                quat_tensor = entity.get_quat()
                if quat_tensor is not None:
                    quat_array = quat_tensor.detach().cpu().numpy()
                    if quat_array.ndim > 1:
                        quat_array = quat_array[0]
                    
                    # Genesis quaternion format: [w, x, y, z]
                    w, x, y, z = float(quat_array[0]), float(quat_array[1]), float(quat_array[2]), float(quat_array[3])
                    
                    # Convert to Euler angles (in radians)
                    import math
                    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
                    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
                else:
                    yaw = getattr(obj, 'yaw', 0.0)
                    pitch = getattr(obj, 'pitch', 0.0)
                    roll = getattr(obj, 'roll', 0.0)
                    
        except Exception as e:
            # If Genesis state reading fails, fallback to static properties
            return {prop: getattr(obj, prop, None) for prop in properties}
        
        # Build return dictionary with only the requested properties
        for prop in properties:
            if prop == 'position':
                values[prop] = position
                if self.verbosity >= 3:
                    print(f"      position: {position}")
            elif prop == 'velocity':
                values[prop] = velocity
            elif prop == 'speed':
                values[prop] = speed
            elif prop == 'angularVelocity':
                values[prop] = angularVelocity
            elif prop == 'angularSpeed':
                values[prop] = angularSpeed
            elif prop == 'yaw':
                values[prop] = yaw
            elif prop == 'pitch':
                values[prop] = pitch
            elif prop == 'roll':
                values[prop] = roll
            elif prop == 'elevation':
                values[prop] = position.z
            else:
                # For any other property, fall back to static object attribute
                values[prop] = getattr(obj, prop, None)
        
        if self.verbosity >= 3:
            print(f"    Returning values: {values}")
        return values
        
    def destroy(self):
        """Clean up Genesis simulation."""
        if hasattr(self, 'gs_scene'):
            # Genesis cleanup if needed
            pass

    # ---- ScenicGym hooks ----
    # TODO: use monitor in .scenic script to return observations to simulation object, remove all the giant try: except pass loops
    def get_obs(self):
        """Return observation vectors (based off of Genesis grasp env).

        """
        import numpy as _np
        # Defaults
        zero3 = _np.zeros(3, dtype=float)
        unit_quat = _np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        ee_pos = zero3
        ee_quat = unit_quat
        obj_pos = zero3
        obj_quat = unit_quat

        try:
            # Understand what this code is doing, finds robot end link and reads poses, not sure about the np reshape methods
            if (self.robot_entity is None or self.end_effector_link is None) and hasattr(self, 'scene'):
                for obj in self.scene.objects:
                    entity = getattr(obj, 'genesis_entity', None)
                    if entity is None:
                        continue
                    try:
                        hand_link = entity.get_link('hand')
                    except Exception:
                        hand_link = None
                    if hand_link is not None:
                        self.robot_entity = entity
                        self.end_effector_link = hand_link
                        break
            if self.object_entity is None and hasattr(self, 'scene'):
                for obj in reversed(self.scene.objects):
                    entity = getattr(obj, 'genesis_entity', None)
                    if entity is None or entity is self.robot_entity:
                        continue
                    cls_name = getattr(obj.__class__, '__name__', '')
                    if cls_name == 'GenesisPlane':
                        continue
                    if hasattr(entity, 'get_pos') and hasattr(entity, 'get_quat'):
                        self.object_entity = entity
                        break
            if self.end_effector_link is not None:
                ee_pos = self.end_effector_link.get_pos()
                ee_quat = self.end_effector_link.get_quat()
                if hasattr(ee_pos, 'cpu'):
                    ee_pos = ee_pos.cpu().numpy()
                if hasattr(ee_quat, 'cpu'):
                    ee_quat = ee_quat.cpu().numpy()
                ee_pos = _np.asarray(ee_pos, dtype=float).reshape(-1)[:3]
                ee_quat = _np.asarray(ee_quat, dtype=float).reshape(-1)[:4]
            if self.object_entity is not None:
                obj_pos = self.object_entity.get_pos()
                obj_quat = self.object_entity.get_quat()
                if hasattr(obj_pos, 'cpu'):
                    obj_pos = obj_pos.cpu().numpy()
                if hasattr(obj_quat, 'cpu'):
                    obj_quat = obj_quat.cpu().numpy()
                obj_pos = _np.asarray(obj_pos, dtype=float).reshape(-1)[:3]
                obj_quat = _np.asarray(obj_quat, dtype=float).reshape(-1)[:4]
        except Exception:
            pass

        diff = ee_pos - obj_pos
        obs = _np.concatenate([diff, ee_quat, obj_pos, obj_quat], axis=0)
        # Cache distance for reward/info
        try:
            self._last_distance = float(_np.linalg.norm(diff))
        except Exception:
            self._last_distance = None
        return obs

    def get_reward(self):
        """Basic reward: negative distance ee to object."""
        try:
            if self._last_distance is None:
                # Ensure obs computed
                _ = self.get_obs()
            if self._last_distance is not None:
                return -self._last_distance
        except Exception:
            pass
        return 0.0

    def get_info(self):
        """Provide diagnostics for learning/analysis."""
        return {"distance": self._last_distance}

    def get_truncation(self):
        return False

    def sampler_feedback(self):
        return None
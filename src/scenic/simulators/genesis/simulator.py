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
        self.gs_scene = gs.Scene(
            viewer_options=gs.options.ViewerOptions(
            res=(600, 450),
            camera_pos=(5, 0.0, 5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=rendered_envs_idx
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
        
        # Create and add Genesis entity to scene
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
        
    def step(self):
        """Advance Genesis simulation by one timestep."""
        self.gs_scene.step()
        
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
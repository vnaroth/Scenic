# genesis_simulator.py

import genesis as gs
from scenic.core.simulators import Simulator, Simulation
from scenic.core.vectors import Vector
import numpy as np
import threading
import scenic.core.dynamics as dynamics 

class GenesisSimulator(Simulator):
    """Scenic simulator interface for Genesis."""
    
    def __init__(self, **genesis_options):
        super().__init__()
        self.genesis_options = genesis_options
        
    def createSimulation(self, scene, **kwargs):
        return GenesisSimulation(scene, self.genesis_options, **kwargs)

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
        
        # Initialize agents list before calling parent constructor
        self.agents = []
        
        # Call parent constructor
        super().__init__(scene, timestep=timestep, **kwargs)

    def _run(self, dynamicScenario, maxSteps):
        """Run the simulation with Genesis viewer support.
        
        Runs the simulation loop in a background thread while displaying
        the Genesis viewer on the main thread.
        """
        # Disable stuck behavior timeout warnings when running in threaded mode
        # since signal handling doesn't work in worker threads
        original_timeout = dynamics.stuckBehaviorWarningTimeout
        dynamics.stuckBehaviorWarningTimeout = 0
        
        try:
            output = None
            exception = None
            
            def sim_worker():
                nonlocal output, exception
                try:
                    output = super(GenesisSimulation, self)._run(dynamicScenario, maxSteps)
                except Exception as e:
                    exception = e
            
            # Start simulation in background thread
            worker = threading.Thread(target=sim_worker)
            worker.start()
            
            # Check if geneisis scene exists if viewer is needed before starting viewer
            if hasattr(self, 'gs_scene') and hasattr(self.gs_scene, 'viewer'):
                self.gs_scene.viewer.start()
            
            # Wait for simulation thread to complete
            worker.join()
            
            # Re-raise any exception that occurred in the simulation thread
            if exception:
                raise exception
                
            return output
        finally:
            # Restore original timeout setting
            # Only useful if running back-to-back simulations since it's global var
            dynamics.stuckBehaviorWarningTimeout = original_timeout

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
        
        # Create Genesis scene with proper physics settings
        self.gs_scene = gs.Scene(
            viewer_options=gs.options.ViewerOptions(
            camera_pos=(5, 0.0, 5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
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
        
        # Ground plane is now created as a Scenic object in the scene file
        # No need to hardcode it here
        
        # Call parent setup to create objects
        super().setup()
        
        # Build the Genesis scene after all objects are added
        self.gs_scene.build()
    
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
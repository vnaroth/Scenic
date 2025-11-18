"""Scenic world model for the Genesis physics simulator.

This model provides classes for creating objects in the Genesis simulator,
supporting rigid body dynamics, soft body simulation, and more.
"""

# Import base Scenic classes
from scenic.core.object_types import Object
from scenic.core.vectors import Vector
from scenic.simulators.genesis.simulator import GenesisSimulator
import genesis as gs

class GenesisObject(Object):
    """Base class for Genesis objects in Scenic."""
    
    # Genesis-specific properties  
    genesis_entity: None       # Will hold actual Genesis entity after creation
    density: 200.0             # Default density
    friction: 1.0              # Default friction
    fixed: False               # Whether the object is fixed/static
    
    # Note: Dynamic properties like position, velocity, speed, yaw, pitch, roll,
    # angularVelocity, angularSpeed, elevation are already defined in the base
    # Object class and will be automatically updated by the simulator
    
    def makeMorph(self):
        """Create and return the Genesis morph for this object.
        
        This method should be implemented by each subclass to define
        how to create the appropriate Genesis morph for that object type.
        
        Returns:
            Genesis morph object
        """
        raise NotImplementedError(f"makeMorph not implemented for {self.__class__.__name__}")

class GenesisBox(GenesisObject):
    """A box object in Genesis."""
    width: 0.5      # Default width in meters
    length: 0.5     # Default length in meters  
    height: 1.0     # Default height in meters
    color: (0.8, 0.8, 0.8)  # RGB color tuple (default gray)
    collision: True  # Whether box has collision
    
    def makeMorph(self):
        """Create a Genesis Box morph."""
        position = (self.position.x, self.position.y, self.position.z)
        return gs.morphs.Box(
            size=(self.width, self.length, self.height),
            pos=position,
            fixed=bool(getattr(self, 'fixed', False)),
            collision=bool(getattr(self, 'collision', True))
        )

class GenesisPlane(GenesisObject):
    """A plane object in Genesis (e.g., ground plane)."""
    normal: (0, 0, 1)           # Default normal vector (pointing up)
    allowCollisions: True       # Allow other objects to intersect with plane
    
    def makeMorph(self):
        """Create a Genesis Plane morph."""
        position = (self.position.x, self.position.y, self.position.z)
        return gs.morphs.Plane(
            pos=position,
            normal=self.normal
        )

class GenesisDrone(GenesisObject):
    """A drone object in Genesis with propeller animation."""
    model: "RACE"               # Drone model: 'CF2X', 'CF2P', or 'RACE'
    drone_file: ""              # Optional custom URDF file (uses built-in model if empty)
    COM_link_name: "center_of_mass_link"  # Center of mass link name
    propellers_link_names: ["prop0_link", "prop1_link", "prop2_link", "prop3_link"]  # Propeller links
    propellers_spin: [-1, 1, -1, 1]      # Spin direction: 1=CCW, -1=CW
    
    def makeMorph(self):
        """Create a Genesis Drone morph."""
        position = (self.position.x, self.position.y, self.position.z)
        
        # Create drone morph using Genesis Drone morph
        if self.drone_file and self.drone_file.strip():
            # Use custom URDF file if provided
            return gs.morphs.Drone(
                file=self.drone_file,
                pos=position,
                model=self.model,
                COM_link_name=self.COM_link_name,
                propellers_link_names=self.propellers_link_names,
                propellers_spin=self.propellers_spin,
                fixed=False  # Drones should be able to fly
            )
        else:
            # Map model names to Genesis built-in URDF files
            model_files = {
                "CF2X": "urdf/drones/cf2x.urdf",
                "CF2P": "urdf/drones/cf2p.urdf", 
                "RACE": "urdf/drones/racer.urdf"
            }
            drone_file = model_files.get(self.model, "urdf/drones/cf2x.urdf")
            
            # Use built-in drone model with proper file path
            return gs.morphs.Drone(
                file=drone_file,
                pos=position,
                model=self.model,
                COM_link_name=self.COM_link_name,
                propellers_link_names=self.propellers_link_names,
                propellers_spin=self.propellers_spin,
                fixed=False  # Drones should be able to fly
            )

class GenesisRobot(GenesisObject):
    """A robot loaded from MJCF/URDF in Genesis."""
    
    # Provide a conservative Scenic bounding box for validation/collision checks.
    # doesn't affect the simulator's pov of geometry (which comes from MJCF);
    # they only inform Scenic's pre-simulation intersection tests.
    width: 0.30
    length: 0.30
    height: 1.10
    
    robot_file: "/Users/pescado/traffic_sim/Genesis/genesis/assets/xml/franka_emika_panda/panda.xml"  # Path to MJCF/URDF file
    def makeMorph(self):
        """Create a Genesis Robot morph from MJCF/URDF file."""
        position = (self.position.x, self.position.y, self.position.z)
        
        # MJCF files define their own physics properties - no need for 'fixed' parameter
        return gs.morphs.MJCF(
            file=self.robot_file,
            pos=position
        )

class GenesisPanda(GenesisRobot):
    """Franka Emika Panda robot with RL training support."""
    
    # Override robot file to use Panda
    robot_file: "xml/franka_emika_panda/panda.xml"
    
    # RL-specific properties
    target_object: None           # Object reference to reach toward
    target_offset: Vector(0, 0, 0.15)  # Hover offset relative to target (default 15cm above)
    
    # Robot configuration (used by training env)
    ee_link_name: "hand"
    gripper_link_names: ["left_finger", "right_finger"]
    default_arm_dof: [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    default_gripper_dof: [0.04, 0.04]
    ik_method: "dls_ik"

# Set up global parameters with defaults
if 'backend' not in globalParameters:
    backend = gs.gpu
else:
    backend = globalParameters.backend
 
if 'show_viewer' not in globalParameters:
    show_viewer = True
else:
    show_viewer = globalParameters.show_viewer

if 'precision' not in globalParameters:
    precision = "32"
else:
    precision = globalParameters.precision

# Optional physics substeps to improve stability (solves arm buzzing)
if 'substeps' not in globalParameters:
    substeps = 5
else:
    substeps = globalParameters.substeps

# Batched parallelism parameters (optional)
if 'batch_size' not in globalParameters:
    batch_size = 0
else:
    batch_size = globalParameters.batch_size

if 'env_spacing' not in globalParameters:
    env_spacing = (1.0, 1.0)
else:
    env_spacing = globalParameters.env_spacing

if 'rendered_envs_idx' not in globalParameters:
    rendered_envs_idx = None
else:
    rendered_envs_idx = globalParameters.rendered_envs_idx

# Create the simulator instance that Scenic will use
simulator GenesisSimulator(
    backend=backend,
    precision=precision,
    show_viewer=show_viewer,
    substeps=substeps,
    batch_size=batch_size,
    env_spacing=env_spacing,
    rendered_envs_idx=rendered_envs_idx
)

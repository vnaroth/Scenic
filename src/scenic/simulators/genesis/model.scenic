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
    
    # Note: Dynamic properties like position, velocity, speed, yaw, pitch, roll,
    # angularVelocity, angularSpeed, elevation are already defined in the base
    # Object class and will be automatically updated by the simulator

class GenesisBox(GenesisObject):
    """A box object in Genesis."""
    width: 0.5      # Default width in meters
    length: 0.5     # Default length in meters  
    height: 0.7     # Default height in meters

class GenesisRobot(GenesisObject):
    """A robot loaded from MJCF/URDF in Genesis."""
    
    robot_file: "/Users/pescado/traffic_sim/Genesis/genesis/assets/xml/franka_emika_panda/panda.xml"  # Path to MJCF/URDF file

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

# Create the simulator instance that Scenic will use
simulator GenesisSimulator(
    backend=backend,
    precision=precision,
    show_viewer=show_viewer
)

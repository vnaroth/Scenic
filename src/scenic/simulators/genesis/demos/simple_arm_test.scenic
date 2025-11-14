"""Simple test for Genesis arm control."""

# Import the Genesis world model
model scenic.simulators.genesis.model

# Import our behaviors - we'll define them inline to avoid import issues
from actions import *

# Set simulation parameters
param backend = gs.gpu
param show_viewer = True

# Simple behavior to move the arm using basic DOF control
behavior SimpleMove():
    """Simple arm movement test using basic joint control."""
    
    # Wait for startup
    for _ in range(50):
        wait
    
    # Move to a simple joint configuration
    # These values are for a 7-DOF arm like Franka
    joint_positions = [0.5, 0.3, 0.0, -1.0, 0.0, 1.0, 0.0]
    motor_dofs = range(7)
    
    take SetDOFPositionAction(joint_positions, motor_dofs)
    
    # Wait for movement to complete
    for _ in range(100):
        wait
    
    # Return to home position
    home_positions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    take SetDOFPositionAction(home_positions, motor_dofs)
    
    # Wait and finish
    for _ in range(100):
        wait

# Create the scene
ground = new GenesisPlane at (0, 0, 0)

# Create a Franka robot
robot = new GenesisRobot at (0, 0, 0),
    with robot_file "xml/franka_emika_panda/panda.xml",
    with behavior SimpleMove

robot1 = new GenesisRobot at (2, 2, 0),
    with robot_file "xml/franka_emika_panda/panda.xml",
    with behavior SimpleMove

# example_genesis.scenic

# Import the Genesis world model
model scenic.simulators.genesis.model

# Create a ground plane
ground = new GenesisPlane at (0, 0, 0)

# Create a simple scene with Genesis objects
ego = new GenesisBox at (0, 0, 0)

robot1 = new GenesisRobot at (0, 0, 2)

obstacle1 = new GenesisBox at (1, 1, 3)

record obstacle1.z as "box_z"

# Create a drone (doesn't fly yet, just falls)
drone1 = new GenesisDrone at (0, 1, 4)
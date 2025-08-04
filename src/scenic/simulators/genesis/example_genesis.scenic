# example_genesis.scenic

# Import the Genesis world model
model scenic.simulators.genesis.model

# Create a simple scene with Genesis objects
ego = new GenesisBox at (0, 0, 1)

obstacle1 = new GenesisBox at (1, 1, 5)

robot1 = new GenesisRobot at (2, 2, 2)
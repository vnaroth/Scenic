# Minimal grasp gym scenario for Genesis

model scenic.simulators.genesis.model

# Global simulator parameters (optional)
param show_viewer = True

from behaviors import *

# Ground plane at z=0
ground = new GenesisPlane at (0, 0, 0)

# Robot base at origin
ego = new GenesisRobot at (0, 0, 0), with behavior SetupRobot()

# Small cube in front of robot on the table/ground
# Use a modest friction so it doesn't slide too easily
cube = new GenesisBox at (0.40, 0.0, 0.025)
cube.width = 0.05
cube.length = 0.05
cube.height = 0.05
cube.friction = 0.8

# ignore, pseudocode for later development
monitor ComputeObsAndReward():
    hand = ego.genesis_entity.get_link('hand')
    dist = hand.position - ...
    simulation().last_observation = ...  # return this from GenesisSimulation.get_obs
    simulation().last_reward = ...  # return this from GenesisSimulation.get_reward






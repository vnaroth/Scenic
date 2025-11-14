"""Batched Genesis demo using Scenic for static initialization.

Run (example):
  scenic batched_demo.scenic --simulate --param batch_size 4 --param env_spacing "(6.0,6.0)"
"""
model scenic.simulators.genesis.model
from scenic.simulators.genesis.model import GenesisPlane, GenesisBox

cube_workspace = CircularRegion((0, 0, 5), radius=2.5)
# Ground plane
plane = new GenesisPlane at (0, 0, 0)

# A simple box whose initial pose is randomized
box = new GenesisBox on cube_workspace,
    with width 0.4, with length 0.4, with height 0.4




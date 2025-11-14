"""Demonstrate per-env randomized yaw, pitch, and roll on identical placements.

Run (example):
  scenic orientation_demo.scenic --simulate --param batch_size 4 --param env_spacing "(5.0,5.0)"
"""

model scenic.simulators.genesis.model
from scenic.simulators.genesis.model import GenesisPlane, GenesisBox

param batch_size = 4
param env_spacing = (5.0, 5.0)

# Ground plane
ground = new GenesisPlane at (0, 0, 0)

# A marker box placed at the same position; only orientation is randomized per env
# deg converts prior number to radians
marker = new GenesisBox at (0.0, 0.0, 2.0), with width 0.4, with length 0.2, with height 0.1,
    with yaw Range(-180 deg, 180 deg), with pitch Range(-180 deg, 180 deg), with roll Range(-180 deg, 180 deg)



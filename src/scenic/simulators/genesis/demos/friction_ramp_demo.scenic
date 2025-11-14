"""Demonstrate per-env friction differences on an identical ramp.

Run:
  scenic friction_ramp_demo.scenic --simulate --param batch_size 4 --param env_spacing "(5.0,5.0)"
"""

model scenic.simulators.genesis.model
from scenic.simulators.genesis.model import GenesisPlane, GenesisBox

# Batch defaults (can be overridden via --param)
param batch_size = 4
param env_spacing = (5.0, 5.0)

# Ground plane (flat)
ground = new GenesisPlane at (0, 0, 0) 

# Build a physical ramp from boxes: one long board propped by a block

# Prop block: fixed so it holds the board up
prop = new GenesisBox at ( -0.8, 0.0, 0.01 ), with width 0.5, with length 0.5, with height 1.1, with friction 0.8, with fixed True

# Board: long thin box resting on prop
board = new GenesisBox at ( 0.0, 0.0, 1.05 ), with width 2.5, with length 0.5, with height 0.1, with friction 0.02

# Slider box placed identically in all envs; only friction differs per env.
# Adapter will apply per-env friction via entity.set_friction_ratio(..., envs_idx=[j]).
slider = new GenesisBox at (-0.9, 0.0, 1.4), with width 0.3, with length 0.3, with height 0.3, with friction VerifaiRange(0.02, 1.5)



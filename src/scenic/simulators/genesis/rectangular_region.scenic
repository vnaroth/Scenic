"""RL Grasp Training Scenario for Genesis - Rectangular Region.

This scenario defines a randomized grasping task with:
- Franka robot at origin (fixed position)
- Box spawning within a rectangular region with randomized orientation
- Ground plane

Run with batching for parallel RL training:
  scenic rectangular_region.scenic --simulate --param batch_size 4
"""
import math
model scenic.simulators.genesis.model

box_workspace = RectangularRegion(
    (0.5, 0.0, 0.0),      # center position - shifted forward in front of robot
    0,                     # heading (0 = aligned with axes)
    1.0,                   # width (y-axis) - narrower side-to-side
    0.8                    # length (x-axis) - depth extending forward
)

box = new GenesisBox on box_workspace,
    with width 0.08,           
    with length 0.03,
    with height 0.06,
    with yaw Normal(-180 deg, 180 deg),    
    #with pitch Range(-45 deg, 45 deg),    
    #with roll Range(-45 deg, 45 deg),     
    with friction 0.5,                # Material property
    with collision False,             # No collision (box is just a visual target)
    with fixed True                   # Fixed in place (doesn't move during episode)


require box.position.x > 0.25  # At least 0.25m forward
require math.sqrt(box.position.x * box.position.x + box.position.y * box.position.y) < 0.8  # Not too far away


"""RL Grasp Training Scenario 

This scenario defines a randomized grasping task with:
- Franka robot at origin (fixed position)
- Box spawning within a 3D box region (allowing varying heights)
- Randomized position and orientation in 3D space

Run with batching for parallel RL training:
  scenic box_3d_region.scenic --simulate --param batch_size 4
"""
import math
model scenic.simulators.genesis.model


# Define a 3D box workspace that allows cubes to spawn at varying heights
# BoxRegion(dimensions=(width, length, height), position=(x, y, z))
box_workspace = BoxRegion(
    dimensions=(1.3, 1.3, 1.7),    # 1m x 1m x 0.4m box
    position=(0.0, 0.0, 0.2)       # centered at origin, lifted 0.2m up
)

box = new GenesisBox in box_workspace,
    with width 0.08,           
    with length 0.03,
    with height 0.06,
    with yaw Normal(-180 deg, 180 deg),    
    with pitch Range(-30 deg, 30 deg),     # Allow some pitch variation
    #with roll Range(-45 deg, 45 deg),     
    #with color (Range(0.3, 1.0), Range(0.3, 1.0), Range(0.3, 1.0)),  # Only changes from training to training, not per episode
    with friction 0.5,            
    with collision False,          
    with fixed True                  

# Ensure box is at reasonable distance from origin (not too close to robot base)
require math.sqrt(box.position.x * box.position.x + box.position.y * box.position.y) > 0.3

#distance from box to coord origin > 0.3

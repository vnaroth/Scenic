import numpy as np
import genesis as gs
import threading
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-v", "--vis", action="store_true", default=False)
args = parser.parse_args()

########################## init ##########################
gs.init(backend=gs.gpu)

########################## create a scene ##########################
viewer_options = gs.options.ViewerOptions(
    camera_pos=(0, -3.5, 2.5),
    camera_lookat=(0.0, 0.0, 0.5),
    camera_fov=40,
    max_FPS=60,
)

scene = gs.Scene(
    viewer_options=viewer_options,
    sim_options=gs.options.SimOptions(
        dt=0.01,
    ),
    show_viewer=args.vis,
)

########################## entities ##########################
# Create a ground plane at (0, 0, 0) - equivalent to GenesisPlane
ground = scene.add_entity(
    gs.morphs.Plane(),
)

# Create a simple scene with Genesis objects
# ego = new GenesisBox at (0, 0, 0) - equivalent to GenesisBox
ego = scene.add_entity(
    gs.morphs.Box(
        size=(0.5, 0.5, 1.0),  # Default dimensions from Scenic model
        pos=(0, 0, 0),
    )
)

# robot1 = new GenesisRobot at (0, 0, 2) - equivalent to GenesisRobot
robot1 = scene.add_entity(
    gs.morphs.MJCF(
        file="xml/franka_emika_panda/panda.xml",
        pos=(0, 0, 2)
    )
)

# obstacle1 = new GenesisBox at (1, 1, 3) - equivalent to GenesisBox
obstacle1 = scene.add_entity(
    gs.morphs.Box(
        size=(0.5, 0.5, 1.0),  # Default dimensions from Scenic model
        pos=(1, 1, 3),
    )
)

# Create a drone at (0, 1, 4) - equivalent to GenesisDrone
drone1 = scene.add_entity(
    gs.morphs.Drone(
        file="urdf/drones/racer.urdf",  # RACE model as specified in Scenic
        pos=(0, 1, 4),
    )
)

########################## build ##########################
scene.build()

########################## run ##########################
scene.reset()

# Record obstacle1.z as "box_z" (equivalent to Scenic's record statement)
# box_z = obstacle1.get_pos()[2]
# print(f"box_z: {box_z}")

# Run simulation in a separate thread (required for non-Linux)
def run_simulation():
    for i in range(1000):  # Run for 10 seconds at 0.01s timestep
        scene.step()

# Start simulation in a separate thread (required for non-Linux)
sim_thread = threading.Thread(target=run_simulation)
sim_thread.start()

# Start the viewer (this will block until the viewer is closed)
scene.viewer.start()

# Wait for simulation thread to finish
sim_thread.join()

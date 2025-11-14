import os
import sys
import numpy as np
# Ensure the Scenic source tree is on sys.path when running this example directly
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
# From .../Scenic/src/scenic/gym/examples up to .../Scenic/src is 3 levels
SRC_DIR = os.path.abspath(os.path.join(FILE_DIR, "..", "..", ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import scenic
from scenic.core.scenarios import Scenario
from scenic.simulators.genesis.simulator import GenesisSimulator
from scenic.gym.envs.scenic_gym import ScenicGymEnv


def main():
    # Load the simple grasp scenario using an absolute file path
    scenario_file = os.path.join(SRC_DIR, "scenic", "simulators", "genesis", "grasp_gym.scenic")
    scenario = scenic.scenarioFromFile(scenario_file)

    # Create the simulator with moderate stability
    simulator = GenesisSimulator(show_viewer=True, substeps=5)

    # Create the Scenic gym env
    env = ScenicGymEnv(
        scenario=scenario,
        simulator=simulator,
        max_steps=200,
    )

    obs, info = env.reset()
    print("Reset: obs shape:", np.shape(obs), "info:", info)

    # needs to be a while (episode not over) loop
    for t in range(200):
        # Small delta-x towards the object
        action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        obs, reward, terminated, truncated, info = env.step(action)
        if (t % 10) == 0:
            print(f"t={t} reward={reward:.4f} distance={info.get('distance')}")
        if terminated or truncated:
            break

    env.close()


if __name__ == "__main__":
    main()


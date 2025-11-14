import os
import sys
import numpy as np

# # Add the src directory to path so we can import scenic modules
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import scenic
from scenic.simulators.genesis.simulator import GenesisSimulator
from scenic.gym.envs.scenic_gym import ScenicGymEnv


def compute_action_from_obs(obs, gain=0.15, max_action=0.03):
    """Compute action dynamically from observation using proportional control.
    
    The observation contains:
    - obs[0:3]: difference vector (EE position - object position)
    - obs[3:7]: EE quaternion
    - obs[7:10]: object position
    - obs[10:14]: object quaternion
    
    Args:
        obs: observation array from environment
        gain: proportional gain (how aggressively to move toward target)
        max_action: maximum action magnitude per dimension (m)
    
    Returns:
        6D action array [dx, dy, dz, droll, dpitch, dyaw]
    """
    # Extract the position difference between EE and object (X,Y,Z)
    diff = obs[:3]
    
    # USE genesis code to run some policy to generate actions 
    # may have to adjust the batch dimensions
    
    
    # Proportional control: action = -gain * error
    # The difference is already (EE - object), so negate it to get desired direction
    # Gain is a scalar multiplier to control the speed of the action
    delta_position = -gain * diff
    
    # limits magnitude of movement to safe range (might be unnecessary)
    delta_position = np.clip(delta_position, -max_action, max_action)
    
    # handles hand orientation, for now just focusing on arm reaching towards cube
    delta_orientation = np.zeros(3)

    # TODO: Compute the desired gripper orientation relative to object
    #Calculate the orientation offsets between hand and object
    
    action = np.concatenate([delta_position, delta_orientation])
    # array with 6 elements: [dx, dy, dz, droll, dpitch, dyaw]

    return action


def main():
    """Demo with dynamic action computation - NO hardcoded strategies!
    
    This demo shows proper gym usage:
    1. Environment provides observations
    2. Controller computes actions from observations
    3. No assumptions about object locations
    4. Works for any cube position sampled by Scenic
    """
    # grasp_gym.scenic is in the same directory as this file
    scenario_file = os.path.join(os.path.dirname(__file__), "grasp_gym.scenic")
    scenario = scenic.scenarioFromFile(scenario_file)

    # Use more substeps for better control stability
    simulator = GenesisSimulator(show_viewer=True, substeps=5)

    env = ScenicGymEnv(
        scenario=scenario,
        simulator=simulator,
        max_steps=300,
    )
    
    obs, info = env.reset()
    
    # obs contains:
    # obs = [ee_pos - obj_pos,   diff (3D) - indices 0:3
    #    ee_quat,                EE orientation (4D) - indices 3:7  
    #    obj_pos,                object position (3D) - indices 7:10
    #    obj_quat]               object orientation (4D) - indices 10:14

    # Parse observation to show initial state
    diff = obs[:3]
    obj_pos = obs[7:10]
    ee_pos = obj_pos + diff
    
    print("\n" + "="*60)
    print(f"Object at:  ({obj_pos[0]:.3f}, {obj_pos[1]:.3f}, {obj_pos[2]:.3f})")
    print(f"EE at:      ({ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f})")
    print(f"Distance:   {info.get('distance'):.3f}m")
    print("="*60 + "\n")

    # TODO: change to when hand has reached object + some timeout
    for t in range(300):
        # Compute action dynamically from current observation
        action = compute_action_from_obs(obs, gain=0.13, max_action=0.06)
        
        obs, reward, terminated, truncated, info = env.step(action)

        # env.step(action) should:
        # Sends the action to Scenic Gym loop , which sets simulation.actions = action
        # After simulation.advance() call, simulation.step() is called
        # where actions is parsed and then passed as param to IK -> control_dofs_position(qpos)

        #print(f"obs: {obs}")
        if (t % 20) == 0:
            diff = obs[:3]
            obj_pos = obs[7:10]
            ee_pos = obj_pos + diff
            distance = info.get('distance')
            print(f"t={t:3d} | dist={distance:.4f}m | reward={reward:7.4f} | action=[{action[0]:+.3f}, {action[1]:+.3f}, {action[2]:+.3f}]")
        
        # # Stop if we're very close to the target
        # if info.get('distance', 1.0) < 0.05:
        #     print(f"\n✓ Reached target at step {t}!")
        #     break
            
        if terminated or truncated:
            print(f"\nEpisode ended at step {t}")
            break

        
    diff = obs[:3]
    # if diff[0] > 0: EE is to the RIGHT of object 
    # if diff[2] > 0: EE is ABOVE object 

    obj_pos = obs[7:10]
    # object position (x, y, z)
    ee_pos = obj_pos + diff
    
    print(f"\n" + "="*60)
    print(f"FINAL STATE")
    print("="*60)
    print(f"Object at:  ({obj_pos[0]:.3f}, {obj_pos[1]:.3f}, {obj_pos[2]:.3f})")
    print(f"EE at:      ({ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f})")
    print(f"Final dist: {info.get('distance'):.4f}m")
    print("="*60)
    
    env.close()

if __name__ == "__main__":
    main()



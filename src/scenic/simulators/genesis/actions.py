"""Actions for controlling Genesis robotic arms."""

import numpy as np
from scenic.core.dynamics.actions import Action


class ControlDOFSAction(Action):
    """Action to control the degrees of freedom (joints) of a Genesis robotic arm.
    
    This action allows setting position, velocity, or force targets for the robot's joints.
    """
    
    def __init__(self, target_values, control_type="position", dof_indices=None):
        """
        Args:
            target_values: Array-like of target values for the joints
            control_type: Type of control - "position", "velocity", or "force"
            dof_indices: Optional array of DOF indices to control. If None, controls all DOFs.
        """
        self.target_values = np.array(target_values)
        self.control_type = control_type.lower()
        self.dof_indices = dof_indices
        
        if self.control_type not in ["position", "velocity", "force"]:
            raise ValueError(f"Invalid control_type: {control_type}. Must be 'position', 'velocity', or 'force'")
    
    def canBeTakenBy(self, agent):
        """Check if this action can be taken by the given agent."""
        # Check if the agent has a Genesis entity that supports DOF control
        return (hasattr(agent, 'genesis_entity') and 
                agent.genesis_entity is not None and
                hasattr(agent.genesis_entity, 'control_dofs_position'))
    
    def applyTo(self, agent, simulation):
        """Apply this action to the given agent in the Genesis simulation."""
        if not hasattr(agent, 'genesis_entity') or agent.genesis_entity is None:
            raise ValueError(f"Agent {agent} does not have a Genesis entity")
        
        entity = agent.genesis_entity
        
        # Get DOF indices if not provided
        if self.dof_indices is None:
            # Default to first N DOFs where N is the length of target_values
            self.dof_indices = np.arange(len(self.target_values))
        
        # Ensure dof_indices is a numpy array
        dof_indices = np.array(self.dof_indices)
        
        # Apply the appropriate control command based on control type
        if self.control_type == "position":
            entity.control_dofs_position(self.target_values, dof_indices)
        elif self.control_type == "velocity":
            entity.control_dofs_velocity(self.target_values, dof_indices)
        elif self.control_type == "force":
            entity.control_dofs_force(self.target_values, dof_indices)


class SetDOFPositionAction(ControlDOFSAction):
    """Convenience action for setting joint positions."""
    
    def __init__(self, target_positions, dof_indices=None):
        super().__init__(target_positions, "position", dof_indices)


class SetDOFVelocityAction(ControlDOFSAction):
    """Convenience action for setting joint velocities."""
    
    def __init__(self, target_velocities, dof_indices=None):
        super().__init__(target_velocities, "velocity", dof_indices)


class SetDOFForceAction(ControlDOFSAction):
    """Convenience action for setting joint forces."""
    
    def __init__(self, target_forces, dof_indices=None):
        super().__init__(target_forces, "force", dof_indices)

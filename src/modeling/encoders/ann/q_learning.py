import torch
import torch.nn as nn
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.rl_module.rl_module import RLModuleSpec


class FactorizedIQLModule(TorchRLModule):
    """
    A factorized Q-learning module that outputs separate Q-values for action type and coordinates.
    Compatible with RLlib's IQL learner interface.
    """

    def __init__(self, observation_space=None, action_space=None, model_config=None, **kwargs):
        # Use the new RLlib initialization pattern
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            model_config=model_config or {},
            **kwargs
        )
        
    def setup(self):
        """Setup the module components after initialization."""
        # Get config values from model_config
        model_config = getattr(self, 'model_config', {})
        self.hidden_dim = model_config.get("hidden_dim", 256)
        self.expand_joint = model_config.get("expand_joint", True)
        
        # Extract dimensions from spaces
        self.obs_dim = self.observation_space.shape[0]
        self.action_type_dim = self.action_space.spaces[0].n  # 3 action types
        self.coord_x_dim = self.action_space.spaces[1].n      # 30 x coords
        self.coord_y_dim = self.action_space.spaces[2].n      # 30 y coords
        
        # Total action dimension for concatenated state-action input
        self.total_action_dim = 3  # We'll use the action indices directly
        
        # Q-function encoder (takes state + action as input)
        self.qf_encoder = nn.Sequential(
            nn.Linear(self.obs_dim + self.total_action_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        
        # Q-function head (outputs scalar Q-value)
        self.qf = nn.Linear(self.hidden_dim, 1)
        
        # Twin Q-function encoder (separate network)
        self.qf_twin_encoder = nn.Sequential(
            nn.Linear(self.obs_dim + self.total_action_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        
        # Twin Q-function head
        self.qf_twin = nn.Linear(self.hidden_dim, 1)
        
        # Target networks (will be copied by RLlib)
        self.target_qf = self.qf
        
        # Value function encoder (state only)
        self.vf_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.vf = nn.Linear(self.hidden_dim, 1)
        
        # Policy encoder (state only)
        self.pi_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        # Policy heads for factorized action space
        self.action_type_head = nn.Linear(self.hidden_dim, self.action_type_dim)
        self.coord_x_head = nn.Linear(self.hidden_dim, self.coord_x_dim)
        self.coord_y_head = nn.Linear(self.hidden_dim, self.coord_y_dim)
        
        # Alias for compatibility
        self.pi = self.pi_encoder

    def _forward_inference(self, batch):
        """Forward pass for inference (action selection)."""
        obs = batch["obs"]
        
        # Actor forward pass
        pi_features = self.pi_encoder(obs)
        action_type_logits = self.action_type_head(pi_features)
        coord_x_logits = self.coord_x_head(pi_features)
        coord_y_logits = self.coord_y_head(pi_features)
        
        # Sample actions
        action_type_dist = torch.distributions.Categorical(logits=action_type_logits)
        coord_x_dist = torch.distributions.Categorical(logits=coord_x_logits)
        coord_y_dist = torch.distributions.Categorical(logits=coord_y_logits)
        
        action_type = action_type_dist.sample()
        coord_x = coord_x_dist.sample()
        coord_y = coord_y_dist.sample()
        
        # Combine into tuple action
        actions = torch.stack([action_type, coord_x, coord_y], dim=1)
        
        return {
            "actions": actions,
            "action_logp": (
                action_type_dist.log_prob(action_type) + 
                coord_x_dist.log_prob(coord_x) + 
                coord_y_dist.log_prob(coord_y)
            )
        }

    def _forward_exploration(self, batch):
        """Forward pass for exploration (same as inference for now)."""
        return self._forward_inference(batch)

    def _forward_train(self, batch):
        """Forward pass for training - simplified for IQL compatibility."""
        obs = batch["obs"]
        actions = batch.get("actions")
        
        # Value function computation
        vf_features = self.vf_encoder(obs)
        values = self.vf.forward(vf_features).squeeze(-1)
        
        # Actor logits for action distribution
        pi_features = self.pi_encoder(obs)
        action_type_logits = self.action_type_head(pi_features)
        coord_x_logits = self.coord_x_head(pi_features)
        coord_y_logits = self.coord_y_head(pi_features)
        
        result = {
            "vf_preds": values,
            "action_dist_inputs": torch.cat([
                action_type_logits, coord_x_logits, coord_y_logits
            ], dim=-1)
        }
        
        # Q-values computation (if actions are provided)
        if actions is not None:
            # Convert discrete actions to continuous representation for Q-function
            actions_continuous = actions.float()  # Convert to float
            
            # Concatenate state and action for Q-function input
            state_action = torch.cat([obs, actions_continuous], dim=-1)
            
            # Main Q-function
            qf_features = self.qf_encoder(state_action)
            q_values = self.qf.forward(qf_features).squeeze(-1)
            result["qf_preds"] = q_values
            
            # Twin Q-function
            qf_twin_features = self.qf_twin_encoder(state_action)
            q_twin_values = self.qf_twin.forward(qf_twin_features).squeeze(-1)
            result["qf_twin_preds"] = q_twin_values
        
        return result

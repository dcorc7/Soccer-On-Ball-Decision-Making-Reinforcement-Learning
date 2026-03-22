import torch
import tqdm
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
from datasets.data_cleaner_config import DataCleanerConfig

ALL_ACTION_MAP = DataCleanerConfig().all_action_map


class ActionType(Enum):
    """Active action types available to the agent"""
    PASS = 0
    SHOT = 1
    DRIBBLE = 2


class TerminationReason(Enum):
    """Reasons why a sequence terminates"""
    NONE = 0
    GK_CONTROL = 1        # Goalkeeper has the ball
    GOAL = 2              # Goal scored
    INTERCEPTION = 3      # Pass intercepted
    OFFSIDE = 4           # Offside call
    OUT = 5               # Ball out of bounds
    OWN_GOAL = 6          # Own goal
    RED_CARD = 7          # Red card shown
    YELLOW_CARD = 8       # Yellow card shown
    FINAL_WHISTLE = 9     # Game ended
    FOUL = 10             # Foul committed


class SequenceStarter(Enum):
    """Events that start a new sequence"""
    CORNER = 0
    FREE_KICK = 1
    GOAL_KICK = 2
    KICK_OFF = 3
    THROW_IN = 4
    KICKOFF_WHISTLE = 5


@dataclass
class SoccerEvent:
    """Represents a single soccer event from the dataset"""
    
    # State features (130 dimensions)
    state_vector: torch.tensor

    # Next state features (130 dimensions)
    next_state_vector: torch.tensor

    # Action information from the data
    action: str  # The actual action string (e.g., "PASS", "RECEPTION", "CORNER")
    action_category: str  # "active", "passive", "starter", or "ender"
    
    # Action components (for active actions)
    action_type: Optional[ActionType] = None  # PASS, SHOT, or DRIBBLE
    action_grid_x: Optional[int] = None       # Target x (0-29)
    action_grid_y: Optional[int] = None       # Target y (0-29)

    # Outcome
    reward: Optional[float] = None

class SoccerEnvironment(gym.Env):
    """
    Gym environment for soccer on-ball decision making.
    
    State Space (130 dimensions):
        - event_num_in_game, player position, team info, pressure, ratings, etc.
    
    Action Space:
        Agent only makes decisions for ACTIVE_ACTIONS (PASS, SHOT, DRIBBLE)
        - Tuple: [3, 30, 30] - [action_type, target_x, target_y]
        - Discrete: 2700 actions (3 types × 30 × 30 grid)
    
    Sequence Structure:
        - Sequences start with: CORNER, FREE_KICK, GOAL_KICK, KICK_OFF, THROW_IN, KICKOFF_WHISTLE
        - Sequences end with: GK_CONTROL, GOAL, INTERCEPTION, OFFSIDE, OUT, OWN_GOAL, 
                             RED_CARD, YELLOW_CARD, FINAL_WHISTLE, FOUL
        - Active actions (agent decides): PASS, SHOT, DRIBBLE
        - Passive actions (automatic): BLOCK, CLEARANCE, GROUND_DUEL, AERIAL_DUEL, 
                                       LOOSE_BALL_REGAIN, RECEPTION
    
    Episode Flow:
        1. Sequence starts (e.g., CORNER)
        2. Passive actions occur automatically (e.g., RECEPTION)
        3. Agent makes decision: PASS/SHOT/DRIBBLE with target location
        4. Sequence continues or terminates based on outcome
        5. New sequence starts or episode ends
    """

    metadata = {"render_modes": ["human"]}

    # Grid dimensions
    GRID_X = 30  # 0-29 inclusive
    GRID_Y = 30  # 0-29 inclusive

    # State dimension
    STATE_DIM = 130
    
    # Action categories from the data
    ACTIVE_ACTIONS = ["PASS", "SHOT", "DRIBBLE"]
    PASSIVE_ACTIONS = ["BLOCK", "CLEARANCE", "GROUND_DUEL", "AERIAL_DUEL", 
                       "LOOSE_BALL_REGAIN", "RECEPTION"]
    SEQUENCE_STARTERS = ["CORNER", "FREE_KICK", "GOAL_KICK", "KICK_OFF", 
                        "THROW_IN", "KICKOFF_WHISTLE"]
    SEQUENCE_ENDERS = ["GK_CONTROL", "GOAL", "INTERCEPTION", "OFFSIDE", "OUT", 
                       "OWN_GOAL", "RED_CARD", "YELLOW_CARD", "FINAL_WHISTLE", "FOUL"]
    
    # Map action strings to ActionType enum
    ACTION_TYPE_MAP = {
        "PASS": ActionType.PASS,
        "SHOT": ActionType.SHOT,
        "DRIBBLE": ActionType.DRIBBLE,
    }
    
    # Map ender strings to TerminationReason enum
    TERMINATION_MAP = {
        "GK_CONTROL": TerminationReason.GK_CONTROL,
        "GOAL": TerminationReason.GOAL,
        "INTERCEPTION": TerminationReason.INTERCEPTION,
        "OFFSIDE": TerminationReason.OFFSIDE,
        "OUT": TerminationReason.OUT,
        "OWN_GOAL": TerminationReason.OWN_GOAL,
        "RED_CARD": TerminationReason.RED_CARD,
        "YELLOW_CARD": TerminationReason.YELLOW_CARD,
        "FINAL_WHISTLE": TerminationReason.FINAL_WHISTLE,
        "FOUL": TerminationReason.FOUL,
    }
    
    # Feature indices
    FEATURE_INDICES = {
        'event_num': 0,
        'pressure': 35,
        'opponents': 36,
        'player_overall': 47,
        'start_x': 128,
        'start_y': 129,
        'end_x': 126,
        'end_y': 127,
    }

    def __init__(
        self,
        event_sequences: List[List[SoccerEvent]],
        max_steps: int = 100,
        reward_shaping: bool = False,
        use_dataset_rewards: bool = True,
        action_space_type: str = "tuple",
        skip_passive_actions: bool = True,  # Auto-advance through passive actions
        hidden_dim: int = 256,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the soccer environment.

        Arguments:
            event_sequences: List of event sequences from the dataset
            max_steps: Maximum steps per episode
            reward_shaping: Whether to add shaped rewards
            use_dataset_rewards: Whether to use rewards from dataset
            action_space_type: "discrete" or "tuple"
            skip_passive_actions: If True, automatically advance through passive actions
            config: Optional configuration dict (for RLlib compatibility)
        """
        super().__init__()

        # Handle RLlib config
        if config is not None:
            event_sequences = config.get("event_sequences", event_sequences)
            max_steps = config.get("max_steps", max_steps)
            reward_shaping = config.get("reward_shaping", reward_shaping)
            use_dataset_rewards = config.get("use_dataset_rewards", use_dataset_rewards)
            action_space_type = config.get("action_space_type", action_space_type)
            skip_passive_actions = config.get("skip_passive_actions", skip_passive_actions)
            hidden_dim = config.get("hidden_dim", hidden_dim)

        self.event_sequences = event_sequences
        self.max_steps = max_steps
        self.reward_shaping = reward_shaping
        self.use_dataset_rewards = use_dataset_rewards
        self.action_space_type = action_space_type
        self.skip_passive_actions = skip_passive_actions
        self.hidden_dim = hidden_dim

        # Episode tracking
        self.current_episode_index = 0
        self.current_step = 0
        self.current_sequence: List[SoccerEvent] = []
        self.episode_return = 0.0
        self.termination_reason = TerminationReason.NONE
        self.action_count = 0  # Count only active actions

        # Define action space
        if action_space_type == "discrete":
            n_actions = len(ActionType) * self.GRID_X * self.GRID_Y
            self.action_space = spaces.Discrete(n_actions)

        elif action_space_type == "tuple":
            self.action_space = spaces.Tuple([
                spaces.Discrete(len(ActionType)),  # 3 action types
                spaces.Discrete(self.GRID_X),      # 30 x positions
                spaces.Discrete(self.GRID_Y),      # 30 y positions
            ])
        else:
            raise ValueError(f"Unknown action_space_type: {action_space_type}")

        # Observation space
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(self.STATE_DIM,), 
            dtype=np.float32
        )

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to start a new episode."""
        super().reset(seed=seed)

        # Select episode
        if options and "episode_index" in options:
            self.current_episode_index = options["episode_index"]
        else:
            self.current_episode_index = self.np_random.integers(
                0, len(self.event_sequences)
            )

        # Load sequence
        self.current_sequence = self.event_sequences[self.current_episode_index].copy()
        self.current_step = 0
        self.episode_return = 0.0
        self.termination_reason = TerminationReason.NONE
        self.action_count = 0

        # Skip to first active action if needed
        if self.skip_passive_actions:
            self._advance_to_next_active_action()

        obs = self._get_observation()
        info = self._get_info()

        return obs, info

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # Decode action
        #action_type, grid_x, grid_y = self._decode_action(action)
        action_type, grid_x, grid_y = action[0], action[1], action[2]

        # Get current event before stepping
        current_event = self.current_sequence[self.current_step]

        # Calculate reward
        reward = self._calculate_reward(action_type, grid_x, grid_y, current_event)
        self.episode_return += reward

        # Move pointer once
        self.current_step += 1
        self.action_count += 1

        # Skip passive events BEFORE checking termination
        if self.skip_passive_actions:
            passive_reward = self._advance_to_next_active_action()
            reward += passive_reward

        # Check termination *after all pointer movement*
        terminated = self._check_termination()

        # If pointer left the sequence, it's termination
        if self.current_step >= len(self.current_sequence):
            terminated = True
            self.termination_reason = TerminationReason.SEQUENCE_END

        # Truncation independent of sequence termination
        truncated = (
            self.action_count >= self.max_steps or
            self.current_step >= len(self.current_sequence)
        )

        # Next observation
        observation = self._get_observation()

        # Info dict
        info = self._get_info()
        info.update({
            "agent_action_type": {v:k for k,v in ALL_ACTION_MAP.items()}[action_type],
            "agent_action_grid_x": info['dataset_grid_x'],
            "agent_action_grid_y": info['dataset_grid_y'],
            "action_count": self.action_count,
        })

        return observation, reward, terminated, truncated, info

    def _advance_to_next_active_action(self) -> float:
        """
        Advance through passive actions until we reach an active action or termination.
        Returns accumulated reward from passive actions.
        """
        passive_reward = 0.0
        
        while self.current_step < len(self.current_sequence):
            event = self.current_sequence[self.current_step]
            
            # Check if we hit a termination
            if event.action in self.SEQUENCE_ENDERS:
                self.termination_reason = self.TERMINATION_MAP.get(
                    event.action, TerminationReason.NONE
                )
                break
            
            # If it's an active action, stop here (agent decides)
            if event.action in self.ACTIVE_ACTIONS:
                break
            
            # It's a passive action or starter - advance automatically
            if self.use_dataset_rewards and event.reward is not None:
                passive_reward += float(event.reward)
            
            self.current_step += 1
        
        return passive_reward

    def _check_termination(self) -> bool:
        """Check if current event is a sequence ender."""
        if self.current_step >= len(self.current_sequence):
            return True
        
        current_event = self.current_sequence[self.current_step]
        
        if current_event.action in self.SEQUENCE_ENDERS:
            self.termination_reason = self.TERMINATION_MAP.get(
                current_event.action, TerminationReason.NONE
            )
            return True
        
        return False

    def _decode_action(self, action) -> Tuple[ActionType, int, int]:
        """Decode action into (action_type, target_x, target_y)."""
        if self.action_space_type == "discrete":
            action_idx = int(action)
            grid_size = self.GRID_X * self.GRID_Y
            
            action_type_idx = action_idx // grid_size
            remaining = action_idx % grid_size
            
            grid_x = remaining // self.GRID_Y
            grid_y = remaining % self.GRID_Y
            
            action_type = ActionType(action_type_idx)
            
        elif self.action_space_type == "tuple":
            action_type = ActionType(int(action[0]))
            grid_x = int(action[1])
            grid_y = int(action[2])
            
        return action_type, grid_x, grid_y

    def _calculate_reward(self, action_type: ActionType, grid_x: int, grid_y: int, event: SoccerEvent) -> float:
        """Calculate reward for the action."""

        # Use dataset reward if available
        if self.use_dataset_rewards and event.reward is not None:
            reward = float(event.reward)
            
            if self.reward_shaping:
                reward += self._compute_shaped_reward(action_type, grid_x, grid_y, event)
        else:
            # Compute reward from scratch
            reward = self._compute_reward_from_state(action_type, grid_x, grid_y, event)
        
        return reward

    def _compute_reward_from_state(
        self,
        action_type: ActionType,
        grid_x: int,
        grid_y: int,
        event: SoccerEvent
    ) -> float:
        """Compute reward when dataset reward is not available."""
        reward = 0.0
        state = event.state_vector
        
        # Check next event for outcome
        if self.current_step + 1 < len(self.current_sequence):
            next_event = self.current_sequence[self.current_step + 1]
            
            # Big rewards for goals
            if next_event.action == "GOAL":
                reward = 1.0
            elif next_event.action == "OWN_GOAL":
                reward = -1.0
            # Penalties for losing possession
            elif next_event.action in ["INTERCEPTION", "OUT", "FOUL"]:
                reward = -0.3
            # Small reward for maintaining possession
            elif next_event.action in self.ACTIVE_ACTIONS + self.PASSIVE_ACTIONS:
                # Reward forward progress
                start_x = self._extract_feature(state, 'start_x')
                if grid_x > start_x + 2:
                    reward = 0.1
                else:
                    reward = 0.01
        
        # Time penalty
        reward -= 0.01
        
        return reward

    def _compute_shaped_reward(
        self,
        action_type: ActionType,
        grid_x: int,
        grid_y: int,
        event: SoccerEvent
    ) -> float:
        """Additional shaped rewards."""
        shaped = 0.0
        state = event.state_vector
        
        start_x = self._extract_feature(state, 'start_x')
        start_y = self._extract_feature(state, 'start_y')
        pressure = self._extract_feature(state, 'pressure')
        
        # Reward forward progress
        if grid_x > start_x:
            shaped += 0.02 * min(grid_x - start_x, 3)
        
        # Reward dangerous positions
        if grid_x > 14 and 8 < grid_y < 14:
            shaped += 0.05
        
        # Reward taking shots in good positions
        if action_type == ActionType.SHOT and grid_x > 14:
            shaped += 0.03
        
        # Bonus for good decisions under pressure
        if pressure > 60 and action_type == ActionType.PASS:
            shaped += 0.02
        
        return shaped

    def _extract_feature(self, state: np.ndarray, feature_name: str) -> float:
        """Extract a specific feature from state vector."""
        if feature_name in self.FEATURE_INDICES:
            return float(state[self.FEATURE_INDICES[feature_name]])
        return 0.0

    def _get_observation(self) -> np.ndarray:
        """Get current state observation."""
        if self.current_step < len(self.current_sequence):
            event = self.current_sequence[self.current_step]
            obs = event.state_vector.detach().clone()
        else:
            event = self.current_sequence[-1]
            obs = event.state_vector.detach().clone()

        return obs

    def _get_info(self) -> Dict[str, Any]:
        """Return additional information."""
        info = {
            "episode_index": self.current_episode_index,
            "step": self.current_step,
            "action_count": self.action_count,
            "episode_return": self.episode_return,
            "sequence_length": len(self.current_sequence),
            "termination_reason": self.termination_reason.name,
        }

        # Case: inside sequence
        if self.current_step < len(self.current_sequence):
            event = self.current_sequence[self.current_step]
        # Case: just terminated → use last event instead
        else:
            event = self.current_sequence[-1]

        state = event.state_vector
        next_state = event.next_state_vector

        action_id = ALL_ACTION_MAP[event.action]
        action_x = event.action_grid_x
        action_y = event.action_grid_y
        action = (action_id, action_x, action_y)


        info.update({
            "current_action_name": event.action,
            "current_action": action,
            "action_category": event.action_category,
            "pressure": self._extract_feature(state, "pressure"),
            "position_x": self._extract_feature(state, "start_x"),
            "position_y": self._extract_feature(state, "start_y"),
            "next_state_vector": next_state
        })

        if event.action_type is not None:
            info["dataset_action_type"] = event.action_type.name
        if event.action_grid_x is not None:
            info["dataset_grid_x"] = event.action_grid_x
            info["dataset_grid_y"] = event.action_grid_y

        return info

    def render(self, mode: str = "human"):
        """Render the environment."""
        if mode == "human":
            if self.current_step < len(self.current_sequence):
                event = self.current_sequence[self.current_step]
                state = event.state_vector
                
                print(f"\n{'='*60}")
                print(f"Step: {self.current_step} | Active Actions: {self.action_count}")
                print(f"Current Action: {event.action} ({event.action_category})")
                print(f"Position: ({self._extract_feature(state, 'start_x'):.0f}, "
                      f"{self._extract_feature(state, 'start_y'):.0f})")
                print(f"Pressure: {self._extract_feature(state, 'pressure'):.1f}")
                print(f"Episode Return: {self.episode_return:.3f}")
                print(f"Termination: {self.termination_reason.name}")
                print(f"{'='*60}")


def categorize_action(action: str) -> str:
    """Categorize an action string."""
    if action in SoccerEnvironment.ACTIVE_ACTIONS:
        return "active"
    elif action in SoccerEnvironment.PASSIVE_ACTIONS:
        return "passive"
    elif action in SoccerEnvironment.SEQUENCE_STARTERS:
        return "starter"
    elif action in SoccerEnvironment.SEQUENCE_ENDERS:
        return "ender"
    else:
        return "unknown"


def create_events_from_tensors(
    state_tensor: torch.Tensor,
    action_tensor: torch.Tensor,
    action_strings: List[str],
    next_state_tensor: torch.tensor,
    reward_tensor: Optional[torch.tensor] = None,
) -> List[SoccerEvent]:
    """
    Convert tensor data into SoccerEvent objects.
    
    Args:
        state_tensor: Shape (N, 1, 130) or (N, 130)
        action_tensor: Shape (N, 3) - [padding, grid_x, grid_y]
        action_strings: List of action strings (e.g., ["PASS", "RECEPTION", "SHOT"])
        reward_tensor: Shape (N,) or (N, 1)
    """
    if len(state_tensor.shape) == 3:
        state_tensor = state_tensor.squeeze(1)
    
    events = []
    n_events = len(state_tensor)

    ALL_ACTION_MAP = {v: k for k, v in DataCleanerConfig().all_action_map.items()}

    for i in tqdm.tqdm(range(n_events), desc="Creating SoccerEvents"):
        state = state_tensor[i]
        action_str = ALL_ACTION_MAP[int(action_strings[i][0].item())]
        action_category = categorize_action(action_str)
        
        # Extract grid coordinates
        action_x = None
        action_y = None
        if i < len(action_tensor):
            action_x = int(action_tensor[i, 1])
            action_y = int(action_tensor[i, 2])
        
        # Map to ActionType if it's an active action
        action_type = None
        if action_str in SoccerEnvironment.ACTION_TYPE_MAP:
            action_type = SoccerEnvironment.ACTION_TYPE_MAP[action_str]
        
        # Extract reward
        reward = None
        if reward_tensor is not None and i < len(reward_tensor):
            reward = float(reward_tensor[i, 0] if len(reward_tensor.shape) == 2 else reward_tensor[i])
        
        next_state = next_state_tensor[i]

        event = SoccerEvent(
            state_vector=state,
            action=action_str,
            action_category=action_category,
            action_type=action_type,
            action_grid_x=action_x,
            action_grid_y=action_y,
            reward=reward,
            next_state_vector=next_state,
        )
        events.append(event)
    
    return events


def split_into_sequences(events: List[SoccerEvent]) -> List[List[SoccerEvent]]:
    """
    Split events into sequences based on starters and enders.
    
    A sequence starts with a SEQUENCE_STARTER and ends with a SEQUENCE_ENDER.
    """
    sequences = []
    current_sequence = []
    
    for event in events:
        current_sequence.append(event)
        
        # End sequence on enders
        if event.action in SoccerEnvironment.SEQUENCE_ENDERS:
            if len(current_sequence) > 1:  # Only keep non-empty sequences
                sequences.append(current_sequence)
            current_sequence = []
    
    # Add final sequence if it exists
    if len(current_sequence) > 1:
        sequences.append(current_sequence)
    
    return sequences

    
"""
# To use with RLlib:

from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
import ray

# 1. Initialize Ray (required before using RLlib)
ray.init(ignore_reinit_error=True)

# 2. Register the environment
def env_creator(env_config):
    return SoccerEnvironment(
        event_sequences=env_config["event_sequences"],
        max_steps=env_config.get("max_steps", 100),
        use_dataset_rewards=env_config.get("use_dataset_rewards", True),
        reward_shaping=env_config.get("reward_shaping", False),
        skip_passive_actions=env_config.get("skip_passive_actions", False),
    )

register_env("soccer_env", env_creator)

# 3. Configure and train
config = (
    PPOConfig()
    .environment(
        env="soccer_env",
        env_config={
            "event_sequences": sequences,  # Actual sequences
            "max_steps": 20,
            "use_dataset_rewards": True,
            "reward_shaping": False,
            "skip_passive_actions": False,
        }
    )
    .framework("torch")
    .env_runners(
        num_env_runners=4,              # Number of parallel workers (was num_workers)
        num_envs_per_env_runner=1,      # Environments per worker
    )
    .training(
        train_batch_size=4000,
        sgd_minibatch_size=128,
        num_sgd_iter=10,
        lr=3e-4,                         # Learning rate
        gamma=0.99,                      # Discount factor
    )
    .resources(
        num_gpus=1,                      # GPU for training
        num_cpus_for_local_worker=1,    # CPUs for main process
    )
)

algo = config.build()

# 4. Train with proper error handling and metrics
best_reward = float('-inf')

for i in range(100):
    result = algo.train()
    
    # Access metrics correctly
    episode_reward_mean = result.get("env_runners", {}).get("episode_reward_mean", 0)
    episode_len_mean = result.get("env_runners", {}).get("episode_len_mean", 0)
    
    print(f"Iteration {i}:")
    print(f"  Reward: {episode_reward_mean:.3f}")
    print(f"  Episode Length: {episode_len_mean:.1f}")
    print(f"  Training Iterations: {result.get('training_iteration', 0)}")
    
    # Save best model
    if episode_reward_mean > best_reward:
        best_reward = episode_reward_mean
        checkpoint_dir = algo.save()
        print(f"  New best! Checkpoint saved to: {checkpoint_dir}")
    
    print()

# 5. Cleanup
algo.stop()
ray.shutdown()

"""
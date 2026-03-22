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
    GK_CONTROL = 1        
    GOAL = 2              
    INTERCEPTION = 3      
    OFFSIDE = 4           
    OUT = 5               
    OWN_GOAL = 6          
    RED_CARD = 7          
    YELLOW_CARD = 8       
    FINAL_WHISTLE = 9     
    FOUL = 10             
    SEQUENCE_END = 11     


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
    """Lightweight event with minimal memory footprint"""
    state_vector: torch.tensor
    next_state_vector: torch.tensor
    action: str  
    action_category: str  
    action_type: Optional[ActionType] = None  
    action_grid_x: Optional[int] = None       
    action_grid_y: Optional[int] = None       
    reward: Optional[float] = None


class LazyLoadingSoccerEnvironment(gym.Env):
    """
    Soccer environment for reinforcement learning.
    
    For offline RL (num_env_runners=0):
    - Environment is only used for space inference (action_space, observation_space)
    - No sequences are needed or used during training
    - Training data comes from JSONL files read by RLlib's JsonReader
    
    For online RL or testing:
    - Can be initialized with event_sequences for actual rollouts
    """

    metadata = {"render_modes": ["human"]}
    GRID_X = 30
    GRID_Y = 30
    STATE_DIM = 130
    
    # Action categories
    ACTIVE_ACTIONS = ["PASS", "SHOT", "DRIBBLE"]
    PASSIVE_ACTIONS = ["BLOCK", "CLEARANCE", "GROUND_DUEL", "AERIAL_DUEL", 
                       "LOOSE_BALL_REGAIN", "RECEPTION"]
    SEQUENCE_STARTERS = ["CORNER", "FREE_KICK", "GOAL_KICK", "KICK_OFF", 
                        "THROW_IN", "KICKOFF_WHISTLE"]
    SEQUENCE_ENDERS = ["GK_CONTROL", "GOAL", "INTERCEPTION", "OFFSIDE", "OUT", 
                       "OWN_GOAL", "RED_CARD", "YELLOW_CARD", "FINAL_WHISTLE", "FOUL"]
    
    ACTION_TYPE_MAP = {
        "PASS": ActionType.PASS,
        "SHOT": ActionType.SHOT,
        "DRIBBLE": ActionType.DRIBBLE,
    }
    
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
        sequences_ref=None,           # Placeholder (not used in offline RL)
        sequence_indices=None,        # Placeholder (not used in offline RL)
        event_sequences=None,         # For backward compatibility or testing
        max_steps: int = 100,
        action_space_type: str = "tuple",
        skip_passive_actions: bool = True,
        use_dataset_rewards: bool = True,
        reward_shaping: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize environment.
        
        NOTE: For offline RL (num_env_runners=0), this environment is only used
        to infer action/observation spaces. No sequences are needed or used.
        
        Args:
            sequences_ref: Placeholder (ignored for offline RL)
            sequence_indices: Placeholder (ignored for offline RL)
            event_sequences: Full sequences (for backward compatibility or online rollouts)
            max_steps: Maximum steps per episode
            action_space_type: "discrete" or "tuple"
            skip_passive_actions: Auto-advance through passive actions
            use_dataset_rewards: Use rewards from dataset
            reward_shaping: Add shaped rewards
        """
        super().__init__()

        # Handle RLlib config
        if config is not None:
            sequences_ref = config.get("sequences_ref", sequences_ref)
            sequence_indices = config.get("sequence_indices", sequence_indices)
            event_sequences = config.get("event_sequences", event_sequences)
            max_steps = config.get("max_steps", max_steps)
            action_space_type = config.get("action_space_type", action_space_type)
            skip_passive_actions = config.get("skip_passive_actions", skip_passive_actions)
            use_dataset_rewards = config.get("use_dataset_rewards", use_dataset_rewards)
            reward_shaping = config.get("reward_shaping", reward_shaping)

        # Sequence setup - simplified for offline RL
        # In offline RL mode (num_env_runners=0), sequences are not used
        # Environment is only instantiated for space inference
        if event_sequences is not None:
            self.event_sequences = event_sequences
            self.lazy_mode = False
            print(f"Environment initialized with {len(event_sequences)} full sequences")
        else:
            # Placeholder mode - no sequences available (used in offline RL)
            self.event_sequences = []
            self.lazy_mode = False
            print("Environment initialized in placeholder mode (offline RL - space inference only)")
            
        # Environment settings
        self.max_steps = max_steps
        self.action_space_type = action_space_type
        self.skip_passive_actions = skip_passive_actions
        self.use_dataset_rewards = use_dataset_rewards
        self.reward_shaping = reward_shaping
        
        # Episode tracking
        self.current_episode_index = 0
        self.current_step = 0
        self.current_sequence: List[SoccerEvent] = []
        self.episode_return = 0.0
        self.termination_reason = TerminationReason.NONE
        self.action_count = 0

        # Action space
        if action_space_type == "discrete":
            n_actions = len(ActionType) * self.GRID_X * self.GRID_Y
            self.action_space = spaces.Discrete(n_actions)
        elif action_space_type == "tuple":
            self.action_space = spaces.Tuple([
                spaces.Discrete(len(ActionType)),
                spaces.Discrete(self.GRID_X),
                spaces.Discrete(self.GRID_Y),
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

    def _get_sequences(self):
        """Get available sequences."""
        return self.event_sequences

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and select a random sequence."""
        super().reset(seed=seed)
        
        # Get available sequences (lazy loaded)
        sequences = self._get_sequences()
        
        if not sequences:
            raise ValueError("No sequences available")

        # Select episode
        if options and "episode_index" in options:
            self.current_episode_index = min(options["episode_index"], len(sequences) - 1)
        else:
            self.current_episode_index = self.np_random.integers(0, len(sequences))

        # Load sequence (shallow reference, not copy)
        self.current_sequence = sequences[self.current_episode_index]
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
            "agent_action_grid_x": info.get('dataset_grid_x', grid_x),
            "agent_action_grid_y": info.get('dataset_grid_y', grid_y),
            "action_count": self.action_count,
            "available_sequences": len(self._get_sequences()),
        })

        return observation, reward, terminated, truncated, info

    def _advance_to_next_active_action(self) -> float:
        """Advance through passive actions until we reach an active action or termination."""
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

    def _calculate_reward(self, action_type: ActionType, grid_x: int, grid_y: int, event: SoccerEvent) -> float:
        """Calculate reward for the action."""
        if self.use_dataset_rewards and event.reward is not None:
            reward = float(event.reward)
            
            if self.reward_shaping:
                reward += self._compute_shaped_reward(action_type, grid_x, grid_y, event)
        else:
            reward = self._compute_reward_from_state(action_type, grid_x, grid_y, event)
        
        return reward

    def _compute_reward_from_state(self, action_type: ActionType, grid_x: int, grid_y: int, event: SoccerEvent) -> float:
        """Compute reward when dataset reward is not available."""
        reward = 0.0
        
        # Check next event for outcome
        if self.current_step + 1 < len(self.current_sequence):
            next_event = self.current_sequence[self.current_step + 1]
            
            if next_event.action == "GOAL":
                reward = 1.0
            elif next_event.action == "OWN_GOAL":
                reward = -1.0
            elif next_event.action in ["INTERCEPTION", "OUT", "FOUL"]:
                reward = -0.3
            elif next_event.action in self.ACTIVE_ACTIONS + self.PASSIVE_ACTIONS:
                state = event.state_vector
                start_x = self._extract_feature(state, 'start_x')
                if grid_x > start_x + 2:
                    reward = 0.1
                else:
                    reward = 0.01
        
        reward -= 0.01  # Time penalty
        return reward

    def _compute_shaped_reward(self, action_type: ActionType, grid_x: int, grid_y: int, event: SoccerEvent) -> float:
        """Additional shaped rewards."""
        shaped = 0.0
        state = event.state_vector
        
        start_x = self._extract_feature(state, 'start_x')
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
                print(f"{'='*60}")


# Alias for backward compatibility
SoccerEnvironment = LazyLoadingSoccerEnvironment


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
    """Convert tensor data into SoccerEvent objects with memory efficiency."""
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
    """Split events into sequences based on starters and enders."""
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
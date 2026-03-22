import os
import sys
import logging
import warnings
import argparse
from pathlib import Path
from typing import Tuple

import ray
import ray.data
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from ray.rllib.algorithms.iql import IQLConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.tune.registry import register_env
from gymnasium import spaces

# Suppress RLlib's deprecated check_types warnings (legacy API)
warnings.filterwarnings('ignore', message='.*check_types.*deprecated.*')

# Add src to path for imports (ensure we add the top-level src directory)
# __file__ = .../src/modeling/iql.py -> parents[1] == .../src
sys.path.append(str(Path(__file__).resolve().parents[1]))

from environment.soccer_environment_lazy import (
    SoccerEnvironment, 
    create_events_from_tensors, 
    split_into_sequences
)
from modeling.encoders.ann.q_learning import FactorizedIQLModule


def setup_logging():
    """Set up logging configuration."""
    # Clear any existing handlers to avoid duplicates
    root_logger = logging.getLogger()
    if root_logger.handlers:
        for handler in root_logger.handlers:
            root_logger.removeHandler(handler)
    
    # Set up formatting
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Create a custom filter to suppress check_types warnings
    class SuppressCheckTypesFilter(logging.Filter):
        def filter(self, record):
            # Filter out check_types deprecation warnings
            return 'check_types' not in record.getMessage()
    
    check_types_filter = SuppressCheckTypesFilter()
    
    # File handler
    file_handler = logging.FileHandler('iql_soccer_training.log', mode='a')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(check_types_filter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(check_types_filter)
    
    # Configure root logger
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    # Return a logger for this module
    logger = logging.getLogger(__name__)
    
    return logger


def load_tensor_data(context_length: int = 1, num_parts: int = 10, max_events: int = 1000) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load tensor data from your wp dataset with aggressive memory limiting."""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Loading {num_parts} tensor parts with context length {context_length} (max {max_events} events)")
    
    # Load all tensor parts
    states = []
    actions = []
    rewards = []
    next_states = []
    total_loaded = 0
    
    for i in range(1, num_parts + 1):
        try:
            state_path = f'data/cleaned_data/encoder_sequenced_datasets/wp/{context_length}cxt/tensors/state/encoder_sequenced_events_part{i}_{context_length}cxt_wp_state.pt'
            action_path = f'data/cleaned_data/encoder_sequenced_datasets/wp/{context_length}cxt/tensors/action/encoder_sequenced_events_part{i}_{context_length}cxt_wp_action.pt'
            reward_path = f'data/cleaned_data/encoder_sequenced_datasets/wp/{context_length}cxt/tensors/reward/encoder_sequenced_events_part{i}_{context_length}cxt_wp_reward.pt'
            next_state_path = f'data/cleaned_data/encoder_sequenced_datasets/wp/{context_length}cxt/tensors/next_state/encoder_sequenced_events_part{i}_{context_length}cxt_wp_next_state.pt'
            
            # Load and immediately limit
            part_states = torch.load(state_path)
            part_actions = torch.load(action_path)
            part_rewards = torch.load(reward_path)
            part_next_states = torch.load(next_state_path)
            
            # Take only what we need
            remaining_budget = max_events - total_loaded
            if remaining_budget <= 0:
                logger.info(f"Reached max events limit ({max_events}), stopping at part {i-1}")
                break
                
            part_size = min(len(part_states), remaining_budget)
            
            states.append(part_states[:part_size])
            actions.append(part_actions[:part_size])
            rewards.append(part_rewards[:part_size])
            next_states.append(part_next_states[:part_size])
            
            total_loaded += part_size
            logger.info(f"  Part {i}: loaded {part_size} events, total: {total_loaded}")
            
            # Force cleanup
            del part_states, part_actions, part_rewards, part_next_states
            
            if total_loaded >= max_events:
                logger.info(f"Reached max events limit ({max_events})")
                break
                
        except FileNotFoundError:
            logger.warning(f"Could not load part {i}, stopping at {i-1} parts")
            break
    
    if not states:
        raise FileNotFoundError("No tensor files found. Please check your data directory structure.")
    
    # Concatenate all parts
    state_tensor = torch.cat(states, dim=0)
    action_tensor = torch.cat(actions, dim=0)
    reward_tensor = torch.cat(rewards, dim=0)
    next_state_tensor = torch.cat(next_states, dim=0)
    
    logger.info("Loaded tensors:")
    logger.info(f"  States: {state_tensor.shape}")
    logger.info(f"  Actions: {action_tensor.shape}")
    logger.info(f"  Rewards: {reward_tensor.shape}")
    logger.info(f"  Next States: {next_state_tensor.shape}")

    # Note: We return action_tensor twice on purpose:
    #   - First as the full action tuple tensor (type, x, y)
    #   - Second to serve as the action id tensor for mapping to string labels
    return state_tensor, action_tensor, action_tensor, reward_tensor, next_state_tensor


def create_soccer_sequences(state_tensor, action_tensor, action_strings, reward_tensor, next_state_tensor):
    """Create soccer event sequences from tensor data."""
    logger = logging.getLogger(__name__)
    
    logger.info("Creating soccer events from tensors...")
    events = create_events_from_tensors(
        state_tensor=state_tensor,
        action_tensor=action_tensor,
        action_strings=action_strings,
        next_state_tensor=next_state_tensor,
        reward_tensor=reward_tensor
    )
    
    logger.info("Splitting events into sequences...")
    sequences = split_into_sequences(events)
    
    logger.info(f"Created {len(sequences)} sequences")
    logger.info(f"Average sequence length: {np.mean([len(s) for s in sequences]):.1f}")
    
    # Analyze sequence composition
    active_counts = []
    for seq in sequences:
        active = sum(1 for e in seq if e.action_category == "active")
        active_counts.append(active)
    
    logger.info(f"Average active actions per sequence: {np.mean(active_counts):.1f}")
    
    return sequences


def create_environment_creator(env_config):
    """Memory-efficient environment creator for offline RL.
    
    Note: With num_env_runners=0, this env is never actually used.
    It's only registered for space inference by RLlib.
    """
    
    def env_creator(config):
        merged_config = {**env_config, **config}
        
        # For offline RL, we don't need actual sequences in the env
        # The JSONL file provides all the data
        # This is just a placeholder for space inference
        return SoccerEnvironment(
            sequences_ref=None,  # No sequences needed for offline RL
            sequence_indices=[],  # Empty - not used
            max_steps=merged_config.get("max_steps", 100),
            action_space_type="tuple",
            skip_passive_actions=merged_config.get("skip_passive_actions", True),
            use_dataset_rewards=merged_config.get("use_dataset_rewards", True),
            reward_shaping=merged_config.get("reward_shaping", False),
        )
    return env_creator


def create_rl_module_spec():
    """Create RLModule specification for the factorized IQL model."""
    # Define the spaces based on your environment
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(130,), dtype=np.float32)
    action_space = spaces.Tuple([
        spaces.Discrete(3),   # action type
        spaces.Discrete(30),  # x coordinate
        spaces.Discrete(30),  # y coordinate
    ])
    
    return RLModuleSpec(
        module_class=FactorizedIQLModule,
        observation_space=obs_space,
        action_space=action_space,
        model_config={
            "hidden_dim": 256,
            "expand_joint": True,
        }
    )


def create_offline_dataset_from_parquet_files(sequence_dir="data/cleaned_data/encoder_sequenced_datasets", 
                                             output_path="data/offline_dataset.json", 
                                             max_sequences=5,
                                             max_steps_per_sequence=50):
    """
    Create an offline dataset in JSON format from parquet sequence files for IQL training.
    """
    import json
    import pandas as pd
    import numpy as np
    import os
    
    logger = logging.getLogger(__name__)
    
    # Find all sequence files recursively
    sequence_files = []
    for root, dirs, files in os.walk(sequence_dir):
        for file in files:
            if file.endswith('.parquet') and 'encoder_sequenced_events' in file:
                sequence_files.append(os.path.join(root, file))
    
    logger.info(f"Found {len(sequence_files)} sequence files in {sequence_dir}")
    
    if not sequence_files:
        logger.warning(f"No sequence files found in {sequence_dir}")
        return None
    
    episodes = []
    processed_sequences = 0
    
    for seq_file in sequence_files[:max_sequences]:  # Limit number of sequences
        try:
            logger.info(f"Processing sequence file: {seq_file}")
            df = pd.read_parquet(seq_file)
            
            # Group by major_seq_id to create episodes
            for seq_id, seq_df in df.groupby('major_seq_id'):
                seq_df = seq_df.sort_values('event_idx')  # Ensure proper order
                
                # Limit sequence length
                if len(seq_df) > max_steps_per_sequence:
                    seq_df = seq_df.iloc[:max_steps_per_sequence]
                
                # Convert to episode format - handle complex nested data structures
                states = []
                actions = []
                rewards = []
                
                for idx, row in seq_df.iterrows():
                    # Process state - convert array of dicts to flattened representation
                    state = row['state']
                    if isinstance(state, (list, tuple)):
                        # Flatten list of dicts to a single observation vector
                        flat_state = []
                        for state_dict in state:
                            if isinstance(state_dict, dict):
                                # Convert dict values to numbers
                                for key, value in state_dict.items():
                                    if isinstance(value, str):
                                        try:
                                            # Try to convert string to float
                                            if value == 'EMPTY_POS':
                                                flat_state.append(77)  # Special case for empty positions
                                            else:
                                                flat_state.append(float(value))
                                        except (ValueError, TypeError):
                                            flat_state.append(0.0)  # Default for non-numeric strings
                                    elif isinstance(value, dict):
                                        # Handle nested dicts by extracting their values
                                        for sub_key, sub_value in value.items():
                                            try:
                                                flat_state.append(float(sub_value) if sub_value is not None else 0.0)
                                            except (ValueError, TypeError):
                                                flat_state.append(0.0)
                                    else:
                                        flat_state.append(float(value) if value is not None else 0.0)
                        states.append(flat_state)
                    elif isinstance(state, np.ndarray):
                        # Handle numpy array directly
                        flat_state = []
                        for state_dict in state:
                            if isinstance(state_dict, dict):
                                for key, value in state_dict.items():
                                    if isinstance(value, str):
                                        if value == 'EMPTY_POS':
                                            flat_state.append(0.0)
                                        else:
                                            try:
                                                flat_state.append(float(value))
                                            except (ValueError, TypeError):
                                                flat_state.append(0.0)
                                    else:
                                        flat_state.append(float(value) if value is not None else 0.0)
                        states.append(flat_state)
                    else:
                        states.append([float(state) if state is not None else 0.0])
                    
                    # Process action - convert dict to list format [action_type, x, y]
                    action = row['action']
                    if isinstance(action, dict):
                        # Extract coordinates and action type
                        x = float(action.get('end_adj_x', 0))
                        y = float(action.get('end_adj_y', 0))
                        action_type = action.get('action_type_raw', 'PASS')
                        # Map action type to integer (simplified mapping)
                        action_type_map = {'PASS': 0, 'SHOT': 1, 'DRIBBLE': 2, 'RECEPTION': 3, 'INTERCEPTION': 4}
                        action_int = action_type_map.get(action_type, 0)
                        actions.append([action_int, x, y])
                    else:
                        actions.append([0, 0, 0])  # Default action
                    
                    # Process reward - extract numeric value
                    reward = row['reward']
                    if isinstance(reward, dict):
                        reward_val = float(reward.get('reward', 0.0))
                    else:
                        reward_val = float(reward) if reward is not None else 0.0
                    rewards.append(reward_val)
                
                episode = {
                    'observations': states,
                    'actions': actions,
                    'rewards': rewards,
                    'terminateds': [False] * (len(seq_df) - 1) + [True],  # Last step is terminal
                    'truncateds': [False] * len(seq_df),
                    'infos': [{}] * len(seq_df)  # Empty info dicts
                }
                episodes.append(episode)
                
                if len(episodes) >= max_sequences * 10:  # Allow multiple episodes per file
                    break
            
            processed_sequences += 1
            if processed_sequences >= max_sequences:
                break
                
        except Exception as e:
            logger.error(f"Error processing {seq_file}: {e}")
    
    # Save to JSONL file (each episode on a separate line)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Change output to JSONL format
    jsonl_output_path = output_path.replace('.json', '.jsonl')
    with open(jsonl_output_path, 'w') as f:
        for episode in episodes:
            json.dump(episode, f)
            f.write('\n')
    
    logger.info(f"Created offline dataset with {len(episodes)} episodes at {jsonl_output_path}")
    return os.path.abspath(jsonl_output_path)


def create_offline_dataset_from_sequences(sequences, output_path="data/offline_dataset.jsonl"):
    """
    Convert sequences to an RLlib-compatible offline dataset.
    Writes a JSONL file where each line is a single episode dict with keys:
      observations, actions, rewards, terminateds, truncateds, infos.
    Returns the absolute path to the JSONL.
    """
    import json
    import os

    logger = logging.getLogger(__name__)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Ensure .jsonl suffix
    if not output_path.endswith(".jsonl"):
        output_path = output_path.replace(".json", ".jsonl")

    total_transitions = 0
    episode_count = 0

    with open(output_path, "w") as f:
        for seq_idx, sequence in enumerate(sequences):
            # Support both raw list-of-events and objects with .events
            seq_events = getattr(sequence, "events", sequence)
            if not seq_events:
                continue

            episode = {
                "observations": [],
                "actions": [],
                "rewards": [],
                "terminateds": [],
                "truncateds": [],
                "infos": [],
            }

            for event_idx, event in enumerate(seq_events):
                try:
                    # Observation from state_vector (torch Tensor expected)
                    if hasattr(event, "state_vector") and event.state_vector is not None:
                        obs = event.state_vector.detach().cpu().numpy().astype(np.float32).tolist()
                    elif hasattr(event, "state") and event.state is not None:
                        # Fallback if older attribute name is present
                        if hasattr(event.state, "flatten"):
                            obs = event.state.flatten().tolist()
                        else:
                            obs = list(event.state) if hasattr(event.state, "__iter__") else [event.state]
                    else:
                        continue

                    # Action as [type, x, y]
                    act_type = 0
                    grid_x = 0
                    grid_y = 0
                    if hasattr(event, "action_grid_x") and hasattr(event, "action_grid_y"):
                        grid_x = int(event.action_grid_x) if event.action_grid_x is not None else 0
                        grid_y = int(event.action_grid_y) if event.action_grid_y is not None else 0
                    if hasattr(event, "action_type") and event.action_type is not None:
                        # Enum -> int
                        act_type = int(event.action_type.value)
                    action = [act_type, grid_x, grid_y]

                    reward = float(event.reward) if getattr(event, "reward", None) is not None else 0.0

                    episode["observations"].append(obs)
                    episode["actions"].append(action)
                    episode["rewards"].append(reward)
                    episode["terminateds"].append(event_idx == len(seq_events) - 1)
                    episode["truncateds"].append(False)
                    episode["infos"].append({})

                    total_transitions += 1
                except Exception as e:
                    logger.warning(f"Skipping event {event_idx} in sequence {seq_idx}: {e}")
                    continue

            if episode["observations"]:
                # For Tuple action space, RLlib expects actions as tuple of arrays
                # Convert from [[type, x, y], ...] to ([types...], [xs...], [ys...])
                actions_array = np.array(episode["actions"])  # Shape: (N, 3)
                action_types = actions_array[:, 0].tolist()    # All action types
                action_xs = actions_array[:, 1].tolist()       # All x coordinates
                action_ys = actions_array[:, 2].tolist()       # All y coordinates
                
                record = {
                    "type": "SampleBatch",
                    "obs": episode["observations"],
                    "actions": (action_types, action_xs, action_ys),  # Tuple of lists
                    "rewards": episode["rewards"],
                    "dones": episode["terminateds"],
                }
                f.write(json.dumps(record) + "\n")
                episode_count += 1

    logger.info(
        f"Created offline dataset with {episode_count} episodes and {total_transitions} transitions at {os.path.abspath(output_path)}"
    )
    return os.path.abspath(output_path), total_transitions


def plot_training_metrics(iterations, policy_losses, vf_losses, grad_norms, explained_variances, logger):
    """Plot training metrics and save to file."""
    try:
        # Create output directory if needed
        output_dir = Path("data/training_pics")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create figure with 4 subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('IQL Training Progress', fontsize=16, fontweight='bold')
        
        # Filter out NaN values for plotting
        valid_policy = [(i, v) for i, v in zip(iterations, policy_losses) if not np.isnan(v)]
        valid_vf = [(i, v) for i, v in zip(iterations, vf_losses) if not np.isnan(v)]
        valid_grad = [(i, v) for i, v in zip(iterations, grad_norms) if not np.isnan(v)]
        valid_var = [(i, v) for i, v in zip(iterations, explained_variances) if not np.isnan(v)]
        
        # Plot 1: Policy Loss
        if valid_policy:
            iters, vals = zip(*valid_policy)
            axes[0, 0].plot(iters, vals, 'b-', linewidth=2, marker='o', markersize=4)
            axes[0, 0].set_title('Policy Loss (Lower is Better)', fontweight='bold')
            axes[0, 0].set_xlabel('Iteration')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Value Function Loss
        if valid_vf:
            iters, vals = zip(*valid_vf)
            axes[0, 1].plot(iters, vals, 'g-', linewidth=2, marker='o', markersize=4)
            axes[0, 1].set_title('Value Function Loss', fontweight='bold')
            axes[0, 1].set_xlabel('Iteration')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Gradient Norm
        if valid_grad:
            iters, vals = zip(*valid_grad)
            axes[1, 0].plot(iters, vals, 'r-', linewidth=2, marker='o', markersize=4)
            axes[1, 0].set_title('Gradient Norm', fontweight='bold')
            axes[1, 0].set_xlabel('Iteration')
            axes[1, 0].set_ylabel('Norm')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Explained Variance
        if valid_var:
            iters, vals = zip(*valid_var)
            axes[1, 1].plot(iters, vals, 'm-', linewidth=2, marker='o', markersize=4)
            axes[1, 1].set_title('Value Explained Variance (Higher is Better)', fontweight='bold')
            axes[1, 1].set_xlabel('Iteration')
            axes[1, 1].set_ylabel('Explained Variance')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = output_dir / "iql_training_metrics.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training metrics plot saved to: {output_path}")
        
        # Print summary statistics
        if valid_policy:
            initial_loss = valid_policy[0][1]
            final_loss = valid_policy[-1][1]
            improvement = ((initial_loss - final_loss) / initial_loss) * 100
            logger.info(f"Policy Loss: {initial_loss:.4f} → {final_loss:.4f} ({improvement:+.1f}% improvement)")
        
    except Exception as e:
        logger.error(f"Error creating training plots: {e}")
        import traceback
        logger.error(traceback.format_exc())


def train_iql_agent(
    sequences,
    num_iterations: int = 50,
    num_env_runners: int = 1,  # Reduce to 1 to avoid memory duplication
    num_envs_per_env_runner: int = 1,
    rollout_fragment_length: int = 200,
    train_batch_size: int = 128,  # Increase batch size
    learning_rate: float = 1e-4,
    checkpoint_freq: int = 10,
    checkpoint_dir: str = "checkpoints/iql_soccer"
):
    """Train IQL agent using offline data from sequences."""
    logger = logging.getLogger(__name__)

    # Build offline dataset directly from the provided sequences to ensure
    # observation/action shapes match the env definition (avoids parquet parsing).
    logger.info("Creating offline dataset from in-memory sequences (JSONL)...")
    dataset_path, total_transitions = create_offline_dataset_from_sequences(
        sequences, output_path="data/offline_dataset.jsonl"
    )
    # Adapt batch size to dataset size to avoid mismatched batch-shapes (e.g., tiny dataset vs large train_batch_size)
    effective_batch_size = min(train_batch_size, max(32, total_transitions))
    logger.info(f"Total offline transitions: {total_transitions}. Using effective train_batch_size={effective_batch_size}")
    
    # Ray should already be initialized from main()
    if not ray.is_initialized():
        logger.warning("Ray not initialized, initializing now...")
        ray.init(
            ignore_reinit_error=True,
            object_store_memory=2000000000,  # 2GB object store
        )

    # We still need to register the environment for spaces, but it won't be used for data collection
    env_config = {
        "max_steps": 12,
        "skip_passive_actions": True,
        "use_dataset_rewards": True,
        "reward_shaping": False,
        "max_sequences_per_env": 50,
    }

    env_creator = create_environment_creator(env_config)
    # Register env for space inference (not actually used with num_env_runners=0)
    register_env("soccer_env_iql", env_creator)
    
    # Build Ray Dataset from JSONL and wire it into RLlib as offline input
    jsonl_path = dataset_path
    # try:
    #     ray_dataset = ray.data.read_json(jsonl_path)
    #     logger.info(f"Ray Dataset built from {jsonl_path}: {ray_dataset}")
    # except Exception as e:
    #     logger.error(f"Failed to create Ray Dataset from {jsonl_path}: {e}")
    #     raise

    config = (
        IQLConfig()
        .environment(
            env="soccer_env_iql",
            env_config=env_config,
            observation_space=spaces.Box(low=-np.inf, high=np.inf, shape=(130,), dtype=np.float32),
            action_space=spaces.Tuple([
                spaces.Discrete(3),   # action type
                spaces.Discrete(30),  # x coordinate  
                spaces.Discrete(30),  # y coordinate
            ]),
        )
        .framework("torch")
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .env_runners(
            num_env_runners=0,  # No environment interaction needed for offline RL
        )
        .training(
            train_batch_size=effective_batch_size,
            lr=learning_rate,
            gamma=0.95,
            tau=0.005,
            beta=0.7,
            expectile=0.7,
            model={
                "fcnet_hiddens": [512, 512],  # Change hidden dimensions here
                "fcnet_activation": "relu",    # Activation function
                "vf_share_layers": False,      # Separate networks for value/policy
            }
        )
        .offline_data(
            # Legacy API expects input_ to be a list of file paths for JsonReader
            input_=[jsonl_path],
            dataset_num_iters_per_learner=10,
            input_read_sample_batches=True,  # Required for input_read_batch_size
            input_read_batch_size=effective_batch_size,  # Control JsonReader batch size
        )
        .rl_module(
            rl_module_spec=create_rl_module_spec()
        )
        .resources(
            num_gpus=1 if torch.cuda.is_available() else 0,
        )
        .debugging(
            log_level="INFO",
        )
    )

    # Prevent RLlib from flattening/normalizing offline actions (they are discrete tuple indices)
    # These are top-level config flags in RLlib; set them directly to avoid deprecated rollouts API.
    config._disable_action_flattening = True
    config.actions_in_input_normalized = False
    
    # Ensure train_batch_size is set at config level
    config.train_batch_size = effective_batch_size    
    
    # Debug: check the dataset path before building
    logger.info(f"Using dataset path: {jsonl_path}")
    logger.info(f"File exists: {os.path.exists(jsonl_path)}")
    
    logger.info("Building IQL algorithm with custom FactorizedIQLModule...")
    algo = config.build()
    
    # Training loop
    best_reward = float('-inf')
    best_policy_loss = float('inf')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Lists to track metrics for plotting
    iterations = []
    policy_losses = []
    vf_losses = []
    grad_norms = []
    explained_variances = []
    
    logger.info(f"Starting training for {num_iterations} iterations...")
    logger.info("=" * 80)
    
    for i in range(num_iterations):
        try:
            result = algo.train()
            
            # Extract environment metrics (will be NaN for offline learning)
            env_runner_results = result.get("env_runners", {})
            episode_reward_mean = env_runner_results.get("episode_reward_mean", 0)
            episode_len_mean = env_runner_results.get("episode_len_mean", 0)
            
            # Extract LEARNING metrics (these show if the model is learning)
            info = result.get("info", {})
            learner_info = info.get("learner", {})
            default_policy = learner_info.get("default_policy", {})
            learner_stats = default_policy.get("learner_stats", {})
            
            # Key metrics to track learning
            policy_loss = learner_stats.get("policy_loss", None)
            vf_loss = learner_stats.get("vf_loss", None)
            grad_gnorm = learner_stats.get("grad_gnorm", None)
            vf_explained_var = learner_stats.get("vf_explained_var", None)
            
            # Training progress metrics
            num_agent_steps_trained = default_policy.get("num_agent_steps_trained", 0)
            num_grad_updates = default_policy.get("num_grad_updates_lifetime", 0)
            
            logger.info(f"\n{'='*80}")
            logger.info(f"Iteration {i+1}/{num_iterations}:")
            logger.info(f"  Steps Trained: {num_agent_steps_trained:.0f} | Grad Updates: {num_grad_updates:.0f}")
            
            # Track metrics for plotting
            iterations.append(i + 1)
            if policy_loss is not None:
                policy_losses.append(policy_loss)
                logger.info(f"  Policy Loss: {policy_loss:.4f}")
            else:
                policy_losses.append(np.nan)
                
            if vf_loss is not None:
                vf_losses.append(vf_loss)
                logger.info(f"  Value Loss: {vf_loss:.4f}")
            else:
                vf_losses.append(np.nan)
                
            if grad_gnorm is not None:
                grad_norms.append(grad_gnorm)
                logger.info(f"  Gradient Norm: {grad_gnorm:.4f}")
            else:
                grad_norms.append(np.nan)
                
            if vf_explained_var is not None:
                explained_variances.append(vf_explained_var)
                logger.info(f"  Value Explained Variance: {vf_explained_var:.4f}")
            else:
                explained_variances.append(np.nan)
            
            # Track if policy is improving (lower loss is better for offline RL)
            if policy_loss is not None and policy_loss < best_policy_loss:
                best_policy_loss = policy_loss
                logger.info(f"  ✓ New best policy loss! (lower is better)")
            
            # Save best model based on policy loss for offline RL
            if policy_loss is not None and policy_loss < best_policy_loss:
                checkpoint_path = algo.save(checkpoint_dir)
                logger.info(f"  💾 Saved best model checkpoint")
            
            # Periodic checkpoints
            if (i + 1) % checkpoint_freq == 0:
                checkpoint_path = algo.save(checkpoint_dir)
                logger.info(f"  💾 Periodic checkpoint saved")
                
        except Exception as e:
            import traceback
            logger.error(f"Error during iteration {i+1}: {e}")
            logger.error(f"Full traceback: {traceback.format_exc()}")
            continue
    
    logger.info("=" * 80)
    logger.info("Training completed!")
    logger.info(f"  Best Policy Loss: {best_policy_loss:.4f}")
    logger.info(f"  Total Iterations: {num_iterations}")
    logger.info("=" * 80)
    
    # Plot training metrics
    try:
        plot_training_metrics(iterations, policy_losses, vf_losses, grad_norms, explained_variances, logger)
    except Exception as e:
        logger.error(f"Error plotting training metrics: {e}")
    
    # Final save with absolute path
    try:
        checkpoint_dir_full = os.path.abspath(checkpoint_dir)
        final_checkpoint = algo.save(checkpoint_dir_full)
        logger.info(f"Final checkpoint saved: {final_checkpoint}")
    except Exception as e:
        logger.error(f"Error saving final checkpoint: {e}")
        final_checkpoint = None
    
    # Cleanup
    algo.stop()
    return final_checkpoint


def evaluate_agent(checkpoint_path: str, sequences, num_episodes: int = 5):
    """Evaluate trained agent."""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Evaluating agent from checkpoint: {checkpoint_path}")
    
    # Restore algorithm
    from ray.rllib.algorithms.iql import IQL
    algo = IQL.from_checkpoint(checkpoint_path)
    
    # Create environment for evaluation
    env = SoccerEnvironment(
        event_sequences=sequences[:num_episodes],
        max_steps=40,
        action_space_type="tuple",
        skip_passive_actions=True,
        use_dataset_rewards=True,
    )
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # Get action from trained policy
            action = algo.compute_single_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        logger.info(f"Episode {episode+1}: Reward={episode_reward:.3f}, Length={episode_length}")
    
    logger.info("Evaluation Results:")
    logger.info(f"  Mean Reward: {np.mean(episode_rewards):.3f} ± {np.std(episode_rewards):.3f}")
    logger.info(f"  Mean Length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    
    algo.stop()
    return episode_rewards, episode_lengths


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train IQL agent on soccer environment")
    
    parser.add_argument("--context-length", type=int, default=1,
                       help="Context length for data loading (default: 1)")
    parser.add_argument("--num-parts", type=int, default=10,
                       help="Number of tensor parts to load (default: 10)")
    parser.add_argument("--max-events", type=int, default=100000,
                       help="Maximum events to load (default: 100000)")
    parser.add_argument("--num-iterations", type=int, default=50,
                       help="Number of training iterations (default: 50)")
    parser.add_argument("--num-env-runners", type=int, default=2,
                       help="Number of parallel environment runners (default: 2)")
    parser.add_argument("--train-batch-size", type=int, default=2000,
                       help="Training batch size (default: 2000)")
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                       help="Learning rate (default: 1e-4)")
    parser.add_argument("--checkpoint-freq", type=int, default=10,
                       help="Checkpoint frequency (default: 10)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/iql_soccer",
                       help="Checkpoint directory (default: checkpoints/iql_soccer)")
    parser.add_argument("--evaluate", action="store_true",
                       help="Evaluate existing checkpoint instead of training")
    parser.add_argument("--checkpoint-path", type=str,
                       help="Path to checkpoint for evaluation")
    parser.add_argument("--num-eval-episodes", type=int, default=5,
                       help="Number of episodes for evaluation (default: 5)")
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    logger = setup_logging()
    
    logger.info("Starting IQL Soccer Training Script")
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # Initialize Ray BEFORE loading tensor data to prevent fork duplication
        if not ray.is_initialized():
            logger.info("Initializing Ray before loading data...")
            ray.init(
                ignore_reinit_error=True,
                object_store_memory=2000000000,  # 2GB object store
            )
            
            # Re-setup logging after Ray initialization (Ray can override logging)
            logger = setup_logging()
            logger.info("Re-initialized logging after Ray startup")
        
        # Load tensor data with aggressive memory limiting
        logger.info("Loading tensor data...")
        state_tensor, action_tensor, action_strings, reward_tensor, next_state_tensor = load_tensor_data(
            context_length=args.context_length,
            num_parts=args.num_parts,
            max_events=args.max_events,  # Now uses command-line argument
        )
        
        # Create sequences
        logger.info("Creating event sequences...")
        sequences = create_soccer_sequences(
            state_tensor, action_tensor, action_strings, reward_tensor, next_state_tensor
        )
        
        logger.info(f"Using {len(sequences)} sequences for training")
        
        if args.evaluate:
            if not args.checkpoint_path:
                raise ValueError("--checkpoint-path required for evaluation")
            
            # Evaluation mode
            episode_rewards, episode_lengths = evaluate_agent(
                args.checkpoint_path, 
                sequences, 
                args.num_eval_episodes
            )
            
        else:
            # Training mode
            final_checkpoint = train_iql_agent(
                sequences,
                num_iterations=args.num_iterations,
                num_env_runners=args.num_env_runners,
                train_batch_size=args.train_batch_size,
                learning_rate=args.learning_rate,
                checkpoint_freq=args.checkpoint_freq,
                checkpoint_dir=args.checkpoint_dir,
            )
            
            logger.info("Training completed successfully!")
            logger.info(f"Final checkpoint: {final_checkpoint}")
            
    except Exception as e:
        logger.error(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    finally:
        # Cleanup Ray
        if ray.is_initialized():
            ray.shutdown()
        logger.info("Script completed")


if __name__ == "__main__":
    main()
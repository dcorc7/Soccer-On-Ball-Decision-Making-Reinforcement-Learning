import tqdm
import os
import sys
import argparse
import logging
from pathlib import Path

import ray
import torch
import numpy as np
import polars as pl
from ray.rllib.algorithms.iql import IQLConfig
try:
    from ray.rllib.core.rl_module.rl_module import SingleAgentRLModuleSpec
except ImportError:
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec as SingleAgentRLModuleSpec
from ray.tune.registry import register_env

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from environment.soccer_environment_v2 import (
    SoccerEnvironment, 
    create_events_from_tensors, 
    split_into_sequences
)
from modeling.encoders.ann.q_learning import FactorizedIQLModule


def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('iql_soccer_training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_wp_reward_data(context_length: int = 1) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """
    Load the wp reward data with specified context length.
    
    Returns:
        tuple: (state_tensor, action_tensor, action_strings, reward_tensor)
    """
    logger = logging.getLogger(__name__)
    
    # Load the parquet file with sequenced data
    data_path = f"data/cleaned_data/encoder_sequenced_datasets/wp/{context_length}cxt/dataframes"
    
    # Find the parquet file
    parquet_files = list(Path(data_path).glob("*.parquet"))
    if not parquet_files:
        # Look in dataframes subfolder
        parquet_files = list(Path(data_path).glob("dataframes/*.parquet"))
    
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_path}")
    
    logger.info(f"Loading data from {len(parquet_files)} parquet files")
    
    # Load all parquet files and combine
    all_dfs = []
    for pf in parquet_files:
        df = pl.read_parquet(pf)
        all_dfs.append(df)
    
    combined_df = pl.concat(all_dfs)
    logger.info(f"Loaded {len(combined_df)} sequences")
    
    # Extract states, actions, and rewards
    states = []
    actions = []
    action_strings = []
    rewards = []
    
    for row in tqdm.tqdm(combined_df.iter_rows(named=True), total=len(combined_df), desc="Processing rows"):
        # Extract state sequence (context window)
        state_context = row['state']
        if state_context:
            # Use the last state in the context as current state
            current_state = state_context[-1]
            # Convert state values, handling non-numeric values
            state_vector = []
            for key, value in current_state.items():
                if isinstance(value, (int, float)):
                    state_vector.append(float(value))
                elif isinstance(value, str):
                    # Handle string values (e.g., categorical data)
                    if value == 'EMPTY_POS':
                        state_vector.append(-1.0)  # Special encoding
                    else:
                        # Try to convert to float, or use hash-based encoding
                        try:
                            state_vector.append(float(value))
                        except ValueError:
                            state_vector.append(float(hash(value) % 1000))  # Simple encoding
                else:
                    state_vector.append(0.0)  # Default for unknown types

            # REMOVE IN FUTURE WORK
            # Ensure we have exactly 130 features
            # if len(state_vector) >= 130:
            #     states.append(state_vector[:130])
            # else:
            #     # Pad with zeros if needed
            #     state_vector.extend([0.0] * (130 - len(state_vector)))
            #     states.append(state_vector)
            
            # Extract action
            action_dict = row['action']
            if action_dict:
                # Map action to discrete values
                action_type = action_dict.get('action', 'PASS')  # Default to PASS
                start_x = action_dict.get('start_adj_x', 15)  # Default center
                start_y = action_dict.get('start_adj_y', 15)  # Default center
                
                # Map action string to index
                action_type_idx = 0  # PASS
                if action_type == 'SHOT':
                    action_type_idx = 1
                elif action_type == 'DRIBBLE':
                    action_type_idx = 2
                
                # Ensure coordinates are in valid range [0, 29]
                try:
                    grid_x = int(max(0, min(29, float(start_x))))
                    grid_y = int(max(0, min(29, float(start_y))))
                except (ValueError, TypeError):
                    grid_x = 15  # Default center
                    grid_y = 15  # Default center
                
                actions.append([action_type_idx, grid_x, grid_y])
                action_strings.append(action_type)
            else:
                actions.append([0, 15, 15])  # Default action
                action_strings.append('PASS')
            
            # Extract reward
            reward_dict = row['reward']
            if reward_dict and 'reward' in reward_dict:
                try:
                    reward_value = float(reward_dict['reward'])
                except (ValueError, TypeError):
                    reward_value = 0.0
                rewards.append(reward_value)
            else:
                rewards.append(0.0)
    
    logger.info(f"Processed {len(states)} samples")
    logger.info(f"State dimension: {len(states[0]) if states else 0}")
    logger.info(f"Action distribution: {np.bincount([a[0] for a in actions])}")
    logger.info(f"Reward statistics: mean={np.mean(rewards):.3f}, std={np.std(rewards):.3f}")
    
    return (
        np.array(states, dtype=np.float32),
        np.array(actions, dtype=np.int32), 
        action_strings,
        np.array(rewards, dtype=np.float32)
    )


def create_soccer_environment_creator(sequences, env_config):
    """Create environment creator function for RLlib registration."""
    def env_creator(config):
        merged_config = {**env_config, **config}
        return SoccerEnvironment(
            event_sequences=sequences,
            max_steps=merged_config.get("max_steps", 50),
            action_space_type="tuple",  # Required for factorized model
            skip_passive_actions=merged_config.get("skip_passive_actions", True),
            use_dataset_rewards=merged_config.get("use_dataset_rewards", True),
            reward_shaping=merged_config.get("reward_shaping", False),
        )
    return env_creator


def create_rl_module_spec():
    """Create RLModule specification for the factorized IQL model."""
    from gymnasium import spaces
    
    # Define the spaces explicitly
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(130,), dtype=np.float32)
    action_space = spaces.Tuple([
        spaces.Discrete(3),   # action type
        spaces.Discrete(30),  # x coordinate
        spaces.Discrete(30),  # y coordinate
    ])
    
    return SingleAgentRLModuleSpec(
        module_class=FactorizedIQLModule,
        observation_space=obs_space,
        action_space=action_space,
        model_config={
            "hidden_dim": 256,
            "expand_joint": True,  # Enable for RLlib/IQL compatibility
        }
    )


def train_iql_agent(
    sequences,
    num_iterations: int = 100,
    num_env_runners: int = 4,
    train_batch_size: int = 4000,
    learning_rate: float = 3e-4,
    checkpoint_freq: int = 10,
    checkpoint_dir: str = "checkpoints/iql_soccer"
):
    """Train IQL agent on soccer environment."""
    logger = logging.getLogger(__name__)
    
    # Initialize Ray
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    
    # Register environment
    env_config = {
        "max_steps": 50,
        "skip_passive_actions": True,
        "use_dataset_rewards": True,
        "reward_shaping": False,
    }
    
    env_creator = create_soccer_environment_creator(sequences, env_config)
    register_env("soccer_env_iql", env_creator)
    
    # Create configuration
    from gymnasium import spaces
    
    # Define spaces
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(130,), dtype=np.float32)
    action_space = spaces.Tuple([
        spaces.Discrete(3),   # action type
        spaces.Discrete(30),  # x coordinate
        spaces.Discrete(30),  # y coordinate
    ])
    
    config = (
        IQLConfig()
        .environment(
            env="soccer_env_iql",
            env_config=env_config,
            observation_space=obs_space,
            action_space=action_space,
        )
        .framework("torch")
        .env_runners(
            num_env_runners=num_env_runners,
            num_envs_per_env_runner=1,
            rollout_fragment_length=200,
        )
        .training(
            train_batch_size=train_batch_size,
            lr=learning_rate,
            gamma=0.99,                    # Discount factor
            tau=0.005,                     # Polyak averaging coefficient
            beta=0.8,                      # IQL advantage weight (must be 0-1)
            expectile=0.8,                 # IQL expectile for value estimation  
        )
        .offline_data(
            dataset_num_iters_per_learner=1,  # Required for IQL
        )
        .rl_module(
            rl_module_spec=create_rl_module_spec()
        )
        .resources(
            num_gpus=1 if torch.cuda.is_available() else 0,
            num_cpus_for_main_process=1,
        )
        .debugging(
            log_level="INFO",
        )
    )
    
    logger.info("Building IQL algorithm...")
    algo = config.build()
    
    # Training loop
    best_reward = float('-inf')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    logger.info(f"Starting training for {num_iterations} iterations...")
    
    for i in range(num_iterations):
        result = algo.train()
        
        # Extract metrics
        env_runner_results = result.get("env_runners", {})
        episode_reward_mean = env_runner_results.get("episode_reward_mean", 0)
        episode_len_mean = env_runner_results.get("episode_len_mean", 0)
        
        # Training metrics
        learner_results = result.get("learner", {})
        loss_total = learner_results.get("default_policy", {}).get("total_loss", 0)
        
        logger.info(f"Iteration {i+1}/{num_iterations}:")
        logger.info(f"  Episode Reward Mean: {episode_reward_mean:.3f}")
        logger.info(f"  Episode Length Mean: {episode_len_mean:.1f}")
        logger.info(f"  Total Loss: {loss_total:.6f}")
        
        # Save best model
        if episode_reward_mean > best_reward:
            best_reward = episode_reward_mean
            checkpoint_path = algo.save(checkpoint_dir)
            logger.info(f"  New best reward! Saved checkpoint: {checkpoint_path}")
        
        # Periodic checkpoints
        if (i + 1) % checkpoint_freq == 0:
            checkpoint_path = algo.save(checkpoint_dir)
            logger.info(f"  Checkpoint saved: {checkpoint_path}")
    
    logger.info(f"Training completed! Best reward: {best_reward:.3f}")
    
    # Final save
    final_checkpoint = algo.save(checkpoint_dir)
    logger.info(f"Final checkpoint saved: {final_checkpoint}")
    
    # Cleanup
    algo.stop()
    return final_checkpoint


def evaluate_agent(checkpoint_path: str, sequences, num_episodes: int = 10):
    """Evaluate trained agent."""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Evaluating agent from checkpoint: {checkpoint_path}")
    
    # Restore algorithm
    from ray.rllib.algorithms.iql import IQL
    algo = IQL.from_checkpoint(checkpoint_path)
    
    # Create environment for evaluation
    env = SoccerEnvironment(
        event_sequences=sequences[:num_episodes],
        max_steps=50,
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
    
    logger.info(f"Evaluation Results:")
    logger.info(f"  Mean Reward: {np.mean(episode_rewards):.3f} ± {np.std(episode_rewards):.3f}")
    logger.info(f"  Mean Length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    
    algo.stop()
    return episode_rewards, episode_lengths


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train IQL agent on soccer environment")
    
    parser.add_argument("--context-length", type=int, default=1,
                       help="Context length for data loading (default: 1)")
    parser.add_argument("--num-iterations", type=int, default=100,
                       help="Number of training iterations (default: 100)")
    parser.add_argument("--num-env-runners", type=int, default=4,
                       help="Number of parallel environment runners (default: 4)")
    parser.add_argument("--train-batch-size", type=int, default=4000,
                       help="Training batch size (default: 4000)")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                       help="Learning rate (default: 3e-4)")
    parser.add_argument("--checkpoint-freq", type=int, default=10,
                       help="Checkpoint frequency (default: 10)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/iql_soccer",
                       help="Checkpoint directory (default: checkpoints/iql_soccer)")
    parser.add_argument("--evaluate", action="store_true",
                       help="Evaluate existing checkpoint instead of training")
    parser.add_argument("--checkpoint-path", type=str,
                       help="Path to checkpoint for evaluation")
    parser.add_argument("--num-eval-episodes", type=int, default=10,
                       help="Number of episodes for evaluation (default: 10)")
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    logger = setup_logging()
    
    logger.info("Starting IQL Soccer Training Script")
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # Load data
        logger.info("Loading wp reward data...")
        state_data, action_data, action_strings, reward_data = load_wp_reward_data(args.context_length)
        
        # Create sequences for environment
        logger.info("Creating event sequences...")
        events = create_events_from_tensors(state_data, action_data, action_strings, reward_data)
        sequences = split_into_sequences(events)
        
        logger.info(f"Created {len(sequences)} sequences")
        logger.info(f"Average sequence length: {np.mean([len(s) for s in sequences]):.1f}")
        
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
            
            logger.info(f"Training completed successfully!")
            logger.info(f"Final checkpoint: {final_checkpoint}")
            
    except Exception as e:
        logger.error(f"Error during execution: {e}")
        raise
    
    finally:
        # Cleanup Ray
        if ray.is_initialized():
            ray.shutdown()
        logger.info("Script completed")


if __name__ == "__main__":
    main()
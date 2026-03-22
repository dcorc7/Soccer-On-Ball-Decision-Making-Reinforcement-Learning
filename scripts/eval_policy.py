import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import ray
from ray.rllib.algorithms.iql import IQL
from tqdm import tqdm

# Add your src folder to path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))
from environment.soccer_environment_v2 import SoccerEnvironment, create_events_from_tensors, split_into_sequences

# -------------------------------
# Setup Ray and load policy
# -------------------------------
ray.init(ignore_reinit_error=True, _metrics_export_port=None)

checkpoint_path = "checkpoints/iql_soccer"
algo = IQL.from_checkpoint(os.path.abspath(checkpoint_path))

# -------------------------------
# Load one sequence dataset (example)
# -------------------------------
data_dir = "data/cleaned_data/encoder_sequenced_datasets/wp/1cxt/tensors"
state_file = os.path.join(data_dir, "state", "encoder_sequenced_events_part100_1cxt_wp_state.pt")
action_file = os.path.join(data_dir, "action", "encoder_sequenced_events_part100_1cxt_wp_action.pt")
next_state_file = os.path.join(data_dir, "next_state", "encoder_sequenced_events_part100_1cxt_wp_next_state.pt")
reward_file = os.path.join(data_dir, "reward", "encoder_sequenced_events_part100_1cxt_wp_reward.pt")

states = torch.load(state_file)
actions = torch.load(action_file)
next_states = torch.load(next_state_file)
rewards = torch.load(reward_file)
action_strings = torch.zeros(actions.shape[0], dtype=torch.long)

events = create_events_from_tensors(states, actions, next_states, rewards, action_strings)
sequences = split_into_sequences(events)

# -------------------------------
# Initialize environment
# -------------------------------
env = SoccerEnvironment(
    event_sequences=sequences,
    max_steps=50,
    action_space_type="tuple",
    skip_passive_actions=True,
    use_dataset_rewards=True
)

# -------------------------------
# Collect state coordinates and value estimates
# -------------------------------
x_positions = []
y_positions = []
state_values = []

for seq_idx in tqdm(range(len(sequences)), desc="Evaluating sequences"):
    obs, info = env.reset(options={"episode_index": seq_idx})
    done = False
    
    while not done:
        # Compute action and value
        action, state_value, _ = algo.compute_single_action(obs, explore=False, full_fetch=True)
        
        # Append coordinates and value
        x_positions.append(info.get("agent_action_grid_x", 0))
        y_positions.append(info.get("agent_action_grid_y", 0))
        state_values.append(state_value.item() if isinstance(state_value, torch.Tensor) else state_value)
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

# -------------------------------
# Convert to numpy arrays
# -------------------------------
x_positions = np.array(x_positions)
y_positions = np.array(y_positions)
state_values = np.array(state_values)

# -------------------------------
# Build 2D heatmap
# -------------------------------
x_bins = np.linspace(x_positions.min(), x_positions.max(), 50)
y_bins = np.linspace(y_positions.min(), y_positions.max(), 50)

heatmap_grid = np.zeros((len(y_bins)-1, len(x_bins)-1))
counts_grid = np.zeros_like(heatmap_grid)

for x, y, val in zip(x_positions, y_positions, state_values):
    xi = np.digitize(x, x_bins) - 1
    yi = np.digitize(y, y_bins) - 1
    if 0 <= xi < heatmap_grid.shape[1] and 0 <= yi < heatmap_grid.shape[0]:
        heatmap_grid[yi, xi] += val
        counts_grid[yi, xi] += 1

heatmap_grid = np.divide(heatmap_grid, counts_grid, out=np.zeros_like(heatmap_grid), where=counts_grid!=0)

# -------------------------------
#  Plot heatmap
# -------------------------------
plt.figure(figsize=(12, 7))
sns.heatmap(heatmap_grid, cmap="viridis", origin="lower", xticklabels=False, yticklabels=False)
plt.title("State Value Heatmap (IQL Policy)")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.show()

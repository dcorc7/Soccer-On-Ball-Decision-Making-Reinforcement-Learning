#  Deep Reinforcement Learning for Soccer On-Ball Decision Making

## Authors
- Jarden Zirkes
- Hung Tran
- Sophia Rutman
- David Corcoran

## Project Overview

Traditional Expected Threat (xT) models treat each field position the same regardless of game context. However, soccer is inherently dynamic. Every pass, run, or press is influenced by evolving tactical structures, player movement, and situational pressure. Decision-making in soccer involves weighing multiple competing options in real time: whether to pass, dribble, or shoot; when to exploit space or retain possession; how to adapt to opponent positioning and teammate support.

This project extends beyond static evaluation by modeling on-ball decision making through the use of deep reinforcement learning. By incorporating expanded context into game state representations, we aim to better generalize decision-making processes. 

### Problem Statement

**Our Solution:** (Subject to Change)
- Deeper contextual representation of event sequences, including opponents, prior action, and pressure
- FIFA ratings integration for player-specific context
- IQL model for offline learning of optimal policy

## Dataset

### Impect Data (2023-25 English Premier League)
- **Events:** ~2,900 events per match, event-by-event play snapshots
- **Coverage:** 2 full EPL seasons
- **Granularity:** Player positions, pitch coordinates, pressure levels, action outcomes

### FIFA Ratings (2024-25)
- Player skill ratings merged via fuzzy matching
- Used for player-specific state modelin


## Architecture

### State Representatios

- **N Features** ≈ 130 features per event (position, pressure, phase, player ratings)


**Key Features:**
- Pitch position (x & y coordinates, zones, lanes)
- Pressure level (0-100%, 11 discrete levels)
- Prior action type
- Player position & FIFA rating
- Time context

### Action Space
- **Discrete Actions:** Pass, Shoot, Dribble
- **Target Location:** Discretized field grid (e.g., 30x30 zones)


### Model Architecture

1. **IQL:**  
   Offline learning via RLLib 

### Reward Structure (Subject to Change)
Random Forest based win probability model as trained in src/modeling/win_probability_model.py

## Files to Run
**FROM THE LAUNCH FILE VIA DEBUGGER**

1. build_datasets (player_ratings)
2. build_datasets (ALL)
3. IQL Training (FULL)
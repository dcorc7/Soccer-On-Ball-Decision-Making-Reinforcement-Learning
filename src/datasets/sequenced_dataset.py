import os
import logging
import torch

import polars as pl

from polars import struct
from typing import List

from tqdm import tqdm
from datasets.data_cleaner_config import DataCleanerConfig


class EncoderSequentizer(DataCleanerConfig):
    def __init__(self, reward_type: str, df: pl.DataFrame, save_output: bool = True, **kwargs):
        """
        chunk_size: Number of major sequences to process/sequence in each chunk
        """
        super().__init__(**kwargs)

        # Ensure a master dataset has been built, and load it in
        self.df = df
        self.reward_type = reward_type
        self.save_output = save_output

    def build_sequenced_dataset(self):
        # Prepare the dataframe by dropping unnecessary columns
        self.prepare_df()

        # Create major sequences for use in minor sequence building
        self.create_major_sequences()

        logging.info("Creating encoder sequenced dataset...")
        # Create and save and sequences
        self.sequentize()

    def prepare_df(self) -> pl.DataFrame:
        self.df = self.df.drop(
            [
                "event_id",
                "start_pitch_position",
                "start_lane",
                "end_pitch_position",
                "end_lane",
                "phase",
                "game_time_seconds",
                "player_id",
                "shot_distance",
                "shot_angle",
                "season_id",
                "scheduled_date",
                "home_team_id",
                "away_team_id",
                "match_day_index",
                "birth_date",
                "common_name",
                "match_id",
                "ind_action_reward",
                'action_passivity',
                "player_age_years",
                'action'
            ]
        ).with_row_index("row_index")

        if 'exp_pts' in self.df.columns:
            self.df = self.df.drop('exp_pts', "exp_pts",
                "total_rp_diff",
                "prob_draw",
                "prob_loss",
                "prob_win",
                'pxt_team')
        elif 'pxt_team' in self.df.columns:
            self.df = self.df.drop('pxt_team')

        self.df = self.df.with_columns(pl.col('action_type').alias('action_type_raw'))

        self.df = self.df.to_dummies(['player_position', 'team_id', 'player_position_side', 'leg', 'action_type'])

    def create_major_sequences(self) -> pl.DataFrame:
        # Define the columns we want to keep in the transformer
        self.sequence_cols = [
            c
            for c in self.df.columns
            if c not in [
                "major_sequence_start",
                "major_sequence_end",
                "minor_sequence_start",
                "minor_sequence_end",
                "row_index",
                "major_seq_id",
                "minor_seq_id",
            ]
        ]

        self.major_seqs = self.df.group_by("major_seq_id").agg(
            pl.struct(self.sequence_cols).implode().alias("all_events")
        )

    def sequentize(self) -> pl.DataFrame:
        # Settings
        flush_size = getattr(self, "SEQUENTIZER_CHUNK_SIZE", 8000)
        out_dir = "data/cleaned_data"
        os.makedirs(out_dir, exist_ok=True)

        part_files = []
        batch_rows: List[dict] = []

        # streaming stats (avoid building self.data in memory)
        total_examples = 0
        sum_full_context_length = 0
        max_full_context_length = 0
        target_category_counts = {}

        cols = self.major_seqs.columns

        # Iterate rows without building a giant list
        row_iter = self.major_seqs.iter_rows()

        for row_tuple in tqdm(row_iter, desc="Sequencing major sequences", total=self.major_seqs.height):
            row = dict(zip(cols, row_tuple))
            padded_rows = []
            all_events: List[struct] = row["all_events"]
            major_seq_id: int = row["major_seq_id"]

            # sequence each major sequence (same logic as before)
            for event_idx in range(len(all_events) - 1):  # need a Y_target
                next_event = all_events[event_idx + 1]
                next_action_type = next_event.get("action_type_raw")

                if next_action_type in self.SEQUENCE_STARTERS:
                    continue

                full_context = all_events[: event_idx + 1]
                target = next_event

                pad_struct = {
                    c: self.PAD_VALUE
                    for c in self.sequence_cols
                    if c not in ["major_seq_id", "minor_seq_id"]
                }

                if len(full_context) < self.ENCODER_CONTEXT_LENGTH:
                    context = full_context + [pad_struct] * (
                        self.ENCODER_CONTEXT_LENGTH - len(full_context)
                    )
                else:
                    context = full_context[-self.ENCODER_CONTEXT_LENGTH :]

                if next_action_type in self.PASSIVE_ACTIONS:
                    target_category = "PASSIVE"
                elif next_action_type in self.ACTIVE_ACTIONS:
                    target_category = "ACTIVE"
                elif next_action_type in self.SEQUENCE_ENDERS:
                    target_category = "ENDER"
                elif next_action_type in self.SEQUENCE_STARTERS:
                    target_category = "STARTER"
                else:
                    target_category = "UNKNOWN"

                # Remove the reward from the context
                for x in context:
                    if 'reward' in x:
                        del x['reward']

                row_obj = {
                    "major_seq_id": major_seq_id,
                    "event_idx": event_idx,
                    "full_context_length": len(full_context),
                    "target_category": target_category,
                    "state": [{k: cxt[k] for k in cxt if k != 'action_type_raw'} for cxt in context],
                    "action": {k: target[k] for k in self.ENCODER_Y_TARGET_GENERATED_COLS},
                    "reward": {'reward': target['reward']}
                }
                row_obj['next_state'] = row_obj['state'][1:] + [{k:v for k,v in target.items() if k not in ['action_type_raw', 'reward']}]
                padded_rows.append(row_obj)

                # update streaming stats
                total_examples += 1
                sum_full_context_length += len(full_context)
                if len(full_context) > max_full_context_length:
                    max_full_context_length = len(full_context)
                target_category_counts[target_category] = (
                    target_category_counts.get(target_category, 0) + 1
                )

                if next_action_type in self.SEQUENCE_ENDERS:
                    break

            if padded_rows:
                batch_rows.extend(padded_rows)

            # flush batch to disk when large enough
            if len(batch_rows) >= flush_size:
                part_idx = len(part_files) + 1
                part_path = os.path.join(
                out_dir,
                'encoder_sequenced_datasets',
                self.reward_type,
                f'{self.ENCODER_CONTEXT_LENGTH}cxt',
                'dataframes',
                f"encoder_sequenced_events_part{part_idx}_{self.ENCODER_CONTEXT_LENGTH}cxt_{self.reward_type}.parquet",
                )
                os.makedirs(os.path.dirname(part_path), exist_ok=True)

                # Filter to only active rows before saving --> for rllib were now keeping all
                #active_batch_rows = [row for row in batch_rows if row.get('target_category') == 'ACTIVE']
                active_batch_rows = [row for row in batch_rows if -999 not in (row.get('action') or {}).values()]
                
                logging.info(f'Converting part {part_idx} to DataFrame')
                batch_df = pl.DataFrame(active_batch_rows, strict=False)
                part_files.append(part_path)
                batch_rows = []
                
                logging.info(f'Writing DataFrame {part_idx}')
                batch_df.write_parquet(part_path)

                logging.info(f'Converting part {part_idx} to Tensors')
                state_tensor = self.struct_to_tensor(batch_df, col_to_tensor='state')
                action_tensor = self.struct_to_tensor(batch_df, col_to_tensor='action')
                reward_tensor = self.struct_to_tensor(batch_df, col_to_tensor='reward')
                next_state_tensor = self.struct_to_tensor(batch_df, col_to_tensor='next_state')

                logging.info(f'Saved Tensors for part {part_idx}')
                tensor_dir = f'data/cleaned_data/encoder_sequenced_datasets/{self.reward_type}/{self.ENCODER_CONTEXT_LENGTH}cxt/tensors'
                os.makedirs(tensor_dir, exist_ok=True)

                state_dir = os.path.join(tensor_dir, 'state')
                os.makedirs(state_dir, exist_ok=True)
                torch.save(state_tensor, os.path.join(state_dir, f'encoder_sequenced_events_part{part_idx}_{self.ENCODER_CONTEXT_LENGTH}cxt_{self.reward_type}_state.pt'))
                
                action_dir = os.path.join(tensor_dir, 'action')
                os.makedirs(action_dir, exist_ok=True)
                torch.save(action_tensor, os.path.join(action_dir, f'encoder_sequenced_events_part{part_idx}_{self.ENCODER_CONTEXT_LENGTH}cxt_{self.reward_type}_action.pt'))

                reward_dir = os.path.join(tensor_dir, 'reward')
                os.makedirs(reward_dir, exist_ok=True)
                torch.save(reward_tensor, os.path.join(reward_dir, f'encoder_sequenced_events_part{part_idx}_{self.ENCODER_CONTEXT_LENGTH}cxt_{self.reward_type}_reward.pt'))

                next_state_dir = os.path.join(tensor_dir, 'next_state')
                os.makedirs(next_state_dir, exist_ok=True)
                torch.save(next_state_tensor, os.path.join(next_state_dir, f'encoder_sequenced_events_part{part_idx}_{self.ENCODER_CONTEXT_LENGTH}cxt_{self.reward_type}_next_state.pt'))

        # flush remaining
        if batch_rows:
            part_idx = len(part_files) + 1
            part_path = os.path.join(
                out_dir,
                'encoder_sequenced_datasets',
                self.reward_type,
                f'{self.ENCODER_CONTEXT_LENGTH}cxt',
                f"encoder_sequenced_events_part{part_idx}_{self.ENCODER_CONTEXT_LENGTH}cxt_{self.reward_type}.parquet",
            )
            pl.DataFrame(batch_rows, strict=False).write_parquet(part_path)
            part_files.append(part_path)
            batch_rows = []

        # Summary (computed incrementally)
        avg_full_context_len = (
            sum_full_context_length / total_examples if total_examples else 0
        )

        print(f"Written {len(part_files)} part files to {out_dir}")
        print(f"Training examples: {total_examples}")
        print(f"Average full context length: {avg_full_context_len:.2f}")
        print(f"Max full context length: {max_full_context_length}")
        print("\nTarget category distribution:")
        for k in sorted(target_category_counts):
            print(k, target_category_counts[k])

        # expose results:
        # - if user wanted in-memory (save_output=False) we still load and return it
        # - otherwise keep file list to avoid a huge memory spike
        if not self.save_output:
            # load parts into memory (user explicitly chose this)
            self.data = pl.concat([pl.read_parquet(p) for p in part_files])
            return self.data

        # when save_output is True, keep file list and don't build a huge DataFrame
        self.data_files = part_files
        self.data = None
        logging.info("Saved encoder sequenced event parts; use self.data_files to access them.")
        return None
    
    def struct_to_tensor(self, df: pl.DataFrame, col_to_tensor: str = 'state') -> torch.Tensor:    
        def _struct_to_numeric_list(struct, feature_order):
            out = []
            for k in feature_order:
                v = struct.get(k, None)
                if v == "PAD":  
                    out.append(-999)   # Padding value
                elif v == "UNK":
                    out.append(-998)   # Unknown value
                elif v == "EMPTY_POS":
                    out.append(77)   # Another sentinel if needed
                elif v in self.all_action_map:  # PASS/SHOT/DRIBBLE/etc mapping
                    out.append(self.all_action_map[v])
                else:
                    try:
                        out.append(float(v))
                    except Exception:
                        out.append(-998)  # Treat conversion errors as unknown
            return out

        # Get feature order from one struct (assuming all have same keys)
        if col_to_tensor == 'state' or col_to_tensor == 'next_state':
            sample_struct = df[col_to_tensor][0][0]
            feature_order = list(sample_struct.keys())
            # Convert all states to numeric arrays (2D: [context_len, feature_dim])
            all_states = []
            for context_window in df[col_to_tensor]:
                numeric_context = [_struct_to_numeric_list(struct, feature_order) for struct in context_window]
                all_states.append(numeric_context)
            tensor = torch.tensor(all_states, dtype=torch.float32)
        else:
            sample_struct = df[col_to_tensor][0]
            feature_order = list(sample_struct.keys())
            # Convert all actions/rewards to numeric arrays (1D: [feature_dim])
            all_items = [_struct_to_numeric_list(struct, feature_order) for struct in df[col_to_tensor]]
            tensor = torch.tensor(all_items, dtype=torch.float32)
        return tensor


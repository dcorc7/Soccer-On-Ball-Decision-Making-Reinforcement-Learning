import logging
import os

import numpy as np
import polars as pl
import pickle as pkl

from modeling.win_probability_reward import WinProbabilityRewardModel


def generate_rewards(model_dir, df: pl.LazyFrame, save_df: bool = True, reward_type: str = 'wp') -> pl.LazyFrame:
        """
        Generate reward predictions based on game states.
        """
        """Generate reward predictions based on game states."""

        logging.basicConfig(
            level=logging.INFO,  # Set the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",  # Log message format
            datefmt="%Y-%m-%d %H:%M:%S",  # Date format
        )

        # Create a logger instance
        logger = logging.getLogger(__name__)

        logger.info("Generating reward predictions...")

        if reward_type == 'pxt':
            df_with_preds = df.rename({'pxt_team': 'reward'})
        else:

            reward_model_instance = WinProbabilityRewardModel()
            reward_df = reward_model_instance.load_and_preprocess_data().drop('match_result').collect()

            if not os.path.isdir(model_dir):
                raise FileNotFoundError(f"Model directory {model_dir} does not exist. Please train the model first.")

            # Load in the trained model and preprocessing pipeline
            model_type = model_dir.split("/")[-1].replace('_reward', '')
            final_bool = 'final_' if os.path.isdir(os.path.join('data', 'models', 'wp_reward_model', f'final_{model_type}_reward')) else ''
            model_dir = model_dir.replace(f"{model_type}_reward", f"{final_bool}{model_type}_reward")
            with open(os.path.join(model_dir, f"{final_bool}{model_type}_reward_model.pkl"), "rb") as f:
                reward_model = pkl.load(f)
            with open(os.path.join(model_dir, f"pipeline_{final_bool}{model_type}.pkl"), "rb") as f:
                model_pipeline = pkl.load(f)


            X = np.asarray(model_pipeline.transform(reward_df.drop('event_id').to_pandas()), dtype=float)
            predictions = reward_model.predict_proba(X)
            predictions_df = pl.DataFrame(predictions, schema=['prob_draw', 'prob_loss', 'prob_win'])
            predictions_df = pl.concat([predictions_df, reward_df.select('total_rp_diff', 'event_num_in_game', 'event_id')], how='horizontal')

            # Align the df with the predictions -- this is clunky but works
            df = df.sort(['match_id', 'event_num_in_game'])

            df_with_preds = (
                df.join(predictions_df.select(['event_id', 'prob_win', 'prob_draw', 'prob_loss', 'total_rp_diff']), on=['event_id'], how='left')
                .with_columns(
                    (((pl.col("prob_win") * 3) + pl.col("prob_draw")).alias('exp_pts'))
                )
                # Forward fill exp_pts within each team, but only for valid actions
                .with_columns(
                    pl.when(
                        (pl.col('start_adj_x') != -999) & (pl.col('start_adj_y') != -999)
                    ).then(pl.col('exp_pts'))
                    .otherwise(None)
                    .forward_fill()
                    .over(['match_id', 'team_id'])
                    .alias('last_valid_exp_pts')
                )
                # Use last_valid_exp_pts for invalid actions, otherwise use exp_pts
                .with_columns(
                    pl.when(
                        (pl.col('start_adj_x') == -999) | (pl.col('start_adj_y') == -999)
                    ).then(pl.col('last_valid_exp_pts'))
                    .otherwise(pl.col('exp_pts'))
                    .alias('exp_pts')
                )
                # Calculate reward using original logic with team_id checks
                .with_columns(
                    pl.when(pl.col('team_id').shift(-1).over('match_id') == -999)
                    .then(-999)
                    .when(pl.col('team_id').shift(-1).over('match_id') == pl.col('team_id'))
                    .then(pl.col('exp_pts').shift(-1) - pl.col('exp_pts'))
                    .otherwise((3 - pl.col('exp_pts').shift(-1)) - (pl.col('exp_pts')))
                    .alias('reward')
                )
                .drop('last_valid_exp_pts')
            )

        # Accumulate the rewards within each active sequence
        df_with_preds = (
            df_with_preds
            .with_columns([
                # Create a marker for when accumulation should start (active or sequence_starter)
                pl.when(
                    pl.col('action_passivity').is_in(['active', 'sequence_starter'])
                )
                .then(pl.lit(1))
                .otherwise(pl.lit(0))
                .alias('accumulation_start')
            ])
            .with_columns([
                # Create accumulation groups by cumulative sum of starts within each match
                pl.col('accumulation_start')
                .cum_sum()
                .over('match_id')
                .alias('accumulation_group')
            ])
            .with_columns([
                # Sum rewards within each accumulation group
                pl.when(
                    pl.col('action_passivity').is_in(['active', 'sequence_starter'])
                )
                .then(
                    pl.col('reward').sum().over(['match_id', 'accumulation_group'])
                )
                .otherwise(pl.lit(0))
                .alias('accumulated_reward')
            ])
            .rename({'reward': 'ind_action_reward'})
            .rename({'accumulated_reward': 'reward'})
            .drop(['accumulation_start', 'accumulation_group'])
)

        if save_df:
            df_with_preds.write_parquet(f'data/cleaned_data/master_epl_dataset_{reward_type}_reward.parquet')
        
        return df_with_preds
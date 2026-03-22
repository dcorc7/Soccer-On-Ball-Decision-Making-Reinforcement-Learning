import argparse

from datasets.sequenced_dataset import EncoderSequentizer
from datasets.master_dataset import MasterDatasetBuilder
from datasets.player_ratings import PlayerRatingBuilder
from datasets.on_field_players import build_on_field_players
from datasets.utils import generate_rewards


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build Datasets for ImpectEPLData Project"
    )
    parser.add_argument(
        "--build_ratings",
        action="store_true",
        help="Flag to build the player ratings dataset",
    )
    parser.add_argument(
        "--on_field_players",
        action="store_true",
        help="Flag to build the on-field players dataset",
    )
    parser.add_argument(
        "--build_master",
        action="store_true",
        help="Flag to build the master dataset",
    )
    parser.add_argument(
        "--build_sequenced",
        action="store_true",
        help="Flag to build the sequenced dataset",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=['logistic_regression', 'random_forest', 'ada_boost', 'mlp', 'knn'],
        default='random_forest',
        help="Type of reward model to use for generating rewards in the master dataset",
    )
    parser.add_argument(
        '--reward_type',
        type=str,
        choices=['wp', 'pxt'],
        default='wp',
        help="Type of reward to generate and attach to the master dataset",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.on_field_players:
        build_on_field_players()

    # Build Player Ratings Dataset if flag is set
    if args.build_ratings:
        ratings_builder = PlayerRatingBuilder()
        ratings_builder.build()
    
    # Build Master Dataset if flag is set
    if args.build_master:
        master_builder = MasterDatasetBuilder()
        master_df = master_builder.build()

        # Attach the rewards to the master dataset
        master_df_with_rewards = generate_rewards(
            model_dir=f"data/models/wp_reward_model/{args.model_type}_reward",
            df=master_df,
            reward_type=args.reward_type,
            save_df=True
        )

    # Build Sequenced Dataset if flag is set
    if args.build_sequenced:
        sequentizer = EncoderSequentizer(df=master_df_with_rewards, reward_type=args.reward_type, decoder_context_length=30, pad_value="PAD")
        sequentizer.build_sequenced_dataset()

import logging
import os
import polars as pl
import pickle as pkl
from datetime import date
from datasets.data_cleaner_config import DataCleanerConfig


class MasterDatasetBuilder(DataCleanerConfig):
    """
    Builder class for constructing the master EPL dataset from raw data files.
    Modularizes the pipeline into logical methods for clarity and reusability.
    """

    def __init__(
        self,
        raw_data_dir: str = "data/raw_data",
        output_dir: str = "data/cleaned_data",
        output_filename: str = "master_epl_dataset.parquet",
        reward_model_dir: str = 'data/models/wp_reward_model/random_forest_reward'
    ):
        super().__init__()
        self.raw_data_dir = raw_data_dir
        self.output_dir = output_dir
        self.output_filename = output_filename
        self.output_path = os.path.join(output_dir, output_filename)
        self.logger = logging.getLogger(__name__)
        self.df = None

        # Load reward model and pipeline
        if not os.path.isdir(reward_model_dir):
            raise FileNotFoundError(
                f"Reward model directory not found at {reward_model_dir}. Please ensure the reward model is trained and available."
            )
        reward_model_type = reward_model_dir.split('/')[-1].replace('_reward', '')
        with open(os.path.join(reward_model_dir, f'{reward_model_type}_reward_model.pkl'), 'rb') as f:
            self.reward_model = pkl.load(f)
        with open(os.path.join(reward_model_dir, f'pipeline_{reward_model_type}.pkl'), 'rb') as f:
            self.reward_pipeline = pkl.load(f)

    # ---------------------------
    # Data Loading Methods
    # ---------------------------

    def _load_player_seasons(self) -> pl.LazyFrame:
        """Load and clean player season data."""
        return (
            pl.scan_csv(f"{self.raw_data_dir}/epl_impect_player_seasons.csv")
            .select(
                [
                    "impect_id",
                    "iteration_id",
                    "birth_date",
                    "common_name",
                    "leg",
                ]
            )
            .with_columns(
                [
                    pl.col("birth_date")
                    .str.strptime(pl.Date, "%m/%d/%y", strict=False)
                    .alias("birth_date"),
                    (pl.col("impect_id").cast(pl.Float64)).alias("impect_id"),
                ]
            )
            .rename({"impect_id": "player_id", "iteration_id": "season_id"})
            .with_columns(
                pl.col("season_id").replace_strict(
                    {1014: 2025, 744: 2024}, default=pl.col("season_id")
                )
            )
        )

    def _load_player_ratings(self) -> pl.LazyFrame:
        """Load and clean player ratings data."""

        # Wrap in try-except to as this file needs to be created in advance
        try:
            return (
                pl.scan_csv(f"{self.raw_data_dir}/player_ratings_merged.csv")
                .select(
                    [
                        "impect_id",
                        'Overall',
                        'Shooting',
                        'Passing',
                        'Dribbling',
                        'Defending',
                        'Physicality',
                        'Interceptions',
                        'GK',
                    ]
                )
                .with_columns(
                    (pl.col("impect_id").cast(pl.Float64)).alias("player_id")
                )
                .drop("impect_id")
                .group_by(["player_id"]).agg(pl.all().mean())
            )

        except FileNotFoundError:
            raise FileNotFoundError(
                "Player ratings dataset not found at data/raw_data/merged_players_names.csv. Please build via datasets runner in scripts/build_datasets.py."
            )
    
    def _load_team_ratings(self) -> pl.LazyFrame:
        """Load and clean team ratings data."""

        # Wrap in try-except to as this file needs to be created in advance
        try:
            return (
                pl.scan_csv(f"{self.raw_data_dir}/fifa_team_ratings.csv")
                .select(
                    [
                        "team_id",
                        "attacking_rating",
                        "defending_rating"
                    ]
                )
                .rename({"attacking_rating": "team_attacking_rating",
                         "defending_rating": "team_defending_rating"})
                .with_columns(
                    (pl.col("team_id").cast(pl.Float64)).alias("team_id")
            )
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                "Team ratings dataset not found at data/raw_data/team_ratings.csv. Please build via datasets runner in scripts/build_datasets.py."
            )

    def _load_team_seasons(self) -> pl.LazyFrame:
        """Load and clean team season data."""
        return (
            pl.scan_csv(f"{self.raw_data_dir}/epl_impect_team_seasons.csv")
            .select(
                [
                    "impect_id",
                    "iteration_id",
                    "name",
                ]
            )
            .rename(
                {
                    "impect_id": "team_id",
                    "name": "team_name",
                    "iteration_id": "season_id",
                }
            )
            .with_columns((pl.col("team_id").cast(pl.Float64)).alias("team_id"))
        )

    def _load_matches(self) -> pl.LazyFrame:
        """Load and clean match data."""
        return (
            pl.scan_csv(f"{self.raw_data_dir}/epl_impect_matches.csv")
            .select(
                [
                    "impect_id",
                    "scheduled_date",
                    "home_team_id",
                    "away_team_id",
                    "match_day_index",
                ]
            )
            .with_columns(
                (
                    pl.col("scheduled_date")
                    .str.split(" ")
                    .list.get(0)
                    .str.strptime(pl.Date, "%m/%d/%y")
                    .alias("scheduled_date")
                ),
            )
            .rename({"impect_id": "match_id"})
        )

    def _load_lineups(self) -> pl.LazyFrame:
        """Load and clean lineup data."""
        return (
            pl.scan_csv(f"{self.raw_data_dir}/epl_impect_match_lineups.csv")
            .select(
                [
                    "match_id",
                    "team_id",
                    "player_id",
                    "position",
                    "position_side",
                    "game_time_in_sec",
                    "is_starter",
                ]
            )
            .rename(
                {
                    "position": "player_position",
                    "position_side": "player_position_side",
                    "game_time_in_sec": "player_enterance_time_sec",
                    "is_starter": "entered_as_starter",
                }
            )
            .with_columns(
                pl.col("player_id").cast(pl.Float64).alias("player_id"),
                pl.col("match_id").cast(pl.Int64).alias("match_id"),
                pl.col("team_id").cast(pl.Float64).alias("team_id"),
            )
            .group_by(["match_id", "player_id"])
            .agg(pl.all().first())
        )

    def _load_events(self) -> pl.LazyFrame:
        """Load and clean event data from both seasons."""
        return (
            pl.concat(
                [
                    pl.scan_parquet(
                        f"{self.raw_data_dir}/epl_impect_events_23-24.parquet"
                    ),
                    pl.scan_parquet(
                        f"{self.raw_data_dir}/epl_impect_events_24-25.parquet"
                    ),
                ]
            )
            .drop(
                # Raw coordinates -- use adjusted coordinates instead
                "start_x",
                "start_y",
                "end_x",
                "end_y",
                # Opponent packing features
                "start_packing_zone",
                "end_packing_zone",
                "distance_to_opponent",
                # Other player location features
                "pass_receiver_player_id",
                "pressing_player_id",
                "duel_player_id",
                "fouled_player_id",
                "pass_receiver_type",
                # Ball/player location that cannot be realistically generated
                "shot_target_y",
                "shot_target_z",
                "duel_type",
                "body_part",
                # Granular features requiring sub-models
                "result",
                "attacking_team_id",
                "duration",
                #"pxt_team",
                "pxt_opponent",
                # Redundant features
                "pass_distance",
                "pass_angle",
                "distance_to_goal",
                "period_id",
            )
            .rename({"index": "event_num_in_game"})
            .with_columns(
                pl.col("iteration_id")
                .replace_strict({1014: 2025, 744: 2024}, default=pl.col("iteration_id"))
                .alias("season_id")
            )
            .drop("game_clock", "iteration_id")
        )
    
    def _load_on_field_players(self) -> pl.LazyFrame:
        """Load events with the on-field players"""
        return pl.scan_csv('data/raw_data/events_with_full_lineups.csv')
           
    # ---------------------------
    # Join Methods
    # ---------------------------

    def _join_datasets(self, events: pl.LazyFrame) -> pl.LazyFrame:
        """Join events with match, lineup, team, and player data."""
        self.logger.info("Joining datasets...")

        player_seasons = self._load_player_seasons()
        team_seasons = self._load_team_seasons()
        matches = self._load_matches()
        lineups = self._load_lineups()
        player_ratings = self._load_player_ratings()
        team_ratings = self._load_team_ratings()
        current_players = self._load_on_field_players()
        
        base_df = (
            events.join(matches, on="match_id", how="left")
            .join(lineups, on=["match_id", "player_id"], how="left")
            .join(team_seasons, on=["team_id", "season_id"], how="left")
            .join(player_seasons, left_on=["player_id", "season_id"], right_on=["player_id", "season_id"], how="left")
            .join(player_ratings, on="player_id", how="left")
            .join(team_ratings, on="team_id", how="left")
            .with_columns(
                [
                    (
                        (
                            pl.col("scheduled_date").cast(pl.Int32)
                            - pl.col("birth_date").cast(pl.Int32)
                        )
                        / 325.25
                    ).alias("player_age_years"),
                    (pl.col("pressure").cast(pl.Utf8)).alias("pressure"),
                ]
            )
            .drop(
                "team_id_right",
                "player_position_right",
                "team_name",
                "entered_as_starter",
                "player_enterance_time_sec",
            )
            .with_columns(
                pl.when(pl.col("team_id") == pl.col("home_team_id"))
                .then(pl.col("away_team_id"))
                .otherwise(pl.col("home_team_id"))
                .alias("opponent_team_id")
            )
            .join(team_ratings.rename({"team_id": "opponent_team_id",
                                       "team_attacking_rating": "opponent_attacking_rating",
                                       "team_defending_rating": "opponent_defending_rating"})
                              .with_columns(pl.col("opponent_team_id").cast(pl.Int64).alias("opponent_team_id")),
                  on="opponent_team_id", how="left")
            .join_asof(
                current_players.rename({'team_id':'opponent_team_id'}).with_columns(
                    pl.col('opponent_team_id').cast(pl.Int64).alias('opponent_team_id')
                ).sort("event_id"),
                left_on="event_id",
                right_on="event_id",
                by=["match_id", "opponent_team_id"],
                strategy="forward"
            )
            .with_columns(
                pl.when(pl.col("action_type").is_in(self.ACTIVE_ACTIONS))
                .then(pl.lit('active'))
                .when(pl.col("action_type").is_in(self.PASSIVE_ACTIONS))
                .then(pl.lit('passive'))
                .when(pl.col('action_type').is_in(self.SEQUENCE_STARTERS))
                .then(pl.lit('sequence_starter'))
                .when(pl.col('action_type').is_in(self.SEQUENCE_ENDERS))
                .then(pl.lit('sequence_ender'))
                .otherwise(pl.lit('UNK'))
                .alias("action_passivity")
            )
        )

        base_df = base_df.with_columns([
            pl.col(pos).cast(pl.Int64).alias(pos) for pos in self.ALL_POSITIONS
        ])

        logging.info("Joining player ratings for all on-field positions...")
                
        for pos in self.ALL_POSITIONS:
            base_df = base_df.join(
                player_ratings.rename({col: f"{col}_{pos}_rating" for col in player_ratings.columns if col != "player_id"}).with_columns(pl.col('player_id').cast(pl.Int64).alias('player_id')),
                left_on=pos,
                right_on="player_id",
                how="left"
            )

        # Drop all positional conflicting ratings
        for position in self.ALL_POSITIONS:
            if position != "CENTRE_GOALKEEPER":
                base_df = base_df.drop([f"Shooting_{position}_rating", f"Passing_{position}_rating",
                                        f"Dribbling_{position}_rating", f"GK_{position}_rating",
                                        f"Physicality_{position}_rating", f"Interceptions_{position}_rating"])

        for metric in ['Overall', 'Shooting', 'Passing', 'Dribbling', 'Defending', 'Physicality', 'Interceptions']:
            base_df = base_df.drop([f"{metric}_CENTRE_GOALKEEPER_rating"])

        base_df = base_df.drop('GK', 'Defending', 'Interceptions')

        # To differentiate each of the player metrics' nulls between attaching to a present but missing player, and there being
        # no player in that position at all, fill nulls row-wise with 'EMPTY' when the position is null.
        for metric in ['Overall', 'Defending', 'Physicality', 'Interceptions']:
            for pos in self.ALL_POSITIONS:
                col_name = f"{metric}_{pos}_rating"
                if col_name in base_df.columns:
                    # Fill nulls only for present players, leave "EMPTY_POS" for no player
                    base_df = base_df.with_columns([
                        pl.when(pl.col(pos).is_null())
                        .then(pl.lit("EMPTY_POS"))
                        .otherwise(
                            pl.col(col_name).fill_null(pl.col(col_name).mean())
                        )
                        .alias(col_name)
                    ])

        # Fill nulls for the main event player
        for col in ['Overall', 'Shooting', 'Passing', 'Dribbling', 'Physicality', 'team_attacking_rating', 'team_defending_rating', "GK_CENTRE_GOALKEEPER_rating"]:
            base_df = base_df.with_columns([
                pl.col(col).fill_null(pl.col(col).mean()).alias(col)
            ])

        # Finally, drop all position columns now that ratings are joined
        base_df = base_df.drop([pos for pos in self.ALL_POSITIONS])

        return base_df



    # ---------------------------
    # Action Correction Methods
    # ---------------------------

    def _apply_action_type_corrections(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Merge similar action types (GK_CATCH/GK_SAVE -> GK_CONTROL, SECOND_YELLOW -> RED_CARD)."""
        self.logger.info("Applying action type corrections...")

        return df.with_columns(
            pl.when(pl.col("action_type").is_in(["GK_CATCH", "GK_SAVE"]))
            .then(pl.lit("GK_CONTROL"))
            .when(pl.col("action_type") == "SECOND_YELLOW_CARD")
            .then(pl.lit("RED_CARD"))
            .otherwise(pl.col("action_type"))
            .alias("action_type")
        )

    def _apply_action_corrections(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Correct action_type and action based on contextual rules."""
        self.logger.info("Applying action corrections...")

        return df.with_columns(
            [
                # Corrected action_type
                pl.when(
                    (pl.col("action_type") == "BLOCK") & (pl.col("action") == "SAVE")
                )
                .then(pl.lit("GK_SAVE"))
                .when(
                    (pl.col("action_type") == "RECEPTION")
                    & (pl.col("action") == "THROW_IN")
                )
                .then(pl.lit("THROW_IN"))
                .when(
                    (pl.col("action_type") == "SHOT") & (pl.col("action") == "CORNER")
                )
                .then(pl.lit("CORNER"))
                .otherwise(pl.col("action_type"))
                .alias("action_type_new"),
                # Corrected action
                pl.when(
                    (pl.col("action_type") == "BLOCK") & (pl.col("action") == "DRIBBLE")
                )
                .then(pl.lit("BLOCK"))
                .when(
                    (pl.col("action_type") == "LOOSE_BALL_REGAIN")
                    & (pl.col("action") == "HEADER")
                )
                .then(pl.lit("LOOSE_BALL_REGAIN_HEADER"))
                .when(
                    (pl.col("action_type") == "PASS") & (pl.col("action") == "HEADER")
                )
                .then(pl.lit("PASS_HEADER"))
                .when(
                    (pl.col("action_type") == "RECEPTION")
                    & (pl.col("action") == "HEADER")
                )
                .then(pl.lit("RECEPTION_HEADER"))
                .when(
                    (pl.col("action_type") == "SHOT") & (pl.col("action") == "HEADER")
                )
                .then(pl.lit("HEADER_SHOT"))
                .otherwise(pl.col("action"))
                .alias("action_new"),
            ]
        )

    # ---------------------------
    # Null Filling Methods
    # ---------------------------

    def _fill_categorical_nulls(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Fill categorical columns with 'UNK' and date columns with sentinel."""
        self.logger.info("Filling categorical nulls...")

        return df.with_columns(
            [
                pl.col("start_lane").fill_null("UNK").alias("start_lane"),
                pl.col("end_lane").fill_null("UNK").alias("end_lane"),
                pl.col("start_pitch_position")
                .fill_null("UNK")
                .alias("start_pitch_position"),
                pl.col("end_pitch_position")
                .fill_null("UNK")
                .alias("end_pitch_position"),
                pl.col("phase").fill_null("UNK").alias("phase"),
                #pl.col("pressure").fill_null("UNK").alias("pressure"),
                pl.col("player_position").fill_null("UNK").alias("player_position"),
                pl.col("player_position_side")
                .fill_null("UNK")
                .alias("player_position_side"),
                pl.col("common_name").fill_null("UNK").alias("common_name"),
                pl.col("leg").fill_null("UNK").alias("leg"),
                pl.col("birth_date").fill_null(date(9999, 1, 1)).alias("birth_date"),
                pl.col("player_age_years").fill_null(27).alias("player_age_years"), #
            ]
        )

    def _create_coordinate_helpers(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Create helper columns for coordinate imputation (free kick, throw-in, foul locations)."""
        self.logger.info("Creating coordinate helpers...")

        return df.with_columns(
            [
                # Free kick coordinate helpers (backward-filled)
                pl.when(pl.col("action_type") == "FREE_KICK")
                .then(pl.col("start_adj_x"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("free_kick_x"),
                pl.when(pl.col("action_type") == "FREE_KICK")
                .then(pl.col("start_adj_y"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("free_kick_y"),
                # Throw-in coordinate helpers (backward-filled from end coords)
                pl.when(pl.col("action_type") == "THROW_IN")
                .then(pl.col("start_adj_x"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("throw_in_x"),
                pl.when(pl.col("action_type") == "THROW_IN")
                .then(pl.col("start_adj_y"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("throw_in_y"),
                # Foul coordinate helpers (forward-filled from end coords)
                pl.when(pl.col("action_type") == "FOUL")
                .then(pl.col("start_adj_x"))
                .otherwise(None)
                .forward_fill()
                .over("match_id")
                .alias("foul_x"),
                pl.when(pl.col("action_type") == "FOUL")
                .then(pl.col("start_adj_y"))
                .otherwise(None)
                .forward_fill()
                .over("match_id")
                .alias("foul_y"),
            ]
        )

    def _fill_end_coordinates(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Fill missing end_adj_x and end_adj_y using complex context-aware rules."""
        self.logger.info("Filling end coordinates...")

        return df.with_columns(
            [
                (
                    pl.when(
                        (
                            pl.col("action_type").is_in(
                                [
                                    "RECEPTION",
                                    "LOOSE_BALL_REGAIN",
                                    "OUT",
                                    "INTERCEPTION",
                                    "BLOCK",
                                    "GROUND_DUEL",
                                    "GK_CATCH",
                                    "GK_SAVE",
                                ]
                            )
                        )
                        & pl.col("end_adj_x").is_null()
                    )
                    .then(pl.col("start_adj_x"))
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("end_adj_x").is_null()
                        & (
                            (pl.col("action_type").shift(-1) == "FREE_KICK")
                            | (pl.col("action_type").shift(-2) == "FREE_KICK")
                        )
                    )
                    .then(
                        pl.col("free_kick_x")
                        * pl.when(
                            pl.col("team_id")
                            == pl.col("team_id").shift(1).over("match_id")
                        )
                        .then(pl.lit(1))
                        .otherwise(pl.lit(-1))
                    )
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("end_adj_x").is_null()
                        & (pl.col("action_type").shift(-1) != "FREE_KICK")
                        & (pl.col("action_type").shift(-2) != "FREE_KICK")
                    )
                    .then(pl.col("start_adj_x").backward_fill())
                    .when(
                        (pl.col("action_type") == "DRIBBLE")
                        & pl.col("end_adj_x").is_null()
                    )
                    .then(pl.col("start_adj_x").shift(-1).backward_fill() * -1)
                    .when(
                        (pl.col("action_type") == "PASS")
                        & pl.col("end_adj_x").is_null()
                        & (pl.col("action_type").shift(-1) == "OUT")
                    )
                    .then(pl.col("start_adj_x").backward_fill())
                    .when(
                        (pl.col("action_type") == "PASS")
                        & pl.col("end_adj_x").is_null()
                        & (pl.col("action_type").shift(-1) == "FOUL")
                    )
                    .then(pl.col("free_kick_x"))
                    .when(
                        (pl.col("action_type") == "PASS")
                        & pl.col("end_adj_x").is_null()
                        & ~(pl.col("action_type").shift(-1).is_in(["FOUL", "OUT"]))
                    )
                    .then(pl.lit(-999))
                    .when(
                        (pl.col("action_type") == "OFFSIDE")
                        & pl.col("end_adj_x").is_null()
                        & pl.col("start_adj_x").is_not_null()
                    )
                    .then(pl.col("start_adj_x"))
                    .when(
                        (pl.col("action_type") == "OFFSIDE")
                        & pl.col("end_adj_x").is_null()
                        & pl.col("start_adj_x").is_null()
                        & (pl.col("action_type").shift(-1) == "FREE_KICK")
                    )
                    .then(pl.col("start_adj_x").shift(-1).backward_fill())
                    .when(
                        (pl.col("action_type") == "OFFSIDE")
                        & pl.col("end_adj_x").is_null()
                        & pl.col("start_adj_x").is_null()
                        & (pl.col("action_type").shift(-1) != "FREE_KICK")
                    )
                    .then(pl.lit(-999))
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("end_adj_x").is_null()
                        & pl.col("start_adj_x").is_not_null()
                    )
                    .then(pl.col("start_adj_x"))
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("end_adj_x").is_null()
                        & pl.col("start_adj_x").is_null()
                        & (pl.col("action_type").shift(1) == "SHOT")
                    )
                    .then(pl.col("end_adj_x").forward_fill())
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("end_adj_x").is_null()
                        & pl.col("start_adj_x").is_null()
                        & (pl.col("action_type").shift(1) != "SHOT")
                    )
                    .then(pl.lit(-999))
                    .when(
                        pl.col("action_type").is_in(
                            ["FINAL_WHISTLE", "REFEREE_INTERCEPTION", "NO_VIDEO"]
                        )
                        & pl.col("end_adj_x").is_null()
                    )
                    .then(pl.lit(-999))
                    .when(
                        pl.col("action_type").is_in(
                            ["YELLOW_CARD", "RED_CARD", "SECOND_YELLOW_CARD"]
                        )
                        & pl.col("end_adj_x").is_null()
                    )
                    .then(pl.col("foul_x"))
                    .when(
                        (pl.col("action_type") == "CLEARANCE")
                        & pl.col("end_adj_x").is_null()
                    )
                    .then(pl.col("start_adj_x").shift(-1).backward_fill())
                    .when(
                        pl.col("action_type").is_in(
                            [
                                "FREE_KICK",
                                "KICK_OFF",
                                "THROW_IN",
                                "GOAL_KICK",
                                "CORNER",
                                "SHOT",
                            ]
                        )
                        & pl.col("end_adj_x").is_null()
                        & (
                            ~(pl.col("action_type").shift(-1) == "FREE_KICK")
                            | ~(pl.col("action_type").shift(-2) == "FREE_KICK")
                            | ~(pl.col("action_type").shift(-3) == "FREE_KICK")
                        )
                    )
                    .then(pl.col("start_adj_x").shift(-1).backward_fill())
                    .when(
                        (pl.col("action_type") == "SHOT")
                        & pl.col("end_adj_x").is_null()
                        & (pl.col("action_type").shift(-1) == "OUT")
                    )
                    .then(pl.col("throw_in_x"))
                    .when(
                        (pl.col("action_type") == "SHOT")
                        & pl.col("end_adj_x").is_null()
                        & ~(pl.col("action_type").shift(-1).is_in(["OUT", "FREE_KICK"]))
                        & (pl.col("action_type").shift(-2) != "FREE_KICK")
                        & (pl.col("action_type").shift(-3) != "FREE_KICK")
                    )
                    .then(pl.lit(-999))
                    .otherwise(pl.col("end_adj_x"))
                )
                .alias("end_adj_x_filled")
                .fill_null(pl.lit(-999)),
                (
                    pl.when(
                        (
                            pl.col("action_type").is_in(
                                [
                                    "RECEPTION",
                                    "LOOSE_BALL_REGAIN",
                                    "OUT",
                                    "INTERCEPTION",
                                    "BLOCK",
                                    "GROUND_DUEL",
                                    "GK_CATCH",
                                    "GK_SAVE",
                                ]
                            )
                        )
                        & pl.col("end_adj_y").is_null()
                    )
                    .then(pl.col("start_adj_y"))
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("end_adj_y").is_null()
                        & (
                            (pl.col("action_type").shift(-1) == "FREE_KICK")
                            | (pl.col("action_type").shift(-2) == "FREE_KICK")
                        )
                    )
                    .then(
                        pl.col("free_kick_y")
                        * pl.when(
                            pl.col("team_id")
                            == pl.col("team_id").shift(1).over("match_id")
                        )
                        .then(pl.lit(1))
                        .otherwise(pl.lit(-1))
                    )
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("end_adj_y").is_null()
                        & (pl.col("action_type").shift(-1) != "FREE_KICK")
                        & (pl.col("action_type").shift(-2) != "FREE_KICK")
                    )
                    .then(pl.col("start_adj_y").backward_fill())
                    .when(
                        (pl.col("action_type") == "DRIBBLE")
                        & pl.col("end_adj_y").is_null()
                    )
                    .then(pl.col("start_adj_y").shift(-1).backward_fill() * -1)
                    .when(
                        (pl.col("action_type") == "PASS")
                        & pl.col("end_adj_y").is_null()
                        & (pl.col("action_type").shift(-1) == "OUT")
                    )
                    .then(pl.col("start_adj_y").backward_fill())
                    .when(
                        (pl.col("action_type") == "PASS")
                        & pl.col("end_adj_y").is_null()
                        & (pl.col("action_type").shift(-1) == "FOUL")
                    )
                    .then(pl.col("free_kick_y"))
                    .when(
                        (pl.col("action_type") == "PASS")
                        & pl.col("end_adj_y").is_null()
                        & ~(pl.col("action_type").shift(-1).is_in(["FOUL", "OUT"]))
                    )
                    .then(pl.lit(-999))
                    .when(
                        (pl.col("action_type") == "OFFSIDE")
                        & pl.col("end_adj_y").is_null()
                        & pl.col("start_adj_y").is_not_null()
                    )
                    .then(pl.col("start_adj_y"))
                    .when(
                        (pl.col("action_type") == "OFFSIDE")
                        & pl.col("end_adj_y").is_null()
                        & pl.col("start_adj_y").is_null()
                        & (pl.col("action_type").shift(-1) == "FREE_KICK")
                    )
                    .then(pl.col("start_adj_y").shift(-1).backward_fill())
                    .when(
                        (pl.col("action_type") == "OFFSIDE")
                        & pl.col("end_adj_y").is_null()
                        & pl.col("start_adj_y").is_null()
                        & (pl.col("action_type").shift(-1) != "FREE_KICK")
                    )
                    .then(pl.lit(-999))
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("end_adj_y").is_null()
                        & pl.col("start_adj_y").is_not_null()
                    )
                    .then(pl.col("start_adj_y"))
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("end_adj_y").is_null()
                        & pl.col("start_adj_y").is_null()
                        & (pl.col("action_type").shift(1) == "SHOT")
                    )
                    .then(pl.col("end_adj_y").forward_fill())
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("end_adj_y").is_null()
                        & pl.col("start_adj_y").is_null()
                        & (pl.col("action_type").shift(1) != "SHOT")
                    )
                    .then(pl.lit(-999))
                    .when(
                        pl.col("action_type").is_in(
                            ["FINAL_WHISTLE", "REFEREE_INTERCEPTION", "NO_VIDEO"]
                        )
                        & pl.col("end_adj_y").is_null()
                    )
                    .then(pl.lit(-999))
                    .when(
                        pl.col("action_type").is_in(
                            ["YELLOW_CARD", "RED_CARD", "SECOND_YELLOW_CARD"]
                        )
                        & pl.col("end_adj_y").is_null()
                    )
                    .then(pl.col("foul_y"))
                    .when(
                        (pl.col("action_type") == "CLEARANCE")
                        & pl.col("end_adj_y").is_null()
                    )
                    .then(pl.col("start_adj_y").shift(-1).backward_fill())
                    .when(
                        pl.col("action_type").is_in(
                            [
                                "FREE_KICK",
                                "KICK_OFF",
                                "THROW_IN",
                                "GOAL_KICK",
                                "CORNER",
                                "SHOT",
                            ]
                        )
                        & pl.col("end_adj_y").is_null()
                        & (
                            ~(pl.col("action_type").shift(-1) == "FREE_KICK")
                            | ~(pl.col("action_type").shift(-2) == "FREE_KICK")
                            | ~(pl.col("action_type").shift(-3) == "FREE_KICK")
                        )
                    )
                    .then(pl.col("start_adj_y").shift(-1).backward_fill())
                    .when(
                        (pl.col("action_type") == "SHOT")
                        & pl.col("end_adj_y").is_null()
                        & (pl.col("action_type").shift(-1) == "OUT")
                    )
                    .then(pl.col("throw_in_y"))
                    .when(
                        (pl.col("action_type") == "SHOT")
                        & pl.col("end_adj_y").is_null()
                        & ~(pl.col("action_type").shift(-1).is_in(["OUT", "FREE_KICK"]))
                        & (pl.col("action_type").shift(-2) != "FREE_KICK")
                        & (pl.col("action_type").shift(-3) != "FREE_KICK")
                    )
                    .then(pl.lit(-999))
                    .otherwise(pl.col("end_adj_y"))
                )
                .alias("end_adj_y_filled")
                .fill_null(pl.lit(-999)),
            ]
        )

    def _replace_end_coordinates(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Replace original end_adj coordinates with filled versions and drop helpers."""
        return (
            df.drop(["action_type", "action", "end_adj_x", "end_adj_y"])
            .with_columns(
                [
                    pl.col("action_type_new").alias("action_type"),
                    pl.col("action_new").alias("action"),
                    pl.col("end_adj_x_filled").alias("end_adj_x"),
                    pl.col("end_adj_y_filled").alias("end_adj_y"),
                ]
            )
            .drop(
                [
                    "free_kick_x",
                    "free_kick_y",
                    "throw_in_x",
                    "throw_in_y",
                    "foul_x",
                    "foul_y",
                    "action_type_new",
                    "action_new",
                    "end_adj_x_filled",
                    "end_adj_y_filled",
                ]
            )
        )

    def _fill_start_coordinates(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Fill missing start_adj_x and start_adj_y coordinates using filled end coords."""
        self.logger.info("Filling start coordinates...")

        # Create helpers based on filled end coordinates
        df_with_helpers = df.with_columns(
            [
                pl.when(pl.col("action_type") == "FREE_KICK")
                .then(pl.col("start_adj_x"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("free_kick_x"),
                pl.when(pl.col("action_type") == "FREE_KICK")
                .then(pl.col("start_adj_y"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("free_kick_y"),
                pl.when(pl.col("action_type") == "THROW_IN")
                .then(pl.col("end_adj_x"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("throw_in_x"),
                pl.when(pl.col("action_type") == "THROW_IN")
                .then(pl.col("end_adj_y"))
                .otherwise(None)
                .backward_fill()
                .over("match_id")
                .alias("throw_in_y"),
                pl.when(pl.col("action_type") == "FOUL")
                .then(pl.col("end_adj_x"))
                .otherwise(None)
                .forward_fill()
                .over("match_id")
                .alias("foul_x"),
                pl.when(pl.col("action_type") == "FOUL")
                .then(pl.col("end_adj_y"))
                .otherwise(None)
                .forward_fill()
                .over("match_id")
                .alias("foul_y"),
            ]
        )

        # Fill start coordinates using complex context rules
        df_filled = df_with_helpers.with_columns(
            [
                (
                    pl.when(
                        (
                            pl.col("action_type").is_in(
                                [
                                    "RECEPTION",
                                    "LOOSE_BALL_REGAIN",
                                    "OUT",
                                    "INTERCEPTION",
                                    "BLOCK",
                                    "GROUND_DUEL",
                                    "GK_CATCH",
                                    "GK_SAVE",
                                    "OFFSIDE",
                                ]
                            )
                        )
                        & pl.col("start_adj_x").is_null()
                    )
                    .then(pl.col("end_adj_x").shift(1))
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("start_adj_x").is_null()
                        & (
                            (pl.col("action_type").shift(-1) == "FREE_KICK")
                            | (pl.col("action_type").shift(-2) == "FREE_KICK")
                        )
                    )
                    .then(
                        pl.col("free_kick_x")
                        * pl.when(
                            pl.col("team_id")
                            == pl.col("team_id").shift(1).over("match_id")
                        )
                        .then(pl.lit(1))
                        .otherwise(pl.lit(-1))
                    )
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("start_adj_x").is_null()
                        & (pl.col("action_type").shift(-1) != "FREE_KICK")
                        & (pl.col("action_type").shift(-2) != "FREE_KICK")
                    )
                    .then(pl.col("end_adj_x").shift(1))
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("start_adj_x").is_null()
                        & pl.col("end_adj_x").shift(1).is_not_null()
                    )
                    .then(pl.col("end_adj_x").shift(1))
                    .when(
                        pl.col("action_type").is_in(
                            ["YELLOW_CARD", "RED_CARD", "SECOND_YELLOW_CARD"]
                        )
                        & pl.col("start_adj_x").is_null()
                    )
                    .then(pl.col("foul_x"))
                    .when(
                        pl.col("action_type").is_in(
                            ["NO_VIDEO", "FINAL_WHISTLE", "REFEREE_INTERCEPTION"]
                        )
                        & pl.col("start_adj_x").is_null()
                    )
                    .then(
                        pl.when(
                            pl.col("team_id") == pl.col("team_id").shift(1).over("match_id")
                        )
                        .then(pl.col("end_adj_x").shift(1))
                        .otherwise(-pl.col("end_adj_x").shift(1))
                    )
                    .when(
                        pl.col("action_type").is_in(
                            [
                                "FREE_KICK",
                                "KICK_OFF",
                                "THROW_IN",
                                "GOAL_KICK",
                                "CORNER",
                                "SHOT",
                            ]
                        )
                        & pl.col("start_adj_x").is_null()
                    )
                    .then(pl.col("end_adj_x").shift(1))
                    .otherwise(pl.coalesce([pl.col("start_adj_x"), pl.lit(-999)]))
                )
                .alias("start_adj_x_filled")
                .fill_null(pl.lit(-999)),
                (
                    pl.when(
                        (
                            pl.col("action_type").is_in(
                                [
                                    "RECEPTION",
                                    "LOOSE_BALL_REGAIN",
                                    "OUT",
                                    "INTERCEPTION",
                                    "BLOCK",
                                    "GROUND_DUEL",
                                    "GK_CATCH",
                                    "GK_SAVE",
                                    "OFFSIDE",
                                ]
                            )
                        )
                        & pl.col("start_adj_y").is_null()
                    )
                    .then(pl.col("end_adj_y").shift(1))
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("start_adj_y").is_null()
                        & (
                            (pl.col("action_type").shift(-1) == "FREE_KICK")
                            | (pl.col("action_type").shift(-2) == "FREE_KICK")
                        )
                    )
                    .then(
                        pl.col("free_kick_y")
                        * pl.when(
                            pl.col("team_id")
                            == pl.col("team_id").shift(1).over("match_id")
                        )
                        .then(pl.lit(1))
                        .otherwise(pl.lit(-1))
                    )
                    .when(
                        (pl.col("action_type") == "FOUL")
                        & pl.col("start_adj_y").is_null()
                        & (pl.col("action_type").shift(-1) != "FREE_KICK")
                        & (pl.col("action_type").shift(-2) != "FREE_KICK")
                    )
                    .then(pl.col("end_adj_y").shift(1))
                    .when(
                        pl.col("action_type").is_in(["GOAL", "OWN_GOAL"])
                        & pl.col("start_adj_y").is_null()
                        & pl.col("end_adj_y").shift(1).is_not_null()
                    )
                    .then(pl.col("end_adj_y").shift(1))
                    .when(
                        pl.col("action_type").is_in(
                            ["YELLOW_CARD", "RED_CARD", "SECOND_YELLOW_CARD"]
                        )
                        & pl.col("start_adj_y").is_null()
                    )
                    .then(pl.col("foul_y"))
                    .when(
                        pl.col("action_type").is_in(
                            ["NO_VIDEO", "FINAL_WHISTLE", "REFEREE_INTERCEPTION"]
                        )
                        & pl.col("start_adj_y").is_null()
                    )
                    .then(
                        pl.when(
                            pl.col("team_id") == pl.col("team_id").shift(1).over("match_id")
                        )
                        .then(pl.col("end_adj_y").shift(1))
                        .otherwise(-pl.col("end_adj_y").shift(1))
                    )
                    .when(
                        pl.col("action_type").is_in(
                            [
                                "FREE_KICK",
                                "KICK_OFF",
                                "THROW_IN",
                                "GOAL_KICK",
                                "CORNER",
                                "SHOT",
                            ]
                        )
                        & pl.col("start_adj_y").is_null()
                    )
                    .then(pl.col("end_adj_y").shift(1))
                    .otherwise(pl.coalesce([pl.col("start_adj_y"), pl.lit(-999)]))
                )
                .alias("start_adj_y_filled")
                .fill_null(pl.lit(-999)),
            ]
        )

        # Replace original start columns and drop helpers
        return (
            df_filled.drop(["start_adj_x", "start_adj_y"])
            .with_columns(
                [
                    pl.col("start_adj_x_filled").alias("start_adj_x"),
                    pl.col("start_adj_y_filled").alias("start_adj_y"),
                ]
            )
            .drop(
                [
                    "free_kick_x",
                    "free_kick_y",
                    "throw_in_x",
                    "throw_in_y",
                    "foul_x",
                    "foul_y",
                    "start_adj_x_filled",
                    "start_adj_y_filled",
                ]
            )
        )

    def _handle_coordinate_flips(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Identify and correct coordinate flips for short duel/loose ball sequences."""
        self.logger.info("Handling coordinate flips...")

        return (
            df.with_columns(
                flip_start=(
                    (
                        (pl.col("action_type") == "LOOSE_BALL_REGAIN")
                        | pl.col("action_type").str.contains("DUEL")
                    )
                    & (pl.col("pressure") >= "80")
                    & (pl.col("team_id") != pl.col("team_id").shift(1).over("match_id"))
                )
            )
            .with_columns(
                exit_flip=(
                    (
                        (pl.col("action_type") == "LOOSE_BALL_REGAIN")
                        | pl.col("action_type").str.contains("DUEL")
                    )
                    & (pl.col("team_id") != pl.col("team_id").shift(1).over("match_id"))
                    & (~pl.col("flip_start"))
                )
            )
            .with_columns(flip_indicator=pl.col("flip_start") | pl.col("exit_flip"))
            .with_columns(flip_group=pl.col("flip_indicator").cast(pl.Int32).cum_sum())
            .with_columns(flip_length=pl.len().over("flip_group"))
            .with_columns(
                short_flip=(pl.col("flip_length") <= 3) & (~pl.col("exit_flip"))
            )
            .with_columns(
                [
                    pl.when((pl.col("short_flip")) & (pl.col("start_adj_x") != -999))
                    .then(-pl.col("start_adj_x"))
                    .otherwise(pl.col("start_adj_x"))
                    .alias("start_adj_x"),
                    pl.when((pl.col("short_flip")) & (pl.col("start_adj_y") != -999))
                    .then(-pl.col("start_adj_y"))
                    .otherwise(pl.col("start_adj_y"))
                    .alias("start_adj_y"),
                    pl.when((pl.col("short_flip")) & (pl.col("end_adj_x") != -999))
                    .then(-pl.col("end_adj_x"))
                    .otherwise(pl.col("end_adj_x"))
                    .alias("end_adj_x"),
                    pl.when((pl.col("short_flip")) & (pl.col("end_adj_y") != -999))
                    .then(-pl.col("end_adj_y"))
                    .otherwise(pl.col("end_adj_y"))
                    .alias("end_adj_y"),
                ]
            )
            .drop(
                [
                    "flip_start",
                    "flip_group",
                    "flip_length",
                    "exit_flip",
                    "short_flip",
                    "flip_indicator",
                ]
            )
        )

    def _fill_numeric_nulls(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Fill numeric columns."""
        self.logger.info("Filling numeric nulls...")

        return df.with_columns(
            [
                pl.col("team_id").forward_fill().over("match_id").alias("team_id"),
                pl.col("player_id").fill_null(-999).alias("player_id"),
                pl.col("shot_angle").fill_null(-999).alias("shot_angle"),
                pl.col("shot_distance").fill_null(-999).alias("shot_distance"),
                pl.col("opponents").fill_null(-999).alias("opponents"),
                pl.col("pxt_team").fill_null(0).alias("pxt_team"),
                pl.col('pressure').fill_null('40').alias('pressure'),
            ]
        )

    # ---------------------------
    # Sequence Indicator Methods
    # ---------------------------

    def _add_sequence_indicators(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add major and minor sequence boundary indicators and IDs."""
        self.logger.info("Adding sequence indicators...")

        return (
            df.with_columns(
                [
                    pl.when(
                        (
                            pl.col("action_type").is_in(self.SEQUENCE_STARTERS)
                            | pl.col("action_type")
                            .shift(1)
                            .over("match_id")
                            .is_in(self.SEQUENCE_ENDERS)
                        )
                    )
                    .then(pl.lit(1))
                    .otherwise(pl.lit(0))
                    .alias("major_sequence_start"),
                    pl.when(pl.col("action_type").is_in(self.ACTIVE_ACTIONS))
                    .then(pl.lit(1))
                    .otherwise(pl.lit(0))
                    .alias("minor_sequence_start"),
                    pl.when(
                        pl.col("action_type")
                        .shift(-1)
                        .over("match_id")
                        .is_in(self.ACTIVE_ACTIONS)
                    )
                    .then(pl.lit(1))
                    .otherwise(pl.lit(0))
                    .alias("minor_sequence_end"),
                    pl.when(pl.col("action_type").is_in(self.SEQUENCE_ENDERS))
                    .then(pl.lit(1))
                    .otherwise(pl.lit(0))
                    .alias("major_sequence_end"),
                ]
            )
            .with_columns(major_seq_id=pl.col("major_sequence_start").cum_sum())
            .with_columns(
                minor_seq_id=pl.col("minor_sequence_start")
                .cum_sum()
                .over("major_seq_id")
            )
        )

    # ---------------------------
    # Coordinate Normalization Methods
    # ---------------------------

    def _normalize_coordinates(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Normalize continuous coordinates to a 30x30 grid system."""
        self.logger.info("Normalizing coordinates to 30x30 grid...")

        df = df.with_columns(
            [
                pl.when(pl.col("start_adj_x") == -999)
                .then(-999)
                .otherwise(
                    ((pl.col("start_adj_x") + 52.5) / (105 / 30))
                    .floor()
                    .clip(0, 29)
                    .cast(pl.Int32)
                )
                .alias("start_adj_x"),
                pl.when(pl.col("start_adj_y") == -999)
                .then(-999)
                .otherwise(
                    ((pl.col("start_adj_y") + 34) / (68 / 30))
                    .floor()
                    .clip(0, 29)
                    .cast(pl.Int32)
                )
                .alias("start_adj_y"),

                pl.when(pl.col("end_adj_x") == -999)
                .then(-999)
                .otherwise(
                    (
                        (pl.col("end_adj_x") + 52.5) / (105 / 30)
                    ).floor()
                    .clip(0, 29)
                    .cast(pl.Int32)
                )
                .alias("end_adj_x"),
                pl.when(pl.col("end_adj_y") == -999)
                .then(-999)
                .otherwise(
                    ((pl.col("end_adj_y") + 34) / (68 / 30))
                    .floor()
                    .clip(0, 29)
                    .cast(pl.Int32)
                )
                .alias("end_adj_y"),
            ]
        )

        df = df.with_columns(
            pl.col('end_adj_x').forward_fill().over('match_id').alias('end_adj_x'),
            pl.col('end_adj_y').forward_fill().over('match_id').alias('end_adj_y'),
        ).with_columns(
            pl.col('end_adj_x').fill_null(pl.col('end_adj_x').mean()).alias('end_adj_x'),
            pl.col('end_adj_y').fill_null(pl.col('end_adj_y').mean()).alias('end_adj_y'),
        )

        return df


    # ---------------------------
    # Main Orchestration Method
    # ---------------------------

    def build(self) -> pl.DataFrame:
        """
        Orchestrate the full pipeline to build the master dataset.
        Loads raw data, applies all transformations, and saves to parquet.
        """
        self.logger.info("=" * 80)
        self.logger.info("Starting master dataset build...")
        self.logger.info("=" * 80)

        # Load events
        events = self._load_events()

        # Join with supplementary data
        df = self._join_datasets(events)

        # Apply action type corrections
        df = self._apply_action_type_corrections(df)

        # Apply action corrections
        df = self._apply_action_corrections(df)

        # Fill categorical nulls
        df = self._fill_categorical_nulls(df)

        # Create coordinate helpers
        df = self._create_coordinate_helpers(df)

        # Fill end coordinates
        df = self._fill_end_coordinates(df)

        # Replace end coordinates and drop helpers
        df = self._replace_end_coordinates(df)

        # Fill start coordinates
        df = self._fill_start_coordinates(df)

        # Handle coordinate flips for short sequences
        df = self._handle_coordinate_flips(df)

        # Fill numeric nulls
        df = self._fill_numeric_nulls(df)

        # Add sequence indicators
        df = self._add_sequence_indicators(df)

        # Normalize coordinates to 30x30 grid
        df = self._normalize_coordinates(df)

        # Collect and save
        self.logger.info("Collecting dataframe...")
        self.df = df.collect()

        self.logger.info(
            f"Master dataset built with {len(self.df)} rows and {len(self.df.columns)} columns"
        )
        self.logger.info(f"Saving to {self.output_path}...")

        os.makedirs(self.output_dir, exist_ok=True)
        self.df.write_parquet(self.output_path)

        self.logger.info("Master dataset saved successfully!")
        self.logger.info("=" * 80)

        return self.df


if __name__ == "__main__":
    builder = MasterDatasetBuilder()
    df = builder.build()

import logging
import polars as pl

class DataCleanerConfig:
    """
    Configuration class for data cleaning and sequence building.
    """

    def __init__(self, decoder_context_length: int = 1, encoder_context_length: int = 1, pad_value: str = "PAD"):
        # Maximum total sequence length (context + target) for
        self.DECODER_CONTEXT_LENGTH = decoder_context_length
        self.ENCODER_CONTEXT_LENGTH = encoder_context_length

        # Padding value for sequences - both encoder and decoder
        self.PAD_VALUE = pad_value

        # Action categories for autoregressive event generation
        self.SEQUENCE_STARTERS = [
            "CORNER",
            "FREE_KICK",
            "GOAL_KICK",
            "KICK_OFF",
            "THROW_IN",
            "KICKOFF_WHISTLE",
        ]
        self.SEQUENCE_ENDERS = [
            "GK_CONTROL",
            "GOAL",
            "INTERCEPTION",
            "OFFSIDE",
            "OUT",
            "OWN_GOAL",
            "RED_CARD",
            "YELLOW_CARD",
            "FINAL_WHISTLE",
            "FOUL",
        ]
        self.ACTIVE_ACTIONS = ["PASS", "SHOT", "DRIBBLE"]
        self.PASSIVE_ACTIONS = [
            "BLOCK",
            "CLEARANCE",
            "GROUND_DUEL",
            "AERIAL_DUEL",
            "LOOSE_BALL_REGAIN",
            "RECEPTION",
        ]

        # Some values in the autoregression Y_target are simple lookups
        # and some are generated via actual prediction
        self.Y_TARGET_LOOKUP_COLS = [
            "event_num_in_game",
            "player_position",
            "home_team_id",
            "away_team_id",
            "player_position_side",
            "leg",
            "player_age_years",
            "action",
        ]
        self.DECODER_Y_TARGET_GENERATED_COLS = [
            "pressure",
            "opponents",
            "action_type",
            "end_adj_x",
            "end_adj_y",
            "start_adj_x",
            "start_adj_y",
        ]

        self.ENCODER_Y_TARGET_GENERATED_COLS = [
            "action_type_raw",
            "end_adj_x",
            "end_adj_y",
        ]


        # Get all positions
        lineups = pl.read_csv('data/raw_data/epl_impect_match_lineups.csv')
        self.ALL_POSITIONS = (
        lineups
        .with_columns([
            pl.when(
                pl.col("position_side").is_in(["CENTRE", "CENTRE_LEFT", "CENTRE_RIGHT", "UNKNOWN"])
            )
            .then(
                pl.concat_str([pl.col("position_side"), pl.col("position")], separator="_")
            )
            .otherwise(pl.col("position"))
            .alias("full_position")
        ])
        .select('full_position')
        .unique()
        .filter(pl.col('full_position') != 'UNKNOWN_BANK')  # Exclude bench
        .sort('full_position')
        .to_series()
        .to_list()
        )
        
        # Create a mapping for action decision
        self.action_map = {action: idx for idx, action in enumerate(['PASS', 'SHOT', 'DRIBBLE'])}

        self.all_action_map = {
            "FREE_KICK": 0,
            "SHOT": 1,
            "BLOCK": 2,
            "INTERCEPTION": 3,
            "REFEREE_INTERCEPTION": 4,
            "GK_SAVE": 5,
            "CLEARANCE": 6,
            "OWN_GOAL": 7,
            "RECEPTION": 8,
            "FOUL": 9,
            "NO_VIDEO": 10,
            "CORNER": 11,
            "OFFSIDE": 12,
            "GK_CONTROL": 13,
            "RED_CARD": 14,
            "GROUND_DUEL": 15,
            "THROW_IN": 16,
            "YELLOW_CARD": 17,
            "GOAL_KICK": 18,
            "GOAL": 19,
            "OUT": 20,
            "LOOSE_BALL_REGAIN": 21,
            "KICK_OFF": 22,
            "PASS": 23,
            "DRIBBLE": 24,
            "FINAL_WHISTLE": 25
        }


        # Set up basic logging
        logging.basicConfig(
            level=logging.INFO,  # Or DEBUG for more detail
            format="%(asctime)s - %(levelname)s - %(message)s",
        )

import polars as pl
import tqdm

def build_on_field_players():
    """Build dataset with players on the field for each event."""
    # Dynamically get all possible positions from the lineups data
    lineups = pl.read_csv('data/raw_data/epl_impect_match_lineups.csv')

    # Load events
    events_24 = pl.read_parquet('data/raw_data/epl_impect_events_23-24.parquet')
    events_25 = pl.read_parquet('data/raw_data/epl_impect_events_24-25.parquet')
    events = pl.concat([events_24, events_25], how='vertical')

    ALL_POSITIONS = (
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

    def get_players_on_field(lineups_df, match_id, team_id, timestamp):
        """Get the 11 most likely players on the field at a given time, with position_realm fallback."""
        # Define position realm mapping
        realm_map = {
            # Goalkeepers
            "CENTRE_GOALKEEPER": "goalie",
            "CENTRE_LEFT_GOALKEEPER": "goalie",
            "CENTRE_RIGHT_GOALKEEPER": "goalie",
            # Defenders
            "CENTRE_LEFT_CENTRAL_DEFENDER": "defender",
            "CENTRE_CENTRAL_DEFENDER": "defender",
            "CENTRE_RIGHT_CENTRAL_DEFENDER": "defender",
            "LEFT_WINGBACK_DEFENDER": "defender",
            "RIGHT_WINGBACK_DEFENDER": "defender",
            # Midfielders
            "CENTRE_LEFT_DEFENSE_MIDFIELD": "midfield",
            "CENTRE_DEFENSE_MIDFIELD": "midfield",
            "CENTRE_RIGHT_DEFENSE_MIDFIELD": "midfield",
            "CENTRE_LEFT_CENTRAL_MIDFIELD": "midfield",
            "CENTRE_CENTRAL_MIDFIELD": "midfield",
            "CENTRE_RIGHT_CENTRAL_MIDFIELD": "midfield",
            "CENTRE_LEFT_ATTACKING_MIDFIELD": "midfield",
            "CENTRE_ATTACKING_MIDFIELD": "midfield",
            "CENTRE_RIGHT_ATTACKING_MIDFIELD": "midfield",
            # Attackers
            "LEFT_WINGER": "attacker",
            "RIGHT_WINGER": "attacker",
            "CENTRE_LEFT_CENTER_FORWARD": "attacker",
            "CENTRE_CENTER_FORWARD": "attacker",
            "CENTRE_RIGHT_CENTER_FORWARD": "attacker",
        }

        team_lineup = (
            lineups_df
            .filter(
                (pl.col('match_id') == match_id) & 
                (pl.col('team_id') == team_id)
            )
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
            .with_columns([
                pl.col("full_position").replace(realm_map).alias("position_realm")
            ])
            .sort('game_time_in_sec')
            .filter(pl.col('position') != 'BANK')  # Exclude bench players
        )
        
        on_field = team_lineup.filter(pl.col('is_starter') == 1.0).to_dicts()
        subs = team_lineup.filter(
            (pl.col('is_starter') == 0.0) & 
            (pl.col('game_time_in_sec') <= timestamp)
        ).to_dicts()
        
        for sub in subs:
            replaced = None
            
            # Try full_position match
            for i, player in enumerate(on_field):
                if player['full_position'] == sub['full_position']:
                    replaced = i
                    break
            
            # Try position match
            if replaced is None:
                for i, player in enumerate(on_field):
                    if player['position'] == sub['position']:
                        replaced = i
                        break

            # Try position_realm match
            if replaced is None:
                for i, player in enumerate(on_field):
                    if player.get('position_realm') == sub.get('position_realm'):
                        replaced = i
                        break

            if replaced is None and len(on_field) > 0:
                replaced = 0
            
            if replaced is not None:
                on_field[replaced] = sub
        
        return on_field

    # Process events
    results = []
    for event in tqdm.tqdm(events.iter_rows(named=True), total=events.height):
        players = get_players_on_field(
            lineups, 
            event['match_id'], 
            event['team_id'], 
            event['game_time_seconds']
        )
        
        # Create dict with ALL positions initialized to None
        position_dict = {
            'event_id': event['event_id'],
            'match_id': event['match_id'],
            'team_id': event['team_id']
        }
        
        # Initialize all positions as None
        for pos in ALL_POSITIONS:
            position_dict[pos] = None
        
        # Fill in actual players
        for player in players:
            position_dict[player['full_position']] = player['player_id']
        
        results.append(position_dict)

    # Add all positions as nullable Int64
    schema = {
        'event_id': pl.Int64,
        'match_id': pl.Int64,
        'team_id': pl.Float64,
    }
    for pos in ALL_POSITIONS:
        schema[pos] = pl.Int64

    result = pl.DataFrame(results, schema=schema)
    result.write_csv('data/raw_data/events_with_full_lineups.csv')



import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PLAYER_FILE = (
    ROOT / "data" / "raw" / "players"
    / "all_historical_players.csv"
)

TEAM_FILE = (
    ROOT / "data" / "processed"
    / "advanced_team_stats"
    / "advanced_team_stats.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed"
    / "advanced_player_stats"
)

LOG_DIR = ROOT / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "advanced_player_stats.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# SAFE DIVISION
# ==========================================

def safe_divide(numerator, denominator):

    return numerator.div(
        denominator.replace(0, np.nan)
    )


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    logger.info("Loading player statistics...")

    players = pd.read_csv(
        PLAYER_FILE,
        dtype={"GAME_ID": str}
    )

    logger.info("Loading advanced team statistics...")

    teams = pd.read_csv(
        TEAM_FILE,
        dtype={"GAME_ID": str}
    )

    players["GAME_DATE"] = pd.to_datetime(
        players["GAME_DATE"],
        errors="raise"
    )

    players["GAME_ID"] = (
        players["GAME_ID"].str.zfill(10)
    )

    teams["GAME_ID"] = (
        teams["GAME_ID"].str.zfill(10)
    )

    logger.info(f"Player records: {len(players)}")
    logger.info(f"Team records: {len(teams)}")

    return players, teams


# ==========================================
# VALIDATE DATASETS
# ==========================================

def validate_data(players, teams):

    logger.info("Validating datasets...")

    required_player_columns = [
        "GAME_ID", "PLAYER_ID", "PLAYER_NAME",
        "TEAM_ID", "GAME_DATE", "MIN",
        "PTS", "FGM", "FGA", "FG3M", "FG3A",
        "FTM", "FTA", "OREB", "DREB",
        "REB", "AST", "STL", "BLK",
        "TOV", "PF"
    ]

    required_team_columns = [
        "GAME_ID", "TEAM_ID", "MIN",
        "PTS", "FGM", "FGA", "FTM", "FTA",
        "OREB", "DREB", "REB", "AST",
        "STL", "BLK", "TOV", "PF",
        "OPP_PTS", "POSS_EST",
        "OFF_RATING_EST", "DEF_RATING_EST",
        "NET_RATING_EST", "PACE_EST"
    ]

    for name, df, columns in [
        ("Players", players, required_player_columns),
        ("Teams", teams, required_team_columns)
    ]:

        if df.empty:
            raise ValueError(f"{name} dataset is empty")

        missing = [
            col for col in columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name} missing columns: {missing}"
            )

        if df[columns].isna().any().any():
            raise ValueError(
                f"{name} contains missing required values"
            )

    if players.duplicated(
        ["GAME_ID", "PLAYER_ID"]
    ).any():
        raise ValueError(
            "Duplicate player-game records found"
        )

    if teams.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():
        raise ValueError(
            "Duplicate team-game records found"
        )

    player_games = set(players["GAME_ID"])
    team_games = set(teams["GAME_ID"])

    missing_team_games = player_games - team_games
    missing_player_games = team_games - player_games

    logger.info(
        f"Games missing from team data: "
        f"{len(missing_team_games)}"
    )

    logger.info(
        f"Games missing from player data: "
        f"{len(missing_player_games)}"
    )

    if missing_team_games or missing_player_games:
        raise ValueError(
            "Game ID mismatch between datasets"
        )

    logger.info("Dataset validation successful")


# ==========================================
# MATCH PLAYER AND TEAM DATA
# ==========================================

def merge_team_data(players, teams):

    logger.info("Matching player and team records...")

    team_columns = [
        "GAME_ID", "TEAM_ID", "MIN",
        "PTS", "FGM", "FGA", "FTM", "FTA",
        "OREB", "DREB", "REB", "AST",
        "STL", "BLK", "TOV", "PF",
        "OPP_PTS", "POSS_EST",
        "OFF_RATING_EST", "DEF_RATING_EST",
        "NET_RATING_EST", "PACE_EST"
    ]

    team_data = teams[team_columns].copy()

    team_data = team_data.rename(
        columns={
            col: f"TEAM_{col}"
            for col in team_columns
            if col not in ["GAME_ID", "TEAM_ID"]
        }
    )

    merged = players.merge(
        team_data,
        on=["GAME_ID", "TEAM_ID"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    unmatched = merged["_merge"].ne("both").sum()

    logger.info(f"Unmatched player records: {unmatched}")

    if unmatched:
        raise ValueError(
            "Some player records have no matching team"
        )

    merged = merged.drop(columns="_merge")

    if len(merged) != len(players):
        raise ValueError(
            "Unexpected record count after merge"
        )

    return merged


# ==========================================
# CALCULATE PLAYER METRICS
# ==========================================

def calculate_metrics(df):

    logger.info("Calculating advanced player metrics...")

    df = df.copy()

    # Convert minutes to numeric
    df["MIN"] = pd.to_numeric(
        df["MIN"],
        errors="raise"
    )

    # Home or away
    df["IS_HOME"] = (
        df["MATCHUP"]
        .str.contains("vs.", regex=False)
        .astype(int)
    )

    # Match result
    df["WIN"] = (df["WL"] == "W").astype(int)

    # Effective field goal percentage
    df["EFG_PCT"] = safe_divide(
        df["FGM"] + 0.5 * df["FG3M"],
        df["FGA"]
    )

    # True shooting percentage
    df["TS_PCT_EST"] = safe_divide(
        df["PTS"],
        2 * (df["FGA"] + 0.44 * df["FTA"])
    )

    # Usage rate estimate (0-100 scale)
    player_usage = (
        df["FGA"]
        + 0.44 * df["FTA"]
        + df["TOV"]
    )

    team_usage = (
        df["TEAM_FGA"]
        + 0.44 * df["TEAM_FTA"]
        + df["TEAM_TOV"]
    )

    df["USG_PCT_EST"] = (
        100 * safe_divide(
            player_usage * (df["TEAM_MIN"] / 5),
            df["MIN"] * team_usage
        )
    )

    # Per-36-minute statistics
    per36_columns = [
        "PTS", "REB", "AST",
        "STL", "BLK", "TOV", "FG3M"
    ]

    for col in per36_columns:

        df[f"{col}_PER_36"] = (
            36 * safe_divide(
                df[col],
                df["MIN"]
            )
        )

    # Hollinger Game Score
    df["GAME_SCORE"] = (
        df["PTS"]
        + 0.4 * df["FGM"]
        - 0.7 * df["FGA"]
        - 0.4 * (df["FTA"] - df["FTM"])
        + 0.7 * df["OREB"]
        + 0.3 * df["DREB"]
        + df["STL"]
        + 0.7 * df["AST"]
        + 0.7 * df["BLK"]
        - 0.4 * df["PF"]
        - df["TOV"]
    )

    # Basic efficiency rating (EFF, not PER)
    df["EFF"] = (
        df["PTS"]
        + df["REB"]
        + df["AST"]
        + df["STL"]
        + df["BLK"]
        - (df["FGA"] - df["FGM"])
        - (df["FTA"] - df["FTM"])
        - df["TOV"]
    )

    # Assist-to-turnover ratio
    df["AST_TO_RATIO"] = safe_divide(
        df["AST"],
        df["TOV"]
    )

    # Turnover percentage
    df["TOV_PCT_EST"] = safe_divide(
        df["TOV"],
        player_usage
    )

    # Team scoring contribution
    df["TEAM_PTS_SHARE"] = safe_divide(
        df["PTS"],
        df["TEAM_PTS"]
    )

    # Team rebounding contribution
    df["TEAM_REB_SHARE"] = safe_divide(
        df["REB"],
        df["TEAM_REB"]
    )

    # Team assist contribution
    df["TEAM_AST_SHARE"] = safe_divide(
        df["AST"],
        df["TEAM_AST"]
    )

    # Share of available game minutes
    df["MIN_SHARE"] = safe_divide(
        df["MIN"],
        df["TEAM_MIN"] / 5
    )

    # Three-point attempt rate
    df["FG3_RATE"] = safe_divide(
        df["FG3A"],
        df["FGA"]
    )

    # Free throw attempt rate
    df["FT_RATE"] = safe_divide(
        df["FTA"],
        df["FGA"]
    )

    # Estimated PIE numerator
    player_impact = (
        df["PTS"]
        + df["FGM"]
        + df["FTM"]
        - df["FGA"]
        - df["FTA"]
        + df["DREB"]
        + 0.5 * df["OREB"]
        + df["AST"]
        + df["STL"]
        + 0.5 * df["BLK"]
        - df["PF"]
        - df["TOV"]
    )

    # Calculate game-wide impact from all players
    game_impact = player_impact.groupby(
        df["GAME_ID"]
    ).transform("sum")

    df["PIE_EST"] = safe_divide(
        player_impact,
        game_impact
    )

    return df


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    logger.info("=" * 60)
    logger.info(
        "COURTVISION AI - ADVANCED PLAYER STATISTICS"
    )
    logger.info("=" * 60)

    players, teams = load_data()

    validate_data(players, teams)

    df = merge_team_data(players, teams)

    df = calculate_metrics(df)

    df = df.sort_values(
        ["GAME_DATE", "GAME_ID", "PLAYER_ID"]
    ).reset_index(drop=True)

    metrics = [
        "EFG_PCT",
        "TS_PCT_EST",
        "USG_PCT_EST",
        "PTS_PER_36",
        "REB_PER_36",
        "AST_PER_36",
        "GAME_SCORE",
        "EFF",
        "AST_TO_RATIO",
        "TOV_PCT_EST",
        "TEAM_PTS_SHARE",
        "TEAM_REB_SHARE",
        "TEAM_AST_SHARE",
        "MIN_SHARE",
        "PIE_EST"
    ]

    # Replace any infinite results with missing values
    df[metrics] = df[metrics].replace(
        [np.inf, -np.inf],
        np.nan
    )

    output_file = (
        OUTPUT_DIR / "advanced_player_stats.csv"
    )

    df.to_csv(output_file, index=False)

    logger.info("=" * 60)
    logger.info("ADVANCED PLAYER STATISTICS SUMMARY")
    logger.info("=" * 60)

    logger.info(f"Total records: {len(df)}")

    logger.info(
        f"Unique players: {df['PLAYER_ID'].nunique()}"
    )

    logger.info(
        f"Unique games: {df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: {df['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Total columns: {len(df.columns)}"
    )

    print("\nMETRIC SUMMARY:")

    print(
        df[metrics]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nMISSING METRIC VALUES:")

    print(
        df[metrics].isna().sum().to_string()
    )

    print("\nSAMPLE PLAYER STATISTICS:")

    sample_columns = [
        "GAME_DATE",
        "PLAYER_NAME",
        "TEAM_ABBREVIATION",
        "MIN",
        "PTS",
        "REB",
        "AST",
        "TS_PCT_EST",
        "USG_PCT_EST",
        "GAME_SCORE",
        "EFF",
        "PIE_EST"
    ]

    print(
        df[sample_columns]
        .head(10)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    logger.info(f"Dataset saved: {output_file}")

    logger.info(
        "ADVANCED PLAYER STATISTICS "
        "GENERATED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()

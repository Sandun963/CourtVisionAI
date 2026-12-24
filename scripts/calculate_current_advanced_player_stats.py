
from pathlib import Path
import logging
import time

import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEASON = "2026-27"

PLAYER_FILE = (
    ROOT
    / "data/raw/current_season/players"
    / f"current_players_{SEASON}.csv"
)

TEAM_FILE = (
    ROOT
    / "data/processed/current_season/advanced_team_stats"
    / f"current_advanced_team_stats_{SEASON}.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/current_season/advanced_player_stats"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / f"current_advanced_player_stats_{SEASON}.csv"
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
            LOG_DIR / "current_advanced_player_stats.log",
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

    return numerator / denominator.replace(
        0,
        np.nan
    )


# ==========================================
# SAFE CSV SAVE
# ==========================================

def save_csv(df, path):

    temp_path = path.with_suffix(".tmp")

    df.to_csv(temp_path, index=False)

    temp_path.replace(path)


# ==========================================
# LOAD DATASETS
# ==========================================

def load_data():

    if not PLAYER_FILE.exists():

        raise FileNotFoundError(PLAYER_FILE)

    if not TEAM_FILE.exists():

        raise FileNotFoundError(TEAM_FILE)

    players = pd.read_csv(
        PLAYER_FILE,
        dtype={"GAME_ID": str},
        low_memory=False
    )

    teams = pd.read_csv(
        TEAM_FILE,
        dtype={"GAME_ID": str},
        low_memory=False
    )

    if players.empty or teams.empty:

        raise ValueError("Empty input dataset")

    player_required = [
        "GAME_ID",
        "GAME_DATE",
        "PLAYER_ID",
        "PLAYER_NAME",
        "TEAM_ID",
        "MIN",
        "PTS",
        "FGM",
        "FGA",
        "FG3M",
        "FG3A",
        "FTM",
        "FTA",
        "OREB",
        "DREB",
        "REB",
        "AST",
        "STL",
        "BLK",
        "TOV",
        "PF"
    ]

    team_required = [
        "GAME_ID",
        "TEAM_ID",
        "MIN",
        "PTS",
        "FGM",
        "FGA",
        "FTA",
        "REB",
        "AST",
        "TOV",
        "POSS_EST",
        "OFF_RATING_EST",
        "DEF_RATING_EST",
        "NET_RATING_EST",
        "PACE_EST",
        "IS_HOME",
        "HOME_AWAY_VALID"
    ]

    for column in player_required:

        if column not in players.columns:

            raise ValueError(
                f"Missing player column: {column}"
            )

    for column in team_required:

        if column not in teams.columns:

            raise ValueError(
                f"Missing team column: {column}"
            )

    if players[player_required].isna().any().any():

        raise ValueError(
            "Missing required player values"
        )

    # IS_HOME can legitimately be missing.

    non_nullable_team_columns = [
        column
        for column in team_required
        if column != "IS_HOME"
    ]

    if teams[
        non_nullable_team_columns
    ].isna().any().any():

        raise ValueError(
            "Missing required team values"
        )

    players["GAME_ID"] = (
        players["GAME_ID"].str.zfill(10)
    )

    teams["GAME_ID"] = (
        teams["GAME_ID"].str.zfill(10)
    )

    players["GAME_DATE"] = pd.to_datetime(
        players["GAME_DATE"],
        errors="raise"
    )

    player_numeric = [
        "PLAYER_ID",
        "TEAM_ID",
        "MIN",
        "PTS",
        "FGM",
        "FGA",
        "FG3M",
        "FG3A",
        "FTM",
        "FTA",
        "OREB",
        "DREB",
        "REB",
        "AST",
        "STL",
        "BLK",
        "TOV",
        "PF"
    ]

    for column in player_numeric:

        players[column] = pd.to_numeric(
            players[column],
            errors="raise"
        )

    if players[
        player_numeric
    ].lt(0).any().any():

        raise ValueError(
            "Negative player statistics detected"
        )

    if players.duplicated(
        ["GAME_ID", "PLAYER_ID"]
    ).any():

        raise ValueError(
            "Duplicate player-game records"
        )

    if teams.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate team-game records"
        )

    player_games = set(
        players["GAME_ID"]
    )

    team_games = set(
        teams["GAME_ID"]
    )

    if player_games != team_games:

        raise ValueError(
            "Player and team game IDs do not match"
        )

    logger.info(
        f"Loaded player records: {len(players)}"
    )

    logger.info(
        f"Loaded team records: {len(teams)}"
    )

    logger.info(
        f"Unique games: {len(player_games)}"
    )

    logger.info(
        f"Unique players: "
        f"{players['PLAYER_ID'].nunique()}"
    )

    logger.info("INPUT VALIDATION PASSED")

    return players, teams


# ==========================================
# MERGE PLAYER AND TEAM DATA
# ==========================================

def merge_datasets(players, teams):

    logger.info(
        "Joining player and team statistics"
    )

    team_columns = [
        "GAME_ID",
        "TEAM_ID",
        "MIN",
        "PTS",
        "FGM",
        "FGA",
        "FTA",
        "REB",
        "AST",
        "TOV",
        "POSS_EST",
        "OFF_RATING_EST",
        "DEF_RATING_EST",
        "NET_RATING_EST",
        "PACE_EST",
        "IS_HOME",
        "HOME_AWAY_VALID"
    ]

    team_data = teams[
        team_columns
    ].copy()

    team_data = team_data.rename(
        columns={
            column: f"TEAM_{column}"
            for column in team_columns
            if column not in [
                "GAME_ID",
                "TEAM_ID"
            ]
        }
    )

    merged = players.merge(
        team_data,
        on=["GAME_ID", "TEAM_ID"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    unmatched = merged[
        merged["_merge"] != "both"
    ]

    logger.info(
        f"Unmatched player records: "
        f"{len(unmatched)}"
    )

    if not unmatched.empty:

        save_csv(
            unmatched,
            OUTPUT_DIR / "unmatched_players.csv"
        )

        raise ValueError(
            "Unmatched player-team records"
        )

    merged = merged.drop(
        columns=["_merge"]
    )

    if len(merged) != len(players):

        raise ValueError(
            "Merge record count mismatch"
        )

    logger.info("DATASET MERGE PASSED")

    return merged


# ==========================================
# CALCULATE ADVANCED PLAYER METRICS
# ==========================================

def calculate_metrics(df):

    df = df.copy()

    logger.info(
        "Calculating advanced player statistics"
    )

    # --------------------------------------
    # Shooting efficiency
    # --------------------------------------

    df["EFG_PCT"] = safe_divide(
        df["FGM"] + 0.5 * df["FG3M"],
        df["FGA"]
    )

    df["TS_PCT_EST"] = safe_divide(
        df["PTS"],
        2 * (
            df["FGA"]
            + 0.44 * df["FTA"]
        )
    )

    # --------------------------------------
    # Estimated usage percentage
    # --------------------------------------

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

    # --------------------------------------
    # Per 36 minute statistics
    # --------------------------------------

    per36_columns = [
        "PTS",
        "REB",
        "AST",
        "STL",
        "BLK",
        "TOV",
        "FG3M"
    ]

    for column in per36_columns:

        df[f"{column}_PER36"] = (
            36 * safe_divide(
                df[column],
                df["MIN"]
            )
        )

    # --------------------------------------
    # Game Score
    # --------------------------------------

    df["GAME_SCORE"] = (
        df["PTS"]
        + 0.4 * df["FGM"]
        - 0.7 * df["FGA"]
        - 0.4 * (
            df["FTA"] - df["FTM"]
        )
        + 0.7 * df["OREB"]
        + 0.3 * df["DREB"]
        + df["STL"]
        + 0.7 * df["AST"]
        + 0.7 * df["BLK"]
        - 0.4 * df["PF"]
        - df["TOV"]
    )

    # --------------------------------------
    # Player efficiency
    # --------------------------------------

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

    # --------------------------------------
    # Ball control
    # --------------------------------------

    df["AST_TO_RATIO"] = safe_divide(
        df["AST"],
        df["TOV"]
    )

    df["TOV_PCT_EST"] = safe_divide(
        df["TOV"],
        df["FGA"]
        + 0.44 * df["FTA"]
        + df["TOV"]
    )

    # --------------------------------------
    # Team contribution
    # --------------------------------------

    df["PTS_SHARE"] = safe_divide(
        df["PTS"],
        df["TEAM_PTS"]
    )

    df["REB_SHARE"] = safe_divide(
        df["REB"],
        df["TEAM_REB"]
    )

    df["AST_SHARE"] = safe_divide(
        df["AST"],
        df["TEAM_AST"]
    )

    df["MIN_SHARE"] = safe_divide(
        df["MIN"],
        df["TEAM_MIN"]
    )

    # --------------------------------------
    # Shot selection
    # --------------------------------------

    df["FG3_RATE"] = safe_divide(
        df["FG3A"],
        df["FGA"]
    )

    df["FT_RATE"] = safe_divide(
        df["FTA"],
        df["FGA"]
    )

    # --------------------------------------
    # Estimated Player Impact (PIE)
    # --------------------------------------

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

    game_impact = player_impact.groupby(
        df["GAME_ID"]
    ).transform("sum")

    df["PIE_EST"] = safe_divide(
        player_impact,
        game_impact
    )

    return df


# ==========================================
# VALIDATE ADVANCED DATASET
# ==========================================

def validate_metrics(df, expected_records):

    if len(df) != expected_records:

        raise ValueError(
            "Advanced player record mismatch"
        )

    if df.duplicated(
        ["GAME_ID", "PLAYER_ID"]
    ).any():

        raise ValueError(
            "Duplicate advanced player records"
        )

    metrics = [
        "EFG_PCT",
        "TS_PCT_EST",
        "USG_PCT_EST",
        "PTS_PER36",
        "REB_PER36",
        "AST_PER36",
        "STL_PER36",
        "BLK_PER36",
        "TOV_PER36",
        "FG3M_PER36",
        "GAME_SCORE",
        "EFF",
        "AST_TO_RATIO",
        "TOV_PCT_EST",
        "PTS_SHARE",
        "REB_SHARE",
        "AST_SHARE",
        "MIN_SHARE",
        "FG3_RATE",
        "FT_RATE",
        "PIE_EST"
    ]

    if np.isinf(
        df[metrics].to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "Infinite metric values detected"
        )

    # --------------------------------------
    # Validate player points against team
    # points
    # --------------------------------------

    point_validation = df.groupby(
        ["GAME_ID", "TEAM_ID"]
    ).agg(
        PLAYER_TOTAL_PTS=("PTS", "sum"),
        TEAM_TOTAL_PTS=("TEAM_PTS", "first")
    )

    if not point_validation[
        "PLAYER_TOTAL_PTS"
    ].eq(
        point_validation["TEAM_TOTAL_PTS"]
    ).all():

        raise ValueError(
            "Player and team point totals mismatch"
        )

    # --------------------------------------
    # Validate home/away metadata
    # --------------------------------------

    valid_venue = df[
        df["TEAM_HOME_AWAY_VALID"] == 1
    ]

    unknown_venue = df[
        df["TEAM_HOME_AWAY_VALID"] == 0
    ]

    if not valid_venue[
        "TEAM_IS_HOME"
    ].isin([0, 1]).all():

        raise ValueError(
            "Invalid known home/away values"
        )

    if not unknown_venue[
        "TEAM_IS_HOME"
    ].isna().all():

        raise ValueError(
            "Unknown venue assignment mismatch"
        )

    logger.info(
        f"Players with unknown venue records: "
        f"{len(unknown_venue)}"
    )

    # --------------------------------------
    # Report undefined metrics
    # --------------------------------------

    print("\nMISSING METRIC VALUES:")

    print(
        df[metrics]
        .isna()
        .sum()
        .to_string()
    )

    # --------------------------------------
    # Report extreme values
    # --------------------------------------

    extreme_usage = df[
        df["USG_PCT_EST"] > 100
    ]

    logger.info(
        f"Usage estimates above 100%: "
        f"{len(extreme_usage)}"
    )

    if not extreme_usage.empty:

        save_csv(
            extreme_usage,
            OUTPUT_DIR / "extreme_usage_records.csv"
        )

    zero_minutes = df[
        df["MIN"] == 0
    ]

    logger.info(
        f"Zero-minute records: "
        f"{len(zero_minutes)}"
    )

    logger.info(
        "ADVANCED PLAYER VALIDATION PASSED"
    )

    return metrics


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 65)

    logger.info(
        "CURRENT SEASON ADVANCED PLAYER STATISTICS"
    )

    logger.info("=" * 65)

    logger.info(f"Season: {SEASON}")

    # Load datasets

    players, teams = load_data()

    expected_records = len(players)

    # Merge datasets

    players = merge_datasets(
        players,
        teams
    )

    # Calculate advanced metrics

    players = calculate_metrics(
        players
    )

    # Validate results

    metrics = validate_metrics(
        players,
        expected_records
    )

    # Sort records

    players = players.sort_values([
        "GAME_DATE",
        "GAME_ID",
        "TEAM_ID",
        "PLAYER_ID"
    ])

    players["GAME_DATE"] = (
        players["GAME_DATE"]
        .dt.strftime("%Y-%m-%d")
    )

    # Save dataset

    save_csv(
        players,
        OUTPUT_FILE
    )

    elapsed = (
        time.time() - start_time
    )

    # Final summary

    logger.info("=" * 65)

    logger.info(
        "ADVANCED PLAYER STATISTICS SUMMARY"
    )

    logger.info("=" * 65)

    logger.info(
        f"Player records: {len(players)}"
    )

    logger.info(
        f"Unique players: "
        f"{players['PLAYER_ID'].nunique()}"
    )

    logger.info(
        f"Unique games: "
        f"{players['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: "
        f"{players['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Total columns: "
        f"{len(players.columns)}"
    )

    logger.info(
        f"First game date: "
        f"{players['GAME_DATE'].min()}"
    )

    logger.info(
        f"Latest game date: "
        f"{players['GAME_DATE'].max()}"
    )

    logger.info(
        f"Elapsed seconds: {elapsed:.2f}"
    )

    logger.info(
        f"Dataset saved: {OUTPUT_FILE}"
    )

    print("\nADVANCED METRIC SUMMARY:")

    print(
        players[metrics]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nLATEST PLAYER RECORDS:")

    sample_columns = [
        "GAME_DATE",
        "PLAYER_NAME",
        "TEAM_ABBREVIATION",
        "MIN",
        "PTS",
        "REB",
        "AST",
        "EFG_PCT",
        "TS_PCT_EST",
        "USG_PCT_EST",
        "GAME_SCORE",
        "EFF",
        "PIE_EST"
    ]

    print(
        players[sample_columns]
        .tail(15)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    logger.info(
        "CURRENT ADVANCED PLAYER STATISTICS COMPLETED"
    )


if __name__ == "__main__":
    main()

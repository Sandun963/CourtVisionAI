
import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "raw" / "games"
    / "all_historical_games.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed"
    / "advanced_team_stats"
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
            LOG_DIR / "advanced_team_stats.log",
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
# LOAD AND VALIDATE DATA
# ==========================================

def load_data():

    logger.info("Loading historical team data...")

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"GAME_ID": str}
    )

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    )

    required_columns = [
        "GAME_ID", "TEAM_ID", "TEAM_NAME",
        "GAME_DATE", "MATCHUP", "WL",
        "MIN", "PTS", "FGM", "FGA",
        "FG3M", "FTM", "FTA", "OREB",
        "DREB", "REB", "AST", "TOV"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Missing values in required columns"
        )

    if df.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():
        raise ValueError(
            "Duplicate team-game records found"
        )

    game_counts = df.groupby("GAME_ID").size()

    if not game_counts.eq(2).all():
        raise ValueError(
            "Some games do not contain two teams"
        )

    logger.info(f"Loaded records: {len(df)}")

    return df


# ==========================================
# MATCH OPPONENT STATISTICS
# ==========================================

def add_opponent_data(df):

    logger.info("Matching opponent statistics...")

    opponent_columns = [
        "GAME_ID", "TEAM_ID", "TEAM_NAME",
        "PTS", "FGA", "FGM", "FTA",
        "OREB", "DREB", "REB", "TOV"
    ]

    opponents = df[opponent_columns].copy()

    opponents = opponents.rename(
        columns={
            col: f"OPP_{col}"
            for col in opponent_columns
            if col != "GAME_ID"
        }
    )

    merged = df.merge(
        opponents,
        on="GAME_ID"
    )

    merged = merged[
        merged["TEAM_ID"] != merged["OPP_TEAM_ID"]
    ].copy()

    if len(merged) != len(df):
        raise ValueError(
            "Opponent matching failed"
        )

    return merged


# ==========================================
# CALCULATE ADVANCED STATISTICS
# ==========================================

def calculate_metrics(df):

    logger.info("Calculating advanced metrics...")

    df = df.copy()

    # Home or away
    df["IS_HOME"] = (
        df["MATCHUP"]
        .str.contains("vs.", regex=False)
        .astype(int)
    )

    # Match result
    df["WIN"] = (df["WL"] == "W").astype(int)

    # Score margin
    df["POINT_DIFF"] = (
        df["PTS"] - df["OPP_PTS"]
    )

    # Estimated team possessions
    df["TEAM_POSS_EST"] = (
        df["FGA"]
        + 0.44 * df["FTA"]
        - df["OREB"]
        + df["TOV"]
    )

    # Estimated opponent possessions
    df["OPP_POSS_EST"] = (
        df["OPP_FGA"]
        + 0.44 * df["OPP_FTA"]
        - df["OPP_OREB"]
        + df["OPP_TOV"]
    )

    # Average possessions
    df["POSS_EST"] = (
        df["TEAM_POSS_EST"]
        + df["OPP_POSS_EST"]
    ) / 2

    # Offensive rating
    df["OFF_RATING_EST"] = (
        100 * safe_divide(
            df["PTS"],
            df["POSS_EST"]
        )
    )

    # Defensive rating
    df["DEF_RATING_EST"] = (
        100 * safe_divide(
            df["OPP_PTS"],
            df["POSS_EST"]
        )
    )

    # Net rating
    df["NET_RATING_EST"] = (
        df["OFF_RATING_EST"]
        - df["DEF_RATING_EST"]
    )

    # Pace normalized to 48 minutes
    # Team MIN represents five players
    df["PACE_EST"] = (
        48 * safe_divide(
            df["POSS_EST"],
            df["MIN"] / 5
        )
    )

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

    # Assist percentage
    df["AST_PCT_EST"] = safe_divide(
        df["AST"],
        df["FGM"]
    )

    # Assist-to-turnover ratio
    df["AST_TO_RATIO"] = safe_divide(
        df["AST"],
        df["TOV"]
    )

    # Offensive rebound percentage
    df["OREB_PCT_EST"] = safe_divide(
        df["OREB"],
        df["OREB"] + df["OPP_DREB"]
    )

    # Defensive rebound percentage
    df["DREB_PCT_EST"] = safe_divide(
        df["DREB"],
        df["DREB"] + df["OPP_OREB"]
    )

    # Total rebound percentage
    df["REB_PCT_EST"] = safe_divide(
        df["REB"],
        df["REB"] + df["OPP_REB"]
    )

    # Turnover percentage
    df["TOV_PCT_EST"] = safe_divide(
        df["TOV"],
        df["FGA"]
        + 0.44 * df["FTA"]
        + df["TOV"]
    )

    # Free throw attempt rate
    df["FT_RATE"] = safe_divide(
        df["FTA"],
        df["FGA"]
    )

    # Three-point attempt rate
    df["FG3_RATE"] = safe_divide(
        df["FG3A"],
        df["FGA"]
    )

    # Total match points
    df["TOTAL_GAME_POINTS"] = (
        df["PTS"] + df["OPP_PTS"]
    )

    return df


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    logger.info("=" * 60)
    logger.info(
        "COURTVISION AI - ADVANCED TEAM STATISTICS"
    )
    logger.info("=" * 60)

    df = load_data()

    df = add_opponent_data(df)

    df = calculate_metrics(df)

    df = df.sort_values(
        ["GAME_DATE", "GAME_ID", "TEAM_ID"]
    ).reset_index(drop=True)

    output_file = (
        OUTPUT_DIR / "advanced_team_stats.csv"
    )

    df.to_csv(output_file, index=False)

    metrics = [
        "OFF_RATING_EST",
        "DEF_RATING_EST",
        "NET_RATING_EST",
        "PACE_EST",
        "EFG_PCT",
        "TS_PCT_EST",
        "AST_PCT_EST",
        "AST_TO_RATIO",
        "OREB_PCT_EST",
        "DREB_PCT_EST",
        "REB_PCT_EST",
        "TOV_PCT_EST"
    ]

    logger.info("=" * 60)
    logger.info("ADVANCED STATISTICS SUMMARY")
    logger.info("=" * 60)

    logger.info(f"Total records: {len(df)}")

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
    print(df[metrics].isna().sum().to_string())

    print("\nSAMPLE ADVANCED STATISTICS:")

    print(
        df[
            [
                "GAME_DATE",
                "TEAM_NAME",
                "OPP_TEAM_NAME",
                "PTS",
                "OPP_PTS",
                "OFF_RATING_EST",
                "DEF_RATING_EST",
                "NET_RATING_EST",
                "PACE_EST"
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    logger.info(f"Dataset saved: {output_file}")

    logger.info(
        "ADVANCED TEAM STATISTICS "
        "GENERATED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()

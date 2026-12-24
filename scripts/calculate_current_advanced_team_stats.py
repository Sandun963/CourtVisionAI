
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

INPUT_FILE = (
    ROOT
    / "data/raw/current_season/teams"
    / f"current_teams_{SEASON}.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/current_season/advanced_team_stats"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / f"current_advanced_team_stats_{SEASON}.csv"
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
            LOG_DIR / "current_advanced_team_stats.log",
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
# LOAD AND VALIDATE DATA
# ==========================================

def load_data():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"GAME_ID": str},
        low_memory=False
    )

    if df.empty:

        raise ValueError("Input dataset is empty")

    required = [
        "GAME_ID",
        "TEAM_ID",
        "TEAM_NAME",
        "TEAM_ABBREVIATION",
        "GAME_DATE",
        "MATCHUP",
        "WL",
        "MIN",
        "PTS",
        "FGM",
        "FGA",
        "FG3M",
        "FG3A",
        "FTA",
        "OREB",
        "DREB",
        "REB",
        "AST",
        "TOV"
    ]

    for column in required:

        if column not in df.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    if df[required].isna().any().any():

        raise ValueError(
            "Missing required values"
        )

    df["GAME_ID"] = (
        df["GAME_ID"].str.zfill(10)
    )

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    )

    numeric_columns = [
        "TEAM_ID",
        "MIN",
        "PTS",
        "FGM",
        "FGA",
        "FG3M",
        "FG3A",
        "FTA",
        "OREB",
        "DREB",
        "REB",
        "AST",
        "TOV"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    if df[numeric_columns].lt(0).any().any():

        raise ValueError(
            "Negative statistical values detected"
        )

    if df.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate team-game records"
        )

    game_counts = df.groupby(
        "GAME_ID"
    ).size()

    if not game_counts.eq(2).all():

        raise ValueError(
            "Expected two teams per game"
        )

    wins = (
        df["WL"].eq("W")
        .groupby(df["GAME_ID"])
        .sum()
    )

    losses = (
        df["WL"].eq("L")
        .groupby(df["GAME_ID"])
        .sum()
    )

    if not wins.eq(1).all():

        raise ValueError(
            "Invalid winner counts"
        )

    if not losses.eq(1).all():

        raise ValueError(
            "Invalid loser counts"
        )

    if not df["MIN"].ge(240).all():

        raise ValueError(
            "Incomplete game minutes detected"
        )

    logger.info("INPUT VALIDATION PASSED")

    logger.info(
        f"Loaded team records: {len(df)}"
    )

    logger.info(
        f"Unique games: {df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: {df['TEAM_ID'].nunique()}"
    )

    return df


# ==========================================
# MATCH OPPONENT STATISTICS
# ==========================================

def match_opponents(df):

    logger.info(
        "Matching opponent statistics"
    )

    opponent_columns = [
        "GAME_ID",
        "TEAM_ID",
        "TEAM_NAME",
        "PTS",
        "FGA",
        "FGM",
        "FTA",
        "OREB",
        "DREB",
        "REB",
        "TOV"
    ]

    opponents = df[
        opponent_columns
    ].copy()

    opponents = opponents.rename(
        columns={
            column: f"OPP_{column}"
            for column in opponent_columns
            if column != "GAME_ID"
        }
    )

    merged = df.merge(
        opponents,
        on="GAME_ID",
        how="inner",
        validate="many_to_many"
    )

    merged = merged[
        merged["TEAM_ID"]
        != merged["OPP_TEAM_ID"]
    ].copy()

    if len(merged) != len(df):

        raise ValueError(
            "Opponent matching record mismatch"
        )

    if merged.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate opponent matches"
        )

    logger.info(
        "OPPONENT MATCHING PASSED"
    )

    return merged


# ==========================================
# CALCULATE ADVANCED METRICS
# ==========================================

def calculate_metrics(df):

    df = df.copy()

    logger.info(
        "Calculating advanced team statistics"
    )

    # --------------------------------------
    # Match information
    # --------------------------------------


    # --------------------------------------
    # Home / Away identification
    # --------------------------------------

    home_mask = df["MATCHUP"].str.contains(
        "vs.",
        regex=False,
        na=False
    )

    away_mask = df["MATCHUP"].str.contains(
        "@",
        regex=False,
        na=False
    )

    df["IS_HOME"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64"
    )

    df.loc[home_mask & ~away_mask, "IS_HOME"] = 1
    df.loc[away_mask & ~home_mask, "IS_HOME"] = 0

    home_counts = home_mask.groupby(
        df["GAME_ID"]
    ).sum()

    away_counts = away_mask.groupby(
        df["GAME_ID"]
    ).sum()

    unknown_counts = df["IS_HOME"].isna().groupby(
        df["GAME_ID"]
    ).sum()

    invalid_game_ids = home_counts.index[
        (home_counts != 1)
        | (away_counts != 1)
        | (unknown_counts != 0)
    ]

    invalid_mask = df["GAME_ID"].isin(
        invalid_game_ids
    )

    df["HOME_AWAY_VALID"] = (
        ~invalid_mask
    ).astype(int)

    # Preserve the game but mark its venue
    # assignment as unknown.

    df.loc[invalid_mask, "IS_HOME"] = pd.NA

    if len(invalid_game_ids) > 0:

        logger.warning(
            f"Games with unknown home/away "
            f"assignments: {len(invalid_game_ids)}"
        )

        diagnostic_file = (
            OUTPUT_DIR
            / "unknown_home_away_games.csv"
        )

        save_csv(
            df.loc[
                invalid_mask,
                [
                    "GAME_ID",
                    "GAME_DATE",
                    "TEAM_ID",
                    "TEAM_NAME",
                    "MATCHUP",
                    "IS_HOME",
                    "HOME_AWAY_VALID"
                ]
            ],
            diagnostic_file
        )

        logger.info(
            f"Home/away diagnostic saved: "
            f"{diagnostic_file}"
        )


    df["WIN"] = (
        df["WL"].eq("W").astype(int)
    )

    df["POINT_DIFF"] = (
        df["PTS"] - df["OPP_PTS"]
    )

    # --------------------------------------
    # Estimated possessions
    # --------------------------------------

    df["TEAM_POSS_EST"] = (
        df["FGA"]
        + 0.44 * df["FTA"]
        - df["OREB"]
        + df["TOV"]
    )

    df["OPP_POSS_EST"] = (
        df["OPP_FGA"]
        + 0.44 * df["OPP_FTA"]
        - df["OPP_OREB"]
        + df["OPP_TOV"]
    )

    df["POSS_EST"] = (
        df["TEAM_POSS_EST"]
        + df["OPP_POSS_EST"]
    ) / 2

    # --------------------------------------
    # Offensive and defensive ratings
    # --------------------------------------

    df["OFF_RATING_EST"] = (
        100 * safe_divide(
            df["PTS"],
            df["POSS_EST"]
        )
    )

    df["DEF_RATING_EST"] = (
        100 * safe_divide(
            df["OPP_PTS"],
            df["POSS_EST"]
        )
    )

    df["NET_RATING_EST"] = (
        df["OFF_RATING_EST"]
        - df["DEF_RATING_EST"]
    )

    # --------------------------------------
    # Pace
    # --------------------------------------

    df["PACE_EST"] = (
        48 * safe_divide(
            df["POSS_EST"],
            df["MIN"] / 5
        )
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
    # Ball movement
    # --------------------------------------

    df["AST_PCT_EST"] = safe_divide(
        df["AST"],
        df["FGM"]
    )

    df["AST_TO_RATIO"] = safe_divide(
        df["AST"],
        df["TOV"]
    )

    # --------------------------------------
    # Rebounding
    # --------------------------------------

    df["OREB_PCT_EST"] = safe_divide(
        df["OREB"],
        df["OREB"] + df["OPP_DREB"]
    )

    df["DREB_PCT_EST"] = safe_divide(
        df["DREB"],
        df["DREB"] + df["OPP_OREB"]
    )

    df["REB_PCT_EST"] = safe_divide(
        df["REB"],
        df["REB"] + df["OPP_REB"]
    )

    # --------------------------------------
    # Turnovers
    # --------------------------------------

    df["TOV_PCT_EST"] = safe_divide(
        df["TOV"],
        df["FGA"]
        + 0.44 * df["FTA"]
        + df["TOV"]
    )

    # --------------------------------------
    # Shot selection
    # --------------------------------------

    df["FT_RATE"] = safe_divide(
        df["FTA"],
        df["FGA"]
    )

    df["FG3_RATE"] = safe_divide(
        df["FG3A"],
        df["FGA"]
    )

    # --------------------------------------
    # Total game points
    # --------------------------------------

    df["TOTAL_GAME_POINTS"] = (
        df["PTS"] + df["OPP_PTS"]
    )

    return df


# ==========================================
# VALIDATE ADVANCED METRICS
# ==========================================

def validate_metrics(df, expected_records):

    if len(df) != expected_records:

        raise ValueError(
            "Advanced dataset record mismatch"
        )

    if df.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate advanced records"
        )


    # --------------------------------------
    # Validate home / away assignments
    # --------------------------------------

    valid_venue_records = df[
        df["HOME_AWAY_VALID"] == 1
    ]

    unknown_venue_records = df[
        df["HOME_AWAY_VALID"] == 0
    ]

    home_counts = valid_venue_records.groupby(
        "GAME_ID"
    )["IS_HOME"].sum()

    if not home_counts.eq(1).all():

        raise ValueError(
            "Invalid home/away assignments "
            "in valid venue records"
        )

    if valid_venue_records["IS_HOME"].isna().any():

        raise ValueError(
            "Missing home/away value "
            "in valid venue records"
        )

    if not unknown_venue_records["IS_HOME"].isna().all():

        raise ValueError(
            "Unknown venue records must not "
            "have assigned home/away values"
        )

    if not df.groupby("GAME_ID")[
        "HOME_AWAY_VALID"
    ].nunique().eq(1).all():

        raise ValueError(
            "Inconsistent venue validity flags"
        )

    logger.info(
        f"Valid home/away games: "
        f"{valid_venue_records['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unknown home/away games: "
        f"{unknown_venue_records['GAME_ID'].nunique()}"
    )

    logger.info(
        "HOME/AWAY VALIDATION PASSED"
    )


    if not df["POSS_EST"].gt(0).all():

        raise ValueError(
            "Invalid estimated possessions"
        )

    expected_win = (
        df["POINT_DIFF"] > 0
    ).astype(int)

    if not expected_win.eq(df["WIN"]).all():

        raise ValueError(
            "Score and winner mismatch"
        )

    point_balance = df.groupby(
        "GAME_ID"
    )["POINT_DIFF"].sum()

    if not point_balance.eq(0).all():

        raise ValueError(
            "Game point difference mismatch"
        )

    net_balance = df.groupby(
        "GAME_ID"
    )["NET_RATING_EST"].sum()

    if not np.allclose(
        net_balance,
        0,
        atol=1e-8
    ):

        raise ValueError(
            "Net rating balance mismatch"
        )

    total_points_counts = df.groupby(
        "GAME_ID"
    )["TOTAL_GAME_POINTS"].nunique()

    if not total_points_counts.eq(1).all():

        raise ValueError(
            "Total game points mismatch"
        )

    metrics = [
        "POSS_EST",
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
        "TOV_PCT_EST",
        "FT_RATE",
        "FG3_RATE"
    ]

    if np.isinf(
        df[metrics].to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "Infinite metric values detected"
        )

    missing = df[metrics].isna().sum()

    logger.info(
        "ADVANCED METRIC VALIDATION PASSED"
    )

    print("\nMISSING METRIC VALUES:")

    print(missing.to_string())

    return metrics


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 65)
    logger.info(
        "CURRENT SEASON ADVANCED TEAM STATISTICS"
    )
    logger.info("=" * 65)

    logger.info(f"Season: {SEASON}")

    # Load current season data

    teams = load_data()

    expected_records = len(teams)

    # Match opponents

    teams = match_opponents(teams)

    # Calculate metrics

    teams = calculate_metrics(teams)

    # Validate

    metrics = validate_metrics(
        teams,
        expected_records
    )

    # Sort records

    teams = teams.sort_values([
        "GAME_DATE",
        "GAME_ID",
        "TEAM_ID"
    ])

    teams["GAME_DATE"] = (
        teams["GAME_DATE"]
        .dt.strftime("%Y-%m-%d")
    )

    # Save dataset

    save_csv(
        teams,
        OUTPUT_FILE
    )

    elapsed = (
        time.time() - start_time
    )

    # Final summary

    logger.info("=" * 65)
    logger.info("ADVANCED TEAM STATISTICS SUMMARY")
    logger.info("=" * 65)

    logger.info(
        f"Team records: {len(teams)}"
    )

    logger.info(
        f"Unique games: "
        f"{teams['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: "
        f"{teams['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Total columns: {len(teams.columns)}"
    )

    logger.info(
        f"First game date: "
        f"{teams['GAME_DATE'].min()}"
    )

    logger.info(
        f"Latest game date: "
        f"{teams['GAME_DATE'].max()}"
    )

    logger.info(
        f"Elapsed seconds: {elapsed:.2f}"
    )

    logger.info(
        f"Dataset saved: {OUTPUT_FILE}"
    )

    print("\nADVANCED METRIC SUMMARY:")

    print(
        teams[metrics]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nLATEST ADVANCED TEAM RECORDS:")

    sample_columns = [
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

    print(
        teams[sample_columns]
        .tail(10)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    logger.info(
        "CURRENT ADVANCED TEAM STATISTICS COMPLETED"
    )


if __name__ == "__main__":
    main()

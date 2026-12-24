
import logging
from pathlib import Path

import pandas as pd

from nba_api.stats.static import teams, players


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TEAM_FILE = (
    ROOT / "data" / "raw" / "games"
    / "all_historical_games.csv"
)

PLAYER_FILE = (
    ROOT / "data" / "raw" / "players"
    / "all_historical_players.csv"
)

OUTPUT_DIR = ROOT / "data" / "raw" / "profiles"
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
            LOG_DIR / "profile_collection.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# SAVE DATA
# ==========================================

def save_csv(df, filename):

    output_file = OUTPUT_DIR / filename
    temp_file = output_file.with_suffix(".tmp")

    df.to_csv(temp_file, index=False)
    temp_file.replace(output_file)

    logger.info(f"Dataset saved: {output_file}")


# ==========================================
# LOAD HISTORICAL DATA
# ==========================================

def load_historical_data():

    logger.info("Loading historical datasets...")

    historical_teams = pd.read_csv(
        TEAM_FILE,
        dtype={"GAME_ID": str}
    )

    historical_players = pd.read_csv(
        PLAYER_FILE,
        dtype={"GAME_ID": str}
    )

    for df in [historical_teams, historical_players]:

        df["GAME_ID"] = df["GAME_ID"].str.zfill(10)

        df["GAME_DATE"] = pd.to_datetime(
            df["GAME_DATE"],
            errors="raise"
        )

    logger.info(
        f"Historical teams: "
        f"{historical_teams['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Historical players: "
        f"{historical_players['PLAYER_ID'].nunique()}"
    )

    return historical_teams, historical_players


# ==========================================
# COLLECT TEAM PROFILES
# ==========================================

def collect_team_profiles(historical):

    logger.info("Collecting static team profiles...")

    df = pd.DataFrame(teams.get_teams())

    df = df.rename(columns={
        "id": "TEAM_ID",
        "full_name": "TEAM_NAME",
        "abbreviation": "TEAM_ABBREVIATION",
        "nickname": "TEAM_NICKNAME",
        "city": "CITY",
        "state": "STATE",
        "year_founded": "YEAR_FOUNDED"
    })

    if df["TEAM_ID"].duplicated().any():
        raise ValueError("Duplicate static team IDs")

    if df["TEAM_ID"].isna().any():
        raise ValueError("Missing static team IDs")

    # Calculate historical dataset coverage
    coverage = historical.groupby(
        "TEAM_ID"
    ).agg(
        HISTORICAL_GAMES=("GAME_ID", "nunique"),
        FIRST_GAME_DATE=("GAME_DATE", "min"),
        LAST_GAME_DATE=("GAME_DATE", "max"),
        SEASONS_AVAILABLE=("SEASON", "nunique")
    ).reset_index()

    df = df.merge(
        coverage,
        on="TEAM_ID",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    missing = df[df["_merge"] == "right_only"]

    if not missing.empty:

        save_csv(
            missing,
            "missing_team_profiles.csv"
        )

        logger.warning(
            f"Missing static team profiles: {len(missing)}"
        )

    df["STATIC_PROFILE_AVAILABLE"] = (
        df["_merge"] != "right_only"
    )

    df["IN_HISTORICAL_DATASET"] = (
        df["_merge"] != "left_only"
    )

    df = df.drop(columns="_merge")

    for col in [
        "HISTORICAL_GAMES",
        "SEASONS_AVAILABLE"
    ]:

        df[col] = df[col].fillna(0).astype(int)

    df = df.sort_values(
        "TEAM_NAME",
        na_position="last"
    ).reset_index(drop=True)

    save_csv(df, "team_profiles.csv")

    logger.info(f"Total team profiles: {len(df)}")

    logger.info(
        f"Historical teams matched: "
        f"{(df['STATIC_PROFILE_AVAILABLE'] & df['IN_HISTORICAL_DATASET']).sum()}"
    )

    return df


# ==========================================
# COLLECT PLAYER PROFILES
# ==========================================

def collect_player_profiles(historical):

    logger.info("Collecting static player profiles...")

    df = pd.DataFrame(players.get_players())

    df = df.rename(columns={
        "id": "PLAYER_ID",
        "full_name": "PLAYER_NAME",
        "first_name": "FIRST_NAME",
        "last_name": "LAST_NAME",
        "is_active": "IS_ACTIVE_STATIC"
    })

    if df["PLAYER_ID"].duplicated().any():
        raise ValueError("Duplicate static player IDs")

    if df["PLAYER_ID"].isna().any():
        raise ValueError("Missing static player IDs")

    # Historical player participation
    coverage = historical.groupby(
        "PLAYER_ID"
    ).agg(
        HISTORICAL_GAMES=("GAME_ID", "nunique"),
        HISTORICAL_TEAMS=("TEAM_ID", "nunique"),
        FIRST_GAME_DATE=("GAME_DATE", "min"),
        LAST_GAME_DATE=("GAME_DATE", "max"),
        SEASONS_AVAILABLE=("SEASON", "nunique")
    ).reset_index()

    # Latest recorded historical team
    latest = (
        historical
        .sort_values(
            ["GAME_DATE", "GAME_ID"]
        )
        .drop_duplicates(
            "PLAYER_ID",
            keep="last"
        )
        [[
            "PLAYER_ID",
            "PLAYER_NAME",
            "TEAM_ID",
            "TEAM_ABBREVIATION"
        ]]
        .rename(columns={
            "PLAYER_NAME": "HISTORICAL_PLAYER_NAME",
            "TEAM_ID": "LAST_HISTORICAL_TEAM_ID",
            "TEAM_ABBREVIATION":
                "LAST_HISTORICAL_TEAM_ABBREVIATION"
        })
    )

    coverage = coverage.merge(
        latest,
        on="PLAYER_ID",
        how="left",
        validate="one_to_one"
    )

    df = df.merge(
        coverage,
        on="PLAYER_ID",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    missing = df[df["_merge"] == "right_only"].copy()

    save_csv(
        missing,
        "missing_player_profiles.csv"
    )

    df["STATIC_PROFILE_AVAILABLE"] = (
        df["_merge"] != "right_only"
    )

    df["IN_HISTORICAL_DATASET"] = (
        df["_merge"] != "left_only"
    )

    df["PLAYER_NAME"] = df["PLAYER_NAME"].fillna(
        df["HISTORICAL_PLAYER_NAME"]
    )

    df = df.drop(columns="_merge")

    for col in [
        "HISTORICAL_GAMES",
        "HISTORICAL_TEAMS",
        "SEASONS_AVAILABLE"
    ]:

        df[col] = df[col].fillna(0).astype(int)

    df["LAST_HISTORICAL_TEAM_ID"] = (
        df["LAST_HISTORICAL_TEAM_ID"].astype("Int64")
    )

    df = df.sort_values(
        "PLAYER_NAME",
        na_position="last"
    ).reset_index(drop=True)

    # All players available in static NBA data
    save_csv(df, "all_player_profiles.csv")

    # Players relevant to our historical dataset
    historical_profiles = df[
        df["IN_HISTORICAL_DATASET"]
    ].copy()

    save_csv(
        historical_profiles,
        "historical_player_profiles.csv"
    )

    # Players marked active by the installed package
    active_profiles = df[
        df["IS_ACTIVE_STATIC"].eq(True)
    ].copy()

    save_csv(
        active_profiles,
        "active_player_profiles.csv"
    )

    logger.info(f"Total player profiles: {len(df)}")

    logger.info(
        f"Historical player profiles: "
        f"{len(historical_profiles)}"
    )

    logger.info(
        f"Static active player profiles: "
        f"{len(active_profiles)}"
    )

    logger.info(
        f"Missing static player profiles: "
        f"{len(missing)}"
    )

    return df, historical_profiles, active_profiles


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    logger.info("=" * 60)
    logger.info(
        "COURTVISION AI - BASIC PROFILE COLLECTION"
    )
    logger.info("=" * 60)

    historical_teams, historical_players = (
        load_historical_data()
    )

    team_profiles = collect_team_profiles(
        historical_teams
    )

    (
        all_players,
        historical_profiles,
        active_profiles
    ) = collect_player_profiles(
        historical_players
    )

    logger.info("=" * 60)
    logger.info("PROFILE COLLECTION SUMMARY")
    logger.info("=" * 60)

    logger.info(
        f"Team profiles: {len(team_profiles)}"
    )

    logger.info(
        f"All player profiles: {len(all_players)}"
    )

    logger.info(
        f"Historical player profiles: "
        f"{len(historical_profiles)}"
    )

    logger.info(
        f"Static active players: {len(active_profiles)}"
    )

    logger.info(
        f"Missing static historical players: "
        f"{(~historical_profiles['STATIC_PROFILE_AVAILABLE']).sum()}"
    )

    print("\nSAMPLE TEAM PROFILES:")

    print(
        team_profiles[[
            "TEAM_ID",
            "TEAM_NAME",
            "CITY",
            "YEAR_FOUNDED",
            "HISTORICAL_GAMES"
        ]].head(10).to_string(index=False)
    )

    print("\nSAMPLE PLAYER PROFILES:")

    print(
        historical_profiles[[
            "PLAYER_ID",
            "PLAYER_NAME",
            "IS_ACTIVE_STATIC",
            "HISTORICAL_GAMES",
            "SEASONS_AVAILABLE",
            "LAST_HISTORICAL_TEAM_ABBREVIATION"
        ]].head(10).to_string(index=False)
    )

    logger.info(
        "BASIC PROFILE COLLECTION COMPLETED"
    )


if __name__ == "__main__":
    main()

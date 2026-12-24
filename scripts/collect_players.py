
import time
import logging
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "players"
LOG_DIR = ROOT / "logs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEASONS = [
    f"{year}-{str(year + 1)[-2:]}"
    for year in range(2016, 2026)
]

SEASON_TYPE = "Regular Season"

MAX_RETRIES = 3
REQUEST_DELAY = 5
TIMEOUT = 120


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "player_collection.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# DATA VALIDATION
# ==========================================

def validate_data(df):

    required_columns = [
        "GAME_ID",
        "PLAYER_ID",
        "PLAYER_NAME",
        "TEAM_ID",
        "GAME_DATE",
        "MIN",
        "PTS"
    ]

    if df.empty:
        raise ValueError("Empty player dataset")

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.copy()

    identity_columns = [
        "GAME_ID",
        "PLAYER_ID",
        "TEAM_ID",
        "GAME_DATE"
    ]

    if df[identity_columns].isna().any().any():
        raise ValueError(
            "Missing player or game identifiers"
        )

    df["GAME_ID"] = (
        df["GAME_ID"].astype(str).str.zfill(10)
    )

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    )

    df = df.drop_duplicates(
        subset=["GAME_ID", "PLAYER_ID"]
    )

    df = df.sort_values(
        ["GAME_DATE", "GAME_ID", "PLAYER_ID"]
    ).reset_index(drop=True)

    return df


# ==========================================
# COLLECT INDIVIDUAL SEASON
# ==========================================

def collect_season(season):

    output_file = (
        DATA_DIR / f"players_{season}.csv"
    )

    # Resume support
    if output_file.exists():

        try:
            df = pd.read_csv(
                output_file,
                dtype={"GAME_ID": str}
            )

            df = validate_data(df)

            logger.info(
                f"{season} already collected. Skipping."
            )

            return df

        except Exception as error:
            logger.warning(
                f"Invalid existing file: {error}"
            )

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            logger.info(
                f"Collecting player data: {season} "
                f"| Attempt {attempt}/{MAX_RETRIES}"
            )

            response = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=SEASON_TYPE,
                player_or_team_abbreviation="P",
                timeout=TIMEOUT
            )

            df = response.get_data_frames()[0]

            df = validate_data(df)

            df["SEASON"] = season
            df["SEASON_TYPE"] = SEASON_TYPE

            temp_file = output_file.with_suffix(".tmp")

            df.to_csv(temp_file, index=False)
            temp_file.replace(output_file)

            logger.info(
                f"SUCCESS | {season} | "
                f"Records: {len(df)} | "
                f"Players: {df['PLAYER_ID'].nunique()} | "
                f"Games: {df['GAME_ID'].nunique()}"
            )

            time.sleep(REQUEST_DELAY)

            return df

        except Exception as error:

            logger.error(
                f"{season} | Attempt {attempt} failed: "
                f"{error}"
            )

            if attempt < MAX_RETRIES:

                wait_time = REQUEST_DELAY * (2 ** attempt)

                logger.info(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

    logger.error(
        f"FAILED TO COLLECT PLAYER DATA: {season}"
    )

    return None


# ==========================================
# MAIN COLLECTION PROCESS
# ==========================================

def main():

    logger.info("=" * 60)
    logger.info("COURTVISION AI - PLAYER DATA COLLECTION")
    logger.info("=" * 60)

    all_seasons = []
    failed_seasons = []

    for season in SEASONS:

        df = collect_season(season)

        if df is not None:
            all_seasons.append(df)
        else:
            failed_seasons.append(season)

    if not all_seasons:
        logger.error("No player data collected.")
        return

    combined_df = pd.concat(
        all_seasons,
        ignore_index=True
    )

    combined_df = validate_data(combined_df)

    if failed_seasons:
        output_file = (
            DATA_DIR /
            "all_historical_players_partial.csv"
        )
    else:
        output_file = (
            DATA_DIR /
            "all_historical_players.csv"
        )

    combined_df.to_csv(
        output_file,
        index=False
    )

    logger.info("=" * 60)
    logger.info("PLAYER COLLECTION SUMMARY")
    logger.info("=" * 60)

    logger.info(
        f"Successful seasons: {len(all_seasons)}"
    )

    logger.info(
        f"Failed seasons: {len(failed_seasons)}"
    )

    logger.info(
        f"Total player records: {len(combined_df)}"
    )

    logger.info(
        f"Unique players: "
        f"{combined_df['PLAYER_ID'].nunique()}"
    )

    logger.info(
        f"Unique games: "
        f"{combined_df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: "
        f"{combined_df['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Earliest game: "
        f"{combined_df['GAME_DATE'].min()}"
    )

    logger.info(
        f"Latest game: "
        f"{combined_df['GAME_DATE'].max()}"
    )

    logger.info(
        f"Available columns: "
        f"{combined_df.columns.tolist()}"
    )

    logger.info(f"Dataset saved: {output_file}")

    if failed_seasons:
        logger.warning(
            f"Failed seasons: {failed_seasons}"
        )
        logger.warning(
            "Run the script again to retry."
        )
    else:
        logger.info(
            "ALL HISTORICAL PLAYER DATA "
            "COLLECTED SUCCESSFULLY"
        )


if __name__ == "__main__":
    main()

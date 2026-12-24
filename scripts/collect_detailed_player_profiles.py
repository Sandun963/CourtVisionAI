
from pathlib import Path
from datetime import datetime, timezone
import logging
import time

import pandas as pd
from nba_api.stats.endpoints import commonplayerinfo


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/raw/profiles/historical_player_profiles.csv"
)

OUTPUT_DIR = ROOT / "data/raw/profiles/detailed_players"
CACHE_DIR = OUTPUT_DIR / "individual"
LOG_DIR = ROOT / "logs"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

TIMEOUT = 60
REQUEST_DELAY = 5
MAX_RETRIES = 3

# Test with 5 players first.
# Change to None for full collection.
MAX_PLAYERS = None


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "detailed_player_profiles.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# SAVE CSV SAFELY
# ==========================================

def save_csv(df, path):

    temp_path = path.with_suffix(".tmp")

    df.to_csv(temp_path, index=False)

    temp_path.replace(path)


# ==========================================
# VALIDATE PLAYER PROFILE
# ==========================================

def validate_profile(df, player_id):

    required = [
        "PERSON_ID",
        "DISPLAY_FIRST_LAST"
    ]

    if len(df) != 1:
        raise ValueError("Expected exactly one player record")

    for column in required:

        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

        if df[column].isna().any():
            raise ValueError(f"Missing value: {column}")

    if int(df.iloc[0]["PERSON_ID"]) != player_id:
        raise ValueError("Player ID mismatch")

    return True


# ==========================================
# COLLECT INDIVIDUAL PLAYER
# ==========================================

def collect_player(player_id):

    cache_file = CACHE_DIR / f"player_{player_id}.csv"

    if cache_file.exists():

        try:

            df = pd.read_csv(cache_file)

            validate_profile(df, player_id)

            logger.info(f"CACHED | Player {player_id}")

            return df

        except Exception as error:

            logger.warning(f"Invalid cache: {error}")

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            logger.info(
                f"Requesting player {player_id} | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = commonplayerinfo.CommonPlayerInfo(
                player_id=player_id,
                timeout=TIMEOUT
            )

            df = response.common_player_info.get_data_frame()

            df["COLLECTED_AT_UTC"] = (
                datetime.now(timezone.utc).isoformat()
            )

            validate_profile(df, player_id)

            save_csv(df, cache_file)

            player_name = df.iloc[0]["DISPLAY_FIRST_LAST"]

            logger.info(
                f"SUCCESS | {player_id} | {player_name}"
            )

            time.sleep(REQUEST_DELAY)

            return df

        except Exception as error:

            logger.error(
                f"Player {player_id} | "
                f"Attempt {attempt} failed: {error}"
            )

            if attempt < MAX_RETRIES:

                time.sleep(10 * (2 ** (attempt - 1)))

    logger.error(f"FAILED PLAYER | {player_id}")

    return None


# ==========================================
# MAIN COLLECTION
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 60)
    logger.info("DETAILED PLAYER PROFILE COLLECTION")
    logger.info("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    players = pd.read_csv(INPUT_FILE)

    players["PLAYER_ID"] = players["PLAYER_ID"].astype(int)

    if players["PLAYER_ID"].duplicated().any():
        raise ValueError("Duplicate player IDs in input")

    sort_columns = [
        column for column in
        ["IS_ACTIVE_STATIC", "HISTORICAL_GAMES"]
        if column in players.columns
    ]

    if sort_columns:

        players = players.sort_values(
            sort_columns,
            ascending=False
        )

    total_players = len(players)

    selected = (
        players.head(MAX_PLAYERS)
        if MAX_PLAYERS is not None
        else players
    )

    logger.info(f"Total historical players: {total_players}")
    logger.info(f"Players selected: {len(selected)}")

    failed_players = []

    try:

        for index, player in enumerate(
            selected.itertuples(),
            start=1
        ):

            player_id = int(player.PLAYER_ID)

            logger.info(
                f"PROGRESS | {index}/{len(selected)} | "
                f"{index / len(selected) * 100:.2f}%"
            )

            result = collect_player(player_id)

            if result is None:
                failed_players.append(player_id)

    except KeyboardInterrupt:

        logger.warning(
            "Collection interrupted. Cached data preserved."
        )

    # ======================================
    # REBUILD COMBINED DATASET FROM CACHE
    # ======================================

    records = []
    collected_ids = set()

    expected_ids = set(players["PLAYER_ID"])

    for cache_file in CACHE_DIR.glob("player_*.csv"):

        try:

            player_id = int(cache_file.stem.split("_")[1])

            if player_id not in expected_ids:
                continue

            df = pd.read_csv(cache_file)

            validate_profile(df, player_id)

            records.append(df)

            collected_ids.add(player_id)

        except Exception as error:

            logger.warning(
                f"Invalid cached file {cache_file.name}: {error}"
            )

    missing_ids = sorted(expected_ids - collected_ids)

    save_csv(
        pd.DataFrame({"PLAYER_ID": missing_ids}),
        OUTPUT_DIR / "missing_players.csv"
    )

    save_csv(
        pd.DataFrame({"PLAYER_ID": failed_players}),
        OUTPUT_DIR / "failed_players.csv"
    )

    if not records:

        logger.error("No valid player profiles collected")

        return

    combined = pd.concat(
        records,
        ignore_index=True
    )

    combined = combined.rename(
        columns={"PERSON_ID": "PLAYER_ID"}
    )

    if combined["PLAYER_ID"].duplicated().any():
        raise ValueError("Duplicate collected player IDs")

    combined = combined.sort_values("PLAYER_ID")

    complete = len(missing_ids) == 0

    output_file = OUTPUT_DIR / (
        "all_detailed_player_profiles.csv"
        if complete
        else "detailed_player_profiles_partial.csv"
    )

    save_csv(combined, output_file)

    elapsed = (time.time() - start_time) / 60

    coverage = len(collected_ids) / total_players * 100

    # ======================================
    # FINAL SUMMARY
    # ======================================

    logger.info("=" * 60)
    logger.info("COLLECTION SUMMARY")
    logger.info("=" * 60)

    logger.info(f"Total historical players: {total_players}")
    logger.info(f"Successful profiles: {len(collected_ids)}")
    logger.info(f"Failed this run: {len(failed_players)}")
    logger.info(f"Missing profiles: {len(missing_ids)}")
    logger.info(f"Coverage: {coverage:.2f}%")
    logger.info(f"Total columns: {len(combined.columns)}")
    logger.info(f"Elapsed minutes: {elapsed:.2f}")
    logger.info(f"Dataset saved: {output_file}")

    logger.info(
        "DETAILED PLAYER PROFILE COLLECTION COMPLETED"
        if complete
        else "PARTIAL COLLECTION SAVED"
    )

    print("\nAVAILABLE COLUMNS:")
    print(combined.columns.tolist())

    print("\nSAMPLE RECORDS:")
    print(combined.head(3).to_string(index=False))


if __name__ == "__main__":
    main()


import time
import logging
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from nba_api.stats.endpoints import teaminfocommon


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "raw" / "profiles"
    / "team_profiles.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "raw" / "profiles"
    / "detailed_teams"
)

CACHE_DIR = OUTPUT_DIR / "individual"
LOG_DIR = ROOT / "logs"

for directory in [OUTPUT_DIR, CACHE_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SEASON = "2026-27"
TIMEOUT = 60
REQUEST_DELAY = 10
MAX_RETRIES = 3

# Set to 3 for the initial test.
# Change to None to collect all teams.
MAX_TEAMS = None


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "detailed_team_profiles.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# SAVE DATA SAFELY
# ==========================================

def save_csv(df, output_file):

    temp_file = output_file.with_suffix(".tmp")

    df.to_csv(temp_file, index=False)

    temp_file.replace(output_file)


# ==========================================
# VALIDATE TEAM PROFILE
# ==========================================

def validate_profile(df, team_id):

    if df.empty:
        raise ValueError("Empty team profile")

    if len(df) != 1:
        raise ValueError("Unexpected number of records")

    if "TEAM_ID" not in df.columns:
        raise ValueError("TEAM_ID column missing")

    if not df["TEAM_ID"].astype(int).eq(team_id).all():
        raise ValueError("Team ID mismatch")

    if "REQUESTED_SEASON" not in df.columns:
        raise ValueError("Requested season missing")

    if not df["REQUESTED_SEASON"].eq(SEASON).all():
        raise ValueError("Requested season mismatch")

    return df


# ==========================================
# COLLECT INDIVIDUAL TEAM PROFILE
# ==========================================

def collect_team(team_id, team_name):

    output_file = (
        CACHE_DIR /
        f"team_{team_id}_{SEASON}.csv"
    )

    # Reuse previously downloaded profiles
    if output_file.exists():

        try:

            df = pd.read_csv(output_file)

            df = validate_profile(df, team_id)

            logger.info(f"CACHED | {team_name}")

            return df

        except Exception as error:

            logger.warning(
                f"Invalid cached profile: {error}"
            )

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            logger.info(
                f"Requesting {team_name} | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = teaminfocommon.TeamInfoCommon(
                team_id=team_id,
                season_nullable=SEASON,
                timeout=TIMEOUT
            )

            df = (
                response.team_info_common
                .get_data_frame()
            )

            df["REQUESTED_SEASON"] = SEASON

            df["COLLECTED_AT_UTC"] = (
                datetime.now(timezone.utc).isoformat()
            )

            df = validate_profile(df, team_id)

            save_csv(df, output_file)

            logger.info(f"SUCCESS | {team_name}")

            time.sleep(REQUEST_DELAY)

            return df

        except Exception as error:

            logger.error(
                f"{team_name} | "
                f"Attempt {attempt} failed: {error}"
            )

            if attempt < MAX_RETRIES:

                wait_time = REQUEST_DELAY * (2 ** attempt)

                logger.info(
                    f"Retrying in {wait_time} seconds"
                )

                time.sleep(wait_time)

    time.sleep(REQUEST_DELAY)

    return None


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    logger.info("=" * 60)
    logger.info(
        "COURTVISION AI - DETAILED TEAM PROFILES"
    )
    logger.info("=" * 60)

    teams = pd.read_csv(INPUT_FILE)

    teams = teams[
        teams["IN_HISTORICAL_DATASET"].eq(True)
    ].copy()

    if teams["TEAM_ID"].duplicated().any():
        raise ValueError("Duplicate team IDs")

    total_teams = len(teams)

    logger.info(f"Total available teams: {total_teams}")
    logger.info(f"Requested season: {SEASON}")

    if MAX_TEAMS is not None:
        teams = teams.head(MAX_TEAMS)

    successful = []
    failed = []

    start_time = time.monotonic()

    try:

        for index, (_, team) in enumerate(
            teams.iterrows(),
            start=1
        ):

            team_id = int(team["TEAM_ID"])
            team_name = team["TEAM_NAME"]

            logger.info(
                f"PROGRESS | {index}/{len(teams)}"
            )

            df = collect_team(
                team_id,
                team_name
            )

            if df is not None:

                successful.append(df)

            else:

                failed.append({
                    "TEAM_ID": team_id,
                    "TEAM_NAME": team_name
                })

    except KeyboardInterrupt:

        logger.warning(
            "Collection interrupted. "
            "Cached profiles are preserved."
        )

    pd.DataFrame(
        failed,
        columns=["TEAM_ID", "TEAM_NAME"]
    ).to_csv(
        OUTPUT_DIR / "failed_teams.csv",
        index=False
    )

    if not successful:

        logger.error("No team profiles collected")
        return

    combined = pd.concat(
        successful,
        ignore_index=True
    )

    if combined["TEAM_ID"].duplicated().any():
        raise ValueError("Duplicate collected team IDs")

    complete = len(combined) == total_teams

    if complete:

        output_file = (
            OUTPUT_DIR /
            f"all_detailed_team_profiles_{SEASON}.csv"
        )

    else:

        output_file = (
            OUTPUT_DIR /
            f"detailed_team_profiles_{SEASON}_partial.csv"
        )

    save_csv(combined, output_file)

    logger.info("=" * 60)
    logger.info("DETAILED TEAM PROFILE SUMMARY")
    logger.info("=" * 60)

    logger.info(f"Total teams: {total_teams}")
    logger.info(f"Successful teams: {len(combined)}")
    logger.info(f"Failed teams: {len(failed)}")

    logger.info(
        f"Coverage: "
        f"{len(combined) / total_teams * 100:.2f}%"
    )

    logger.info(f"Total columns: {len(combined.columns)}")

    logger.info(
        f"Elapsed minutes: "
        f"{(time.monotonic() - start_time) / 60:.2f}"
    )

    print("\nAVAILABLE COLUMNS:")
    print(combined.columns.tolist())

    print("\nSAMPLE TEAM PROFILES:")
    print(combined.head(3).to_string(index=False))

    logger.info(f"Dataset saved: {output_file}")

    if complete:

        logger.info(
            "DETAILED TEAM PROFILE COLLECTION COMPLETED"
        )

    else:

        logger.info(
            "PARTIAL TEAM PROFILE COLLECTION COMPLETED"
        )


if __name__ == "__main__":
    main()

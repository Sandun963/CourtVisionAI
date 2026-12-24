
from pathlib import Path
from datetime import datetime, timezone
import logging
import time

import pandas as pd

from nba_api.stats.endpoints import leaguegamelog


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEASON = "2026-27"
SEASON_TYPE = "Regular Season"

OUTPUT_DIR = ROOT / "data/raw/current_season"

TEAM_DIR = OUTPUT_DIR / "teams"
PLAYER_DIR = OUTPUT_DIR / "players"
LOG_DIR = ROOT / "logs"

TIMEOUT = 120
REQUEST_DELAY = 5
MAX_RETRIES = 3

for directory in [
    TEAM_DIR,
    PLAYER_DIR,
    LOG_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "current_season_collection.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# SAFE CSV SAVE
# ==========================================

def save_csv(df, path):

    temp_path = path.with_suffix(".tmp")

    df.to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(path)


# ==========================================
# NORMALIZE DATA
# ==========================================

def normalize_data(df):

    df = df.copy()

    if df["GAME_ID"].isna().any():
        raise ValueError("Missing game IDs")

    df["GAME_ID"] = (
        df["GAME_ID"]
        .astype(str)
        .str.zfill(10)
    )

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    ).dt.strftime("%Y-%m-%d")

    df["TEAM_ID"] = pd.to_numeric(
        df["TEAM_ID"],
        errors="raise"
    ).astype(int)

    df["PTS"] = pd.to_numeric(
        df["PTS"],
        errors="raise"
    )

    if "PLAYER_ID" in df.columns:

        df["PLAYER_ID"] = pd.to_numeric(
            df["PLAYER_ID"],
            errors="raise"
        ).astype(int)

    df["SEASON"] = SEASON
    df["SEASON_TYPE"] = SEASON_TYPE
    df["IS_PLAYOFF"] = 0

    df["COLLECTED_AT_UTC"] = (
        datetime.now(timezone.utc).isoformat()
    )

    return df


# ==========================================
# FILTER COMPLETED GAMES
# ==========================================

def filter_completed_games(df):

    df = df.copy()

    completed_game_ids = []
    excluded_game_ids = []

    for game_id, game in df.groupby("GAME_ID"):

        valid = (
            len(game) == 2
            and game["TEAM_ID"].nunique() == 2
            and game["WL"].eq("W").sum() == 1
            and game["WL"].eq("L").sum() == 1
            and game["PTS"].notna().all()
            and game["MIN"].notna().all()
            and game["MIN"].ge(240).all()
        )

        if valid:

            completed_game_ids.append(game_id)

        else:

            excluded_game_ids.append(game_id)

    excluded = df[
        df["GAME_ID"].isin(excluded_game_ids)
    ].copy()

    completed = df[
        df["GAME_ID"].isin(completed_game_ids)
    ].copy()

    save_csv(
        excluded,
        OUTPUT_DIR / "excluded_unfinished_games.csv"
    )

    logger.info(
        f"Total received games: "
        f"{df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Completed games: "
        f"{len(completed_game_ids)}"
    )

    logger.info(
        f"Temporarily excluded games: "
        f"{len(excluded_game_ids)}"
    )

    logger.info(
        f"Completed team records: "
        f"{len(completed)}"
    )

    if completed.empty:

        raise ValueError(
            "No completed games available"
        )

    return completed


# ==========================================
# VALIDATE COMMON DATA
# ==========================================

def validate_common(df):

    if df.empty:
        raise ValueError("Empty dataset")

    required = [
        "GAME_ID",
        "TEAM_ID",
        "GAME_DATE",
        "MATCHUP",
        "WL",
        "PTS",
        "MIN"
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

    if not df["WL"].isin(["W", "L"]).all():
        raise ValueError(
            "Invalid game results"
        )

    if df["PTS"].lt(0).any():
        raise ValueError(
            "Negative points detected"
        )

    if not df["GAME_ID"].str.fullmatch(
        r"\d{10}"
    ).all():
        raise ValueError(
            "Invalid game ID format"
        )

    if not df["SEASON"].eq(SEASON).all():
        raise ValueError(
            "Season mismatch"
        )


# ==========================================
# VALIDATE TEAM DATA
# ==========================================

def validate_teams(df):

    validate_common(df)

    if df.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():
        raise ValueError(
            "Duplicate team records"
        )

    counts = df.groupby(
        "GAME_ID"
    ).size()

    if not counts.eq(2).all():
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

    winner_points = df.loc[
        df["WL"] == "W"
    ].set_index("GAME_ID")["PTS"]

    loser_points = df.loc[
        df["WL"] == "L"
    ].set_index("GAME_ID")["PTS"]

    if not (
        winner_points.sort_index()
        > loser_points.sort_index()
    ).all():
        raise ValueError(
            "Score and result mismatch"
        )

    logger.info(
        "TEAM VALIDATION PASSED"
    )


# ==========================================
# VALIDATE PLAYER DATA
# ==========================================

def validate_players(df):

    validate_common(df)

    required = [
        "PLAYER_ID",
        "PLAYER_NAME"
    ]

    for column in required:

        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

        if df[column].isna().any():
            raise ValueError(
                f"Missing values: {column}"
            )

    if df.duplicated(
        ["GAME_ID", "PLAYER_ID"]
    ).any():
        raise ValueError(
            "Duplicate player records"
        )

    logger.info(
        "PLAYER VALIDATION PASSED"
    )


# ==========================================
# COLLECT DATA
# ==========================================

def collect_data(data_type, completed_game_ids=None):

    label = (
        "TEAM"
        if data_type == "T"
        else "PLAYER"
    )

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            logger.info(
                f"Requesting {label} | "
                f"{SEASON} | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = leaguegamelog.LeagueGameLog(
                season=SEASON,
                season_type_all_star=SEASON_TYPE,
                player_or_team_abbreviation=data_type,
                league_id="00",
                timeout=TIMEOUT
            )

            df = response.get_data_frames()[0]

            if df.empty:
                raise ValueError(
                    "API returned empty dataset"
                )

            df = normalize_data(df)

            if data_type == "T":

                df = filter_completed_games(df)

                validate_teams(df)

                sort_columns = [
                    "GAME_DATE",
                    "GAME_ID",
                    "TEAM_ID"
                ]

            else:

                if completed_game_ids is None:

                    raise ValueError(
                        "Completed game IDs are required"
                    )

                original_count = len(df)

                df = df[
                    df["GAME_ID"].isin(completed_game_ids)
                ].copy()

                logger.info(
                    f"Excluded player records: "
                    f"{original_count - len(df)}"
                )

                validate_players(df)

                sort_columns = [
                    "GAME_DATE",
                    "GAME_ID",
                    "TEAM_ID",
                    "PLAYER_ID"
                ]

            df = df.sort_values(
                sort_columns
            )

            logger.info(
                f"SUCCESS | {label} | "
                f"Records: {len(df)} | "
                f"Games: {df['GAME_ID'].nunique()}"
            )

            return df

        except Exception as error:

            logger.error(
                f"{label} | "
                f"Attempt {attempt} failed: "
                f"{error}"
            )

            if attempt < MAX_RETRIES:

                time.sleep(
                    10 * (2 ** (attempt - 1))
                )

    return None


# ==========================================
# CROSS-DATASET VALIDATION
# ==========================================

def cross_validate(teams, players):

    team_keys = set(
        zip(
            teams["GAME_ID"],
            teams["TEAM_ID"]
        )
    )

    player_keys = set(
        zip(
            players["GAME_ID"],
            players["TEAM_ID"]
        )
    )

    missing_player_keys = (
        team_keys - player_keys
    )

    unexpected_player_keys = (
        player_keys - team_keys
    )

    logger.info(
        f"Missing player game-team pairs: "
        f"{len(missing_player_keys)}"
    )

    logger.info(
        f"Unexpected player game-team pairs: "
        f"{len(unexpected_player_keys)}"
    )

    player_totals = (
        players.groupby(
            ["GAME_ID", "TEAM_ID"],
            as_index=False
        )["PTS"]
        .sum()
        .rename(
            columns={
                "PTS": "PLAYER_TOTAL_PTS"
            }
        )
    )

    comparison = teams[[
        "GAME_ID",
        "TEAM_ID",
        "TEAM_NAME",
        "GAME_DATE",
        "PTS"
    ]].merge(
        player_totals,
        on=["GAME_ID", "TEAM_ID"],
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    comparison["POINT_DIFFERENCE"] = (
        comparison["PTS"]
        - comparison["PLAYER_TOTAL_PTS"]
    )

    issues = comparison[
        (comparison["_merge"] != "both")
        | (comparison["POINT_DIFFERENCE"] != 0)
    ].copy()

    save_csv(
        issues,
        OUTPUT_DIR / "validation_issues.csv"
    )

    if not issues.empty:

        logger.warning(
            f"Validation issues: {len(issues)}"
        )

        print(
            issues.head(20).to_string(
                index=False
            )
        )

        return False

    logger.info(
        "CROSS VALIDATION PASSED"
    )

    return True


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 65)
    logger.info("CURRENT NBA SEASON COLLECTION")
    logger.info("=" * 65)

    logger.info(f"Season: {SEASON}")
    logger.info(f"Season type: {SEASON_TYPE}")

    # Collect team data

    teams = collect_data("T")

    if teams is None:

        logger.error(
            "Team collection failed. "
            "Existing dataset preserved."
        )

        return

    time.sleep(REQUEST_DELAY)

    # Collect player data

    completed_game_ids = set(
        teams["GAME_ID"].unique()
    )

    players = collect_data(
        "P",
        completed_game_ids=completed_game_ids
    )

    if players is None:

        logger.error(
            "Player collection failed. "
            "Existing datasets preserved."
        )

        return

    # Validate both datasets

    valid = cross_validate(
        teams,
        players
    )

    if not valid:

        logger.error(
            "Cross validation failed. "
            "Existing validated datasets preserved."
        )

        save_csv(
            teams,
            TEAM_DIR /
            f"current_teams_{SEASON}_review.csv"
        )

        save_csv(
            players,
            PLAYER_DIR /
            f"current_players_{SEASON}_review.csv"
        )

        return

    # Save validated datasets

    team_output = (
        TEAM_DIR /
        f"current_teams_{SEASON}.csv"
    )

    player_output = (
        PLAYER_DIR /
        f"current_players_{SEASON}.csv"
    )

    save_csv(
        teams,
        team_output
    )

    save_csv(
        players,
        player_output
    )

    # Collection metadata

    metadata = pd.DataFrame([{
        "SEASON": SEASON,
        "SEASON_TYPE": SEASON_TYPE,
        "COLLECTED_AT_UTC":
            datetime.now(timezone.utc).isoformat(),
        "TEAM_RECORDS": len(teams),
        "PLAYER_RECORDS": len(players),
        "UNIQUE_GAMES":
            teams["GAME_ID"].nunique(),
        "UNIQUE_TEAMS":
            teams["TEAM_ID"].nunique(),
        "UNIQUE_PLAYERS":
            players["PLAYER_ID"].nunique(),
        "FIRST_GAME_DATE":
            teams["GAME_DATE"].min(),
        "LAST_GAME_DATE":
            teams["GAME_DATE"].max(),
        "VALIDATION_STATUS": "PASSED"
    }])

    save_csv(
        metadata,
        OUTPUT_DIR / "collection_metadata.csv"
    )

    elapsed = (
        time.time() - start_time
    ) / 60

    # ======================================
    # FINAL SUMMARY
    # ======================================

    logger.info("=" * 65)
    logger.info("CURRENT SEASON COLLECTION SUMMARY")
    logger.info("=" * 65)

    logger.info(
        f"Season: {SEASON}"
    )

    logger.info(
        f"Team records: {len(teams)}"
    )

    logger.info(
        f"Player records: {len(players)}"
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
        f"Unique players: "
        f"{players['PLAYER_ID'].nunique()}"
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
        f"Elapsed minutes: {elapsed:.2f}"
    )

    logger.info(
        f"Team dataset: {team_output}"
    )

    logger.info(
        f"Player dataset: {player_output}"
    )

    logger.info(
        "CURRENT SEASON COLLECTION COMPLETED"
    )

    print("\nTEAM COLUMNS:")
    print(teams.columns.tolist())

    print("\nPLAYER COLUMNS:")
    print(players.columns.tolist())

    print("\nLATEST TEAM RECORDS:")
    print(
        teams[[
            "GAME_DATE",
            "TEAM_NAME",
            "MATCHUP",
            "WL",
            "PTS"
        ]].tail(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()

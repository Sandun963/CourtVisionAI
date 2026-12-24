
from pathlib import Path
from datetime import datetime, timezone
import logging
import json
import time

import pandas as pd
import numpy as np

from nba_api.stats.endpoints import scheduleleaguev2


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEASON = "2026-27"
LEAGUE_ID = "00"

TIMEOUT = 90
MAX_RETRIES = 3

UPCOMING_DAYS = 14

TEAM_FILE = (
    ROOT
    / "data/raw/current_season/teams"
    / f"current_teams_{SEASON}.csv"
)

OUTPUT_DIR = (
    ROOT / "data/raw/current_season/schedule"
)

SNAPSHOT_DIR = OUTPUT_DIR / "snapshots"

LOG_DIR = ROOT / "logs"

for directory in [
    OUTPUT_DIR,
    SNAPSHOT_DIR,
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
            LOG_DIR / "upcoming_schedule.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# SAFE FILE SAVING
# ==========================================

def save_csv(df, path):

    temp_path = path.with_suffix(".tmp")

    df.to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(path)


def save_json(data, path):

    temp_path = path.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temp_path.replace(path)


# ==========================================
# LOAD COMPLETED GAMES
# ==========================================

def load_completed_games():

    if not TEAM_FILE.exists():

        raise FileNotFoundError(
            f"Missing dataset: {TEAM_FILE}"
        )

    df = pd.read_csv(
        TEAM_FILE,
        dtype={"GAME_ID": str},
        low_memory=False
    )

    required = [
        "GAME_ID",
        "GAME_DATE",
        "TEAM_ID",
        "TEAM_NAME",
        "TEAM_ABBREVIATION",
        "WL"
    ]

    missing = set(required) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.empty:

        raise ValueError(
            "Completed-game dataset is empty"
        )

    if df[required].isna().any().any():

        raise ValueError(
            "Missing required completed-game values"
        )

    df["GAME_ID"] = (
        df["GAME_ID"].str.zfill(10)
    )

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    ).dt.normalize()

    df["TEAM_ID"] = pd.to_numeric(
        df["TEAM_ID"],
        errors="raise"
    ).astype(int)

    if df.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate completed-game records"
        )

    if not df.groupby(
        "GAME_ID"
    ).size().eq(2).all():

        raise ValueError(
            "Invalid team count per game"
        )

    if not df["WL"].isin(
        ["W", "L"]
    ).all():

        raise ValueError(
            "Unfinished games detected"
        )

    wins = df["WL"].eq("W").groupby(
        df["GAME_ID"]
    ).sum()

    if not wins.eq(1).all():

        raise ValueError(
            "Invalid winner count"
        )

    if df["TEAM_ID"].nunique() != 30:

        raise ValueError(
            "Expected 30 NBA teams"
        )

    logger.info(
        f"Completed games: "
        f"{df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Completed team records: {len(df)}"
    )

    logger.info(
        "COMPLETED GAME VALIDATION PASSED"
    )

    return df


# ==========================================
# COLLECT SEASON SCHEDULE
# ==========================================

def collect_schedule():

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            logger.info(
                f"Requesting NBA schedule | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = (
                scheduleleaguev2.ScheduleLeagueV2(
                    league_id=LEAGUE_ID,
                    season=SEASON,
                    timeout=TIMEOUT
                )
            )

            raw = response.get_dict()

            save_json(
                raw,
                OUTPUT_DIR
                / f"raw_schedule_{SEASON}.json"
            )

            logger.info(
                f"Raw response keys: {list(raw.keys())}"
            )

            league_schedule = raw.get(
                "leagueSchedule"
            )

            if not isinstance(
                league_schedule,
                dict
            ):

                raise ValueError(
                    "leagueSchedule not found "
                    "in API response"
                )

            game_dates = league_schedule.get(
                "gameDates",
                []
            )

            if not game_dates:

                raise ValueError(
                    "No schedule dates returned"
                )

            records = []

            for date_group in game_dates:

                group_date = date_group.get(
                    "gameDate"
                )

                for game in date_group.get(
                    "games",
                    []
                ):

                    record = game.copy()

                    record["scheduleGroupDate"] = (
                        group_date
                    )

                    records.append(record)

            if not records:

                raise ValueError(
                    "No schedule games returned"
                )

            schedule = pd.json_normalize(
                records,
                sep="_"
            )

            save_csv(
                schedule,
                OUTPUT_DIR
                / f"raw_schedule_{SEASON}.csv"
            )

            logger.info(
                f"Raw schedule records: "
                f"{len(schedule)}"
            )

            logger.info(
                f"Raw schedule columns: "
                f"{len(schedule.columns)}"
            )

            logger.info(
                f"Available columns: "
                f"{list(schedule.columns)}"
            )

            return schedule

        except Exception as error:

            last_error = str(error)

            logger.warning(
                f"Schedule request failed: "
                f"{last_error}"
            )

            if attempt < MAX_RETRIES:

                delay = (
                    10 * 2 ** (attempt - 1)
                )

                logger.info(
                    f"Retrying in {delay} seconds"
                )

                time.sleep(delay)

    raise RuntimeError(
        f"Schedule collection failed: {last_error}"
    )


# ==========================================
# NORMALIZE SCHEDULE
# ==========================================

def normalize_schedule(raw):

    required = [
        "gameId",
        "gameStatus",
        "gameStatusText",
        "gameDateTimeUTC",
        "homeTeam_teamId",
        "awayTeam_teamId"
    ]

    missing = set(required) - set(raw.columns)

    if missing:

        raise ValueError(
            f"Missing API columns: {missing}"
        )

    column_mapping = {

        "gameId": "GAME_ID",

        "gameCode": "GAME_CODE",

        "gameStatus": "GAME_STATUS",

        "gameStatusText": "GAME_STATUS_TEXT",

        "gameDateEst": "GAME_DATE_EST",

        "scheduleGroupDate":
            "SCHEDULE_GROUP_DATE",

        "gameDateTimeUTC":
            "GAME_DATETIME_UTC",

        "gameDateTimeEst":
            "GAME_DATETIME_EST",

        "gameLabel": "GAME_LABEL",

        "gameSubLabel": "GAME_SUB_LABEL",

        "gameSubtype": "GAME_SUBTYPE",

        "weekNumber": "WEEK_NUMBER",

        "arenaName": "ARENA_NAME",

        "arenaCity": "ARENA_CITY",

        "arenaState": "ARENA_STATE",

        "postponedStatus":
            "POSTPONED_STATUS",

        "homeTeam_teamId":
            "HOME_TEAM_ID",

        "homeTeam_teamName":
            "HOME_TEAM_NAME",

        "homeTeam_teamCity":
            "HOME_TEAM_CITY",

        "homeTeam_teamTricode":
            "HOME_TEAM_ABBREVIATION",

        "awayTeam_teamId":
            "AWAY_TEAM_ID",

        "awayTeam_teamName":
            "AWAY_TEAM_NAME",

        "awayTeam_teamCity":
            "AWAY_TEAM_CITY",

        "awayTeam_teamTricode":
            "AWAY_TEAM_ABBREVIATION"

    }

    available = [
        column
        for column in column_mapping
        if column in raw.columns
    ]

    df = raw[available].rename(
        columns=column_mapping
    ).copy()

    # Stable schema for optional API columns.

    for column in column_mapping.values():

        if column not in df.columns:

            df[column] = pd.NA

    df["GAME_ID"] = (
        df["GAME_ID"]
        .astype("string")
        .str.strip()
        .str.zfill(10)
    )

    df["GAME_STATUS"] = pd.to_numeric(
        df["GAME_STATUS"],
        errors="coerce"
    ).astype("Int64")

    for column in [
        "HOME_TEAM_ID",
        "AWAY_TEAM_ID"
    ]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).astype("Int64")

    df["GAME_DATETIME_UTC"] = pd.to_datetime(
        df["GAME_DATETIME_UTC"],
        errors="coerce",
        utc=True,
        format="mixed"
    )

    # Use the NBA schedule date for rest calculations.
    # Do not use Sri Lanka calendar dates.

    nba_dates = pd.to_datetime(
        df["GAME_DATE_EST"]
        .astype("string")
        .str.slice(0, 10),
        errors="coerce",
        format="mixed"
    )

    group_dates = pd.to_datetime(
        df["SCHEDULE_GROUP_DATE"],
        errors="coerce",
        format="mixed"
    )

    df["GAME_DATE"] = (
        nba_dates.fillna(group_dates)
        .dt.strftime("%Y-%m-%d")
    )

    # Classify game types by NBA game ID prefix.

    game_types = {

        "001": "Pre Season",

        "002": "Regular Season",

        "003": "All Star",

        "004": "Playoffs",

        "005": "Play In",

        "006": "NBA Cup"

    }

    df["SEASON_TYPE"] = (
        df["GAME_ID"]
        .str[:3]
        .map(game_types)
        .fillna("Unknown")
    )

    df["SEASON"] = SEASON

    df["COLLECTED_AT_UTC"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    # Combine team city and nickname.

    for side in ["HOME", "AWAY"]:

        city = f"{side}_TEAM_CITY"

        name = f"{side}_TEAM_NAME"

        df[name] = (

            df[city].fillna("").astype(str)

            + " "

            + df[name].fillna("").astype(str)

        ).str.strip()

    return df


# ==========================================
# VALIDATE SEASON SCHEDULE
# ==========================================

def validate_schedule(df, completed):

    if df.empty:

        raise ValueError(
            "Normalized schedule is empty"
        )

    if df["GAME_ID"].isna().any():

        raise ValueError(
            "Missing schedule game IDs"
        )

    if not df["GAME_ID"].str.fullmatch(
        r"\d{10}"
    ).all():

        raise ValueError(
            "Invalid schedule game IDs"
        )

    if df["GAME_ID"].duplicated().any():

        duplicates = df[
            df["GAME_ID"].duplicated(
                keep=False
            )
        ]

        save_csv(
            duplicates,
            OUTPUT_DIR
            / "duplicate_schedule_games.csv"
        )

        raise ValueError(
            "Duplicate schedule game IDs"
        )

    completed_ids = set(
        completed["GAME_ID"]
    )

    schedule_ids = set(
        df["GAME_ID"]
    )

    missing_ids = (
        completed_ids - schedule_ids
    )

    if missing_ids:

        save_csv(
            pd.DataFrame({
                "GAME_ID": sorted(missing_ids)
            }),
            OUTPUT_DIR
            / "missing_completed_games.csv"
        )

        raise ValueError(
            f"{len(missing_ids)} completed games "
            "are missing from the season schedule"
        )

    logger.info(
        "COMPLETED GAME COVERAGE PASSED"
    )

    # Check scheduled team IDs against completed games.

    completed_schedule = df[
        df["GAME_ID"].isin(completed_ids)
    ]

    home = completed_schedule[
        ["GAME_ID", "HOME_TEAM_ID"]
    ].rename(
        columns={"HOME_TEAM_ID": "TEAM_ID"}
    )

    away = completed_schedule[
        ["GAME_ID", "AWAY_TEAM_ID"]
    ].rename(
        columns={"AWAY_TEAM_ID": "TEAM_ID"}
    )

    scheduled_pairs = pd.concat(
        [home, away],
        ignore_index=True
    )

    expected_pairs = completed[
        ["GAME_ID", "TEAM_ID"]
    ]

    comparison = expected_pairs.merge(
        scheduled_pairs,
        on=["GAME_ID", "TEAM_ID"],
        how="outer",
        indicator=True
    )

    mismatches = comparison[
        comparison["_merge"] != "both"
    ]

    save_csv(
        mismatches,
        OUTPUT_DIR
        / "schedule_team_mismatches.csv"
    )

    if not mismatches.empty:

        raise ValueError(
            "Schedule team IDs do not match "
            "completed-game data"
        )

    logger.info(
        "SCHEDULE TEAM VALIDATION PASSED"
    )

    logger.info(
        "SCHEDULE VALIDATION PASSED"
    )


# ==========================================
# EXTRACT UPCOMING GAMES
# ==========================================

def extract_upcoming(
    schedule,
    completed,
    now
):

    completed_ids = set(
        completed["GAME_ID"]
    )

    valid_team_ids = set(
        completed["TEAM_ID"]
    )

    regular = schedule[
        schedule["SEASON_TYPE"].eq(
            "Regular Season"
        )
    ].copy()

    scheduled = regular[
        regular["GAME_STATUS"].eq(1)
    ].copy()

    invalid_status = scheduled[
        "GAME_STATUS_TEXT"
    ].fillna("").astype(str).str.contains(
        r"postpon|cancel|suspend|TBD",
        case=False,
        regex=True
    )

    postponed_status = scheduled[
        "POSTPONED_STATUS"
    ].fillna("").astype(str).str.strip()

    postponed_mask = postponed_status.str.contains(
        r"postpon|cancel|suspend|^P$",
        case=False,
        regex=True
    )

    valid_mask = (

        ~invalid_status

        & ~postponed_mask

        & ~scheduled["GAME_ID"].isin(
            completed_ids
        )

        & scheduled["GAME_DATETIME_UTC"].notna()

        & scheduled["GAME_DATE"].notna()

        & scheduled["HOME_TEAM_ID"].isin(
            valid_team_ids
        )

        & scheduled["AWAY_TEAM_ID"].isin(
            valid_team_ids
        )

        & scheduled["HOME_TEAM_ID"].ne(
            scheduled["AWAY_TEAM_ID"]
        )

        & scheduled["GAME_DATETIME_UTC"].gt(
            now
        )

    ).fillna(False)

    excluded = scheduled[
        ~valid_mask
    ].copy()

    save_csv(
        excluded,
        OUTPUT_DIR
        / "excluded_schedule_games.csv"
    )

    upcoming = scheduled[
        valid_mask
    ].copy()

    upcoming = upcoming.sort_values(
        ["GAME_DATETIME_UTC", "GAME_ID"]
    ).reset_index(drop=True)

    logger.info(
        f"Regular-season schedule games: "
        f"{len(regular)}"
    )

    logger.info(
        f"Excluded scheduled games: "
        f"{len(excluded)}"
    )

    logger.info(
        f"Upcoming regular-season games: "
        f"{len(upcoming)}"
    )

    return upcoming


# ==========================================
# BUILD TEAM SCHEDULE HISTORY
# ==========================================

def build_team_history(
    completed,
    upcoming
):

    actual = completed[
        ["GAME_ID", "GAME_DATE", "TEAM_ID"]
    ].copy()

    actual["SOURCE"] = "COMPLETED"

    home = upcoming[
        ["GAME_ID", "GAME_DATE", "HOME_TEAM_ID"]
    ].rename(
        columns={"HOME_TEAM_ID": "TEAM_ID"}
    )

    away = upcoming[
        ["GAME_ID", "GAME_DATE", "AWAY_TEAM_ID"]
    ].rename(
        columns={"AWAY_TEAM_ID": "TEAM_ID"}
    )

    projected = pd.concat(
        [home, away],
        ignore_index=True
    )

    projected["SOURCE"] = "SCHEDULED"

    history = pd.concat(
        [actual, projected],
        ignore_index=True
    )

    history["GAME_DATE"] = pd.to_datetime(
        history["GAME_DATE"],
        errors="raise"
    ).dt.normalize()

    history = history.drop_duplicates(
        subset=["GAME_ID", "TEAM_ID"],
        keep="first"
    )

    return history.sort_values(
        ["TEAM_ID", "GAME_DATE", "GAME_ID"]
    )


# ==========================================
# CALCULATE REST AND WORKLOAD
# ==========================================

def calculate_team_features(
    team_id,
    target_date,
    history
):

    target_date = pd.Timestamp(
        target_date
    ).normalize()

    previous_games = history[

        history["TEAM_ID"].eq(team_id)

        & history["GAME_DATE"].lt(target_date)

    ].copy()

    if previous_games.empty:

        return {

            "PREVIOUS_GAME_DATE": None,

            "REST_DAYS": np.nan,

            "B2B": np.nan,

            "GAMES_LAST7": 0,

            "GAMES_LAST14": 0,

            "REST_SOURCE": "UNKNOWN",

            "USES_PROJECTED_GAMES": 0

        }

    previous_game = previous_games.iloc[-1]

    previous_date = previous_game[
        "GAME_DATE"
    ]

    days_between = (
        target_date - previous_date
    ).days

    rest_days = max(
        days_between - 1,
        0
    )

    last7 = previous_games[
        previous_games["GAME_DATE"].ge(
            target_date
            - pd.Timedelta(days=7)
        )
    ]

    last14 = previous_games[
        previous_games["GAME_DATE"].ge(
            target_date
            - pd.Timedelta(days=14)
        )
    ]

    uses_projected = (

        last14["SOURCE"].eq(
            "SCHEDULED"
        ).any()

        or previous_game["SOURCE"] == "SCHEDULED"

    )

    return {

        "PREVIOUS_GAME_DATE":
            previous_date.strftime("%Y-%m-%d"),

        "REST_DAYS":
            rest_days,

        "B2B":
            int(days_between == 1),

        "GAMES_LAST7":
            len(last7),

        "GAMES_LAST14":
            len(last14),

        "REST_SOURCE":
            previous_game["SOURCE"],

        "USES_PROJECTED_GAMES":
            int(uses_projected)

    }


# ==========================================
# ADD UPCOMING GAME FEATURES
# ==========================================

def add_schedule_features(
    upcoming,
    completed
):

    logger.info(
        "Calculating team rest and workload"
    )

    history = build_team_history(
        completed,
        upcoming
    )

    feature_names = [

        "PREVIOUS_GAME_DATE",

        "REST_DAYS",

        "B2B",

        "GAMES_LAST7",

        "GAMES_LAST14",

        "REST_SOURCE",

        "USES_PROJECTED_GAMES"

    ]

    result = upcoming.copy()

    for side in ["HOME", "AWAY"]:

        features = [

            calculate_team_features(

                team_id=int(
                    game[f"{side}_TEAM_ID"]
                ),

                target_date=game["GAME_DATE"],

                history=history

            )

            for _, game in result.iterrows()

        ]

        feature_df = pd.DataFrame(
            features,
            columns=feature_names,
            index=result.index
        )

        feature_df = feature_df.add_prefix(
            f"{side}_"
        )

        result = pd.concat(
            [result, feature_df],
            axis=1
        )

    result["REST_ADVANTAGE"] = (

        result["HOME_REST_DAYS"]

        - result["AWAY_REST_DAYS"]

    )

    result["WORKLOAD_DIFF_LAST7"] = (

        result["HOME_GAMES_LAST7"]

        - result["AWAY_GAMES_LAST7"]

    )

    result["WORKLOAD_DIFF_LAST14"] = (

        result["HOME_GAMES_LAST14"]

        - result["AWAY_GAMES_LAST14"]

    )

    # Sri Lanka currently uses UTC+05:30.

    sri_lanka_timezone = timezone(
        pd.Timedelta(hours=5, minutes=30)
        .to_pytimedelta()
    )

    result["GAME_DATETIME_SL"] = (

        result["GAME_DATETIME_UTC"]

        .dt.tz_convert(sri_lanka_timezone)

    )

    return result


# ==========================================
# VALIDATE UPCOMING DATASET
# ==========================================

def validate_upcoming(
    df,
    completed,
    now
):

    if df.empty:

        logger.warning(
            "No upcoming games available"
        )

        return

    if df["GAME_ID"].duplicated().any():

        raise ValueError(
            "Duplicate upcoming game IDs"
        )

    if not df["GAME_STATUS"].eq(1).all():

        raise ValueError(
            "Invalid upcoming game status"
        )

    if not df["GAME_DATETIME_UTC"].gt(
        now
    ).all():

        raise ValueError(
            "Past games in upcoming dataset"
        )

    completed_ids = set(
        completed["GAME_ID"]
    )

    upcoming_ids = set(
        df["GAME_ID"]
    )

    if completed_ids.intersection(
        upcoming_ids
    ):

        raise ValueError(
            "Completed games in upcoming dataset"
        )

    if df["HOME_TEAM_ID"].eq(
        df["AWAY_TEAM_ID"]
    ).any():

        raise ValueError(
            "Identical home and away teams"
        )

    for side in ["HOME", "AWAY"]:

        rest = df[
            f"{side}_REST_DAYS"
        ].dropna()

        if rest.lt(0).any():

            raise ValueError(
                "Negative rest days"
            )

        b2b = df[
            f"{side}_B2B"
        ].dropna()

        if not b2b.isin([0, 1]).all():

            raise ValueError(
                "Invalid back-to-back indicator"
            )

        if (

            df[f"{side}_GAMES_LAST7"]

            > df[f"{side}_GAMES_LAST14"]

        ).any():

            raise ValueError(
                "Invalid workload calculation"
            )

    logger.info(
        "UPCOMING SCHEDULE VALIDATION PASSED"
    )


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 65)

    logger.info(
        "COURTVISION AI - UPCOMING GAME SCHEDULE"
    )

    logger.info("=" * 65)

    logger.info(
        f"Season: {SEASON}"
    )

    # Step 1: Load completed games.

    completed = load_completed_games()

    # Step 2: Collect schedule.

    raw = collect_schedule()

    # Step 3: Normalize and validate.

    schedule = normalize_schedule(raw)

    validate_schedule(
        schedule,
        completed
    )

    now = pd.Timestamp.now(
        tz="UTC"
    )

    logger.info(
        f"Prediction cutoff UTC: {now}"
    )

    # Check for finished schedule games that
    # are not yet available in the local dataset.

    final_games = schedule[

        schedule["SEASON_TYPE"].eq(
            "Regular Season"
        )

        & schedule["GAME_STATUS"].eq(3)

    ]

    missing_local = final_games[
        ~final_games["GAME_ID"].isin(
            completed["GAME_ID"]
        )
    ]

    save_csv(
        missing_local,
        OUTPUT_DIR
        / "completed_games_missing_locally.csv"
    )

    if not missing_local.empty:

        raise ValueError(

            f"{len(missing_local)} completed games "
            "are missing locally. Run "
            "update_current_season.py first."

        )

    # Step 4: Extract future games.

    upcoming = extract_upcoming(
        schedule,
        completed,
        now
    )

    # Step 5: Calculate schedule features.

    upcoming = add_schedule_features(
        upcoming,
        completed
    )

    # Step 6: Validate final dataset.

    validate_upcoming(
        upcoming,
        completed,
        now
    )

    # Step 7: Create prediction window.

    cutoff = now + pd.Timedelta(
        days=UPCOMING_DAYS
    )

    upcoming_window = upcoming[
        upcoming["GAME_DATETIME_UTC"].le(
            cutoff
        )
    ].copy()

    # Step 8: Save datasets.

    schedule_file = (

        OUTPUT_DIR

        / f"full_schedule_{SEASON}.csv"

    )

    upcoming_file = (

        OUTPUT_DIR

        / f"upcoming_games_{SEASON}.csv"

    )

    window_file = (

        OUTPUT_DIR

        / f"upcoming_next_{UPCOMING_DAYS}_days.csv"

    )

    save_csv(
        schedule,
        schedule_file
    )

    save_csv(
        upcoming,
        upcoming_file
    )

    save_csv(
        upcoming_window,
        window_file
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    save_csv(
        upcoming,
        SNAPSHOT_DIR
        / f"upcoming_games_{timestamp}.csv"
    )

    # Step 9: Generate collection metadata.

    elapsed = time.time() - start_time

    summary = {

        "SEASON": SEASON,

        "COLLECTED_AT_UTC":
            now.isoformat(),

        "FULL_SCHEDULE_RECORDS":
            len(schedule),

        "COMPLETED_LOCAL_GAMES":
            completed["GAME_ID"].nunique(),

        "UPCOMING_GAMES":
            len(upcoming),

        "PREDICTION_WINDOW_DAYS":
            UPCOMING_DAYS,

        "UPCOMING_WINDOW_GAMES":
            len(upcoming_window),

        "HOME_BACK_TO_BACK_GAMES":
            int(upcoming["HOME_B2B"].eq(1).sum()),

        "AWAY_BACK_TO_BACK_GAMES":
            int(upcoming["AWAY_B2B"].eq(1).sum()),

        "TOTAL_COLUMNS":
            len(upcoming.columns),

        "ELAPSED_SECONDS":
            round(elapsed, 2),

        "VALIDATION_STATUS":
            "PASSED"

    }

    save_csv(
        pd.DataFrame([summary]),
        OUTPUT_DIR
        / "collection_metadata.csv"
    )

    # Step 10: Print final summary.

    logger.info("=" * 65)

    logger.info(
        "UPCOMING SCHEDULE COLLECTION SUMMARY"
    )

    logger.info("=" * 65)

    for key, value in summary.items():

        logger.info(
            f"{key}: {value}"
        )

    if not upcoming.empty:

        logger.info(
            f"First upcoming game UTC: "
            f"{upcoming['GAME_DATETIME_UTC'].min()}"
        )

        logger.info(
            f"Last upcoming game UTC: "
            f"{upcoming['GAME_DATETIME_UTC'].max()}"
        )

    logger.info(
        f"Full schedule saved: {schedule_file}"
    )

    logger.info(
        f"Upcoming games saved: {upcoming_file}"
    )

    logger.info(
        f"Prediction window saved: {window_file}"
    )

    if not upcoming_window.empty:

        display_columns = [

            "GAME_DATETIME_SL",

            "AWAY_TEAM_ABBREVIATION",

            "HOME_TEAM_ABBREVIATION",

            "AWAY_REST_DAYS",

            "HOME_REST_DAYS",

            "AWAY_B2B",

            "HOME_B2B",

            "REST_ADVANTAGE"

        ]

        print("\nNEXT 20 UPCOMING GAMES:")

        print(

            upcoming_window[
                display_columns
            ]

            .head(20)

            .to_string(index=False)

        )

    logger.info(
        "UPCOMING SCHEDULE COLLECTION COMPLETED"
    )


if __name__ == "__main__":

    main()

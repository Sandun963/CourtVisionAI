
from pathlib import Path
from datetime import datetime, timezone
import logging
import json
import time

import numpy as np
import pandas as pd

from nba_api.stats.endpoints import scoreboardv3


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
    / "data/raw/current_season/quarter_scores"
)

CACHE_DIR = OUTPUT_DIR / "daily"

JSON_DIR = OUTPUT_DIR / "json"

LOG_DIR = ROOT / "logs"

TIMEOUT = 60

REQUEST_DELAY = 5

MAX_RETRIES = 3

# None = collect all available dates
# 3 = test using the first three dates

MAX_DATES = None

for directory in [
    OUTPUT_DIR,
    CACHE_DIR,
    JSON_DIR,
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
            LOG_DIR / "current_quarter_scores.log",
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
            ensure_ascii=False,
            indent=2
        )

    temp_path.replace(path)


# ==========================================
# LOAD CURRENT SEASON DATA
# ==========================================

def load_current_games():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"GAME_ID": str},
        low_memory=False
    )

    required = [
        "GAME_ID",
        "GAME_DATE",
        "TEAM_ID",
        "TEAM_NAME",
        "TEAM_ABBREVIATION",
        "MATCHUP",
        "PTS",
        "WL"
    ]

    if df.empty:

        raise ValueError("Empty input dataset")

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
    ).dt.strftime("%Y-%m-%d")

    df["TEAM_ID"] = pd.to_numeric(
        df["TEAM_ID"],
        errors="raise"
    ).astype(int)

    df["PTS"] = pd.to_numeric(
        df["PTS"],
        errors="raise"
    )

    if df.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate team-game records"
        )

    if not df.groupby(
        "GAME_ID"
    ).size().eq(2).all():

        raise ValueError(
            "Invalid team count per game"
        )

    if not df["WL"].isin(["W", "L"]).all():

        raise ValueError(
            "Unfinished games in input dataset"
        )

    if not df.groupby(
        "GAME_ID"
    )["GAME_DATE"].nunique().eq(1).all():

        raise ValueError(
            "Inconsistent game dates"
        )

    logger.info(
        f"Team records: {len(df)}"
    )

    logger.info(
        f"Unique games: "
        f"{df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique dates: "
        f"{df['GAME_DATE'].nunique()}"
    )

    logger.info(
        "INPUT VALIDATION PASSED"
    )

    return df


# ==========================================
# VALIDATE QUARTER DATA
# ==========================================

def validate_quarters(df, expected):

    required = [
        "GAME_ID",
        "GAME_DATE",
        "TEAM_ID",
        "TEAM_ABBREVIATION",
        "IS_HOME",
        "PTS_QTR1",
        "PTS_QTR2",
        "PTS_QTR3",
        "PTS_QTR4",
        "FIRST_HALF_PTS",
        "SECOND_HALF_PTS",
        "REGULATION_PTS",
        "OVERTIME_PTS",
        "OVERTIME_PERIODS",
        "PTS"
    ]

    if df.empty:

        raise ValueError(
            "Empty quarter dataset"
        )

    for column in required:

        if column not in df.columns:

            raise ValueError(
                f"Missing quarter column: {column}"
            )

    if df[required].isna().any().any():

        raise ValueError(
            "Missing required quarter values"
        )

    if df.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate quarter records"
        )

    if not df.groupby(
        "GAME_ID"
    ).size().eq(2).all():

        raise ValueError(
            "Invalid quarter team counts"
        )

    if not df["IS_HOME"].isin([0, 1]).all():

        raise ValueError(
            "Invalid home/away values"
        )

    if not df.groupby(
        "GAME_ID"
    )["IS_HOME"].sum().eq(1).all():

        raise ValueError(
            "Invalid scoreboard home/away assignments"
        )

    quarter_columns = [
        "PTS_QTR1",
        "PTS_QTR2",
        "PTS_QTR3",
        "PTS_QTR4"
    ]

    numeric_columns = quarter_columns + [
        "FIRST_HALF_PTS",
        "SECOND_HALF_PTS",
        "REGULATION_PTS",
        "OVERTIME_PTS",
        "OVERTIME_PERIODS",
        "PTS"
    ]

    for column in numeric_columns:

        values = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if (
            values.isna().any()
            or not np.isfinite(values).all()
            or values.lt(0).any()
            or not values.mod(1).eq(0).all()
        ):

            raise ValueError(
                f"Invalid values in {column}"
            )

    first_half = (
        df["PTS_QTR1"]
        + df["PTS_QTR2"]
    )

    second_half = (
        df["PTS_QTR3"]
        + df["PTS_QTR4"]
    )

    regulation = df[
        quarter_columns
    ].sum(axis=1)

    if not first_half.eq(
        df["FIRST_HALF_PTS"]
    ).all():

        raise ValueError(
            "First-half score mismatch"
        )

    if not second_half.eq(
        df["SECOND_HALF_PTS"]
    ).all():

        raise ValueError(
            "Second-half score mismatch"
        )

    if not regulation.eq(
        df["REGULATION_PTS"]
    ).all():

        raise ValueError(
            "Regulation score mismatch"
        )

    if not df.groupby(
        "GAME_ID"
    )["OVERTIME_PERIODS"].nunique().eq(1).all():

        raise ValueError(
            "Overtime period count mismatch"
        )

    # Validate individual overtime periods

    overtime_columns = [
        column
        for column in df.columns
        if column.startswith("PTS_OT")
    ]

    max_overtime = int(
        df["OVERTIME_PERIODS"].max()
    )

    overtime_total = pd.Series(
        0,
        index=df.index,
        dtype=float
    )

    for period in range(
        1,
        max_overtime + 1
    ):

        column = f"PTS_OT{period}"

        if column not in df.columns:

            raise ValueError(
                f"Missing overtime column: {column}"
            )

    for column in overtime_columns:

        period = int(
            column.replace("PTS_OT", "")
        )

        played = (
            df["OVERTIME_PERIODS"] >= period
        )

        values = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if values[played].isna().any():

            raise ValueError(
                f"Missing played overtime score: {column}"
            )

        values = values.fillna(0)

        if (
            not np.isfinite(values).all()
            or values.lt(0).any()
            or not values.mod(1).eq(0).all()
        ):

            raise ValueError(
                f"Invalid overtime score: {column}"
            )

        if not values[~played].eq(0).all():

            raise ValueError(
                f"Unexpected overtime score: {column}"
            )

        overtime_total += values

    if not overtime_total.eq(
        df["OVERTIME_PTS"]
    ).all():

        raise ValueError(
            "Overtime score mismatch"
        )

    calculated_final = (
        df["REGULATION_PTS"]
        + df["OVERTIME_PTS"]
    )

    if not calculated_final.eq(
        df["PTS"]
    ).all():

        raise ValueError(
            "Calculated final score mismatch"
        )

    # Compare against existing team dataset

    comparison = df[
        [
            "GAME_ID",
            "TEAM_ID",
            "GAME_DATE",
            "PTS"
        ]
    ].merge(
        expected[
            [
                "GAME_ID",
                "TEAM_ID",
                "GAME_DATE",
                "PTS"
            ]
        ],
        on=[
            "GAME_ID",
            "TEAM_ID",
            "GAME_DATE"
        ],
        how="outer",
        suffixes=(
            "_QUARTER",
            "_EXPECTED"
        ),
        indicator=True,
        validate="one_to_one"
    )

    if not comparison[
        "_merge"
    ].eq("both").all():

        raise ValueError(
            "Game-team coverage mismatch"
        )

    if not comparison[
        "PTS_QUARTER"
    ].eq(
        comparison["PTS_EXPECTED"]
    ).all():

        raise ValueError(
            "Final score mismatch against team data"
        )

    return True


# ==========================================
# EXTRACT QUARTER SCORES FROM RAW JSON
# ==========================================

def extract_quarters(
    raw,
    game_date,
    expected
):

    scoreboard = raw["scoreboard"]

    returned_date = scoreboard.get(
        "gameDate"
    )

    if returned_date:

        returned_date = pd.to_datetime(
            returned_date
        ).strftime("%Y-%m-%d")

        if returned_date != game_date:

            raise ValueError(
                "Scoreboard date mismatch"
            )

    games = scoreboard["games"]

    expected_game_ids = set(
        expected["GAME_ID"]
    )

    records = []

    collected_at = datetime.now(
        timezone.utc
    ).isoformat()

    for game in games:

        game_id = str(
            game["gameId"]
        ).zfill(10)

        # Ignore games not included in our
        # validated completed-game snapshot.

        if game_id not in expected_game_ids:

            continue

        game_status = int(
            game["gameStatus"]
        )

        if game_status != 3:

            raise ValueError(
                f"Game is not final: {game_id}"
            )

        final_period = int(
            game["period"]
        )

        if final_period < 4:

            raise ValueError(
                f"Invalid final period: {game_id}"
            )

        overtime_periods = (
            final_period - 4
        )

        for side, is_home in [
            ("homeTeam", 1),
            ("awayTeam", 0)
        ]:

            team = game[side]

            period_scores = {}

            for period in team["periods"]:

                period_number = int(
                    period["period"]
                )

                score = int(
                    period["score"]
                )

                if period_number in period_scores:

                    raise ValueError(
                        f"Duplicate period: {game_id}"
                    )

                if score < 0:

                    raise ValueError(
                        f"Negative period score: {game_id}"
                    )

                period_scores[
                    period_number
                ] = score

            expected_periods = set(
                range(
                    1,
                    final_period + 1
                )
            )

            if set(
                period_scores
            ) != expected_periods:

                raise ValueError(
                    f"Missing or unexpected periods: "
                    f"{game_id}"
                )

            q1 = period_scores[1]

            q2 = period_scores[2]

            q3 = period_scores[3]

            q4 = period_scores[4]

            regulation = (
                q1 + q2 + q3 + q4
            )

            overtime_points = sum(
                score
                for period, score
                in period_scores.items()
                if period > 4
            )

            final_score = int(
                team["score"]
            )

            if (
                regulation + overtime_points
                != final_score
            ):

                raise ValueError(
                    f"Final score mismatch: "
                    f"{game_id} | "
                    f"{team['teamTricode']}"
                )

            record = {
                "GAME_ID": game_id,
                "GAME_DATE": game_date,
                "TEAM_ID": int(
                    team["teamId"]
                ),
                "TEAM_ABBREVIATION": (
                    team["teamTricode"]
                ),
                "IS_HOME": is_home,
                "PTS_QTR1": q1,
                "PTS_QTR2": q2,
                "PTS_QTR3": q3,
                "PTS_QTR4": q4,
                "FIRST_HALF_PTS": q1 + q2,
                "SECOND_HALF_PTS": q3 + q4,
                "REGULATION_PTS": regulation,
                "OVERTIME_PTS": overtime_points,
                "OVERTIME_PERIODS": overtime_periods,
                "PTS": final_score,
                "SEASON": SEASON,
                "SEASON_TYPE": "Regular Season",
                "COLLECTED_AT_UTC": collected_at
            }

            for period, score in (
                period_scores.items()
            ):

                if period > 4:

                    record[
                        f"PTS_OT{period - 4}"
                    ] = score

            records.append(record)

    df = pd.DataFrame(records)

    if df.empty:

        raise ValueError(
            f"No matching games: {game_date}"
        )

    overtime_columns = [
        column
        for column in df.columns
        if column.startswith("PTS_OT")
    ]

    for column in overtime_columns:

        df[column] = (
            df[column]
            .fillna(0)
            .astype(int)
        )

    validate_quarters(
        df,
        expected
    )

    return df.sort_values(
        ["GAME_ID", "TEAM_ID"]
    )


# ==========================================
# COLLECT A SINGLE GAME DATE
# ==========================================

def collect_date(
    game_date,
    expected
):

    csv_file = (
        CACHE_DIR
        / f"quarters_{game_date}.csv"
    )

    json_file = (
        JSON_DIR
        / f"scoreboard_{game_date}.json"
    )

    # --------------------------------------
    # Reuse validated CSV cache
    # --------------------------------------

    if csv_file.exists():

        try:

            cached = pd.read_csv(
                csv_file,
                dtype={"GAME_ID": str}
            )

            cached["GAME_ID"] = (
                cached["GAME_ID"]
                .str.zfill(10)
            )

            validate_quarters(
                cached,
                expected
            )

            logger.info(
                f"CACHE | {game_date} | "
                f"Records: {len(cached)}"
            )

            return cached

        except Exception as error:

            logger.warning(
                f"Invalid CSV cache | "
                f"{game_date} | {error}"
            )

    # --------------------------------------
    # Reuse raw JSON cache
    # --------------------------------------

    if json_file.exists():

        try:

            with open(
                json_file,
                "r",
                encoding="utf-8"
            ) as file:

                raw = json.load(file)

            df = extract_quarters(
                raw,
                game_date,
                expected
            )

            save_csv(
                df,
                csv_file
            )

            logger.info(
                f"JSON CACHE | {game_date}"
            )

            return df

        except Exception as error:

            logger.warning(
                f"Invalid JSON cache | "
                f"{game_date} | {error}"
            )

    # --------------------------------------
    # Request API
    # --------------------------------------

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            logger.info(
                f"Requesting {game_date} | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = scoreboardv3.ScoreboardV3(
                game_date=game_date,
                league_id="00",
                timeout=TIMEOUT
            )

            raw = response.get_dict()

            # Preserve API response for diagnostics

            save_json(
                raw,
                json_file
            )

            df = extract_quarters(
                raw,
                game_date,
                expected
            )

            save_csv(
                df,
                csv_file
            )

            logger.info(
                f"SUCCESS | {game_date} | "
                f"Records: {len(df)} | "
                f"Games: "
                f"{df['GAME_ID'].nunique()}"
            )

            time.sleep(
                REQUEST_DELAY
            )

            return df

        except Exception as error:

            last_error = str(error)

            logger.warning(
                f"FAILED | {game_date} | "
                f"{last_error}"
            )

            if attempt < MAX_RETRIES:

                delay = (
                    10 * 2 ** (attempt - 1)
                )

                time.sleep(delay)

    raise RuntimeError(
        f"{game_date}: {last_error}"
    )


# ==========================================
# HOME / AWAY COMPARISON
# ==========================================

def compare_home_away(
    quarters,
    teams
):

    comparison = quarters[
        [
            "GAME_ID",
            "GAME_DATE",
            "TEAM_ID",
            "TEAM_ABBREVIATION",
            "IS_HOME"
        ]
    ].merge(
        teams[
            [
                "GAME_ID",
                "TEAM_ID",
                "TEAM_NAME",
                "MATCHUP"
            ]
        ],
        on=["GAME_ID", "TEAM_ID"],
        how="left",
        validate="one_to_one"
    )

    comparison = comparison.rename(
        columns={
            "IS_HOME": "SCOREBOARD_IS_HOME"
        }
    )

    home_mask = comparison[
        "MATCHUP"
    ].str.contains(
        "vs.",
        regex=False,
        na=False
    )

    away_mask = comparison[
        "MATCHUP"
    ].str.contains(
        "@",
        regex=False,
        na=False
    )

    comparison["MATCHUP_IS_HOME"] = (
        pd.Series(
            pd.NA,
            index=comparison.index,
            dtype="Int64"
        )
    )

    comparison.loc[
        home_mask & ~away_mask,
        "MATCHUP_IS_HOME"
    ] = 1

    comparison.loc[
        away_mask & ~home_mask,
        "MATCHUP_IS_HOME"
    ] = 0

    home_counts = home_mask.groupby(
        comparison["GAME_ID"]
    ).sum()

    away_counts = away_mask.groupby(
        comparison["GAME_ID"]
    ).sum()

    invalid_ids = home_counts.index[
        (home_counts != 1)
        | (away_counts != 1)
    ]

    comparison["MATCHUP_VALID"] = (
        ~comparison["GAME_ID"].isin(
            invalid_ids
        )
    ).astype(int)

    mismatches = comparison[
        (
            comparison["MATCHUP_VALID"] == 0
        )
        | (
            comparison["MATCHUP_IS_HOME"]
            .ne(
                comparison["SCOREBOARD_IS_HOME"]
            )
            .fillna(True)
        )
    ].copy()

    save_csv(
        mismatches,
        OUTPUT_DIR
        / "home_away_comparison.csv"
    )

    logger.info(
        f"Home/away comparison issues: "
        f"{mismatches['GAME_ID'].nunique()} games"
    )

    if not mismatches.empty:

        print(
            "\nHOME/AWAY COMPARISON:"
        )

        print(
            mismatches.to_string(
                index=False
            )
        )


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 65)

    logger.info(
        "CURRENT SEASON QUARTER SCORE COLLECTION"
    )

    logger.info("=" * 65)

    logger.info(f"Season: {SEASON}")

    teams = load_current_games()

    all_dates = sorted(
        teams["GAME_DATE"].unique()
    )

    selected_dates = all_dates

    if MAX_DATES is not None:

        selected_dates = (
            all_dates[:MAX_DATES]
        )

    failed_dates = []

    collected = []

    total_dates = len(
        selected_dates
    )

    # --------------------------------------
    # Collect daily scores
    # --------------------------------------

    try:

        for index, game_date in enumerate(
            selected_dates,
            start=1
        ):

            progress = (
                index / total_dates * 100
            )

            logger.info(
                f"PROGRESS | "
                f"{index}/{total_dates} | "
                f"{progress:.2f}%"
            )

            expected = teams[
                teams["GAME_DATE"]
                == game_date
            ].copy()

            try:

                df = collect_date(
                    game_date,
                    expected
                )

                collected.append(df)

            except Exception as error:

                failed_dates.append({
                    "GAME_DATE": game_date,
                    "ERROR": str(error)
                })

                logger.error(
                    f"DATE FAILED | {game_date}"
                )

    except KeyboardInterrupt:

        logger.warning(
            "Collection interrupted. "
            "Validated cache preserved."
        )

    # --------------------------------------
    # Rebuild from validated daily cache
    # --------------------------------------

    collected = []

    for game_date in all_dates:

        cache_file = (
            CACHE_DIR
            / f"quarters_{game_date}.csv"
        )

        if not cache_file.exists():

            continue

        try:

            df = pd.read_csv(
                cache_file,
                dtype={"GAME_ID": str}
            )

            df["GAME_ID"] = (
                df["GAME_ID"].str.zfill(10)
            )

            expected = teams[
                teams["GAME_DATE"]
                == game_date
            ]

            validate_quarters(
                df,
                expected
            )

            collected.append(df)

        except Exception as error:

            logger.warning(
                f"Cache excluded | "
                f"{game_date} | {error}"
            )

    # --------------------------------------
    # Save failed date report
    # --------------------------------------

    save_csv(
        pd.DataFrame(
            failed_dates,
            columns=[
                "GAME_DATE",
                "ERROR"
            ]
        ),
        OUTPUT_DIR / "failed_dates.csv"
    )

    if not collected:

        logger.error(
            "No validated quarter data available"
        )

        return

    combined = pd.concat(
        collected,
        ignore_index=True
    )

    overtime_columns = [
        column
        for column in combined.columns
        if column.startswith("PTS_OT")
    ]

    for column in overtime_columns:

        combined[column] = (
            combined[column]
            .fillna(0)
            .astype(int)
        )

    combined = combined.sort_values(
        [
            "GAME_DATE",
            "GAME_ID",
            "TEAM_ID"
        ]
    )

    # --------------------------------------
    # Validate combined dataset
    # --------------------------------------

    successful_dates = set(
        combined["GAME_DATE"]
    )

    missing_dates = sorted(
        set(all_dates)
        - successful_dates
    )

    expected_subset = teams[
        teams["GAME_DATE"].isin(
            successful_dates
        )
    ]

    validate_quarters(
        combined,
        expected_subset
    )

    logger.info(
        "COMBINED VALIDATION PASSED"
    )

    save_csv(
        pd.DataFrame({
            "GAME_DATE": missing_dates
        }),
        OUTPUT_DIR / "missing_dates.csv"
    )

    # --------------------------------------
    # Compare home / away assignments
    # --------------------------------------

    compare_home_away(
        combined,
        teams
    )

    # --------------------------------------
    # Save combined dataset
    # --------------------------------------

    complete = (
        len(missing_dates) == 0
        and len(combined) == len(teams)
    )

    if complete:

        output_file = (
            OUTPUT_DIR
            / f"current_quarters_{SEASON}.csv"
        )

    else:

        output_file = (
            OUTPUT_DIR
            / f"current_quarters_{SEASON}_partial.csv"
        )

    save_csv(
        combined,
        output_file
    )

    coverage = (
        len(combined) / len(teams) * 100
    )

    elapsed = (
        time.time() - start_time
    ) / 60

    # --------------------------------------
    # Final summary
    # --------------------------------------

    logger.info("=" * 65)

    logger.info(
        "CURRENT QUARTER COLLECTION SUMMARY"
    )

    logger.info("=" * 65)

    logger.info(
        f"Expected dates: {len(all_dates)}"
    )

    logger.info(
        f"Successful dates: "
        f"{len(successful_dates)}"
    )

    logger.info(
        f"Missing dates: {len(missing_dates)}"
    )

    logger.info(
        f"Expected records: {len(teams)}"
    )

    logger.info(
        f"Collected records: {len(combined)}"
    )

    logger.info(
        f"Unique games: "
        f"{combined['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: "
        f"{combined['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Overtime games: "
        f"{combined.loc[combined['OVERTIME_PERIODS'] > 0, 'GAME_ID'].nunique()}"
    )

    logger.info(
        f"Coverage: {coverage:.2f}%"
    )

    logger.info(
        f"Elapsed minutes: {elapsed:.2f}"
    )

    logger.info(
        f"Dataset saved: {output_file}"
    )

    print("\nLATEST QUARTER RECORDS:")

    display_columns = [
        "GAME_DATE",
        "TEAM_ABBREVIATION",
        "PTS_QTR1",
        "PTS_QTR2",
        "PTS_QTR3",
        "PTS_QTR4",
        "OVERTIME_PTS",
        "PTS"
    ]

    print(
        combined[display_columns]
        .tail(10)
        .to_string(index=False)
    )

    if complete:

        logger.info(
            "CURRENT QUARTER COLLECTION COMPLETED"
        )

    else:

        logger.warning(
            "CURRENT QUARTER COLLECTION PARTIAL"
        )


if __name__ == "__main__":

    main()

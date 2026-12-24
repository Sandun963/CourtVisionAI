
import time
import json
import logging
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import scoreboardv3


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "raw" / "games"
    / "all_historical_games.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "raw" / "quarter_scores"
)

CACHE_DIR = OUTPUT_DIR / "daily"
RAW_JSON_DIR = OUTPUT_DIR / "json"
TEST_JSON_DIR = OUTPUT_DIR / "v3_tests"

LOG_DIR = ROOT / "logs"

for directory in [
    OUTPUT_DIR,
    CACHE_DIR,
    RAW_JSON_DIR,
    LOG_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

MAX_RETRIES = 3
REQUEST_DELAY = 5
TIMEOUT = 60

# None = collect all historical dates.
# Set to 10 for a small initial test.
MAX_DATES = None


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "quarter_collection.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD HISTORICAL DATA
# ==========================================

def load_historical_data():

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"GAME_ID": str}
    )

    df["GAME_ID"] = df["GAME_ID"].str.zfill(10)

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    ).dt.strftime("%Y-%m-%d")

    if df.duplicated(["GAME_ID", "TEAM_ID"]).any():
        raise ValueError("Duplicate historical records")

    if not df.groupby("GAME_ID").size().eq(2).all():
        raise ValueError("Invalid historical game coverage")

    logger.info(f"Historical records: {len(df)}")

    logger.info(
        f"Historical games: {df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique game dates: {df['GAME_DATE'].nunique()}"
    )

    return df


# ==========================================
# VALIDATE QUARTER DATA
# ==========================================

def validate_data(df, expected):

    quarter_columns = [
        "PTS_QTR1",
        "PTS_QTR2",
        "PTS_QTR3",
        "PTS_QTR4"
    ]

    required_columns = [
        "GAME_ID",
        "TEAM_ID",
        "GAME_DATE",
        "IS_HOME",
        "PTS",
        "FIRST_HALF_PTS",
        "SECOND_HALF_PTS",
        "REGULATION_PTS",
        "OVERTIME_PTS",
        "OVERTIME_PERIODS"
    ] + quarter_columns

    if df.empty:
        raise ValueError("Empty quarter dataset")

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()

    df["GAME_ID"] = (
        df["GAME_ID"].astype(str).str.zfill(10)
    )

    if df[required_columns].isna().any().any():
        raise ValueError("Missing required values")

    if df.duplicated(["GAME_ID", "TEAM_ID"]).any():
        raise ValueError("Duplicate quarter records")

    if not df.groupby("GAME_ID").size().eq(2).all():
        raise ValueError("Incomplete game records")

    numeric_columns = quarter_columns + [
        "PTS",
        "FIRST_HALF_PTS",
        "SECOND_HALF_PTS",
        "REGULATION_PTS",
        "OVERTIME_PTS",
        "OVERTIME_PERIODS",
        "IS_HOME"
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

        if (df[col] < 0).any():
            raise ValueError(f"Negative value: {col}")

        if (df[col] % 1 != 0).any():
            raise ValueError(f"Non-integer value: {col}")

    if not df["IS_HOME"].isin([0, 1]).all():
        raise ValueError("Invalid home/away value")

    if not df.groupby("GAME_ID")["IS_HOME"].sum().eq(1).all():
        raise ValueError("Invalid home/away records")

    if not (
        df["PTS_QTR1"] + df["PTS_QTR2"]
        == df["FIRST_HALF_PTS"]
    ).all():
        raise ValueError("First-half score mismatch")

    if not (
        df["PTS_QTR3"] + df["PTS_QTR4"]
        == df["SECOND_HALF_PTS"]
    ).all():
        raise ValueError("Second-half score mismatch")

    regulation = df[quarter_columns].sum(axis=1)

    if not regulation.eq(df["REGULATION_PTS"]).all():
        raise ValueError("Regulation score mismatch")

    calculated_total = (
        regulation + df["OVERTIME_PTS"]
    )

    if not calculated_total.eq(df["PTS"]).all():
        raise ValueError("Quarter total mismatch")

    # Validate individual overtime scores
    max_ot = int(df["OVERTIME_PERIODS"].max())

    overtime_columns = [
        f"PTS_OT{i}"
        for i in range(1, max_ot + 1)
    ]

    for i, col in enumerate(overtime_columns, start=1):

        if col not in df.columns:
            raise ValueError(f"Missing overtime column: {col}")

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

        played = df["OVERTIME_PERIODS"] >= i

        if df.loc[played, col].isna().any():
            raise ValueError(f"Missing played overtime: {col}")

        df[col] = df[col].fillna(0)

        if (df[col] < 0).any():
            raise ValueError(f"Negative overtime score: {col}")

        if (df[col] % 1 != 0).any():
            raise ValueError(f"Invalid overtime score: {col}")

        if df.loc[~played, col].ne(0).any():
            raise ValueError(f"Unexpected overtime score: {col}")

    if overtime_columns:

        if not df[overtime_columns].sum(axis=1).eq(
            df["OVERTIME_PTS"]
        ).all():
            raise ValueError("Overtime total mismatch")

    elif df["OVERTIME_PTS"].ne(0).any():

        raise ValueError("Unexpected overtime points")

    if not df.groupby("GAME_ID")[
        "OVERTIME_PERIODS"
    ].nunique().eq(1).all():

        raise ValueError("Overtime period count mismatch")

    # Match against historical final scores
    expected = expected[
        ["GAME_ID", "TEAM_ID", "GAME_DATE", "PTS"]
    ].rename(columns={"PTS": "EXPECTED_PTS"})

    matched = expected.merge(
        df,
        on=["GAME_ID", "TEAM_ID", "GAME_DATE"],
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if matched["_merge"].ne("both").any():
        raise ValueError("Historical coverage mismatch")

    if not matched["EXPECTED_PTS"].eq(
        matched["PTS"]
    ).all():
        raise ValueError("Historical final score mismatch")

    return df


# ==========================================
# EXTRACT QUARTER SCORES
# ==========================================

def extract_quarters(raw, game_date, expected):

    scoreboard = raw["scoreboard"]

    if scoreboard["gameDate"] != game_date:
        raise ValueError("API date mismatch")

    games = scoreboard["games"]

    expected_ids = set(expected["GAME_ID"])

    records = []

    for game in games:

        game_id = str(game["gameId"]).zfill(10)

        if game_id not in expected_ids:
            continue

        if int(game["gameStatus"]) != 3:
            raise ValueError(f"Game not final: {game_id}")

        final_period = int(game["period"])

        if final_period < 4:
            raise ValueError("Invalid final period")

        for side in ["homeTeam", "awayTeam"]:

            team = game[side]

            periods = team.get("periods")

            if not periods:
                raise ValueError(
                    f"Missing period data: {game_id}"
                )

            scores = {}

            for period in periods:

                number = int(period["period"])
                score = int(period["score"])

                if number in scores:
                    raise ValueError("Duplicate period")

                if score < 0:
                    raise ValueError("Negative period score")

                scores[number] = score

            if set(scores) != set(
                range(1, final_period + 1)
            ):
                raise ValueError("Incomplete periods")

            regulation_points = sum(
                scores[q] for q in range(1, 5)
            )

            overtime_points = sum(
                score
                for period, score in scores.items()
                if period > 4
            )

            final_score = int(team["score"])

            if regulation_points + overtime_points != final_score:
                raise ValueError("Final score mismatch")

            record = {
                "GAME_ID": game_id,
                "GAME_DATE": game_date,
                "TEAM_ID": int(team["teamId"]),
                "TEAM_ABBREVIATION": team["teamTricode"],
                "IS_HOME": int(side == "homeTeam"),
                "PTS_QTR1": scores[1],
                "PTS_QTR2": scores[2],
                "PTS_QTR3": scores[3],
                "PTS_QTR4": scores[4],
                "FIRST_HALF_PTS": scores[1] + scores[2],
                "SECOND_HALF_PTS": scores[3] + scores[4],
                "REGULATION_PTS": regulation_points,
                "OVERTIME_PTS": overtime_points,
                "OVERTIME_PERIODS": final_period - 4,
                "PTS": final_score
            }

            for period, score in scores.items():

                if period > 4:

                    record[f"PTS_OT{period - 4}"] = score

            records.append(record)

    df = pd.DataFrame(records)

    return validate_data(df, expected)


# ==========================================
# SAVE FILE SAFELY
# ==========================================

def save_csv(df, output_file):

    temp_file = output_file.with_suffix(".tmp")

    df.to_csv(temp_file, index=False)

    temp_file.replace(output_file)


# ==========================================
# COLLECT ONE GAME DATE
# ==========================================

def collect_date(game_date, expected):

    csv_file = CACHE_DIR / f"quarters_{game_date}.csv"

    json_file = (
        RAW_JSON_DIR / f"scoreboard_{game_date}.json"
    )

    test_json_file = (
        TEST_JSON_DIR / f"scoreboard_v3_{game_date}.json"
    )

    # Reuse validated daily CSV
    if csv_file.exists():

        try:

            df = pd.read_csv(
                csv_file,
                dtype={"GAME_ID": str}
            )

            df = validate_data(df, expected)

            logger.info(f"CACHED CSV | {game_date}")

            return df

        except Exception as error:

            logger.warning(
                f"Invalid CSV cache: {error}"
            )

    # Reuse existing raw JSON
    for existing_json in [json_file, test_json_file]:

        if existing_json.exists():

            try:

                with open(
                    existing_json,
                    encoding="utf-8"
                ) as file:

                    raw = json.load(file)

                df = extract_quarters(
                    raw,
                    game_date,
                    expected
                )

                save_csv(df, csv_file)

                logger.info(f"CACHED JSON | {game_date}")

                return df

            except Exception as error:

                logger.warning(
                    f"Invalid JSON cache: {error}"
                )

    # Request new API data
    for attempt in range(1, MAX_RETRIES + 1):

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

            df = extract_quarters(
                raw,
                game_date,
                expected
            )

            # Save validated raw response
            temp_json = json_file.with_suffix(".tmp")

            with open(
                temp_json,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    raw,
                    file,
                    ensure_ascii=False
                )

            temp_json.replace(json_file)

            # Save validated CSV
            save_csv(df, csv_file)

            logger.info(
                f"SUCCESS | {game_date} | "
                f"Games: {df['GAME_ID'].nunique()} | "
                f"Records: {len(df)}"
            )

            time.sleep(REQUEST_DELAY)

            return df

        except Exception as error:

            logger.error(
                f"{game_date} | "
                f"Attempt {attempt} failed: {error}"
            )

            if attempt < MAX_RETRIES:

                wait_time = REQUEST_DELAY * (2 ** attempt)

                logger.info(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

    logger.error(f"FAILED DATE: {game_date}")

    time.sleep(REQUEST_DELAY)

    return None


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    logger.info("=" * 60)
    logger.info(
        "COURTVISION AI - HISTORICAL QUARTER COLLECTION"
    )
    logger.info("=" * 60)

    historical = load_historical_data()

    grouped = historical.groupby("GAME_DATE")

    all_dates = sorted(
        historical["GAME_DATE"].unique()
    )

    dates = all_dates

    if MAX_DATES is not None:
        dates = all_dates[:MAX_DATES]

    successful = []
    failed_dates = []

    start_time = time.monotonic()

    interrupted = False

    try:

        for index, game_date in enumerate(dates, start=1):

            progress = index / len(dates) * 100

            logger.info(
                f"PROGRESS | {index}/{len(dates)} | "
                f"{progress:.2f}%"
            )

            expected = grouped.get_group(game_date)

            df = collect_date(game_date, expected)

            if df is not None:

                successful.append(df)

            else:

                failed_dates.append(game_date)

    except KeyboardInterrupt:

        interrupted = True

        logger.warning(
            "Collection interrupted by user. "
            "Saved daily files are preserved."
        )

    if not successful:

        logger.error("No validated quarter data collected.")
        return

    combined = pd.concat(
        successful,
        ignore_index=True
    )

    # Fill absent overtime columns with zero
    overtime_columns = [
        col for col in combined.columns
        if col.startswith("PTS_OT")
    ]

    if overtime_columns:

        combined[overtime_columns] = (
            combined[overtime_columns]
            .fillna(0)
            .astype(int)
        )

    combined = combined.sort_values(
        ["GAME_DATE", "GAME_ID", "TEAM_ID"]
    ).reset_index(drop=True)

    completed_dates = set(combined["GAME_DATE"])

    expected_subset = historical[
        historical["GAME_DATE"].isin(completed_dates)
    ]

    combined = validate_data(
        combined,
        expected_subset
    )

    missing_dates = sorted(
        set(all_dates) - completed_dates
    )

    is_complete = (
        not missing_dates
        and len(combined) == len(historical)
    )

    if is_complete:

        combined = validate_data(combined, historical)

        output_file = (
            OUTPUT_DIR / "all_historical_quarters.csv"
        )

    else:

        output_file = (
            OUTPUT_DIR / "all_historical_quarters_partial.csv"
        )

    save_csv(combined, output_file)

    pd.DataFrame({
        "GAME_DATE": failed_dates
    }).to_csv(
        OUTPUT_DIR / "failed_dates.csv",
        index=False
    )

    pd.DataFrame({
        "GAME_DATE": missing_dates
    }).to_csv(
        OUTPUT_DIR / "missing_dates.csv",
        index=False
    )

    elapsed = time.monotonic() - start_time

    logger.info("=" * 60)
    logger.info("QUARTER COLLECTION SUMMARY")
    logger.info("=" * 60)

    logger.info(f"Total historical dates: {len(all_dates)}")

    logger.info(f"Successful dates: {len(completed_dates)}")

    logger.info(f"Failed dates: {len(failed_dates)}")

    logger.info(f"Missing dates: {len(missing_dates)}")

    logger.info(f"Total records: {len(combined)}")

    logger.info(
        f"Unique games: {combined['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: {combined['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Overtime games: "
        f"{combined.loc[combined['OVERTIME_PERIODS'] > 0, 'GAME_ID'].nunique()}"
    )

    logger.info(
        f"Coverage: {len(combined) / len(historical) * 100:.2f}%"
    )

    logger.info(f"Elapsed minutes: {elapsed / 60:.2f}")

    logger.info(f"Dataset saved: {output_file}")

    if is_complete:

        logger.info(
            "ALL HISTORICAL QUARTER DATA "
            "COLLECTED SUCCESSFULLY"
        )

    else:

        logger.warning(
            "Partial dataset saved. "
            "Run again to resume collection."
        )

    if interrupted:
        logger.info("Resume using the same command.")


if __name__ == "__main__":
    main()

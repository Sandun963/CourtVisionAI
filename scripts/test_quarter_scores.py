
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import scoreboardv2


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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_DATES = [
    "2016-10-25",
    "2020-08-01",
    "2025-10-21"
]

REQUEST_DELAY = 5
TIMEOUT = 60


# ==========================================
# LOAD EXISTING HISTORICAL DATA
# ==========================================

historical = pd.read_csv(
    INPUT_FILE,
    dtype={"GAME_ID": str}
)

historical["GAME_DATE"] = pd.to_datetime(
    historical["GAME_DATE"]
).dt.strftime("%Y-%m-%d")

historical["GAME_ID"] = (
    historical["GAME_ID"].str.zfill(10)
)


# ==========================================
# TEST QUARTER SCORE ENDPOINT
# ==========================================

def test_date(game_date):

    print("\n" + "=" * 60)
    print(f"TEST DATE: {game_date}")
    print("=" * 60)

    expected = historical[
        historical["GAME_DATE"] == game_date
    ][["GAME_ID", "TEAM_ID", "PTS"]].copy()

    expected = expected.rename(
        columns={"PTS": "EXPECTED_PTS"}
    )

    print(f"Expected games: {expected['GAME_ID'].nunique()}")
    print(f"Expected team records: {len(expected)}")

    try:

        response = scoreboardv2.ScoreboardV2(
            game_date=game_date,
            league_id="00",
            day_offset=0,
            timeout=TIMEOUT
        )

        df = response.line_score.get_data_frame()

        if df.empty:
            raise ValueError("Empty line score dataset")

        print("\nAvailable columns:")
        print(df.columns.tolist())

        required = [
            "GAME_ID",
            "TEAM_ID",
            "PTS_QTR1",
            "PTS_QTR2",
            "PTS_QTR3",
            "PTS_QTR4",
            "PTS"
        ]

        missing = [
            col for col in required
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        df["GAME_ID"] = (
            df["GAME_ID"].astype(str).str.zfill(10)
        )

        # Keep only games in our historical dataset
        df = df.merge(
            expected,
            on=["GAME_ID", "TEAM_ID"],
            how="inner",
            validate="one_to_one"
        )

        if df.empty:
            raise ValueError(
                "No matching historical games"
            )

        # Identify overtime columns
        overtime_columns = [
            col for col in df.columns
            if col.startswith("PTS_OT")
        ]

        quarter_columns = [
            "PTS_QTR1",
            "PTS_QTR2",
            "PTS_QTR3",
            "PTS_QTR4"
        ]

        for col in quarter_columns + overtime_columns + ["PTS"]:
            df[col] = pd.to_numeric(
                df[col],
                errors="raise"
            )

        if df[quarter_columns + ["PTS"]].isna().any().any():
            raise ValueError(
                "Missing quarter or final scores"
            )

        if overtime_columns:
            df[overtime_columns] = (
                df[overtime_columns].fillna(0)
            )

        # Calculate first-half points
        df["FIRST_HALF_PTS"] = (
            df["PTS_QTR1"] + df["PTS_QTR2"]
        )

        # Calculate second-half points
        df["SECOND_HALF_PTS"] = (
            df["PTS_QTR3"] + df["PTS_QTR4"]
        )

        # Calculate regulation points
        df["REGULATION_PTS"] = (
            df[quarter_columns].sum(axis=1)
        )

        # Calculate overtime points
        if overtime_columns:
            df["OVERTIME_PTS"] = (
                df[overtime_columns].sum(axis=1)
            )
        else:
            df["OVERTIME_PTS"] = 0

        df["CALCULATED_TOTAL"] = (
            df["REGULATION_PTS"]
            + df["OVERTIME_PTS"]
        )

        # Validate final scores
        invalid_totals = (
            df["CALCULATED_TOTAL"] != df["PTS"]
        ).sum()

        historical_mismatches = (
            df["PTS"] != df["EXPECTED_PTS"]
        ).sum()

        print(f"\nReceived team records: {len(df)}")
        print(f"Received games: {df['GAME_ID'].nunique()}")
        print(f"Invalid quarter totals: {invalid_totals}")
        print(f"Historical score mismatches: {historical_mismatches}")

        if len(df) != len(expected):
            raise ValueError(
                "Incomplete historical game coverage"
            )

        if invalid_totals or historical_mismatches:
            raise ValueError("Score validation failed")

        df["GAME_DATE"] = game_date

        sample_columns = [
            "GAME_ID",
            "TEAM_ID",
            "PTS_QTR1",
            "PTS_QTR2",
            "PTS_QTR3",
            "PTS_QTR4",
            "FIRST_HALF_PTS",
            "SECOND_HALF_PTS",
            "OVERTIME_PTS",
            "PTS"
        ]

        print("\nSAMPLE QUARTER SCORES:")

        print(
            df[sample_columns].to_string(index=False)
        )

        output_file = (
            OUTPUT_DIR /
            f"test_quarters_{game_date}.csv"
        )

        df.to_csv(output_file, index=False)

        print(f"\nDataset saved: {output_file}")
        print("STATUS: SUCCESS")

        return True

    except Exception as error:

        print(f"\nSTATUS: FAILED - {error}")

        return False


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    print("=" * 60)
    print("COURTVISION AI - QUARTER SCORE API TEST")
    print("=" * 60)

    results = {}

    for game_date in TEST_DATES:

        results[game_date] = test_date(game_date)

        time.sleep(REQUEST_DELAY)

    print("\n" + "=" * 60)
    print("QUARTER SCORE TEST SUMMARY")
    print("=" * 60)

    for game_date, success in results.items():

        status = "SUCCESS" if success else "FAILED"

        print(f"{game_date}: {status}")

    print(
        f"\nSuccessful tests: "
        f"{sum(results.values())}/{len(TEST_DATES)}"
    )


if __name__ == "__main__":
    main()

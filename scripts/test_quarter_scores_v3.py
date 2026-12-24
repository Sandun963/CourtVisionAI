
import time
import json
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
    / "v3_tests"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_DATES = [
    "2016-10-25",
    "2020-08-01",
    "2025-10-21",
    "2025-10-22"
]

TIMEOUT = 60
REQUEST_DELAY = 5


# ==========================================
# LOAD HISTORICAL DATA
# ==========================================

historical = pd.read_csv(
    INPUT_FILE,
    dtype={"GAME_ID": str}
)

historical["GAME_DATE"] = pd.to_datetime(
    historical["GAME_DATE"]
).dt.strftime("%Y-%m-%d")


# ==========================================
# TEST SCOREBOARD V3
# ==========================================

def test_date(game_date):

    print("\n" + "=" * 60)
    print(f"TEST DATE: {game_date}")
    print("=" * 60)

    expected = historical[
        historical["GAME_DATE"] == game_date
    ]

    print(
        f"Expected games: "
        f"{expected['GAME_ID'].nunique()}"
    )

    print(f"Expected team records: {len(expected)}")

    try:

        response = scoreboardv3.ScoreboardV3(
            game_date=game_date,
            league_id="00",
            timeout=TIMEOUT
        )

        # Save complete raw API response
        raw_data = response.get_dict()

        json_file = (
            OUTPUT_DIR /
            f"scoreboard_v3_{game_date}.json"
        )

        with open(
            json_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                raw_data,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nRaw JSON saved: {json_file}")

        print("\nTOP-LEVEL JSON KEYS:")
        print(list(raw_data.keys()))

        # Inspect available DataFrames
        frames = response.get_data_frames()

        print(f"\nTotal DataFrames: {len(frames)}")

        nonempty_frames = 0

        for index, df in enumerate(frames):

            print("\n" + "-" * 60)
            print(f"DATAFRAME {index + 1}")
            print("-" * 60)

            print(f"Records: {len(df)}")
            print(f"Columns: {len(df.columns)}")

            print("\nAvailable columns:")
            print(df.columns.tolist())

            if df.empty:

                print("Dataset is empty.")
                continue

            nonempty_frames += 1

            print("\nSample data:")

            print(
                df.head(4).to_string(
                    index=False
                )
            )

            output_file = (
                OUTPUT_DIR /
                f"v3_{game_date}_frame_{index + 1}.csv"
            )

            df.to_csv(
                output_file,
                index=False
            )

            print(f"\nCSV saved: {output_file}")

        if nonempty_frames == 0:

            raise ValueError(
                "All returned DataFrames are empty"
            )

        print("\nSTATUS: RESPONSE RECEIVED")

        return True

    except Exception as error:

        print(f"\nSTATUS: FAILED - {error}")

        return False


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    print("=" * 60)
    print("COURTVISION AI - SCOREBOARD V3 TEST")
    print("=" * 60)

    results = {}

    for game_date in TEST_DATES:

        results[game_date] = test_date(game_date)

        time.sleep(REQUEST_DELAY)

    print("\n" + "=" * 60)
    print("SCOREBOARD V3 TEST SUMMARY")
    print("=" * 60)

    for game_date, success in results.items():

        status = (
            "RESPONSE RECEIVED"
            if success
            else "FAILED"
        )

        print(f"{game_date}: {status}")

    print(
        f"\nSuccessful responses: "
        f"{sum(results.values())}/{len(TEST_DATES)}"
    )


if __name__ == "__main__":
    main()

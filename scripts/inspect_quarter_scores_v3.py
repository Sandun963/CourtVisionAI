
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

JSON_DIR = (
    ROOT / "data" / "raw" / "quarter_scores"
    / "v3_tests"
)

HISTORICAL_FILE = (
    ROOT / "data" / "raw" / "games"
    / "all_historical_games.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "raw" / "quarter_scores"
    / "validated_tests"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

historical = pd.read_csv(
    HISTORICAL_FILE,
    dtype={"GAME_ID": str}
)

historical["GAME_DATE"] = pd.to_datetime(
    historical["GAME_DATE"]
).dt.strftime("%Y-%m-%d")


def inspect_file(file_path):

    print("\n" + "=" * 60)
    print(f"INSPECTING: {file_path.name}")
    print("=" * 60)

    with open(file_path, encoding="utf-8") as file:
        raw = json.load(file)

    scoreboard = raw["scoreboard"]
    game_date = scoreboard["gameDate"]
    games = scoreboard["games"]

    expected = historical[
        historical["GAME_DATE"] == game_date
    ][["GAME_ID", "TEAM_ID", "PTS"]].copy()

    expected = expected.rename(
        columns={"PTS": "EXPECTED_PTS"}
    )

    print(f"Games available: {len(games)}")
    print(f"Expected games: {expected['GAME_ID'].nunique()}")

    expected_ids = set(expected["GAME_ID"])
    records = []

    for game in games:

        game_id = str(game["gameId"]).zfill(10)

        if game_id not in expected_ids:
            continue

        print(f"\nGAME ID: {game_id}")
        print(f"Game status: {game.get('gameStatusText')}")
        print(f"Game periods: {game.get('period')}")

        if int(game["gameStatus"]) != 3:
            raise ValueError(f"Game not final: {game_id}")

        for side in ["homeTeam", "awayTeam"]:

            team = game[side]

            print(f"\nTEAM: {team.get('teamTricode')}")
            print(f"Available keys: {list(team.keys())}")

            periods = team.get("periods")

            if not periods:

                print("\nTEAM JSON CONTENT:")
                print(json.dumps(team, indent=2))

                raise ValueError(
                    f"Quarter periods not available: "
                    f"{game_id} - {side}"
                )

            print("\nPERIOD DATA:")
            print(json.dumps(periods, indent=2))

            scores = {}

            for period in periods:

                period_number = int(period["period"])
                period_score = int(period["score"])

                if period_number in scores:
                    raise ValueError("Duplicate period")

                if period_score < 0:
                    raise ValueError("Negative period score")

                scores[period_number] = period_score

            final_period = int(game["period"])

            if final_period < 4:
                raise ValueError("Invalid final period")

            if set(scores) != set(range(1, final_period + 1)):
                raise ValueError("Incomplete period scores")

            final_score = int(team["score"])

            regulation_points = sum(
                scores[q] for q in range(1, 5)
            )

            overtime_points = sum(
                score
                for period, score in scores.items()
                if period > 4
            )

            calculated_total = (
                regulation_points + overtime_points
            )

            if calculated_total != final_score:
                raise ValueError(
                    f"Score mismatch: {game_id}"
                )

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

            # Preserve individual overtime scores
            for period, score in scores.items():

                if period > 4:
                    record[f"PTS_OT{period - 4}"] = score

            records.append(record)

    if not records:
        raise ValueError("No quarter records extracted")

    df = pd.DataFrame(records)

    validated = expected.merge(
        df,
        on=["GAME_ID", "TEAM_ID"],
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if validated["_merge"].ne("both").any():
        raise ValueError("Historical coverage mismatch")

    mismatches = (
        validated["EXPECTED_PTS"] != validated["PTS"]
    ).sum()

    if mismatches:
        raise ValueError("Historical final score mismatch")

    overtime_columns = [
        col for col in df.columns
        if col.startswith("PTS_OT")
    ]

    if overtime_columns:
        df[overtime_columns] = (
            df[overtime_columns].fillna(0).astype(int)
        )

    output_file = (
        OUTPUT_DIR / f"quarters_{game_date}.csv"
    )

    df.to_csv(output_file, index=False)

    print("\nVALIDATION SUMMARY")
    print(f"Team records: {len(df)}")
    print(f"Unique games: {df['GAME_ID'].nunique()}")
    print(f"Historical score mismatches: {mismatches}")

    print(
        f"Overtime games: "
        f"{df.loc[df['OVERTIME_PERIODS'] > 0, 'GAME_ID'].nunique()}"
    )

    print("\nQUARTER SCORE DATA:")
    print(df.to_string(index=False))

    print(f"\nDataset saved: {output_file}")
    print("STATUS: SUCCESS")

    return df


def main():

    print("=" * 60)
    print("COURTVISION AI - V3 QUARTER SCORE EXTRACTION")
    print("=" * 60)

    files = sorted(
        JSON_DIR.glob("scoreboard_v3_*.json")
    )

    if not files:
        print("No saved JSON files found.")
        return

    successful = []
    failed = []

    for file_path in files:

        try:

            df = inspect_file(file_path)
            successful.append(df)

        except Exception as error:

            failed.append(file_path.name)
            print(f"\nSTATUS: FAILED - {error}")

    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)

    print(f"Successful files: {len(successful)}")
    print(f"Failed files: {len(failed)}")

    if successful:

        combined = pd.concat(
            successful,
            ignore_index=True
        )

        print(f"Total team records: {len(combined)}")

        print(
            f"Total unique games: "
            f"{combined['GAME_ID'].nunique()}"
        )

    if failed:
        print(f"Failed filenames: {failed}")


if __name__ == "__main__":
    main()

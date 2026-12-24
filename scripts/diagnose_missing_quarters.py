
from pathlib import Path
import json
import time

import pandas as pd

from nba_api.stats.endpoints import scoreboardv2
from nba_api.stats.endpoints import scoreboardv3


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

GAME_DATE = "2018-01-28"

INPUT_FILE = (
    ROOT / "data" / "raw" / "games"
    / "all_historical_games.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "raw" / "quarter_scores"
    / "diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD EXPECTED HISTORICAL SCORES
# ==========================================

historical = pd.read_csv(
    INPUT_FILE,
    dtype={"GAME_ID": str}
)

historical["GAME_ID"] = (
    historical["GAME_ID"].str.zfill(10)
)

historical["GAME_DATE"] = pd.to_datetime(
    historical["GAME_DATE"]
).dt.strftime("%Y-%m-%d")

expected = historical[
    historical["GAME_DATE"] == GAME_DATE
][[
    "GAME_ID",
    "TEAM_ID",
    "TEAM_NAME",
    "PTS"
]].copy()

expected = expected.rename(
    columns={"PTS": "EXPECTED_PTS"}
)

print("=" * 70)
print("EXPECTED HISTORICAL SCORES")
print("=" * 70)

print(expected.to_string(index=False))

print(f"\nExpected games: {expected['GAME_ID'].nunique()}")
print(f"Expected records: {len(expected)}")


# ==========================================
# DIAGNOSE SCOREBOARD V3
# ==========================================

print("\n" + "=" * 70)
print("SCOREBOARD V3 DIAGNOSTICS")
print("=" * 70)

try:

    response = scoreboardv3.ScoreboardV3(
        game_date=GAME_DATE,
        league_id="00",
        timeout=60
    )

    raw = response.get_dict()

    with open(
        OUTPUT_DIR / f"scoreboard_v3_{GAME_DATE}.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(raw, file, indent=2)

    records = []

    for game in raw["scoreboard"]["games"]:

        game_id = str(game["gameId"]).zfill(10)

        for side in ["homeTeam", "awayTeam"]:

            team = game[side]

            periods = team.get("periods", [])

            scores = [
                int(period["score"])
                for period in periods
            ]

            records.append({
                "GAME_ID": game_id,
                "TEAM_ID": int(team["teamId"]),
                "TEAM": team["teamTricode"],
                "API_FINAL_PTS": int(team["score"]),
                "QUARTER_SUM": sum(scores),
                "PERIOD_COUNT": len(scores),
                "PERIOD_SCORES": str(scores)
            })

    v3 = pd.DataFrame(records)

    comparison = expected.merge(
        v3,
        on=["GAME_ID", "TEAM_ID"],
        how="outer",
        indicator=True
    )

    comparison["API_SCORE_MATCH"] = (
        comparison["EXPECTED_PTS"]
        == comparison["API_FINAL_PTS"]
    )

    comparison["QUARTER_SUM_MATCH"] = (
        comparison["API_FINAL_PTS"]
        == comparison["QUARTER_SUM"]
    )

    print(comparison.to_string(index=False))

    comparison.to_csv(
        OUTPUT_DIR / "v3_comparison.csv",
        index=False
    )

    mismatches = comparison[
        (~comparison["API_SCORE_MATCH"])
        | (~comparison["QUARTER_SUM_MATCH"])
        | (comparison["_merge"] != "both")
    ]

    print("\nV3 MISMATCHED RECORDS:")

    print(mismatches.to_string(index=False))

    print(f"\nV3 mismatch count: {len(mismatches)}")

except Exception as error:

    print(f"ScoreboardV3 error: {error}")


# ==========================================
# WAIT BEFORE NEXT API REQUEST
# ==========================================

time.sleep(5)


# ==========================================
# DIAGNOSE SCOREBOARD V2
# ==========================================

print("\n" + "=" * 70)
print("SCOREBOARD V2 DIAGNOSTICS")
print("=" * 70)

try:

    response = scoreboardv2.ScoreboardV2(
        game_date=GAME_DATE,
        league_id="00",
        day_offset=0,
        timeout=60
    )

    v2 = response.line_score.get_data_frame()

    if v2.empty:
        raise ValueError("Empty V2 line score dataset")

    v2["GAME_ID"] = (
        v2["GAME_ID"].astype(str).str.zfill(10)
    )

    v2.to_csv(
        OUTPUT_DIR / f"scoreboard_v2_{GAME_DATE}.csv",
        index=False
    )

    quarter_columns = [
        col for col in v2.columns
        if col.startswith("PTS_QTR")
        or col.startswith("PTS_OT")
    ]

    v2[quarter_columns] = (
        v2[quarter_columns]
        .apply(pd.to_numeric, errors="coerce")
    )

    v2["QUARTER_SUM"] = (
        v2[quarter_columns].sum(axis=1)
    )

    v2 = v2.rename(
        columns={"PTS": "API_FINAL_PTS"}
    )

    comparison = expected.merge(
        v2[[
            "GAME_ID",
            "TEAM_ID",
            "API_FINAL_PTS",
            "QUARTER_SUM"
        ] + quarter_columns],
        on=["GAME_ID", "TEAM_ID"],
        how="outer",
        indicator=True
    )

    comparison["API_SCORE_MATCH"] = (
        comparison["EXPECTED_PTS"]
        == comparison["API_FINAL_PTS"]
    )

    comparison["QUARTER_SUM_MATCH"] = (
        comparison["API_FINAL_PTS"]
        == comparison["QUARTER_SUM"]
    )

    print(comparison[[
        "GAME_ID",
        "TEAM_NAME",
        "EXPECTED_PTS",
        "API_FINAL_PTS",
        "QUARTER_SUM",
        "API_SCORE_MATCH",
        "QUARTER_SUM_MATCH",
        "_merge"
    ]].to_string(index=False))

    comparison.to_csv(
        OUTPUT_DIR / "v2_comparison.csv",
        index=False
    )

    mismatches = comparison[
        (~comparison["API_SCORE_MATCH"])
        | (~comparison["QUARTER_SUM_MATCH"])
        | (comparison["_merge"] != "both")
    ]

    print("\nV2 MISMATCHED RECORDS:")

    print(mismatches.to_string(index=False))

    print(f"\nV2 mismatch count: {len(mismatches)}")

except Exception as error:

    print(f"ScoreboardV2 error: {error}")


print("\n" + "=" * 70)
print("DIAGNOSTICS COMPLETED")
print("=" * 70)

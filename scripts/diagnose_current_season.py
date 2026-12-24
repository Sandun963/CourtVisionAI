
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data/raw/current_season/diagnostics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEASON = "2026-27"

print("=" * 70)
print("CURRENT SEASON DATA DIAGNOSTICS")
print("=" * 70)

response = leaguegamelog.LeagueGameLog(
    season=SEASON,
    season_type_all_star="Regular Season",
    player_or_team_abbreviation="T",
    league_id="00",
    timeout=120
)

df = response.get_data_frames()[0]

print(f"\nTotal records: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Unique games: {df['GAME_ID'].nunique()}")
print(f"Unique teams: {df['TEAM_ID'].nunique()}")

print("\nAVAILABLE COLUMNS:")
print(df.columns.tolist())

# Save original API response

df.to_csv(
    OUTPUT_DIR / "raw_current_team_data.csv",
    index=False
)

# Check missing values

print("\n" + "=" * 70)
print("MISSING VALUES BY COLUMN")
print("=" * 70)

missing = df.isna().sum()

print(missing.to_string())

# Check required columns

required = [
    "GAME_ID",
    "TEAM_ID",
    "GAME_DATE",
    "MATCHUP",
    "WL",
    "PTS",
    "MIN"
]

print("\n" + "=" * 70)
print("REQUIRED COLUMN VALIDATION")
print("=" * 70)

for column in required:

    if column not in df.columns:

        print(f"{column}: COLUMN NOT FOUND")

    else:

        count = df[column].isna().sum()

        status = "OK" if count == 0 else "MISSING"

        print(f"{column}: {count} | {status}")

# Identify problematic records

available_required = [
    column for column in required
    if column in df.columns
]

invalid = df[
    df[available_required].isna().any(axis=1)
].copy()

print("\n" + "=" * 70)
print("INVALID RECORDS")
print("=" * 70)

print(f"Invalid records: {len(invalid)}")

display_columns = [
    "GAME_ID",
    "GAME_DATE",
    "TEAM_ID",
    "TEAM_NAME",
    "MATCHUP",
    "WL",
    "MIN",
    "PTS"
]

display_columns = [
    column for column in display_columns
    if column in df.columns
]

if not invalid.empty:

    print(
        invalid[display_columns]
        .head(50)
        .to_string(index=False)
    )

    invalid.to_csv(
        OUTPUT_DIR / "invalid_team_records.csv",
        index=False
    )

# Check game results

print("\n" + "=" * 70)
print("GAME RESULT DISTRIBUTION")
print("=" * 70)

print(df["WL"].value_counts(dropna=False))

# Check game completeness

print("\n" + "=" * 70)
print("GAME COMPLETENESS")
print("=" * 70)

game_counts = df.groupby("GAME_ID").size()

print(game_counts.value_counts().sort_index())

incomplete_games = game_counts[game_counts != 2]

print(f"Incomplete games: {len(incomplete_games)}")

if not incomplete_games.empty:

    print(incomplete_games.head(20))

# Check latest games

print("\n" + "=" * 70)
print("LATEST GAME RECORDS")
print("=" * 70)

print(
    df.sort_values("GAME_DATE", ascending=False)
    [display_columns]
    .head(20)
    .to_string(index=False)
)

print("\nDIAGNOSTICS COMPLETED")

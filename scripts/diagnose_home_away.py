
from pathlib import Path

import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data/raw/current_season/teams"
    / "current_teams_2026-27.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/raw/current_season/diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(
    INPUT_FILE,
    dtype={"GAME_ID": str}
)

df["GAME_ID"] = df["GAME_ID"].str.zfill(10)

print("=" * 70)
print("HOME/AWAY ASSIGNMENT DIAGNOSTICS")
print("=" * 70)

print(f"Total records: {len(df)}")
print(f"Unique games: {df['GAME_ID'].nunique()}")


# ==========================================
# IDENTIFY HOME AND AWAY
# ==========================================

df["IS_HOME"] = (
    df["MATCHUP"]
    .str.contains("vs.", regex=False, na=False)
    .astype(int)
)

df["IS_AWAY"] = (
    df["MATCHUP"]
    .str.contains("@", regex=False, na=False)
    .astype(int)
)


# ==========================================
# CHECK GAME ASSIGNMENTS
# ==========================================

game_summary = df.groupby(
    "GAME_ID"
).agg(
    TEAM_COUNT=("TEAM_ID", "size"),
    HOME_COUNT=("IS_HOME", "sum"),
    AWAY_COUNT=("IS_AWAY", "sum")
).reset_index()

invalid_games = game_summary[
    (game_summary["TEAM_COUNT"] != 2)
    | (game_summary["HOME_COUNT"] != 1)
    | (game_summary["AWAY_COUNT"] != 1)
].copy()

print("\nHOME TEAM COUNT DISTRIBUTION:")

print(
    game_summary["HOME_COUNT"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nAWAY TEAM COUNT DISTRIBUTION:")

print(
    game_summary["AWAY_COUNT"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n" + "=" * 70)
print("INVALID GAME ASSIGNMENTS")
print("=" * 70)

print(f"Invalid games: {len(invalid_games)}")

print(
    f"Valid games: "
    f"{len(game_summary) - len(invalid_games)}"
)

if not invalid_games.empty:

    print("\nINVALID GAME SUMMARY:")

    print(
        invalid_games.to_string(index=False)
    )

    invalid_records = df[
        df["GAME_ID"].isin(
            invalid_games["GAME_ID"]
        )
    ].copy()

    display_columns = [
        "GAME_ID",
        "GAME_DATE",
        "TEAM_ID",
        "TEAM_NAME",
        "MATCHUP",
        "IS_HOME",
        "IS_AWAY",
        "WL",
        "PTS",
        "MIN"
    ]

    invalid_records = invalid_records.sort_values(
        ["GAME_DATE", "GAME_ID", "TEAM_ID"]
    )

    print("\nINVALID TEAM RECORDS:")

    print(
        invalid_records[display_columns]
        .to_string(index=False)
    )

    output_file = (
        OUTPUT_DIR
        / "invalid_home_away_assignments.csv"
    )

    invalid_records.to_csv(
        output_file,
        index=False
    )

    invalid_games.to_csv(
        OUTPUT_DIR / "invalid_home_away_games.csv",
        index=False
    )

    print(f"\nDiagnostic file saved: {output_file}")

else:

    print("\nAll game assignments are valid.")


# ==========================================
# CHECK UNKNOWN MATCHUP FORMATS
# ==========================================

unknown = df[
    (df["IS_HOME"] == 0)
    & (df["IS_AWAY"] == 0)
]

print("\nUNKNOWN MATCHUP FORMATS:")

print(f"Unknown records: {len(unknown)}")

if not unknown.empty:

    print(
        unknown[
            ["GAME_ID", "TEAM_NAME", "MATCHUP"]
        ].to_string(index=False)
    )


print("\n" + "=" * 70)
print("DIAGNOSTICS COMPLETED")
print("=" * 70)

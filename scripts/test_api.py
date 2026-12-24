
from pathlib import Path
from nba_api.stats.static import teams
from nba_api.stats.endpoints import leaguegamelog
from nba_api.live.nba.endpoints import scoreboard

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("COURTVISION AI - NBA API CONNECTIVITY TEST")
print("=" * 60)

# TEST 01 - Team Information
print("\n[TEST 01] NBA Team Information")

try:
    nba_teams = teams.get_teams()

    print(f"Total teams: {len(nba_teams)}")

    for team in nba_teams[:5]:
        print(team["id"], team["full_name"])

    print("STATUS: SUCCESS")

except Exception as e:
    print(f"STATUS: FAILED - {e}")


# TEST 02 - Historical Match Data
print("\n[TEST 02] Historical Match Data")

try:
    response = leaguegamelog.LeagueGameLog(
        season="2025-26",
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="T",
        timeout=60
    )

    df = response.get_data_frames()[0]

    if df.empty:
        raise ValueError("Empty dataset received")

    print(f"Total records: {len(df)}")
    print(f"Unique games: {df['GAME_ID'].nunique()}")

    print("\nAvailable columns:")
    print(df.columns.tolist())

    print("\nSample data:")
    print(df.head().to_string())

    output_file = DATA_DIR / "test_nba_games.csv"

    df.to_csv(output_file, index=False)

    print(f"\nDataset saved: {output_file}")
    print("STATUS: SUCCESS")

except Exception as e:
    print(f"STATUS: FAILED - {e}")


# TEST 03 - Live Scoreboard
print("\n[TEST 03] Live Scoreboard")

try:
    live_data = scoreboard.ScoreBoard(timeout=30)
    games = live_data.games.get_dict()

    print(f"Games available: {len(games)}")

    for game in games:
        home = game["homeTeam"]
        away = game["awayTeam"]

        print(
            f"{away['teamTricode']} {away['score']} "
            f"vs "
            f"{home['teamTricode']} {home['score']}"
        )

    print("STATUS: SUCCESS")

except Exception as e:
    print(f"STATUS: FAILED - {e}")


print("\n" + "=" * 60)
print("ALL TESTS COMPLETED")
print("=" * 60)

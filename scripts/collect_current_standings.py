
from pathlib import Path
from datetime import datetime, timezone
import logging
import time

import numpy as np
import pandas as pd

from nba_api.stats.endpoints import leaguestandingsv3


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEASON = "2026-27"

SEASON_TYPE = "Regular Season"

TEAM_FILE = (
    ROOT
    / "data/processed/current_season/advanced_team_stats"
    / f"current_advanced_team_stats_{SEASON}.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/raw/current_season/standings"
)

SNAPSHOT_DIR = OUTPUT_DIR / "snapshots"

LOG_DIR = ROOT / "logs"

TIMEOUT = 60

MAX_RETRIES = 3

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
            LOG_DIR / "current_standings.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# SAFE CSV SAVE
# ==========================================

def save_csv(df, path):

    temp_path = path.with_suffix(".tmp")

    df.to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(path)


# ==========================================
# LOAD LOCAL TEAM DATA
# ==========================================

def load_team_data():

    if not TEAM_FILE.exists():

        raise FileNotFoundError(
            TEAM_FILE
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
        "WL",
        "PTS",
        "OPP_PTS",
        "IS_HOME",
        "HOME_AWAY_VALID",
        "OFF_RATING_EST",
        "DEF_RATING_EST",
        "NET_RATING_EST",
        "PACE_EST"
    ]

    if df.empty:

        raise ValueError(
            "Empty team dataset"
        )

    for column in required:

        if column not in df.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    non_nullable = [
        column
        for column in required
        if column != "IS_HOME"
    ]

    if df[non_nullable].isna().any().any():

        raise ValueError(
            "Missing required team values"
        )

    df["GAME_ID"] = (
        df["GAME_ID"].str.zfill(10)
    )

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    )

    df["TEAM_ID"] = pd.to_numeric(
        df["TEAM_ID"],
        errors="raise"
    ).astype(int)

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

    if not df["WL"].isin(
        ["W", "L"]
    ).all():

        raise ValueError(
            "Invalid win/loss values"
        )

    wins_per_game = (
        df["WL"].eq("W")
        .groupby(df["GAME_ID"])
        .sum()
    )

    if not wins_per_game.eq(1).all():

        raise ValueError(
            "Invalid game outcomes"
        )

    if not df[
        "HOME_AWAY_VALID"
    ].isin([0, 1]).all():

        raise ValueError(
            "Invalid venue validity flags"
        )

    known = df["HOME_AWAY_VALID"].eq(1)

    if not df.loc[
        known, "IS_HOME"
    ].isin([0, 1]).all():

        raise ValueError(
            "Invalid known venue assignments"
        )

    if not df.loc[
        ~known, "IS_HOME"
    ].isna().all():

        raise ValueError(
            "Invalid unknown venue assignments"
        )

    if df["TEAM_ID"].nunique() != 30:

        raise ValueError(
            "Expected 30 NBA teams"
        )

    logger.info(
        f"Local team records: {len(df)}"
    )

    logger.info(
        f"Local games: "
        f"{df['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Local teams: "
        f"{df['TEAM_ID'].nunique()}"
    )

    logger.info(
        "LOCAL DATA VALIDATION PASSED"
    )

    return df


# ==========================================
# COLLECT NBA API STANDINGS
# ==========================================

def collect_api_standings():

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            logger.info(
                f"Requesting NBA standings | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = (
                leaguestandingsv3.LeagueStandingsV3(
                    league_id="00",
                    season=SEASON,
                    season_type=SEASON_TYPE,
                    timeout=TIMEOUT
                )
            )

            frames = response.get_data_frames()

            if not frames:

                raise ValueError(
                    "No standings dataset returned"
                )

            df = frames[0].copy()

            if df.empty:

                raise ValueError(
                    "Empty standings dataset"
                )

            required = [
                "TeamID",
                "TeamCity",
                "TeamName",
                "Conference",
                "Division",
                "WINS",
                "LOSSES",
                "WinPCT"
            ]

            for column in required:

                if column not in df.columns:

                    raise ValueError(
                        f"Missing API column: {column}"
                    )

            if df[required].isna().any().any():

                raise ValueError(
                    "Missing API standings values"
                )

            df["TeamID"] = pd.to_numeric(
                df["TeamID"],
                errors="raise"
            ).astype(int)

            for column in [
                "WINS",
                "LOSSES",
                "WinPCT"
            ]:

                df[column] = pd.to_numeric(
                    df[column],
                    errors="raise"
                )

            if df["TeamID"].duplicated().any():

                raise ValueError(
                    "Duplicate standings teams"
                )

            if len(df) != 30:

                raise ValueError(
                    f"Expected 30 teams, "
                    f"received {len(df)}"
                )

            if df[
                ["WINS", "LOSSES"]
            ].lt(0).any().any():

                raise ValueError(
                    "Negative win/loss values"
                )

            if not df[
                ["WINS", "LOSSES"]
            ].mod(1).eq(0).all().all():

                raise ValueError(
                    "Non-integer win/loss values"
                )

            if not df[
                "WinPCT"
            ].between(0, 1).all():

                raise ValueError(
                    "Invalid win percentage"
                )

            df["SEASON"] = SEASON

            df["SEASON_TYPE"] = SEASON_TYPE

            df["COLLECTED_AT_UTC"] = (
                datetime.now(
                    timezone.utc
                ).isoformat()
            )

            logger.info(
                f"API teams collected: {len(df)}"
            )

            logger.info(
                "API STANDINGS VALIDATION PASSED"
            )

            return df

        except Exception as error:

            last_error = str(error)

            logger.warning(
                f"API request failed: {last_error}"
            )

            if attempt < MAX_RETRIES:

                delay = (
                    10 * 2 ** (attempt - 1)
                )

                time.sleep(delay)

    raise RuntimeError(
        f"Standings collection failed: "
        f"{last_error}"
    )


# ==========================================
# CALCULATE CURRENT STREAK
# ==========================================

def calculate_streak(results):

    results = list(results)

    if not results:

        return 0, "N/A"

    latest_result = results[-1]

    count = 0

    for result in reversed(results):

        if result == latest_result:

            count += 1

        else:

            break

    signed_streak = (
        count
        if latest_result == "W"
        else -count
    )

    streak_text = (
        f"{latest_result}{count}"
    )

    return signed_streak, streak_text


# ==========================================
# CALCULATE LOCAL STANDINGS
# ==========================================

def calculate_local_standings(df):

    logger.info(
        "Calculating standings from local games"
    )

    records = []

    collected_at = datetime.now(
        timezone.utc
    ).isoformat()

    for team_id, team in df.groupby(
        "TEAM_ID"
    ):

        team = team.sort_values([
            "GAME_DATE",
            "GAME_ID"
        ])

        latest = team.iloc[-1]

        games_played = len(team)

        wins = int(
            team["WL"].eq("W").sum()
        )

        losses = int(
            team["WL"].eq("L").sum()
        )

        # ----------------------------------
        # Home / away performance
        # ----------------------------------

        home = team[
            team["HOME_AWAY_VALID"].eq(1)
            & team["IS_HOME"].eq(1)
        ]

        away = team[
            team["HOME_AWAY_VALID"].eq(1)
            & team["IS_HOME"].eq(0)
        ]

        unknown = team[
            team["HOME_AWAY_VALID"].eq(0)
        ]

        home_wins = int(
            home["WL"].eq("W").sum()
        )

        home_losses = int(
            home["WL"].eq("L").sum()
        )

        away_wins = int(
            away["WL"].eq("W").sum()
        )

        away_losses = int(
            away["WL"].eq("L").sum()
        )

        # ----------------------------------
        # Last 5, 10 and 20 games
        # ----------------------------------

        last5 = team.tail(5)

        last10 = team.tail(10)

        last20 = team.tail(20)

        streak, streak_text = (
            calculate_streak(
                team["WL"]
            )
        )

        record = {

            "TEAM_ID": int(team_id),

            "TEAM_NAME": latest[
                "TEAM_NAME"
            ],

            "TEAM_ABBREVIATION": latest[
                "TEAM_ABBREVIATION"
            ],

            "SEASON": SEASON,

            "SEASON_TYPE": SEASON_TYPE,

            "GP": games_played,

            "WINS": wins,

            "LOSSES": losses,

            "WIN_PCT": (
                wins / games_played
            ),

            "HOME_GP": len(home),

            "HOME_WINS": home_wins,

            "HOME_LOSSES": home_losses,

            "HOME_WIN_PCT": (
                home_wins / len(home)
                if len(home) > 0
                else np.nan
            ),

            "AWAY_GP": len(away),

            "AWAY_WINS": away_wins,

            "AWAY_LOSSES": away_losses,

            "AWAY_WIN_PCT": (
                away_wins / len(away)
                if len(away) > 0
                else np.nan
            ),

            "UNKNOWN_VENUE_GP": len(unknown),

            "UNKNOWN_VENUE_WINS": int(
                unknown["WL"].eq("W").sum()
            ),

            "UNKNOWN_VENUE_LOSSES": int(
                unknown["WL"].eq("L").sum()
            ),

            "LAST5_GP": len(last5),

            "LAST5_WINS": int(
                last5["WL"].eq("W").sum()
            ),

            "LAST5_LOSSES": int(
                last5["WL"].eq("L").sum()
            ),

            "LAST5_WIN_PCT": (
                last5["WL"].eq("W").mean()
            ),

            "LAST10_GP": len(last10),

            "LAST10_WINS": int(
                last10["WL"].eq("W").sum()
            ),

            "LAST10_LOSSES": int(
                last10["WL"].eq("L").sum()
            ),

            "LAST10_WIN_PCT": (
                last10["WL"].eq("W").mean()
            ),

            "LAST20_GP": len(last20),

            "LAST20_WINS": int(
                last20["WL"].eq("W").sum()
            ),

            "LAST20_LOSSES": int(
                last20["WL"].eq("L").sum()
            ),

            "LAST20_WIN_PCT": (
                last20["WL"].eq("W").mean()
            ),

            "CURRENT_STREAK": streak,

            "STREAK_TEXT": streak_text,

            "PPG": team["PTS"].mean(),

            "OPP_PPG": team["OPP_PTS"].mean(),

            "POINT_DIFF_PER_GAME": (
                team["PTS"]
                - team["OPP_PTS"]
            ).mean(),

            "AVG_GAME_OFF_RATING_EST": (
                team["OFF_RATING_EST"].mean()
            ),

            "AVG_GAME_DEF_RATING_EST": (
                team["DEF_RATING_EST"].mean()
            ),

            "AVG_GAME_NET_RATING_EST": (
                team["NET_RATING_EST"].mean()
            ),

            "AVG_GAME_PACE_EST": (
                team["PACE_EST"].mean()
            ),

            "FIRST_GAME_DATE": (
                team["GAME_DATE"]
                .min()
                .strftime("%Y-%m-%d")
            ),

            "LATEST_GAME_DATE": (
                team["GAME_DATE"]
                .max()
                .strftime("%Y-%m-%d")
            ),

            "COLLECTED_AT_UTC": collected_at

        }

        records.append(record)

    standings = pd.DataFrame(records)

    standings = standings.sort_values(
        [
            "WIN_PCT",
            "POINT_DIFF_PER_GAME",
            "TEAM_ID"
        ],
        ascending=[
            False,
            False,
            True
        ]
    ).reset_index(drop=True)

    standings["LOCAL_LEAGUE_RANK"] = (
        standings.index + 1
    )

    return standings


# ==========================================
# VALIDATE LOCAL STANDINGS
# ==========================================

def validate_local_standings(
    standings,
    teams
):

    if len(standings) != 30:

        raise ValueError(
            "Invalid standings team count"
        )

    if standings["TEAM_ID"].duplicated().any():

        raise ValueError(
            "Duplicate standings teams"
        )

    if not (
        standings["WINS"]
        + standings["LOSSES"]
    ).eq(
        standings["GP"]
    ).all():

        raise ValueError(
            "Games played mismatch"
        )

    if not (
        standings["HOME_GP"]
        + standings["AWAY_GP"]
        + standings["UNKNOWN_VENUE_GP"]
    ).eq(
        standings["GP"]
    ).all():

        raise ValueError(
            "Venue game count mismatch"
        )

    if not (
        standings["HOME_WINS"]
        + standings["AWAY_WINS"]
        + standings["UNKNOWN_VENUE_WINS"]
    ).eq(
        standings["WINS"]
    ).all():

        raise ValueError(
            "Venue win count mismatch"
        )

    if not (
        standings["HOME_LOSSES"]
        + standings["AWAY_LOSSES"]
        + standings["UNKNOWN_VENUE_LOSSES"]
    ).eq(
        standings["LOSSES"]
    ).all():

        raise ValueError(
            "Venue loss count mismatch"
        )

    total_games = teams[
        "GAME_ID"
    ].nunique()

    if standings["WINS"].sum() != total_games:

        raise ValueError(
            "League total wins mismatch"
        )

    if standings["LOSSES"].sum() != total_games:

        raise ValueError(
            "League total losses mismatch"
        )

    if standings["GP"].sum() != len(teams):

        raise ValueError(
            "League total game records mismatch"
        )

    for window in [5, 10, 20]:

        if not (
            standings[f"LAST{window}_WINS"]
            + standings[f"LAST{window}_LOSSES"]
        ).eq(
            standings[f"LAST{window}_GP"]
        ).all():

            raise ValueError(
                f"Last {window} games mismatch"
            )

    logger.info(
        "LOCAL STANDINGS VALIDATION PASSED"
    )


# ==========================================
# COMPARE API AND LOCAL STANDINGS
# ==========================================

def compare_standings(
    api,
    local
):

    api_data = api[
        [
            "TeamID",
            "Conference",
            "Division",
            "WINS",
            "LOSSES",
            "WinPCT"
        ]
    ].copy()

    api_data = api_data.rename(
        columns={
            "TeamID": "TEAM_ID",
            "Conference": "CONFERENCE",
            "Division": "DIVISION",
            "WINS": "API_WINS",
            "LOSSES": "API_LOSSES",
            "WinPCT": "API_WIN_PCT"
        }
    )

    local_data = local[
        [
            "TEAM_ID",
            "TEAM_NAME",
            "TEAM_ABBREVIATION",
            "GP",
            "WINS",
            "LOSSES",
            "WIN_PCT",
            "LATEST_GAME_DATE"
        ]
    ].rename(
        columns={
            "GP": "LOCAL_GP",
            "WINS": "LOCAL_WINS",
            "LOSSES": "LOCAL_LOSSES",
            "WIN_PCT": "LOCAL_WIN_PCT"
        }
    )

    comparison = local_data.merge(
        api_data,
        on="TEAM_ID",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not comparison[
        "_merge"
    ].eq("both").all():

        raise ValueError(
            "API and local team IDs mismatch"
        )

    comparison = comparison.drop(
        columns=["_merge"]
    )

    comparison["API_GP"] = (
        comparison["API_WINS"]
        + comparison["API_LOSSES"]
    )

    comparison["GP_DIFF"] = (
        comparison["API_GP"]
        - comparison["LOCAL_GP"]
    )

    comparison["WINS_DIFF"] = (
        comparison["API_WINS"]
        - comparison["LOCAL_WINS"]
    )

    comparison["LOSSES_DIFF"] = (
        comparison["API_LOSSES"]
        - comparison["LOCAL_LOSSES"]
    )

    comparison["WIN_PCT_DIFF"] = (
        comparison["API_WIN_PCT"]
        - comparison["LOCAL_WIN_PCT"]
    )

    comparison["RECORD_MATCH"] = (
        comparison["WINS_DIFF"].eq(0)
        & comparison["LOSSES_DIFF"].eq(0)
    ).astype(int)

    mismatches = comparison[
        comparison["RECORD_MATCH"] == 0
    ].copy()

    save_csv(
        comparison,
        OUTPUT_DIR
        / "standings_comparison.csv"
    )

    save_csv(
        mismatches,
        OUTPUT_DIR
        / "standings_mismatches.csv"
    )

    logger.info(
        f"Matching team records: "
        f"{comparison['RECORD_MATCH'].sum()}"
    )

    logger.info(
        f"Mismatching team records: "
        f"{len(mismatches)}"
    )

    if not mismatches.empty:

        logger.warning(
            "API and local standings differ. "
            "Snapshot timing or data differences "
            "require investigation."
        )

        print("\nSTANDINGS DIFFERENCES:")

        columns = [
            "TEAM_NAME",
            "LOCAL_GP",
            "API_GP",
            "LOCAL_WINS",
            "API_WINS",
            "LOCAL_LOSSES",
            "API_LOSSES"
        ]

        print(
            mismatches[columns]
            .to_string(index=False)
        )

    return comparison


# ==========================================
# ADD CONFERENCE AND DIVISION
# ==========================================

def enrich_local_standings(
    local,
    api
):

    metadata = api[
        [
            "TeamID",
            "Conference",
            "Division"
        ]
    ].rename(
        columns={
            "TeamID": "TEAM_ID",
            "Conference": "CONFERENCE",
            "Division": "DIVISION"
        }
    )

    standings = local.merge(
        metadata,
        on="TEAM_ID",
        how="left",
        validate="one_to_one"
    )

    if standings[
        ["CONFERENCE", "DIVISION"]
    ].isna().any().any():

        raise ValueError(
            "Missing team conference or division"
        )

    standings = standings.sort_values(
        [
            "WIN_PCT",
            "POINT_DIFF_PER_GAME",
            "TEAM_ID"
        ],
        ascending=[
            False,
            False,
            True
        ]
    )

    standings["LOCAL_CONFERENCE_RANK"] = (
        standings.groupby(
            "CONFERENCE"
        ).cumcount() + 1
    )

    standings["LOCAL_DIVISION_RANK"] = (
        standings.groupby(
            "DIVISION"
        ).cumcount() + 1
    )

    return standings


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 65)

    logger.info(
        "CURRENT SEASON TEAM STANDINGS"
    )

    logger.info("=" * 65)

    logger.info(
        f"Season: {SEASON}"
    )

    # Load existing team statistics

    teams = load_team_data()

    # Calculate local standings

    local = calculate_local_standings(
        teams
    )

    validate_local_standings(
        local,
        teams
    )

    # Collect official API standings

    api = collect_api_standings()

    # Compare both sources

    comparison = compare_standings(
        api,
        local
    )

    # Add team metadata

    local = enrich_local_standings(
        local,
        api
    )

    # Save datasets

    api_file = (
        OUTPUT_DIR
        / f"api_standings_{SEASON}.csv"
    )

    local_file = (
        OUTPUT_DIR
        / f"calculated_standings_{SEASON}.csv"
    )

    save_csv(
        api,
        api_file
    )

    save_csv(
        local,
        local_file
    )

    # Save timestamped snapshots

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S"
    )

    save_csv(
        api,
        SNAPSHOT_DIR
        / f"api_standings_{timestamp}.csv"
    )

    save_csv(
        local,
        SNAPSHOT_DIR
        / f"local_standings_{timestamp}.csv"
    )

    # --------------------------------------
    # Summary
    # --------------------------------------

    elapsed = (
        time.time() - start_time
    )

    logger.info("=" * 65)

    logger.info(
        "TEAM STANDINGS COLLECTION SUMMARY"
    )

    logger.info("=" * 65)

    logger.info(
        f"API teams: {len(api)}"
    )

    logger.info(
        f"Local teams: {len(local)}"
    )

    logger.info(
        f"Local completed games: "
        f"{teams['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Local total wins: "
        f"{local['WINS'].sum()}"
    )

    logger.info(
        f"Local total losses: "
        f"{local['LOSSES'].sum()}"
    )

    logger.info(
        f"Matching teams: "
        f"{comparison['RECORD_MATCH'].sum()}"
    )

    logger.info(
        f"Mismatching teams: "
        f"{comparison['RECORD_MATCH'].eq(0).sum()}"
    )

    logger.info(
        f"API columns: {len(api.columns)}"
    )

    logger.info(
        f"Calculated columns: "
        f"{len(local.columns)}"
    )

    logger.info(
        f"Elapsed seconds: {elapsed:.2f}"
    )

    logger.info(
        f"API dataset saved: {api_file}"
    )

    logger.info(
        f"Local dataset saved: {local_file}"
    )

    # --------------------------------------
    # Display conference standings
    # --------------------------------------

    display_columns = [
        "LOCAL_CONFERENCE_RANK",
        "TEAM_ABBREVIATION",
        "GP",
        "WINS",
        "LOSSES",
        "WIN_PCT",
        "LAST10_WINS",
        "LAST10_LOSSES",
        "STREAK_TEXT",
        "PPG",
        "OPP_PPG"
    ]

    for conference in sorted(
        local["CONFERENCE"].unique()
    ):

        print(
            f"\n{conference.upper()} "
            f"CONFERENCE - LOCAL STANDINGS:"
        )

        conference_data = local[
            local["CONFERENCE"] == conference
        ].sort_values(
            "LOCAL_CONFERENCE_RANK"
        )

        print(
            conference_data[
                display_columns
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}"
            )
        )

    if comparison["RECORD_MATCH"].eq(1).all():

        logger.info(
            "CURRENT STANDINGS COLLECTION COMPLETED"
        )

    else:

        logger.warning(
            "CURRENT STANDINGS COLLECTION COMPLETED "
            "WITH COMPARISON WARNINGS"
        )


if __name__ == "__main__":

    main()

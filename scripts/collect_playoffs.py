
from pathlib import Path
import logging
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data/raw/playoffs"

TEAM_DIR = OUTPUT_DIR / "teams"
PLAYER_DIR = OUTPUT_DIR / "players"
LOG_DIR = ROOT / "logs"

for directory in [TEAM_DIR, PLAYER_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SEASONS = [
    f"{year}-{str(year + 1)[-2:]}"
    for year in range(2016, 2026)
]

SEASON_TYPE = "Playoffs"

TIMEOUT = 120
REQUEST_DELAY = 5
MAX_RETRIES = 3

# Test one season first.
# Change to None for all ten seasons.
MAX_SEASONS = None


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "playoff_collection.log",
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

    df.to_csv(temp_path, index=False)

    temp_path.replace(path)


# ==========================================
# NORMALIZE DATA
# ==========================================

def normalize_data(df):

    df = df.copy()

    df["GAME_ID"] = (
        df["GAME_ID"].astype(str).str.zfill(10)
    )

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="raise"
    ).dt.strftime("%Y-%m-%d")

    return df


# ==========================================
# VALIDATE DATA
# ==========================================

def validate_data(df, data_type, season):

    if df.empty:
        raise ValueError("Empty dataset")

    required = [
        "GAME_ID",
        "TEAM_ID",
        "GAME_DATE",
        "PTS",
        "WL",
        "SEASON",
        "SEASON_TYPE"
    ]

    if data_type == "P":
        required += [
            "PLAYER_ID",
            "PLAYER_NAME",
            "MIN"
        ]

    for column in required:

        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    key_columns = (
        ["GAME_ID", "TEAM_ID"]
        if data_type == "T"
        else ["GAME_ID", "PLAYER_ID"]
    )

    if df[key_columns].isna().any().any():
        raise ValueError("Missing key values")

    if df.duplicated(key_columns).any():
        raise ValueError("Duplicate records")

    if not df["SEASON"].eq(season).all():
        raise ValueError("Season mismatch")

    if not df["SEASON_TYPE"].eq("Playoffs").all():
        raise ValueError("Season type mismatch")

    if data_type == "T":

        game_counts = df.groupby(
            "GAME_ID"
        ).size()

        if not game_counts.eq(2).all():
            raise ValueError(
                "Expected two team records per game"
            )

        wins = (
            df["WL"].eq("W")
            .groupby(df["GAME_ID"])
            .sum()
        )

        losses = (
            df["WL"].eq("L")
            .groupby(df["GAME_ID"])
            .sum()
        )

        if not wins.eq(1).all():
            raise ValueError("Invalid game winners")

        if not losses.eq(1).all():
            raise ValueError("Invalid game losers")

        points = pd.to_numeric(
            df["PTS"],
            errors="raise"
        )

        if points.isna().any() or points.lt(0).any():
            raise ValueError("Invalid team points")

        winner_points = df.loc[
            df["WL"] == "W"
        ].set_index("GAME_ID")["PTS"]

        loser_points = df.loc[
            df["WL"] == "L"
        ].set_index("GAME_ID")["PTS"]

        if not (
            winner_points.sort_index()
            > loser_points.sort_index()
        ).all():
            raise ValueError("Score and result mismatch")

    return True


# ==========================================
# COLLECT ONE SEASON
# ==========================================

def collect_season(season, data_type):

    directory = (
        TEAM_DIR
        if data_type == "T"
        else PLAYER_DIR
    )

    label = (
        "TEAM"
        if data_type == "T"
        else "PLAYER"
    )

    cache_file = (
        directory / f"playoffs_{label.lower()}_{season}.csv"
    )

    # Reuse previously collected data

    if cache_file.exists():

        try:

            df = pd.read_csv(
                cache_file,
                dtype={"GAME_ID": str}
            )

            df = normalize_data(df)

            validate_data(
                df,
                data_type,
                season
            )

            logger.info(
                f"CACHED | {label} | {season}"
            )

            return df

        except Exception as error:

            logger.warning(
                f"Invalid cache | {season} | {error}"
            )

    # Request from NBA API

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            logger.info(
                f"Requesting {label} | {season} | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=SEASON_TYPE,
                player_or_team_abbreviation=data_type,
                league_id="00",
                timeout=TIMEOUT
            )

            df = response.get_data_frames()[0]

            df["SEASON"] = season
            df["SEASON_TYPE"] = SEASON_TYPE
            df["IS_PLAYOFF"] = 1

            df = normalize_data(df)

            validate_data(
                df,
                data_type,
                season
            )

            sort_columns = [
                "GAME_DATE",
                "GAME_ID",
                "TEAM_ID"
            ]

            if data_type == "P":
                sort_columns.append("PLAYER_ID")

            df = df.sort_values(sort_columns)

            save_csv(df, cache_file)

            logger.info(
                f"SUCCESS | {label} | {season} | "
                f"Records: {len(df)} | "
                f"Games: {df['GAME_ID'].nunique()}"
            )

            time.sleep(REQUEST_DELAY)

            return df

        except Exception as error:

            logger.error(
                f"{label} | {season} | "
                f"Attempt {attempt} failed: {error}"
            )

            if attempt < MAX_RETRIES:

                time.sleep(
                    10 * (2 ** (attempt - 1))
                )

    logger.error(
        f"FAILED | {label} | {season}"
    )

    return None


# ==========================================
# CROSS-DATASET VALIDATION
# ==========================================

def validate_season_pair(teams, players):

    team_keys = set(
        zip(
            teams["GAME_ID"],
            teams["TEAM_ID"]
        )
    )

    player_keys = set(
        zip(
            players["GAME_ID"],
            players["TEAM_ID"]
        )
    )

    if team_keys != player_keys:

        raise ValueError(
            "Team/player game coverage mismatch"
        )

    player_totals = (
        players.groupby(
            ["GAME_ID", "TEAM_ID"],
            as_index=False
        )["PTS"]
        .sum()
        .rename(columns={"PTS": "PLAYER_TOTAL_PTS"})
    )

    comparison = teams.merge(
        player_totals,
        on=["GAME_ID", "TEAM_ID"],
        how="left",
        validate="one_to_one"
    )

    mismatches = comparison[
        comparison["PTS"]
        != comparison["PLAYER_TOTAL_PTS"]
    ]

    if not mismatches.empty:

        logger.warning(
            f"Player/team point mismatches: "
            f"{len(mismatches)}"
        )

        return mismatches[[
            "GAME_ID",
            "TEAM_ID",
            "PTS",
            "PLAYER_TOTAL_PTS"
        ]]

    logger.info(
        "CROSS VALIDATION PASSED"
    )

    return pd.DataFrame()


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    selected_seasons = (
        SEASONS[:MAX_SEASONS]
        if MAX_SEASONS is not None
        else SEASONS
    )

    logger.info("=" * 65)
    logger.info("HISTORICAL NBA PLAYOFF DATA COLLECTION")
    logger.info("=" * 65)

    logger.info(
        f"Total seasons: {len(SEASONS)}"
    )

    logger.info(
        f"Selected seasons: {len(selected_seasons)}"
    )

    failed = []

    try:

        for index, season in enumerate(
            selected_seasons,
            start=1
        ):

            logger.info(
                f"SEASON {index}/{len(selected_seasons)}"
                f" | {season}"
            )

            teams = collect_season(
                season,
                "T"
            )

            players = collect_season(
                season,
                "P"
            )

            if teams is None:
                failed.append({
                    "SEASON": season,
                    "DATA_TYPE": "TEAM"
                })

            if players is None:
                failed.append({
                    "SEASON": season,
                    "DATA_TYPE": "PLAYER"
                })

    except KeyboardInterrupt:

        logger.warning(
            "Interrupted. Cached files preserved."
        )

    # Rebuild combined datasets from valid cache

    all_teams = []
    all_players = []
    validation_issues = []
    successful_seasons = []

    for season in SEASONS:

        team_file = (
            TEAM_DIR / f"playoffs_team_{season}.csv"
        )

        player_file = (
            PLAYER_DIR / f"playoffs_player_{season}.csv"
        )

        if not team_file.exists():
            continue

        if not player_file.exists():
            continue

        try:

            teams = pd.read_csv(
                team_file,
                dtype={"GAME_ID": str}
            )

            players = pd.read_csv(
                player_file,
                dtype={"GAME_ID": str}
            )

            teams = normalize_data(teams)
            players = normalize_data(players)

            validate_data(teams, "T", season)
            validate_data(players, "P", season)

            issues = validate_season_pair(
                teams,
                players
            )

            if not issues.empty:

                issues["SEASON"] = season

                validation_issues.append(issues)

            all_teams.append(teams)
            all_players.append(players)

            successful_seasons.append(season)

        except Exception as error:

            logger.error(
                f"VALIDATION FAILED | {season} | {error}"
            )

    missing_seasons = [
        season for season in SEASONS
        if season not in successful_seasons
    ]

    save_csv(
        pd.DataFrame(
            failed,
            columns=["SEASON", "DATA_TYPE"]
        ),
        OUTPUT_DIR / "failed_collections.csv"
    )

    save_csv(
        pd.DataFrame({
            "SEASON": missing_seasons
        }),
        OUTPUT_DIR / "missing_seasons.csv"
    )

    issue_columns = [
        "GAME_ID",
        "TEAM_ID",
        "PTS",
        "PLAYER_TOTAL_PTS",
        "SEASON"
    ]

    issue_df = (
        pd.concat(
            validation_issues,
            ignore_index=True
        )
        if validation_issues
        else pd.DataFrame(columns=issue_columns)
    )

    save_csv(
        issue_df,
        OUTPUT_DIR / "validation_issues.csv"
    )

    if not all_teams or not all_players:

        logger.error(
            "No valid paired playoff datasets"
        )

        return

    teams = pd.concat(
        all_teams,
        ignore_index=True
    )

    players = pd.concat(
        all_players,
        ignore_index=True
    )

    if teams.duplicated(
        ["GAME_ID", "TEAM_ID"]
    ).any():

        raise ValueError(
            "Duplicate combined team records"
        )

    if players.duplicated(
        ["GAME_ID", "PLAYER_ID"]
    ).any():

        raise ValueError(
            "Duplicate combined player records"
        )

    complete = len(missing_seasons) == 0

    suffix = "" if complete else "_partial"

    team_output = (
        TEAM_DIR /
        f"all_historical_playoff_teams{suffix}.csv"
    )

    player_output = (
        PLAYER_DIR /
        f"all_historical_playoff_players{suffix}.csv"
    )

    save_csv(teams, team_output)
    save_csv(players, player_output)

    elapsed = (
        time.time() - start_time
    ) / 60

    logger.info("=" * 65)
    logger.info("PLAYOFF COLLECTION SUMMARY")
    logger.info("=" * 65)

    logger.info(
        f"Successful seasons: "
        f"{len(successful_seasons)}/{len(SEASONS)}"
    )

    logger.info(
        f"Missing seasons: {len(missing_seasons)}"
    )

    logger.info(
        f"Team records: {len(teams)}"
    )

    logger.info(
        f"Player records: {len(players)}"
    )

    logger.info(
        f"Unique games: {teams['GAME_ID'].nunique()}"
    )

    logger.info(
        f"Unique teams: {teams['TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Unique players: "
        f"{players['PLAYER_ID'].nunique()}"
    )

    logger.info(
        f"Point validation issues: {len(issue_df)}"
    )

    logger.info(
        f"Elapsed minutes: {elapsed:.2f}"
    )

    logger.info(
        f"Team dataset: {team_output}"
    )

    logger.info(
        f"Player dataset: {player_output}"
    )

    if complete and issue_df.empty:

        logger.info(
            "PLAYOFF DATA COLLECTION COMPLETED"
        )

    elif complete:

        logger.warning(
            "ALL SEASONS COLLECTED - VALIDATION REVIEW REQUIRED"
        )

    else:

        logger.info(
            "PARTIAL PLAYOFF COLLECTION SAVED"
        )

    print("\nTEAM COLUMNS:")
    print(teams.columns.tolist())

    print("\nPLAYER COLUMNS:")
    print(players.columns.tolist())


if __name__ == "__main__":
    main()

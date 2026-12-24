
from pathlib import Path
from datetime import datetime, timezone
import logging
import subprocess
import shutil
import sys
import time
import json
import os

import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEASON = "2026-27"

SCRIPTS_DIR = ROOT / "scripts"

RAW_DIR = ROOT / "data/raw/current_season"

PROCESSED_DIR = (
    ROOT / "data/processed/current_season"
)

LOG_DIR = ROOT / "logs"

BACKUP_DIR = (
    ROOT / "data/backups/current_season"
)

REPORT_DIR = (
    ROOT / "data/reports/current_season"
)

LOCK_FILE = (
    LOG_DIR / "current_season_update.lock"
)

HISTORY_FILE = (
    REPORT_DIR / "update_history.csv"
)

TEAM_FILE = (
    RAW_DIR
    / "teams"
    / f"current_teams_{SEASON}.csv"
)

PLAYER_FILE = (
    RAW_DIR
    / "players"
    / f"current_players_{SEASON}.csv"
)

ADVANCED_TEAM_FILE = (
    PROCESSED_DIR
    / "advanced_team_stats"
    / f"current_advanced_team_stats_{SEASON}.csv"
)

ADVANCED_PLAYER_FILE = (
    PROCESSED_DIR
    / "advanced_player_stats"
    / f"current_advanced_player_stats_{SEASON}.csv"
)

QUARTER_FILE = (
    RAW_DIR
    / "quarter_scores"
    / f"current_quarters_{SEASON}.csv"
)

PARTIAL_QUARTER_FILE = (
    RAW_DIR
    / "quarter_scores"
    / f"current_quarters_{SEASON}_partial.csv"
)

API_STANDINGS_FILE = (
    RAW_DIR
    / "standings"
    / f"api_standings_{SEASON}.csv"
)

LOCAL_STANDINGS_FILE = (
    RAW_DIR
    / "standings"
    / f"calculated_standings_{SEASON}.csv"
)

STANDINGS_COMPARISON_FILE = (
    RAW_DIR
    / "standings"
    / "standings_comparison.csv"
)

SCHEDULE_DIR = RAW_DIR / "schedule"
FULL_SCHEDULE_FILE = SCHEDULE_DIR / f"full_schedule_{SEASON}.csv"
UPCOMING_FILE = SCHEDULE_DIR / f"upcoming_games_{SEASON}.csv"
UPCOMING_WINDOW_FILE = SCHEDULE_DIR / "upcoming_next_14_days.csv"
SCHEDULE_METADATA_FILE = SCHEDULE_DIR / "collection_metadata.csv"

# Allow partial quarter coverage.
# Missing quarters will be reported.

ALLOW_PARTIAL_QUARTERS = True

# Keep the latest five successful backups.

MAX_BACKUPS = 5

PIPELINE_STEPS = [

    {
        "name": "Raw team and player collection",
        "script": "collect_current_season.py"
    },

    {
        "name": "Advanced team statistics",
        "script": "calculate_current_advanced_team_stats.py"
    },

    {
        "name": "Advanced player statistics",
        "script": "calculate_current_advanced_player_stats.py"
    },

    {
        "name": "Quarter score collection",
        "script": "collect_current_quarter_scores.py"
    },

    {
        "name": "Team standings collection",
        "script": "collect_current_standings.py"
    },
    {
        "name": "Upcoming schedule collection",
        "script": "collect_upcoming_schedule.py"
    }

]

for directory in [
    LOG_DIR,
    BACKUP_DIR,
    REPORT_DIR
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
            LOG_DIR / "current_season_update.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def save_csv(df, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = path.with_suffix(".tmp")

    df.to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(path)


def save_json(data, path):

    temp_path = path.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temp_path.replace(path)


def read_csv(path):

    if not path.exists():

        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        dtype={"GAME_ID": str},
        low_memory=False
    )

    if df.empty:

        raise ValueError(
            f"Empty dataset: {path}"
        )

    if "GAME_ID" in df.columns:

        if df["GAME_ID"].isna().any():

            raise ValueError(
                f"Missing GAME_ID: {path}"
            )

        df["GAME_ID"] = (
            df["GAME_ID"].str.zfill(10)
        )

    return df


# ==========================================
# PIPELINE LOCK
# ==========================================

def acquire_lock():

    try:

        with open(
            LOCK_FILE,
            "x",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "PID": os.getpid(),
                    "STARTED_AT_UTC": utc_now()
                },
                file
            )

    except FileExistsError:

        raise RuntimeError(
            "Another update may be running. "
            f"Lock file exists: {LOCK_FILE}"
        )

    logger.info(
        "Pipeline lock acquired"
    )


def release_lock():

    if LOCK_FILE.exists():

        LOCK_FILE.unlink()

    logger.info(
        "Pipeline lock released"
    )


# ==========================================
# PRE-FLIGHT CHECKS
# ==========================================

def preflight_checks():

    logger.info(
        "Running pre-flight checks"
    )

    for step in PIPELINE_STEPS:

        script_path = (
            SCRIPTS_DIR
            / step["script"]
        )

        if not script_path.exists():

            raise FileNotFoundError(
                script_path
            )

    logger.info(
        f"Python executable: {sys.executable}"
    )

    logger.info(
        "PRE-FLIGHT CHECKS PASSED"
    )


# ==========================================
# CREATE BACKUP
# ==========================================

def create_backup(run_id):

    backup_path = (
        BACKUP_DIR / run_id
    )

    backup_path.mkdir(
        parents=True,
        exist_ok=False
    )

    logger.info(
        "Creating pre-update backup"
    )

    manifest = {

        "RUN_ID": run_id,

        "CREATED_AT_UTC": utc_now(),

        "RAW_EXISTED": RAW_DIR.exists(),

        "PROCESSED_EXISTED": (
            PROCESSED_DIR.exists()
        )

    }

    if RAW_DIR.exists():

        shutil.copytree(
            RAW_DIR,
            backup_path / "raw"
        )

    if PROCESSED_DIR.exists():

        shutil.copytree(
            PROCESSED_DIR,
            backup_path / "processed"
        )

    save_json(
        manifest,
        backup_path / "manifest.json"
    )

    logger.info(
        f"Backup created: {backup_path}"
    )

    return backup_path


# ==========================================
# RESTORE BACKUP
# ==========================================

def restore_backup(backup_path):

    logger.warning(
        "Restoring previous datasets"
    )

    with open(
        backup_path / "manifest.json",
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    targets = [

        (
            RAW_DIR,
            backup_path / "raw",
            manifest["RAW_EXISTED"]
        ),

        (
            PROCESSED_DIR,
            backup_path / "processed",
            manifest["PROCESSED_EXISTED"]
        )

    ]

    # Verify backup directories before
    # modifying any existing dataset.

    for target, source, existed in targets:

        if existed and not source.exists():

            raise FileNotFoundError(source)

    for target, source, existed in targets:

        if target.exists():

            shutil.rmtree(target)

        if existed:

            shutil.copytree(
                source,
                target
            )

    logger.info(
        "PREVIOUS DATASETS RESTORED"
    )


# ==========================================
# READ PREVIOUS GAME IDS
# ==========================================

def get_existing_game_ids():

    if not TEAM_FILE.exists():

        return set()

    df = read_csv(TEAM_FILE)

    return set(
        df["GAME_ID"].unique()
    )


# ==========================================
# EXECUTE CHILD SCRIPT
# ==========================================

def run_script(step, run_id):

    script_path = (
        SCRIPTS_DIR
        / step["script"]
    )

    start_time = time.time()

    logger.info("=" * 65)

    logger.info(
        f"STARTING: {step['name']}"
    )

    logger.info("=" * 65)

    command = [

        sys.executable,

        "-u",

        str(script_path)

    ]

    child_log = (
        LOG_DIR
        / f"{run_id}_{script_path.stem}.log"
    )

    output_lines = []

    with open(
        child_log,
        "w",
        encoding="utf-8"
    ) as log_file:

        process = subprocess.Popen(

            command,

            cwd=str(ROOT),

            stdout=subprocess.PIPE,

            stderr=subprocess.STDOUT,

            text=True,

            encoding="utf-8",

            errors="replace",

            bufsize=1,

            env={
                **os.environ,
                "PYTHONIOENCODING": "utf-8"
            }

        )

        try:

            for line in process.stdout:

                print(
                    line,
                    end="",
                    flush=True
                )

                log_file.write(line)

                log_file.flush()

                output_lines.append(line)

            return_code = process.wait()

        except BaseException:

            process.terminate()

            try:

                process.wait(timeout=10)

            except subprocess.TimeoutExpired:

                process.kill()

                process.wait()

            raise

    elapsed = (
        time.time() - start_time
    )

    if return_code != 0:

        raise RuntimeError(
            f"Script failed: {step['script']} | "
            f"Exit code: {return_code}"
        )

    output = "".join(output_lines)

    completion_markers = {

        "calculate_current_advanced_team_stats.py":
            ["CURRENT ADVANCED TEAM STATISTICS COMPLETED"],

        "calculate_current_advanced_player_stats.py":
            ["CURRENT ADVANCED PLAYER STATISTICS COMPLETED"],

        "collect_current_quarter_scores.py":
            [
                "CURRENT QUARTER COLLECTION COMPLETED",
                "CURRENT QUARTER COLLECTION PARTIAL"
            ],

        "collect_current_standings.py":
            ["CURRENT STANDINGS COLLECTION COMPLETED"],

        "collect_upcoming_schedule.py":
            ["UPCOMING SCHEDULE COLLECTION COMPLETED"]

    }

    markers = completion_markers.get(
        step["script"]
    )

    if markers and not any(
        marker in output
        for marker in markers
    ):

        raise RuntimeError(
            f"Missing completion message: "
            f"{step['script']}"
        )

    logger.info(
        f"COMPLETED: {step['name']} | "
        f"{elapsed:.2f} seconds"
    )

    return {

        "STEP": step["name"],

        "SCRIPT": step["script"],

        "STATUS": "SUCCESS",

        "ELAPSED_SECONDS": round(
            elapsed,
            2
        ),

        "LOG_FILE": str(child_log)

    }


# ==========================================
# DETECT NEW COMPLETED GAMES
# ==========================================

def detect_new_games(previous_ids):

    teams = read_csv(TEAM_FILE)

    current_ids = set(
        teams["GAME_ID"].unique()
    )

    new_ids = (
        current_ids - previous_ids
    )

    removed_ids = (
        previous_ids - current_ids
    )

    logger.info(
        f"Previous completed games: "
        f"{len(previous_ids)}"
    )

    logger.info(
        f"Current completed games: "
        f"{len(current_ids)}"
    )

    logger.info(
        f"New completed games: "
        f"{len(new_ids)}"
    )

    logger.info(
        f"Removed games: "
        f"{len(removed_ids)}"
    )

    if removed_ids:

        raise ValueError(
            "Previously collected games disappeared "
            "from the refreshed dataset: "
            f"{sorted(removed_ids)}"
        )

    new_games = teams[
        teams["GAME_ID"].isin(new_ids)
    ].copy()

    save_csv(
        new_games,
        REPORT_DIR / "new_completed_games.csv"
    )

    if not new_games.empty:

        columns = [
            "GAME_ID",
            "GAME_DATE",
            "TEAM_NAME",
            "WL",
            "PTS"
        ]

        print("\nNEW COMPLETED GAMES:")

        print(
            new_games[columns]
            .sort_values([
                "GAME_DATE",
                "GAME_ID"
            ])
            .to_string(index=False)
        )

    return new_ids


# ==========================================
# VALIDATION HELPERS
# ==========================================

def get_keys(df, columns):

    return set(
        df[columns]
        .itertuples(
            index=False,
            name=None
        )
    )


def validate_unique(df, columns, name):

    if df[columns].isna().any().any():

        raise ValueError(
            f"Missing keys: {name}"
        )

    if df.duplicated(columns).any():

        raise ValueError(
            f"Duplicate records: {name}"
        )


def validate_scores(
    left,
    right,
    keys,
    name
):

    comparison = left[
        keys + ["PTS"]
    ].merge(

        right[keys + ["PTS"]],

        on=keys,

        how="outer",

        suffixes=("_LEFT", "_RIGHT"),

        indicator=True,

        validate="one_to_one"

    )

    if not comparison[
        "_merge"
    ].eq("both").all():

        raise ValueError(
            f"Record coverage mismatch: {name}"
        )

    if not comparison[
        "PTS_LEFT"
    ].eq(
        comparison["PTS_RIGHT"]
    ).all():

        raise ValueError(
            f"Point mismatch: {name}"
        )


# ==========================================
# SELECT CURRENT QUARTER DATASET
# ==========================================

def select_quarter_dataset(teams):

    team_keys = get_keys(
        teams,
        ["GAME_ID", "TEAM_ID"]
    )

    candidates = []

    for path in [
        QUARTER_FILE,
        PARTIAL_QUARTER_FILE
    ]:

        if not path.exists():

            continue

        try:

            quarters = read_csv(path)

            validate_unique(
                quarters,
                ["GAME_ID", "TEAM_ID"],
                "Quarter scores"
            )

            quarter_keys = get_keys(
                quarters,
                ["GAME_ID", "TEAM_ID"]
            )

            if not quarter_keys.issubset(
                team_keys
            ):

                continue

            if not quarters.groupby(
                "GAME_ID"
            ).size().eq(2).all():

                continue

            expected = teams[
                teams["GAME_ID"].isin(
                    quarters["GAME_ID"]
                )
            ]

            validate_scores(
                quarters,
                expected,
                ["GAME_ID", "TEAM_ID"],
                "Quarter vs raw team scores"
            )

            candidates.append(
                (
                    len(quarters),
                    path.stat().st_mtime,
                    path,
                    quarters
                )
            )

        except Exception as error:

            logger.warning(
                f"Quarter candidate rejected: "
                f"{path.name} | {error}"
            )

    if not candidates:

        raise ValueError(
            "No valid quarter dataset available"
        )

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1]
        ),
        reverse=True
    )

    _, _, path, quarters = candidates[0]

    logger.info(
        f"Selected quarter dataset: {path.name}"
    )

    return quarters, path


# ==========================================
# FINAL CROSS-DATASET VALIDATION
# ==========================================

def validate_schedule_datasets(teams):
    """Validate schedule outputs against the refreshed completed games."""
    full = read_csv(FULL_SCHEDULE_FILE)
    metadata = read_csv(SCHEDULE_METADATA_FILE)
    if len(metadata) != 1:
        raise ValueError("Invalid schedule metadata")
    meta = metadata.iloc[0]
    cutoff = pd.to_datetime(meta["COLLECTED_AT_UTC"], utc=True)
    if pd.isna(cutoff) or cutoff > pd.Timestamp.now(tz="UTC"):
        raise ValueError("Invalid schedule collection timestamp")
    if meta["SEASON"] != SEASON or meta["VALIDATION_STATUS"] != "PASSED":
        raise ValueError("Schedule metadata validation failed")
    if int(meta["PREDICTION_WINDOW_DAYS"]) != 14:
        raise ValueError("Unexpected schedule prediction window")

    # Empty future datasets are valid at the end of a season.
    upcoming = pd.read_csv(UPCOMING_FILE, dtype={"GAME_ID": str})
    window = pd.read_csv(UPCOMING_WINDOW_FILE, dtype={"GAME_ID": str})
    required = ["GAME_ID", "GAME_STATUS", "SEASON", "SEASON_TYPE",
                "GAME_DATETIME_UTC", "HOME_TEAM_ID", "AWAY_TEAM_ID"]
    completed_ids = set(teams["GAME_ID"])
    team_ids = set(teams["TEAM_ID"])
    for frame, name in [(full, "Full schedule"), (upcoming, "Upcoming"),
                        (window, "14-day window")]:
        if not set(required).issubset(frame.columns):
            raise ValueError(f"Missing columns: {name}")
        validate_unique(frame, ["GAME_ID"], name)
        if not frame["GAME_ID"].str.fullmatch(r"\d{10}").all():
            raise ValueError(f"Invalid game IDs: {name}")
        if not frame["SEASON"].eq(SEASON).all():
            raise ValueError(f"Invalid season: {name}")

    finals = full[full["SEASON_TYPE"].eq("Regular Season") &
                  full["GAME_STATUS"].eq(3)]
    if set(finals["GAME_ID"]) != completed_ids:
        raise ValueError("Completed schedule coverage mismatch")
    pairs = pd.concat([
        finals[["GAME_ID", "HOME_TEAM_ID"]].rename(columns={"HOME_TEAM_ID": "TEAM_ID"}),
        finals[["GAME_ID", "AWAY_TEAM_ID"]].rename(columns={"AWAY_TEAM_ID": "TEAM_ID"})
    ], ignore_index=True)
    if get_keys(pairs, ["GAME_ID", "TEAM_ID"]) != get_keys(teams, ["GAME_ID", "TEAM_ID"]):
        raise ValueError("Completed schedule team mismatch")

    for frame, name in [(upcoming, "Upcoming"), (window, "14-day window")]:
        dates = pd.to_datetime(frame["GAME_DATETIME_UTC"], utc=True, errors="raise")
        if dates.isna().any() or not dates.gt(cutoff).all():
            raise ValueError(f"Invalid future game time: {name}")
        if not frame["GAME_STATUS"].eq(1).all() or not frame["SEASON_TYPE"].eq("Regular Season").all():
            raise ValueError(f"Invalid game status/type: {name}")
        if completed_ids.intersection(frame["GAME_ID"]):
            raise ValueError(f"Completed games in {name}")
        if not frame["HOME_TEAM_ID"].isin(team_ids).all() or not frame["AWAY_TEAM_ID"].isin(team_ids).all():
            raise ValueError(f"Unknown team: {name}")
        if frame["HOME_TEAM_ID"].eq(frame["AWAY_TEAM_ID"]).any():
            raise ValueError(f"Identical teams: {name}")
        for side in ["HOME", "AWAY"]:
            rest = pd.to_numeric(frame[f"{side}_REST_DAYS"], errors="raise")
            b2b = pd.to_numeric(frame[f"{side}_B2B"], errors="raise")
            if rest.dropna().lt(0).any() or not b2b.dropna().isin([0, 1]).all():
                raise ValueError(f"Invalid rest/B2B: {name}")
            if not rest.isna().eq(b2b.isna()).all() or not b2b[rest.notna()].eq(rest[rest.notna()].eq(0).astype(int)).all():
                raise ValueError(f"Inconsistent rest/B2B: {name}")
            w7 = pd.to_numeric(frame[f"{side}_GAMES_LAST7"], errors="raise")
            w14 = pd.to_numeric(frame[f"{side}_GAMES_LAST14"], errors="raise")
            if w7.isna().any() or w14.isna().any() or w7.lt(0).any() or w14.lt(w7).any():
                raise ValueError(f"Invalid workload: {name}")
        expected = frame["HOME_REST_DAYS"] - frame["AWAY_REST_DAYS"]
        actual = frame["REST_ADVANTAGE"]
        if not (actual.eq(expected) | (actual.isna() & expected.isna())).all():
            raise ValueError(f"Rest advantage mismatch: {name}")

    keys = ["GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID", "GAME_STATUS", "GAME_DATETIME_UTC"]
    if not get_keys(upcoming, keys).issubset(get_keys(full, keys)):
        raise ValueError("Upcoming games do not match full schedule")
    dates = pd.to_datetime(upcoming["GAME_DATETIME_UTC"], utc=True)
    expected_window = upcoming[dates.le(cutoff + pd.Timedelta(days=14))]
    pd.testing.assert_frame_equal(
        window.sort_values("GAME_ID").reset_index(drop=True),
        expected_window.sort_values("GAME_ID").reset_index(drop=True),
        check_dtype=False
    )
    counts = {"FULL_SCHEDULE_RECORDS": len(full),
              "UPCOMING_GAMES": len(upcoming),
              "UPCOMING_WINDOW_GAMES": len(window)}
    for key, count in counts.items():
        if int(meta[key]) != count:
            raise ValueError(f"Schedule metadata count mismatch: {key}")
    if int(meta["COMPLETED_LOCAL_GAMES"]) != len(completed_ids):
        raise ValueError("Schedule metadata completed game mismatch")
    logger.info("UPCOMING SCHEDULE CROSS-DATASET VALIDATION PASSED")
    return {**counts, "SCHEDULE_VALIDATION_STATUS": "PASSED"}


def validate_datasets():

    logger.info("=" * 65)

    logger.info(
        "FINAL CROSS-DATASET VALIDATION"
    )

    logger.info("=" * 65)

    teams = read_csv(TEAM_FILE)

    players = read_csv(PLAYER_FILE)

    advanced_teams = read_csv(
        ADVANCED_TEAM_FILE
    )

    advanced_players = read_csv(
        ADVANCED_PLAYER_FILE
    )

    local_standings = read_csv(
        LOCAL_STANDINGS_FILE
    )

    api_standings = read_csv(
        API_STANDINGS_FILE
    )

    standings_comparison = read_csv(
        STANDINGS_COMPARISON_FILE
    )

    team_keys = [
        "GAME_ID",
        "TEAM_ID"
    ]

    player_keys = [
        "GAME_ID",
        "PLAYER_ID"
    ]

    # --------------------------------------
    # Duplicate validation
    # --------------------------------------

    validate_unique(
        teams,
        team_keys,
        "Raw team data"
    )

    validate_unique(
        players,
        player_keys,
        "Raw player data"
    )

    validate_unique(
        advanced_teams,
        team_keys,
        "Advanced team data"
    )

    validate_unique(
        advanced_players,
        player_keys,
        "Advanced player data"
    )

    # --------------------------------------
    # Completed-game validation
    # --------------------------------------

    if not teams.groupby(
        "GAME_ID"
    ).size().eq(2).all():

        raise ValueError(
            "Invalid team count per game"
        )

    if not teams["WL"].isin(
        ["W", "L"]
    ).all():

        raise ValueError(
            "Invalid completed-game outcomes"
        )

    wins = teams["WL"].eq("W").groupby(
        teams["GAME_ID"]
    ).sum()

    if not wins.eq(1).all():

        raise ValueError(
            "Invalid wins per game"
        )

    # --------------------------------------
    # Team and player game coverage
    # --------------------------------------

    raw_team_keys = get_keys(
        teams,
        team_keys
    )

    raw_player_team_keys = get_keys(
        players,
        team_keys
    )

    if raw_team_keys != raw_player_team_keys:

        raise ValueError(
            "Raw team/player coverage mismatch"
        )

    if raw_team_keys != get_keys(
        advanced_teams,
        team_keys
    ):

        raise ValueError(
            "Advanced team coverage mismatch"
        )

    if get_keys(
        players,
        player_keys
    ) != get_keys(
        advanced_players,
        player_keys
    ):

        raise ValueError(
            "Advanced player coverage mismatch"
        )

    # Validate player team membership.

    player_membership_keys = [
        "GAME_ID",
        "PLAYER_ID",
        "TEAM_ID"
    ]

    if get_keys(
        players,
        player_membership_keys
    ) != get_keys(
        advanced_players,
        player_membership_keys
    ):

        raise ValueError(
            "Advanced player team membership mismatch"
        )

    logger.info(
        "GAME COVERAGE VALIDATION PASSED"
    )

    # --------------------------------------
    # Point validation
    # --------------------------------------

    player_totals = players.groupby(
        team_keys,
        as_index=False
    )["PTS"].sum()

    validate_scores(
        player_totals,
        teams,
        team_keys,
        "Player totals vs team scores"
    )

    validate_scores(
        advanced_teams,
        teams,
        team_keys,
        "Advanced vs raw team scores"
    )

    validate_scores(
        advanced_players,
        players,
        player_keys,
        "Advanced vs raw player scores"
    )

    logger.info(
        "POINT VALIDATION PASSED"
    )

    # --------------------------------------
    # Quarter validation
    # --------------------------------------

    quarters, quarter_path = (
        select_quarter_dataset(teams)
    )

    quarter_columns = [
        "PTS_QTR1",
        "PTS_QTR2",
        "PTS_QTR3",
        "PTS_QTR4",
        "OVERTIME_PTS"
    ]

    if quarters[
        quarter_columns
    ].isna().any().any():

        raise ValueError(
            "Missing quarter score values"
        )

    if quarters[
        quarter_columns
    ].lt(0).any().any():

        raise ValueError(
            "Negative quarter scores"
        )

    quarter_totals = quarters[
        quarter_columns
    ].sum(axis=1)

    if not quarter_totals.eq(
        quarters["PTS"]
    ).all():

        raise ValueError(
            "Quarter totals mismatch"
        )

    total_games = teams[
        "GAME_ID"
    ].nunique()

    quarter_games = quarters[
        "GAME_ID"
    ].nunique()

    quarter_coverage = (
        quarter_games / total_games * 100
    )

    warnings = []

    if quarter_games != total_games:

        message = (
            f"Quarter coverage incomplete: "
            f"{quarter_games}/{total_games}"
        )

        if not ALLOW_PARTIAL_QUARTERS:

            raise ValueError(message)

        warnings.append(message)

        logger.warning(message)

    logger.info(
        f"Quarter coverage: "
        f"{quarter_coverage:.2f}%"
    )

    # --------------------------------------
    # Standings validation
    # --------------------------------------

    validate_unique(
        local_standings,
        ["TEAM_ID"],
        "Local standings"
    )

    validate_unique(
        api_standings,
        ["TeamID"],
        "API standings"
    )

    validate_unique(
        standings_comparison,
        ["TEAM_ID"],
        "Standings comparison"
    )

    if len(local_standings) != 30:

        raise ValueError(
            "Invalid local standings team count"
        )

    if len(api_standings) != 30:

        raise ValueError(
            "Invalid API standings team count"
        )

    if len(standings_comparison) != 30:

        raise ValueError(
            "Invalid standings comparison count"
        )

    expected_team_ids = set(
        teams["TEAM_ID"]
    )

    if set(
        local_standings["TEAM_ID"]
    ) != expected_team_ids:

        raise ValueError(
            "Local standings team IDs mismatch"
        )

    if set(
        api_standings["TeamID"]
    ) != expected_team_ids:

        raise ValueError(
            "API standings team IDs mismatch"
        )

    if set(
        standings_comparison["TEAM_ID"]
    ) != expected_team_ids:

        raise ValueError(
            "Comparison team IDs mismatch"
        )

    expected_standings = teams.groupby(
        "TEAM_ID",
        as_index=False
    ).agg(

        EXPECTED_GP=("GAME_ID", "size"),

        EXPECTED_WINS=(
            "WL",
            lambda values: values.eq("W").sum()
        ),

        EXPECTED_LOSSES=(
            "WL",
            lambda values: values.eq("L").sum()
        )

    )

    local_check = local_standings.merge(

        expected_standings,

        on="TEAM_ID",

        validate="one_to_one"

    )

    for actual, expected in [

        ("GP", "EXPECTED_GP"),

        ("WINS", "EXPECTED_WINS"),

        ("LOSSES", "EXPECTED_LOSSES")

    ]:

        if not local_check[actual].eq(
            local_check[expected]
        ).all():

            raise ValueError(
                f"Local standings mismatch: {actual}"
            )

    api_check = local_standings[
        ["TEAM_ID", "WINS", "LOSSES"]
    ].merge(

        api_standings[
            ["TeamID", "WINS", "LOSSES"]
        ].rename(
            columns={
                "TeamID": "TEAM_ID"
            }
        ),

        on="TEAM_ID",

        suffixes=("_LOCAL", "_API"),

        validate="one_to_one"

    )

    standings_mismatches = int(

        (
            api_check["WINS_LOCAL"].ne(
                api_check["WINS_API"]
            )

            |

            api_check["LOSSES_LOCAL"].ne(
                api_check["LOSSES_API"]
            )
        ).sum()

    )

    if standings_mismatches:

        message = (
            f"API standings differ for "
            f"{standings_mismatches} teams"
        )

        warnings.append(message)

        logger.warning(message)

    logger.info(
        "STANDINGS VALIDATION PASSED"
    )

    # --------------------------------------
    # Summary
    # --------------------------------------

    schedule_summary = validate_schedule_datasets(teams)

    summary = {

        **schedule_summary,

        "SEASON": SEASON,

        "TOTAL_GAMES": int(total_games),

        "TEAM_RECORDS": len(teams),

        "PLAYER_RECORDS": len(players),

        "UNIQUE_TEAMS": int(
            teams["TEAM_ID"].nunique()
        ),

        "UNIQUE_PLAYERS": int(
            players["PLAYER_ID"].nunique()
        ),

        "ADVANCED_TEAM_RECORDS": len(
            advanced_teams
        ),

        "ADVANCED_PLAYER_RECORDS": len(
            advanced_players
        ),

        "QUARTER_RECORDS": len(quarters),

        "QUARTER_GAMES": int(quarter_games),

        "QUARTER_COVERAGE_PCT": round(
            quarter_coverage,
            4
        ),

        "QUARTER_DATASET": str(quarter_path),

        "STANDINGS_MATCHING_TEAMS": (
            30 - standings_mismatches
        ),

        "STANDINGS_MISMATCHING_TEAMS": (
            standings_mismatches
        ),

        "LATEST_GAME_DATE": str(
            teams["GAME_DATE"].max()
        ),

        "WARNINGS": warnings

    }

    logger.info(
        "FINAL CROSS-DATASET VALIDATION PASSED"
    )

    return summary


# ==========================================
# UPDATE HISTORY
# ==========================================

def append_history(report):

    record = {

        "RUN_ID": report["RUN_ID"],

        "SEASON": SEASON,

        "STARTED_AT_UTC": report[
            "STARTED_AT_UTC"
        ],

        "FINISHED_AT_UTC": report[
            "FINISHED_AT_UTC"
        ],

        "STATUS": report["STATUS"],

        "PREVIOUS_GAMES": report.get(
            "PREVIOUS_GAMES"
        ),

        "NEW_GAMES": report.get(
            "NEW_GAMES"
        ),

        "TOTAL_GAMES": report.get(
            "TOTAL_GAMES"
        ),

        "TEAM_RECORDS": report.get(
            "TEAM_RECORDS"
        ),

        "PLAYER_RECORDS": report.get(
            "PLAYER_RECORDS"
        ),

        "QUARTER_COVERAGE_PCT": report.get(
            "QUARTER_COVERAGE_PCT"
        ),

        "STANDINGS_MISMATCHING_TEAMS": (
            report.get(
                "STANDINGS_MISMATCHING_TEAMS"
            )
        ),

        "UPCOMING_GAMES": report.get("UPCOMING_GAMES"),
        "UPCOMING_WINDOW_GAMES": report.get("UPCOMING_WINDOW_GAMES"),
        "SCHEDULE_VALIDATION_STATUS": report.get("SCHEDULE_VALIDATION_STATUS"),

        "ELAPSED_SECONDS": report[
            "ELAPSED_SECONDS"
        ],

        "ERROR": report.get(
            "ERROR",
            ""
        )

    }

    new_row = pd.DataFrame([record])

    if HISTORY_FILE.exists():

        history = pd.read_csv(
            HISTORY_FILE
        )

        history = pd.concat(
            [history, new_row],
            ignore_index=True
        )

    else:

        history = new_row

    save_csv(
        history,
        HISTORY_FILE
    )


# ==========================================
# CLEAN OLD BACKUPS
# ==========================================

def cleanup_backups():

    backups = sorted(

        [
            path
            for path in BACKUP_DIR.iterdir()

            if path.is_dir()

            and (
                path / "manifest.json"
            ).exists()

            and (
                path / "SUCCESS"
            ).exists()
        ],

        key=lambda path: path.name,

        reverse=True

    )

    for backup in backups[MAX_BACKUPS:]:

        shutil.rmtree(backup)

        logger.info(
            f"Removed old backup: "
            f"{backup.name}"
        )


# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    start_time = time.time()

    run_id = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report = {

        "RUN_ID": run_id,

        "SEASON": SEASON,

        "STARTED_AT_UTC": utc_now(),

        "STATUS": "RUNNING",

        "STEPS": []

    }

    backup_path = None

    lock_acquired = False

    exit_code = 0

    logger.info("=" * 65)

    logger.info(
        "COURTVISION AI - CURRENT SEASON UPDATE"
    )

    logger.info("=" * 65)

    logger.info(
        f"Run ID: {run_id}"
    )

    logger.info(
        f"Season: {SEASON}"
    )

    try:

        acquire_lock()

        lock_acquired = True

        preflight_checks()

        previous_ids = (
            get_existing_game_ids()
        )

        report["PREVIOUS_GAMES"] = len(
            previous_ids
        )

        backup_path = create_backup(
            run_id
        )

        report["BACKUP_PATH"] = str(
            backup_path
        )

        # Execute all collection and
        # calculation scripts.

        for index, step in enumerate(
            PIPELINE_STEPS,
            start=1
        ):

            logger.info(
                f"PIPELINE STEP "
                f"{index}/{len(PIPELINE_STEPS)}"
            )

            step_result = run_script(
                step,
                run_id
            )

            report["STEPS"].append(
                step_result
            )

            # Detect newly completed games
            # after refreshing raw datasets.

            if index == 1:

                new_ids = detect_new_games(
                    previous_ids
                )

                report["NEW_GAMES"] = len(
                    new_ids
                )

                report["NEW_GAME_IDS"] = (
                    sorted(new_ids)
                )

        # Final validation

        validation_summary = (
            validate_datasets()
        )

        report.update(
            validation_summary
        )

        if report["WARNINGS"]:

            report["STATUS"] = (
                "SUCCESS_WITH_WARNINGS"
            )

        else:

            report["STATUS"] = "SUCCESS"

        (
            backup_path / "SUCCESS"
        ).touch()

    except (
        Exception,
        KeyboardInterrupt
    ) as error:

        exit_code = 1

        report["STATUS"] = "FAILED"

        report["ERROR"] = (
            str(error)
            or type(error).__name__
        )

        logger.error(
            f"PIPELINE FAILED: "
            f"{report['ERROR']}"
        )

        if backup_path is not None:

            try:

                restore_backup(
                    backup_path
                )

                report["STATUS"] = (
                    "FAILED_ROLLED_BACK"
                )

            except Exception as restore_error:

                report["STATUS"] = (
                    "ROLLBACK_FAILED"
                )

                report["ROLLBACK_ERROR"] = str(
                    restore_error
                )

                logger.critical(
                    f"Rollback failed: "
                    f"{restore_error}"
                )

    finally:

        report["FINISHED_AT_UTC"] = (
            utc_now()
        )

        report["ELAPSED_SECONDS"] = round(

            time.time() - start_time,

            2

        )

        if lock_acquired:

            try:

                report_file = (
                    REPORT_DIR
                    / f"update_{run_id}.json"
                )

                save_json(
                    report,
                    report_file
                )

                save_json(
                    report,
                    REPORT_DIR
                    / "latest_update.json"
                )

                append_history(report)

                logger.info(
                    f"Update report: {report_file}"
                )

                if report["STATUS"].startswith(
                    "SUCCESS"
                ):

                    cleanup_backups()

            except Exception as report_error:

                exit_code = 1

                logger.error(
                    f"Report or backup cleanup failed: "
                    f"{report_error}"
                )

            finally:

                release_lock()

        logger.info("=" * 65)

        logger.info(
            "CURRENT SEASON UPDATE SUMMARY"
        )

        logger.info("=" * 65)

        for key in [

            "STATUS",

            "PREVIOUS_GAMES",

            "NEW_GAMES",

            "TOTAL_GAMES",

            "TEAM_RECORDS",

            "PLAYER_RECORDS",

            "UNIQUE_PLAYERS",

            "QUARTER_COVERAGE_PCT",

            "STANDINGS_MATCHING_TEAMS",

            "STANDINGS_MISMATCHING_TEAMS",

            "FULL_SCHEDULE_RECORDS",
            "UPCOMING_GAMES",
            "UPCOMING_WINDOW_GAMES",
            "SCHEDULE_VALIDATION_STATUS",

            "LATEST_GAME_DATE",

            "ELAPSED_SECONDS"

        ]:

            if key in report:

                logger.info(
                    f"{key}: {report[key]}"
                )

        if report.get("WARNINGS"):

            for warning in report["WARNINGS"]:

                logger.warning(warning)

        if exit_code == 0:

            logger.info(
                "CURRENT SEASON UPDATE COMPLETED"
            )

        else:

            logger.error(
                "CURRENT SEASON UPDATE FAILED"
            )

    return exit_code


if __name__ == "__main__":

    sys.exit(main())

"""CourtVisionAI 03.10.3: normalize the latest validated injury snapshot."""
import argparse
import csv
import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone, date
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "current_season" / "injuries"
OUTPUT = ROOT / "data" / "processed" / "injuries"
LOG = logging.getLogger("injury_normalization")

STATUS_MAP = {
    "OUT": "OUT", "DOUBTFUL": "DOUBTFUL", "QUESTIONABLE": "QUESTIONABLE",
    "PROBABLE": "PROBABLE", "AVAILABLE": "AVAILABLE",
    "DAYTODAY": "DAY_TO_DAY", "DTD": "DAY_TO_DAY",
    "GAMETIMEDECISION": "DAY_TO_DAY",
}
TEAM_NAMES = """Atlanta Hawks|Boston Celtics|Brooklyn Nets|Charlotte Hornets|Chicago Bulls|Cleveland Cavaliers|Dallas Mavericks|Denver Nuggets|Detroit Pistons|Golden State Warriors|Houston Rockets|Indiana Pacers|LA Clippers|Los Angeles Lakers|Memphis Grizzlies|Miami Heat|Milwaukee Bucks|Minnesota Timberwolves|New Orleans Pelicans|New York Knicks|Oklahoma City Thunder|Orlando Magic|Philadelphia 76ers|Phoenix Suns|Portland Trail Blazers|Sacramento Kings|San Antonio Spurs|Toronto Raptors|Utah Jazz|Washington Wizards""".split("|")

FIELDS = [
    "SEASON", "SOURCE", "SOURCE_SCOPE", "SOURCE_SNAPSHOT_ID", "NBA_PLAYER_ID",
    "ESPN_PLAYER_ID", "ESPN_INJURY_ID", "PLAYER_NAME_RAW", "PLAYER_NAME",
    "PLAYER_NAME_KEY", "TEAM_NAME_RAW", "TEAM_NAME", "TEAM_KEY", "NBA_TEAM_ID",
    "ESPN_TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE", "GAME_TIME_ET_RAW",
    "MATCHUP", "STATUS_RAW", "STATUS", "REASON_RAW", "REASON",
    "INJURY_TYPE", "LOCATION", "SIDE", "RETURN_DATE_RAW", "INJURY_DATE_RAW",
    "SOURCE_TIMESTAMP_RAW", "SOURCE_TIMESTAMP_UTC", "COLLECTED_AT_UTC",
    "SOURCE_URL", "SHORT_COMMENT", "LONG_COMMENT",
]
TEAM_FIELDS = [
    "SEASON", "SOURCE_SNAPSHOT_ID", "GAME_DATE", "GAME_TIME_ET_RAW",
    "MATCHUP", "TEAM_NAME_RAW", "TEAM_NAME", "TEAM_KEY", "REPORT_STATUS",
    "LISTED_PLAYER_COUNT", "REPORT_TIMESTAMP_ET", "REPORT_TIMESTAMP_UTC",
    "COLLECTED_AT_UTC", "SOURCE_URL",
]
ISSUE_FIELDS = ["SEVERITY", "SOURCE", "DETAIL"]


def clean(value):
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def key(value):
    s = unicodedata.normalize("NFKD", clean(value)).casefold()
    return "".join(c for c in s if c.isalnum() and not unicodedata.combining(c))


TEAM_LOOKUP = {key(t): t for t in TEAM_NAMES}
TEAM_LOOKUP[key("Los Angeles Clippers")] = "LA Clippers"


def name_display(value):
    s = clean(value)
    # NBA often reports Last, First. Keep the original field as evidence.
    if s.count(",") == 1:
        last, first = (part.strip() for part in s.split(","))
        if last and first:
            return f"{first} {last}"
    return s


def utc_timestamp(value):
    if not clean(value):
        return ""
    stamp = datetime.fromisoformat(clean(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timestamp lacks a timezone")
    return stamp.astimezone(timezone.utc).isoformat()


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def verify_file(path, meta):
    expected = meta.get("sha256", {}).get(path.name)
    if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Missing or mismatched snapshot checksum: {path.name}")


def load_snapshot(raw, season):
    meta = json.loads((raw / f"latest_{season}.json").read_text(encoding="utf-8"))
    if meta.get("season") != season or meta.get("status") != "SUCCESS":
        raise ValueError("Latest snapshot is not a successful collection for this season")
    run_id = meta["run_id"]
    if not re.fullmatch(r"\d{8}T\d{6}_\d{6}Z", run_id):
        raise ValueError("Invalid snapshot identifier")
    snap = raw / "snapshots" / run_id
    stored = json.loads((snap / "collection_metadata.json").read_text(encoding="utf-8"))
    if stored != meta:
        raise ValueError("Latest pointer and snapshot metadata differ")
    names = [f"current_nba_injuries_{season}.csv",
             f"current_espn_injuries_{season}.csv", f"team_report_status_{season}.csv"]
    for name in names:
        verify_file(snap / name, meta)
    nba = read_csv(snap / names[0], ["PLAYER_NAME_RAW", "TEAM_NAME", "GAME_DATE", "MATCHUP",
        "STATUS_RAW", "REASON_RAW", "REPORT_TIMESTAMP_ET", "COLLECTED_AT_UTC", "SOURCE_URL"])
    espn = read_csv(snap / names[1], ["ESPN_PLAYER_ID", "PLAYER_NAME", "TEAM_NAME",
        "STATUS_RAW", "INJURY_DETAIL", "COLLECTED_AT_UTC", "SOURCE_URL"])
    teams = read_csv(snap / names[2], ["GAME_DATE", "MATCHUP", "TEAM_NAME",
        "REPORT_STATUS", "LISTED_PLAYER_COUNT", "REPORT_TIMESTAMP_ET",
        "COLLECTED_AT_UTC", "SOURCE_URL"])
    for rows, count in [(nba, "nba_player_rows"), (espn, "espn_injury_rows"),
                        (teams, "nba_team_report_rows")]:
        if len(rows) != meta[count]:
            raise ValueError(f"Snapshot row count differs: {count}")
    return meta, nba, espn, teams


def normalize(meta, nba, espn, team_rows):
    issues, players, teams = [], [], []
    season, run_id = meta["season"], meta["run_id"]

    def issue(source, detail, severity="ERROR"):
        issues.append({"SEVERITY": severity, "SOURCE": source, "DETAIL": detail})

    def team_name(raw, source):
        name = TEAM_LOOKUP.get(key(raw))
        if not name:
            issue(source, f"Unrecognized team: {raw!r}")
        return name or ""

    def stamp(raw, source, required=True):
        try:
            result = utc_timestamp(raw)
            if required and not result:
                raise ValueError("Timestamp missing")
            return result
        except (ValueError, TypeError) as e:
            issue(source, f"Invalid timestamp {raw!r}: {e}", "ERROR" if required else "WARNING")
            return ""

    def game_day(raw):
        try:
            return date.fromisoformat(raw).isoformat()
        except (ValueError, TypeError):
            issue("OFFICIAL_NBA", f"Invalid game date: {raw!r}")
            return ""

    seen = set()
    for source, rows in [("OFFICIAL_NBA", nba), ("ESPN", espn)]:
        for r in rows:
            official = source == "OFFICIAL_NBA"
            raw_name = r.get("PLAYER_NAME_RAW" if official else "PLAYER_NAME", "")
            name = name_display(raw_name)
            team = team_name(r["TEAM_NAME"], source)
            status = STATUS_MAP.get(key(r["STATUS_RAW"]).upper(), "UNKNOWN")
            if status == "UNKNOWN":
                issue(source, f"Unmapped status {r['STATUS_RAW']!r} for {name}", "WARNING")
            if not key(name):
                issue(source, "Empty player name")
            pid = clean(r.get("ESPN_PLAYER_ID"))
            if not official and not pid.isdigit():
                issue(source, f"Invalid ESPN player ID for {name}")
            day = game_day(r["GAME_DATE"]) if official else ""
            matchup = clean(r.get("MATCHUP")) if official else ""
            if official and not matchup:
                issue(source, f"Missing matchup for {name}")
            raw_stamp = r.get("REPORT_TIMESTAMP_ET" if official else "SOURCE_TIMESTAMP_RAW", "")
            raw_reason = r.get("REASON_RAW" if official else "INJURY_DETAIL", "")
            dedup_key = (source, day, matchup, team, key(name)) if official else (
                source, pid, clean(r.get("ESPN_INJURY_ID")))
            if dedup_key in seen:
                issue(source, f"Duplicate record: {dedup_key}")
            seen.add(dedup_key)
            row = dict.fromkeys(FIELDS, "")
            row.update({
                "SEASON": season, "SOURCE": source,
                "SOURCE_SCOPE": "GAME_SPECIFIC" if official else "GENERAL_PLAYER",
                "SOURCE_SNAPSHOT_ID": run_id, "ESPN_PLAYER_ID": pid,
                "ESPN_INJURY_ID": r.get("ESPN_INJURY_ID", ""),
                "PLAYER_NAME_RAW": raw_name, "PLAYER_NAME": name,
                "PLAYER_NAME_KEY": key(name), "TEAM_NAME_RAW": r["TEAM_NAME"],
                "TEAM_NAME": team, "TEAM_KEY": key(team),
                "ESPN_TEAM_ID": r.get("ESPN_TEAM_ID", ""),
                "TEAM_ABBREVIATION": r.get("TEAM_ABBREVIATION", ""),
                "GAME_DATE": day, "GAME_TIME_ET_RAW": r.get("GAME_TIME_ET_RAW", "") if official else "",
                "MATCHUP": matchup, "STATUS_RAW": r["STATUS_RAW"], "STATUS": status,
                "REASON_RAW": raw_reason, "REASON": clean(raw_reason),
                "INJURY_TYPE": clean(r.get("INJURY_TYPE")), "LOCATION": clean(r.get("LOCATION")),
                "SIDE": clean(r.get("SIDE")), "RETURN_DATE_RAW": r.get("RETURN_DATE_RAW", ""),
                "INJURY_DATE_RAW": r.get("INJURY_DATE_RAW", ""),
                "SOURCE_TIMESTAMP_RAW": raw_stamp,
                "SOURCE_TIMESTAMP_UTC": stamp(raw_stamp, source, required=official),
                "COLLECTED_AT_UTC": stamp(r["COLLECTED_AT_UTC"], source),
                "SOURCE_URL": r["SOURCE_URL"], "SHORT_COMMENT": r.get("SHORT_COMMENT", ""),
                "LONG_COMMENT": r.get("LONG_COMMENT", ""),
            })
            players.append(row)

    actual_counts = Counter((r["GAME_DATE"], r["MATCHUP"], r["TEAM_NAME"])
                            for r in players if r["SOURCE"] == "OFFICIAL_NBA")
    seen_teams = set()
    for r in team_rows:
        team = team_name(r["TEAM_NAME"], "OFFICIAL_NBA")
        day = game_day(r["GAME_DATE"])
        match = clean(r["MATCHUP"])
        state = r["REPORT_STATUS"]
        k = (day, match, team)
        try:
            n = int(r["LISTED_PLAYER_COUNT"])
            if n < 0:
                raise ValueError
        except (TypeError, ValueError):
            n = -1
            issue("OFFICIAL_NBA", f"Invalid player count for {k}")
        if k in seen_teams:
            issue("OFFICIAL_NBA", f"Duplicate team report: {k}")
        seen_teams.add(k)
        if state not in {"NOT_YET_SUBMITTED", "NO_LISTED_INJURIES", "PLAYER_ROWS_REPORTED"}:
            issue("OFFICIAL_NBA", f"Unrecognized team report status {state!r}")
        if n != actual_counts[k] or (state != "PLAYER_ROWS_REPORTED" and n != 0) or (
                state == "PLAYER_ROWS_REPORTED" and n <= 0):
            issue("OFFICIAL_NBA", f"Player count/status mismatch: {k}")
        teams.append({
            "SEASON": season, "SOURCE_SNAPSHOT_ID": run_id, "GAME_DATE": day,
            "GAME_TIME_ET_RAW": r.get("GAME_TIME_ET_RAW", ""), "MATCHUP": match,
            "TEAM_NAME_RAW": r["TEAM_NAME"], "TEAM_NAME": team, "TEAM_KEY": key(team),
            "REPORT_STATUS": state, "LISTED_PLAYER_COUNT": n,
            "REPORT_TIMESTAMP_ET": r["REPORT_TIMESTAMP_ET"],
            "REPORT_TIMESTAMP_UTC": stamp(r["REPORT_TIMESTAMP_ET"], "OFFICIAL_NBA"),
            "COLLECTED_AT_UTC": stamp(r["COLLECTED_AT_UTC"], "OFFICIAL_NBA"),
            "SOURCE_URL": r["SOURCE_URL"],
        })
    for k in actual_counts.keys() - seen_teams:
        issue("OFFICIAL_NBA", f"Player records lack corresponding team report: {k}")
    return players, teams, issues


def run(raw, output, season):
    meta, nba, espn, team_rows = load_snapshot(raw, season)
    players, teams, issues = normalize(meta, nba, espn, team_rows)
    errors = sum(r["SEVERITY"] == "ERROR" for r in issues)
    warnings = sum(r["SEVERITY"] == "WARNING" for r in issues)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    snap = output / season / "snapshots" / run_id
    snap.mkdir(parents=True, exist_ok=False)
    write_csv(snap / f"normalized_injuries_{season}.csv", FIELDS, players)
    write_csv(snap / f"normalized_team_report_status_{season}.csv", TEAM_FIELDS, teams)
    write_csv(snap / "validation_issues.csv", ISSUE_FIELDS, issues)
    report = {
        "season": season, "run_id": run_id, "source_snapshot_id": meta["run_id"],
        "normalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SUCCESS" if not errors else "REVIEW_REQUIRED",
        "nba_player_rows": len(nba), "espn_player_rows": len(espn),
        "normalized_player_rows": len(players), "team_report_rows": len(teams),
        "not_yet_submitted": sum(r["REPORT_STATUS"] == "NOT_YET_SUBMITTED" for r in teams),
        "status_distribution": dict(Counter(r["STATUS"] for r in players)),
        "nba_player_ids_mapped": 0, "errors": errors, "warnings": warnings,
        "snapshot": str(snap.relative_to(output / season)),
    }
    write_json(snap / "normalization_metadata.json", report)
    if not errors:
        # The pointer is replaced atomically; consumers should read from its referenced snapshot.
        temp = output / season / f".latest_{run_id}.tmp"
        write_json(temp, report)
        temp.replace(output / season / "latest_normalized.json")
    for k, v in report.items():
        LOG.info("%s: %s", k.upper(), v)
    LOG.info("Output: %s", snap)
    LOG.info("INJURY NORMALIZATION %s", "COMPLETED" if not errors else "REVIEW REQUIRED")
    return int(bool(errors))


def self_test():
    meta = {"season": "2026-27", "run_id": "test"}
    t = "2026-12-24T04:15:00-05:00"
    common = {"TEAM_NAME": "MiamiHeat", "GAME_DATE": "2026-12-25",
              "MATCHUP": "MIA@BOS", "REPORT_TIMESTAMP_ET": t,
              "COLLECTED_AT_UTC": t, "SOURCE_URL": "test"}
    nba = [{**common, "PLAYER_NAME_RAW": "Jović, Nikola", "STATUS_RAW": "Questionable",
            "REASON_RAW": "  Ankle  sprain "}]
    teams = [{**common, "REPORT_STATUS": "PLAYER_ROWS_REPORTED", "LISTED_PLAYER_COUNT": "1"},
             {**common, "TEAM_NAME": "Boston Celtics", "REPORT_STATUS": "NOT_YET_SUBMITTED",
              "LISTED_PLAYER_COUNT": "0"}]
    espn = [{"TEAM_NAME": "Miami Heat", "PLAYER_NAME": "Nikola Jović",
             "ESPN_PLAYER_ID": "123", "ESPN_INJURY_ID": "456", "STATUS_RAW": "Day-To-Day",
             "INJURY_DETAIL": "Ankle", "COLLECTED_AT_UTC": t,
             "SOURCE_TIMESTAMP_RAW": t, "SOURCE_URL": "test"}]
    p, tr, issues = normalize(meta, nba, espn, teams)
    assert not issues, issues
    assert len(p) == 2 and len(tr) == 2
    assert p[0]["PLAYER_NAME_KEY"] == p[1]["PLAYER_NAME_KEY"] == "nikolajovic"
    assert p[0]["STATUS"] == "QUESTIONABLE" and p[1]["STATUS"] == "DAY_TO_DAY"
    assert p[1]["NBA_PLAYER_ID"] == "" and p[1]["GAME_DATE"] == ""
    assert tr[1]["REPORT_STATUS"] == "NOT_YET_SUBMITTED"
    # The currently observed zero-NBA-player case is valid.
    empty = [{**r, "REPORT_STATUS": "NOT_YET_SUBMITTED", "LISTED_PLAYER_COUNT": "0"} for r in teams]
    p, tr, issues = normalize(meta, [], espn, empty)
    assert not issues and len(p) == 1 and len(tr) == 2
    # Cross-check counts and keep previous source records distinct.
    _, _, issues = normalize(meta, nba, espn, empty)
    assert any(r["SEVERITY"] == "ERROR" for r in issues)
    print("SELF-TEST PASSED (synthetic records; local snapshots not tested)")


def main():
    now = datetime.now(ZoneInfo("America/New_York"))
    year = now.year if now.month >= 7 else now.year - 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=f"{year}-{(year + 1) % 100:02d}")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not re.fullmatch(r"\d{4}-\d{2}", args.season):
        parser.error("Expected season YYYY-YY")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(
            ROOT / "logs" / "injury_normalization.log", encoding="utf-8")])
    LOG.info("COURTVISION AI - INJURY NORMALIZATION | %s", args.season)
    try:
        return run(RAW, OUTPUT, args.season)
    except Exception:
        LOG.exception("INJURY NORMALIZATION FAILED - previous successful pointer preserved")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

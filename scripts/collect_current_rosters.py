"""CourtVisionAI: collect NBA team roster snapshots and review injury identity candidates.

Rosters are observations made at collection time, not proof of membership on
an earlier injury report date. This script does not modify injury mappings.
"""
import argparse
import csv
import json
import logging
import re
import time
import unicodedata
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("rosters")
ET = ZoneInfo("America/New_York")
RUN_PATTERN = re.compile(r"\d{8}T\d{6}_\d{6}Z")
ROSTER_FIELDS = [
    "SEASON", "NBA_TEAM_ID", "TEAM_NAME", "TEAM_ABBREVIATION", "NBA_PLAYER_ID",
    "PLAYER_NAME", "PLAYER_SLUG", "JERSEY_NUMBER", "POSITION", "HEIGHT", "WEIGHT",
    "BIRTH_DATE", "AGE", "EXPERIENCE", "SCHOOL", "COLLECTED_AT_UTC",
]
REVIEW_FIELDS = [
    "ESPN_PLAYER_ID", "PLAYER_NAME", "TEAM_NAME", "INJURY_COLLECTED_AT_UTC",
    "MAPPING_STATUS", "ORIGINAL_CANDIDATE_IDS", "ROSTER_CANDIDATE_IDS",
    "ROSTER_REVIEW_STATUS", "ROSTER_COLLECTED_AT_UTC", "NOTE",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def key(value):
    return "".join(c for c in unicodedata.normalize(
        "NFKD", str(value or "")).casefold() if c.isalnum())


def team_key(value):
    k = key(value)
    return "laclippers" if k == "losangelesclippers" else k


def valid_id(value):
    s = str(value or "").strip()
    return s if s.isdigit() and int(s) > 0 else ""


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_roster(records, team, season, observed):
    if not records:
        raise ValueError("Empty roster")
    seen, out = set(), []
    for r in records:
        pid = valid_id(r.get("PLAYER_ID"))
        tid = valid_id(r.get("TeamID"))
        name = str(r.get("PLAYER") or "").strip()
        if not pid or tid != team["TEAM_ID"] or not key(name):
            raise ValueError(f"Invalid roster player/team fields: {pid} {tid} {name}")
        if pid in seen:
            raise ValueError(f"Duplicate player ID in team roster: {pid}")
        seen.add(pid)
        out.append(dict(zip(ROSTER_FIELDS, [
            season, tid, team["TEAM_NAME"], team["TEAM_ABBREVIATION"], pid, name,
            r.get("PLAYER_SLUG", ""), r.get("NUM", ""), r.get("POSITION", ""),
            r.get("HEIGHT", ""), r.get("WEIGHT", ""), r.get("BIRTH_DATE", ""),
            r.get("AGE", ""), r.get("EXP", ""), r.get("SCHOOL", ""), observed,
        ])))
    return out


def request_roster(team, season):
    from nba_api.stats.endpoints import commonteamroster
    for attempt in range(1, 4):
        try:
            LOG.info("Requesting %s | Attempt %s/3", team["TEAM_NAME"], attempt)
            response = commonteamroster.CommonTeamRoster(
                team_id=int(team["TEAM_ID"]), season=season, timeout=60)
            frame = response.common_team_roster.get_data_frame()
            required = {"TeamID", "PLAYER_ID", "PLAYER"}
            if not required.issubset(frame.columns):
                raise ValueError(f"Roster schema missing {required - set(frame.columns)}")
            return normalize_roster(frame.fillna("").to_dict("records"), team, season, now())
        except Exception as exc:
            LOG.warning("%s | %s", team["TEAM_NAME"], exc)
            if attempt == 3:
                raise
            time.sleep(attempt * 10)


def review_candidates(review, rosters):
    index = defaultdict(list)
    for r in rosters:
        index[(key(r["PLAYER_NAME"]), team_key(r["TEAM_NAME"]))].append(r)
    result = []
    for r in review:
        if r["MAPPING_STATUS"] == "MAPPED":
            continue
        candidates = index.get((key(r["PLAYER_NAME"]), team_key(r["TEAM_NAME"])), [])
        ids = sorted({p["NBA_PLAYER_ID"] for p in candidates})
        old = set(filter(None, r.get("CANDIDATE_NBA_PLAYER_IDS", "").split("|")))
        if len(ids) == 1 and (not old or ids[0] in old):
            state = "UNIQUE_ROSTER_CANDIDATE"
            note = "Identity candidate from current roster; review before approving"
        elif len(ids) == 1:
            state = "CONFLICTING_CANDIDATE"
            note = "Roster ID differs from earlier candidate; do not auto-assign"
        elif ids:
            state = "MULTIPLE_ROSTER_CANDIDATES"
            note = "Ambiguous roster entries"
        else:
            state = "NO_EXACT_ROSTER_CANDIDATE"
            note = "No exact name and reported-team match in collected rosters"
        result.append({
            "ESPN_PLAYER_ID": r["ESPN_PLAYER_ID"], "PLAYER_NAME": r["PLAYER_NAME"],
            "TEAM_NAME": r["TEAM_NAME"], "INJURY_COLLECTED_AT_UTC": r["COLLECTED_AT_UTC"],
            "MAPPING_STATUS": r["MAPPING_STATUS"],
            "ORIGINAL_CANDIDATE_IDS": r.get("CANDIDATE_NBA_PLAYER_IDS", ""),
            "ROSTER_CANDIDATE_IDS": "|".join(ids), "ROSTER_REVIEW_STATUS": state,
            "ROSTER_COLLECTED_AT_UTC": "|".join(sorted({p["COLLECTED_AT_UTC"] for p in candidates})),
            "NOTE": note,
        })
    return result


def read_mapping_review(root, season):
    base = root / "data/processed/injuries" / season / "mapping"
    pointer = base / "latest_mapping.json"
    if not pointer.exists():
        return [], None
    meta = json.loads(pointer.read_text(encoding="utf-8"))
    rid = meta["run_id"]
    if not RUN_PATTERN.fullmatch(rid) or meta["season"] != season or meta["status"] not in (
            "SUCCESS", "SUCCESS_WITH_REVIEW"):
        raise ValueError("Invalid injury mapping pointer")
    snap = base / "snapshots" / rid
    if json.loads((snap / "mapping_metadata.json").read_text(encoding="utf-8")) != meta:
        raise ValueError("Mapping snapshot metadata mismatch")
    rows = read_csv(snap / "mapping_review.csv", [
        "ESPN_PLAYER_ID", "PLAYER_NAME", "TEAM_NAME", "COLLECTED_AT_UTC",
        "MAPPING_STATUS", "CANDIDATE_NBA_PLAYER_IDS"])
    return rows, rid


def run(root, season, delay):
    teams = read_csv(root / "data/raw/profiles/team_profiles.csv",
                     ["TEAM_ID", "TEAM_NAME", "TEAM_ABBREVIATION"])
    if len(teams) != 30 or len({valid_id(t["TEAM_ID"]) for t in teams}) != 30 or any(
            not valid_id(t["TEAM_ID"]) for t in teams):
        raise ValueError("Expected 30 unique valid NBA teams")
    review, mapping_run = read_mapping_review(root, season)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    base = root / "data/raw/current_season/rosters" / season
    snap = base / "snapshots" / run_id
    individual = snap / "individual"
    individual.mkdir(parents=True, exist_ok=False)
    rosters, failed = [], []
    for i, team in enumerate(teams, 1):
        LOG.info("PROGRESS | %d/30", i)
        try:
            rows = request_roster(team, season)
            write_csv(individual / f"team_{team['TEAM_ID']}.csv", ROSTER_FIELDS, rows)
            rosters.extend(rows)
            LOG.info("SUCCESS | %s | Players: %d", team["TEAM_NAME"], len(rows))
        except Exception as exc:
            failed.append({"TEAM_ID": team["TEAM_ID"], "TEAM_NAME": team["TEAM_NAME"], "ERROR": str(exc)})
            LOG.error("FAILED | %s", team["TEAM_NAME"])
        if i < len(teams):
            time.sleep(delay)
    candidates = review_candidates(review, rosters)
    counts = dict(Counter(r["ROSTER_REVIEW_STATUS"] for r in candidates))
    # Keep multi-team occurrences for inspection: rosters are gathered sequentially,
    # and a transaction during collection may produce conflicting observations.
    player_teams = defaultdict(set)
    for row in rosters:
        player_teams[row["NBA_PLAYER_ID"]].add(row["NBA_TEAM_ID"])
    conflicts = [{"NBA_PLAYER_ID": p, "NBA_TEAM_IDS": "|".join(sorted(t))}
                 for p, t in player_teams.items() if len(t) > 1]
    success = not failed and len({r["NBA_TEAM_ID"] for r in rosters}) == 30
    write_csv(snap / f"current_rosters_{season}.csv", ROSTER_FIELDS, rosters)
    write_csv(snap / "injury_roster_candidates.csv", REVIEW_FIELDS, candidates)
    write_csv(snap / "failed_teams.csv", ["TEAM_ID", "TEAM_NAME", "ERROR"], failed)
    write_csv(snap / "multi_team_players.csv", ["NBA_PLAYER_ID", "NBA_TEAM_IDS"], conflicts)
    meta = {
        "run_id": run_id, "season": season,
        "status": "SUCCESS_WITH_TEAM_CONFLICTS" if success and conflicts else
                  "SUCCESS" if success else "PARTIAL",
        "collected_at_utc": now(), "mapping_run_id": mapping_run,
        "successful_teams": 30 - len(failed), "failed_teams": len(failed),
        "roster_records": len(rosters), "unique_players": len(player_teams),
        "multi_team_player_conflicts": len(conflicts), "injury_review_rows": len(candidates),
        "roster_review_distribution": counts, "snapshot": str(snap.relative_to(base)),
    }
    write_json(snap / "roster_metadata.json", meta)
    if success and not conflicts:
        temp = base / f".latest_{run_id}.tmp"
        write_json(temp, meta)
        temp.replace(base / "latest_rosters.json")
    LOG.info("=" * 65)
    LOG.info("CURRENT ROSTER COLLECTION SUMMARY")
    for k, v in meta.items():
        LOG.info("%s: %s", k.upper(), v)
    LOG.info("Output: %s", snap)
    LOG.info("Existing injury mappings unchanged")
    return 0 if success and not conflicts else 1


def self_test():
    t = {"TEAM_ID": "1", "TEAM_NAME": "Miami Heat", "TEAM_ABBREVIATION": "MIA"}
    r = normalize_roster([{"PLAYER_ID": 123, "TeamID": 1, "PLAYER": "Nikola Jović"}],
                         t, "2026-27", "test")
    review = [{"ESPN_PLAYER_ID": "99", "PLAYER_NAME": "Nikola Jovic",
               "TEAM_NAME": "Miami Heat", "COLLECTED_AT_UTC": "earlier",
               "MAPPING_STATUS": "REVIEW_REQUIRED", "CANDIDATE_NBA_PLAYER_IDS": "123"}]
    assert review_candidates(review, r)[0]["ROSTER_REVIEW_STATUS"] == "UNIQUE_ROSTER_CANDIDATE"
    review[0]["CANDIDATE_NBA_PLAYER_IDS"] = "456"
    assert review_candidates(review, r)[0]["ROSTER_REVIEW_STATUS"] == "CONFLICTING_CANDIDATE"
    review[0]["TEAM_NAME"] = "Boston Celtics"
    assert review_candidates(review, r)[0]["ROSTER_REVIEW_STATUS"] == "NO_EXACT_ROSTER_CANDIDATE"
    print("SELF-TEST PASSED (synthetic roster and candidate checks)")


def main():
    dt = datetime.now(ET)
    year = dt.year if dt.month >= 7 else dt.year - 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=f"{year}-{(year + 1) % 100:02d}")
    parser.add_argument("--delay", type=float, default=5)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not re.fullmatch(r"\d{4}-\d{2}", args.season) or args.delay < 1:
        parser.error("Use season YYYY-YY and delay >= 1 second")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            ROOT / "logs/current_roster_collection.log", encoding="utf-8")])
    try:
        return run(ROOT, args.season, args.delay)
    except Exception:
        LOG.exception("ROSTER COLLECTION FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

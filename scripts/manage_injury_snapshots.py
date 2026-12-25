"""CourtVisionAI 03.10.6 - rebuild an auditable injury history from saved snapshots.

Raw observations stay immutable. Disappearance from a feed is NOT recovery.
Official NBA records are game-specific and never compared across matchups.
Identity mappings are recorded at their own availability time, not backfilled
into older source observations. This is an archive index, not a backtest.
"""
import argparse
import csv
import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("injury_snapshot_manager")
RUN_RE = re.compile(r"\d{8}T\d{6}_\d{6}Z")
ET = ZoneInfo("America/New_York")
STAGES = [
    ("RAW_INJURY", "data/raw/current_season/injuries", "collection_metadata.json", "collected_at_utc"),
    ("NORMALIZED", "data/processed/injuries/{season}", "normalization_metadata.json", "normalized_at_utc"),
    ("MAPPING", "data/processed/injuries/{season}/mapping", "mapping_metadata.json", "mapped_at_utc"),
    ("ROSTER", "data/raw/current_season/rosters/{season}", "roster_metadata.json", "collected_at_utc"),
    ("RECONCILIATION", "data/processed/injuries/{season}/reconciliation", "reconciliation_metadata.json", "reconciled_at_utc"),
    ("IMPACT", "data/processed/injuries/{season}/impact", "impact_metadata.json", "analysis_cutoff_utc"),
]
CAT_FIELDS = ["STAGE", "RUN_ID", "SEASON", "STATUS", "TIMESTAMP_UTC", "TIMESTAMP_KIND",
              "RELATIVE_PATH", "SOURCE_SNAPSHOT_ID", "NORMALIZATION_RUN_ID", "MAPPING_RUN_ID",
              "ROSTER_RUN_ID", "RECONCILIATION_RUN_ID", "FILE_COUNT", "HASH_STATUS", "VALIDATION_STATUS"]
OBS_FIELDS = ["SEASON", "SOURCE", "RAW_SNAPSHOT_ID", "OBSERVED_AT_UTC", "SOURCE_TIMESTAMP_RAW",
              "SOURCE_URL", "ESPN_PLAYER_ID", "PLAYER_NAME_RAW", "TEAM_NAME", "GAME_DATE",
              "MATCHUP", "STATUS_RAW", "STATUS", "REASON_RAW", "OBSERVATION_KEY"]
TEAM_FIELDS = ["SEASON", "RAW_SNAPSHOT_ID", "OBSERVED_AT_UTC", "REPORT_TIMESTAMP_ET",
               "GAME_DATE", "MATCHUP", "TEAM_NAME", "REPORT_STATUS", "LISTED_PLAYER_COUNT",
               "SOURCE_URL"]
EVENT_FIELDS = ["SEASON", "SOURCE", "OBSERVATION_KEY", "ESPN_PLAYER_ID", "PLAYER_NAME_RAW",
                "TEAM_NAME", "GAME_DATE", "MATCHUP", "EVENT", "PREVIOUS_STATUS", "CURRENT_STATUS",
                "OBSERVED_AT_UTC", "RAW_SNAPSHOT_ID", "NOTE"]
IDENTITY_FIELDS = ["RECONCILIATION_RUN_ID", "SOURCE_SNAPSHOT_ID", "SOURCE", "ESPN_PLAYER_ID",
                   "PLAYER_NAME", "NBA_PLAYER_ID", "NBA_TEAM_ID", "MAPPING_STATUS",
                   "MAPPING_METHOD", "IDENTITY_EVIDENCE_AT_UTC", "IDENTITY_AVAILABLE_AT_UTC",
                   "ROSTER_OBSERVED_AT_UTC", "ROSTER_EVIDENCE_AFTER_INJURY"]
IMPACT_FIELDS = ["IMPACT_RUN_ID", "ANALYSIS_CUTOFF_UTC", "RECONCILIATION_RUN_ID", "ROSTER_RUN_ID",
                 "STATUS", "PLAYER_ROWS", "ELIGIBLE_ROWS", "TEAM_ROWS", "UPCOMING_GAME_ROWS",
                 "RELATIVE_PATH", "INDEXED_AT_UTC"]
ISSUE_FIELDS = ["STAGE", "RUN_ID", "DETAIL"]
STATUS_MAP = {"OUT": "OUT", "DOUBTFUL": "DOUBTFUL", "QUESTIONABLE": "QUESTIONABLE",
              "PROBABLE": "PROBABLE", "AVAILABLE": "AVAILABLE", "DAYTODAY": "DAY_TO_DAY",
              "DTD": "DAY_TO_DAY", "GAMETIMEDECISION": "DAY_TO_DAY"}


def utc(value):
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Missing timezone")
    return dt.astimezone(timezone.utc).isoformat()


def key(value):
    return re.sub(r"[^\w]", "", str(value or "").casefold(), flags=re.UNICODE)


def normalized_status(value):
    return STATUS_MAP.get(re.sub(r"[^A-Z]", "", str(value or "").upper()), "UNKNOWN")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv(path, required=()):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def check_hashes(folder, meta):
    hashes = meta.get("output_sha256") or meta.get("sha256")
    if not hashes:
        return "NOT_RECORDED"
    for name, expected in hashes.items():
        if Path(name).name != name or not (folder / name).is_file() or sha(folder / name) != expected:
            raise ValueError(f"Checksum mismatch or missing file: {name}")
    return "VERIFIED"


def scan(root, season):
    catalog, usable, issues = [], defaultdict(dict), []
    for stage, template, mfile, time_field in STAGES:
        base = root / template.format(season=season) / "snapshots"
        if not base.exists():
            issues.append({"STAGE": stage, "RUN_ID": "", "DETAIL": "Snapshot directory not found"})
            continue
        for folder in sorted(base.iterdir()):
            if not folder.is_dir() or not RUN_RE.fullmatch(folder.name):
                continue
            rid = folder.name
            row = dict.fromkeys(CAT_FIELDS, "")
            row.update({"STAGE": stage, "RUN_ID": rid, "SEASON": season,
                        "RELATIVE_PATH": str(folder.relative_to(root)), "TIMESTAMP_KIND": time_field,
                        "FILE_COUNT": sum(1 for p in folder.rglob("*") if p.is_file())})
            try:
                meta = read_json(folder / mfile)
                if meta.get("season") != season:
                    # Raw storage can contain valid snapshots from multiple seasons.
                    if stage == "RAW_INJURY" and meta.get("season"):
                        continue
                    raise ValueError("Unexpected season")
                if meta.get("run_id") != rid:
                    raise ValueError("Run ID mismatch")
                row["STATUS"] = meta["status"]
                row["TIMESTAMP_UTC"] = utc(meta[time_field])
                for f in ["SOURCE_SNAPSHOT_ID", "NORMALIZATION_RUN_ID", "MAPPING_RUN_ID", "ROSTER_RUN_ID", "RECONCILIATION_RUN_ID"]:
                    row[f] = meta.get(f.lower(), "") or ""
                row["HASH_STATUS"] = check_hashes(folder, meta)
                if meta["status"] not in {"SUCCESS", "SUCCESS_WITH_REVIEW"}:
                    row["VALIDATION_STATUS"] = "ARCHIVED_NOT_SUCCESSFUL"
                else:
                    row["VALIDATION_STATUS"] = "VALID_METADATA"
                    usable[stage][rid] = (meta, folder, row)
            except Exception as exc:
                row["VALIDATION_STATUS"] = "INVALID"
                issues.append({"STAGE": stage, "RUN_ID": rid, "DETAIL": str(exc)})
            catalog.append(row)
    # Validate dependency chain in topological order. Failed runs are retained
    # in the catalog but do not become parents of usable derived data.
    dependencies = {
        "NORMALIZED": [("source_snapshot_id", "RAW_INJURY")],
        "MAPPING": [("normalization_run_id", "NORMALIZED"), ("source_snapshot_id", "RAW_INJURY")],
        "ROSTER": [],  # roster collection can be run independently
        "RECONCILIATION": [("mapping_run_id", "MAPPING"), ("roster_run_id", "ROSTER"),
                           ("source_snapshot_id", "RAW_INJURY")],
        "IMPACT": [("reconciliation_run_id", "RECONCILIATION"), ("roster_run_id", "ROSTER")],
    }
    for stage, pairs in dependencies.items():
        for rid, (m, p, row) in list(usable[stage].items()):
            missing = [f"{parent}:{m.get(field)}" for field, parent in pairs
                       if m.get(field) not in usable[parent]]
            if missing:
                row["VALIDATION_STATUS"] = "BROKEN_LINEAGE"
                issues.append({"STAGE": stage, "RUN_ID": rid, "DETAIL": "Missing valid parent: " + ", ".join(missing)})
                del usable[stage][rid]
    return catalog, usable, issues


def raw_observations(meta, folder, season):
    rid = meta["run_id"]
    nba = read_csv(folder / f"current_nba_injuries_{season}.csv",
                   ["GAME_DATE", "MATCHUP", "TEAM_NAME", "PLAYER_NAME_RAW", "STATUS_RAW", "COLLECTED_AT_UTC"])
    espn = read_csv(folder / f"current_espn_injuries_{season}.csv",
                    ["ESPN_PLAYER_ID", "PLAYER_NAME", "TEAM_NAME", "STATUS_RAW", "COLLECTED_AT_UTC"])
    teams = read_csv(folder / f"team_report_status_{season}.csv",
                     ["GAME_DATE", "MATCHUP", "TEAM_NAME", "REPORT_STATUS", "LISTED_PLAYER_COUNT", "COLLECTED_AT_UTC"])
    for records, metric in ((nba, "nba_player_rows"), (espn, "espn_injury_rows"), (teams, "nba_team_report_rows")):
        if len(records) != meta[metric]:
            raise ValueError(f"Count mismatch: {metric}")
    observations = []
    for source, rows in (("ESPN", espn), ("OFFICIAL_NBA", nba)):
        for r in rows:
            official = source == "OFFICIAL_NBA"
            player = r["PLAYER_NAME_RAW"] if official else r["PLAYER_NAME"]
            pid = "" if official else r["ESPN_PLAYER_ID"]
            # ESPN identity is stable across teams. NBA report observations are scoped
            # to each matchup; their raw names alone are not cross-game identity IDs.
            k = ("NBA|" + "|".join([r["GAME_DATE"], r["MATCHUP"], key(r["TEAM_NAME"]), key(player)])
                 if official else "ESPN|" + pid)
            if not official and not pid.isdigit():
                raise ValueError("Invalid ESPN player ID")
            observations.append({
                "SEASON": season, "SOURCE": source, "RAW_SNAPSHOT_ID": rid,
                "OBSERVED_AT_UTC": utc(r["COLLECTED_AT_UTC"]),
                "SOURCE_TIMESTAMP_RAW": r.get("REPORT_TIMESTAMP_ET" if official else "SOURCE_TIMESTAMP_RAW", ""),
                "SOURCE_URL": r.get("SOURCE_URL", ""), "ESPN_PLAYER_ID": pid,
                "PLAYER_NAME_RAW": player, "TEAM_NAME": r["TEAM_NAME"],
                "GAME_DATE": r["GAME_DATE"] if official else "", "MATCHUP": r["MATCHUP"] if official else "",
                "STATUS_RAW": r["STATUS_RAW"], "STATUS": normalized_status(r["STATUS_RAW"]),
                "REASON_RAW": r.get("REASON_RAW" if official else "INJURY_DETAIL", ""),
                "OBSERVATION_KEY": k,
            })
    team_history = [{
        "SEASON": season, "RAW_SNAPSHOT_ID": rid, "OBSERVED_AT_UTC": utc(r["COLLECTED_AT_UTC"]),
        "REPORT_TIMESTAMP_ET": r.get("REPORT_TIMESTAMP_ET", ""), "GAME_DATE": r["GAME_DATE"],
        "MATCHUP": r["MATCHUP"], "TEAM_NAME": r["TEAM_NAME"], "REPORT_STATUS": r["REPORT_STATUS"],
        "LISTED_PLAYER_COUNT": r["LISTED_PLAYER_COUNT"], "SOURCE_URL": r.get("SOURCE_URL", ""),
    } for r in teams]
    return observations, team_history


def events_from_snapshots(observations, teams, snapshots):
    events = []
    previous = {"ESPN": {}, "OFFICIAL_NBA": {}}
    obs_by_run = defaultdict(list)
    team_by_run = defaultdict(list)
    for r in observations:
        obs_by_run[r["RAW_SNAPSHOT_ID"]].append(r)
    for r in teams:
        team_by_run[r["RAW_SNAPSHOT_ID"]].append(r)

    def event(r, state, old, current, observed, run_id, note):
        e = {f: r.get(f, "") for f in EVENT_FIELDS}
        e.update({"EVENT": state, "PREVIOUS_STATUS": old, "CURRENT_STATUS": current,
                  "OBSERVED_AT_UTC": observed, "RAW_SNAPSHOT_ID": run_id, "NOTE": note})
        events.append(e)

    for rid, timestamp in snapshots:
        current_groups = defaultdict(list)
        for r in obs_by_run[rid]:
            current_groups[(r["SOURCE"], r["OBSERVATION_KEY"])].append(r)
        clean = {"ESPN": {}, "OFFICIAL_NBA": {}}
        for (source, k), records in current_groups.items():
            r = dict(records[0])
            if len({(x["STATUS"], x["TEAM_NAME"]) for x in records}) > 1:
                r["STATUS"] = "UNKNOWN"
                event(r, "CONFLICTING_OBSERVATIONS", "", "UNKNOWN", r["OBSERVED_AT_UTC"], rid,
                      "Multiple statuses or teams for the same source identity")
            clean[source][k] = r
        for source in ("ESPN", "OFFICIAL_NBA"):
            prior = previous[source]
            curr = clean[source]
            for k, r in curr.items():
                before = prior.get(k)
                if before is None:
                    event(r, "FIRST_OBSERVED", "", r["STATUS"], r["OBSERVED_AT_UTC"], rid,
                          "First observation in archive or game scope; not injury onset")
                elif before["STATUS"] == "NO_LONGER_LISTED":
                    event(r, "LISTED_AGAIN", before["STATUS"], r["STATUS"], r["OBSERVED_AT_UTC"], rid,
                          "Player appears again in this source scope")
                elif before["STATUS"] != r["STATUS"]:
                    event(r, "STATUS_CHANGED", before["STATUS"], r["STATUS"], r["OBSERVED_AT_UTC"], rid,
                          "Source-reported status change, not clinical recovery")
                elif before["TEAM_NAME"] != r["TEAM_NAME"]:
                    event(r, "REPORTED_TEAM_CHANGED", before["STATUS"], r["STATUS"], r["OBSERVED_AT_UTC"], rid,
                          "Source-reported team changed")
                prior[k] = r
            team_scopes = {(r["GAME_DATE"], r["MATCHUP"], key(r["TEAM_NAME"])): r
                           for r in team_by_run[rid] if r["REPORT_STATUS"] in
                           {"PLAYER_ROWS_REPORTED", "NO_LISTED_INJURIES"}}
            # A successful nonempty ESPN feed is required before disappearance events.
            # An NBA report for a different game, or not yet submitted, proves nothing.
            espn_time = max((r["OBSERVED_AT_UTC"] for r in curr.values()), default="")
            for k, before in list(prior.items()):
                if k in curr or before["STATUS"] == "NO_LONGER_LISTED":
                    continue
                if source == "ESPN":
                    observed = espn_time
                else:
                    scope = (before["GAME_DATE"], before["MATCHUP"], key(before["TEAM_NAME"]))
                    observed = team_scopes.get(scope, {}).get("OBSERVED_AT_UTC", "")
                if observed:
                    event(before, "NO_LONGER_LISTED", before["STATUS"], "NO_LONGER_LISTED",
                          observed, rid, "Absent from a later successful comparable report; availability unknown")
                    prior[k] = dict(before, STATUS="NO_LONGER_LISTED")
    return events


def run(root, season):
    catalog, usable, issues = scan(root, season)
    observations, team_history, ordered = [], [], []
    raw = sorted(usable["RAW_INJURY"].items(), key=lambda x: (x[1][2]["TIMESTAMP_UTC"], x[0]))
    for rid, (m, p, row) in raw:
        try:
            o, t = raw_observations(m, p, season)
            observations.extend(o)
            team_history.extend(t)
            ordered.append((rid, row["TIMESTAMP_UTC"]))
        except Exception as exc:
            row["VALIDATION_STATUS"] = "INVALID"
            issues.append({"STAGE": "RAW_INJURY", "RUN_ID": rid, "DETAIL": str(exc)})
    events = events_from_snapshots(observations, team_history, ordered)
    identities = []
    for rid, (m, p, row) in sorted(usable["RECONCILIATION"].items()):
        try:
            records = read_csv(p / f"reconciled_injuries_{season}.csv",
                               ["NBA_PLAYER_ID", "MAPPING_STATUS", "IDENTITY_AVAILABLE_AT_UTC"])
            if len(records) != m["total_injury_rows"]:
                raise ValueError("Reconciliation row count mismatch")
            for r in records:
                if r["MAPPING_STATUS"] == "MAPPED":
                    utc(r["IDENTITY_AVAILABLE_AT_UTC"])
                identities.append({**r, "RECONCILIATION_RUN_ID": rid,
                                   "SOURCE_SNAPSHOT_ID": m["source_snapshot_id"]})
        except Exception as exc:
            row["VALIDATION_STATUS"] = "INVALID"
            issues.append({"STAGE": "RECONCILIATION", "RUN_ID": rid, "DETAIL": str(exc)})
    at = datetime.now(timezone.utc)
    impacts = []
    for rid, (m, p, row) in sorted(usable["IMPACT"].items()):
        impacts.append({
            "IMPACT_RUN_ID": rid, "ANALYSIS_CUTOFF_UTC": m["analysis_cutoff_utc"],
            "RECONCILIATION_RUN_ID": m["reconciliation_run_id"], "ROSTER_RUN_ID": m["roster_run_id"],
            "STATUS": m["status"], "PLAYER_ROWS": m["player_rows"], "ELIGIBLE_ROWS": m["eligible_rows"],
            "TEAM_ROWS": m["team_rows"], "UPCOMING_GAME_ROWS": m["upcoming_game_rows"],
            "RELATIVE_PATH": str(p.relative_to(root)), "INDEXED_AT_UTC": at.isoformat(),
        })
    run_id = at.strftime("%Y%m%dT%H%M%S_%fZ")
    output = root / "data/processed/injuries" / season / "history"
    snap = output / "snapshots" / run_id
    snap.mkdir(parents=True, exist_ok=False)
    files = [
        ("snapshot_catalog.csv", CAT_FIELDS, catalog),
        ("player_injury_history.csv", OBS_FIELDS, observations),
        ("team_report_history.csv", TEAM_FIELDS, team_history),
        ("injury_status_events.csv", EVENT_FIELDS, events),
        ("identity_mapping_history.csv", IDENTITY_FIELDS, identities),
        ("point_in_time_impact_index.csv", IMPACT_FIELDS, impacts),
        ("validation_issues.csv", ISSUE_FIELDS, issues),
    ]
    for name, fields, rows in files:
        write_csv(snap / name, fields, rows)
    summary = {
        "run_id": run_id, "season": season, "indexed_at_utc": at.isoformat(),
        "status": "SUCCESS" if ordered and not issues else "REVIEW_REQUIRED",
        "snapshot_catalog_rows": len(catalog), "valid_raw_snapshots": len(ordered),
        "player_observations": len(observations), "team_report_observations": len(team_history),
        "identity_mapping_observations": len(identities), "impact_snapshots": len(impacts),
        "status_events": len(events), "event_distribution": dict(Counter(r["EVENT"] for r in events)),
        "stages": dict(Counter(r["STAGE"] for r in catalog)), "validation_issues": len(issues),
        "first_collection_utc": ordered[0][1] if ordered else None,
        "last_collection_utc": ordered[-1][1] if ordered else None,
        "snapshot": str(snap.relative_to(output)),
        "sha256": {name: sha(snap / name) for name, _, _ in files},
        "note": "Observations only; no inferred recovery, no retrospective injury reconstruction",
    }
    write_json(snap / "history_metadata.json", summary)
    if summary["status"] == "SUCCESS":
        temp = output / f".latest_{run_id}.tmp"
        write_json(temp, summary)
        temp.replace(output / "latest_history.json")
    LOG.info("=" * 65)
    LOG.info("INJURY HISTORY MANAGEMENT SUMMARY")
    for k, v in summary.items():
        if k != "sha256":
            LOG.info("%s: %s", k.upper(), v)
    for issue in issues[:10]:
        LOG.warning("%s | %s | %s", issue["STAGE"], issue["RUN_ID"], issue["DETAIL"])
    LOG.info("Output: %s", snap)
    LOG.info("INJURY HISTORY MANAGEMENT %s", "COMPLETED" if summary["status"] == "SUCCESS" else "REVIEW REQUIRED")
    return int(summary["status"] != "SUCCESS")


def self_test():
    def observation(run, pid, status, source="ESPN"):
        return {"SEASON": "2026-27", "SOURCE": source, "RAW_SNAPSHOT_ID": run,
                "OBSERVED_AT_UTC": run, "OBSERVATION_KEY": source + "|" + pid,
                "ESPN_PLAYER_ID": pid, "PLAYER_NAME_RAW": pid, "TEAM_NAME": "Test",
                "GAME_DATE": "2026-12-25", "MATCHUP": "A@B", "STATUS": status}
    observations = [observation("1", "1", "OUT"), observation("1", "2", "OUT"),
                    observation("2", "1", "OUT"), observation("2", "2", "QUESTIONABLE"),
                    observation("3", "2", "QUESTIONABLE"), observation("4", "1", "AVAILABLE"),
                    observation("1", "3", "OUT", "OFFICIAL_NBA")]
    events = events_from_snapshots(observations, [], [(str(i), str(i)) for i in range(1, 5)])
    assert sum(r["EVENT"] == "STATUS_CHANGED" for r in events) == 1
    assert any(r["EVENT"] == "NO_LONGER_LISTED" and r["ESPN_PLAYER_ID"] == "1" for r in events)
    assert any(r["EVENT"] == "LISTED_AGAIN" and r["ESPN_PLAYER_ID"] == "1" for r in events)
    assert not any(r["EVENT"] == "NO_LONGER_LISTED" and r["SOURCE"] == "OFFICIAL_NBA" for r in events)
    print("SELF-TEST PASSED (synthetic status changes, repeat observations, disappearance and game scope)")


def main():
    dt = datetime.now(ET)
    year = dt.year if dt.month >= 7 else dt.year - 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=f"{year}-{(year + 1) % 100:02d}")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not re.fullmatch(r"\d{4}-\d{2}", args.season):
        parser.error("Season must be YYYY-YY")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(
            ROOT / "logs/injury_history.log", encoding="utf-8")])
    try:
        return run(ROOT, args.season)
    except Exception:
        LOG.exception("HISTORY MANAGEMENT FAILED; previous successful history pointer preserved")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

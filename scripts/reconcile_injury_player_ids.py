"""CourtVisionAI 03.10.4.2 - reconcile unresolved identities using current rosters.

No source data or previous mappings are overwritten. The observation time of
a roster match is retained; it is NOT evidence of roster membership at an
earlier injury timestamp. Historical feature builders must enforce cutoffs.
"""
import argparse
import csv
import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("injury_reconciliation")
ET = ZoneInfo("America/New_York")
RUN_RE = re.compile(r"\d{8}T\d{6}_\d{6}Z")
EXTRA = [
    "RECONCILIATION_STATUS", "RECONCILIATION_METHOD",
    "IDENTITY_EVIDENCE_AT_UTC", "IDENTITY_AVAILABLE_AT_UTC",
    "ROSTER_OBSERVED_AT_UTC", "ROSTER_SNAPSHOT_ID",
    "ROSTER_EVIDENCE_AFTER_INJURY", "RECONCILIATION_NOTE",
]
CROSSWALK = [
    "ESPN_PLAYER_ID", "NBA_PLAYER_ID", "NBA_PLAYER_NAME", "MAPPING_METHOD",
    "IDENTITY_EVIDENCE_AT_UTC", "IDENTITY_AVAILABLE_AT_UTC",
    "ROSTER_OBSERVED_AT_UTC", "SOURCE_SNAPSHOT_ID",
]


def key(value):
    return "".join(c for c in unicodedata.normalize(
        "NFKD", str(value or "")).casefold() if c.isalnum())


def team_key(value):
    k = key(value)
    return "laclippers" if k == "losangelesclippers" else k


def valid_id(value):
    s = str(value or "").strip()
    return s if s.isdigit() and int(s) > 0 else ""


def parse_time(value):
    t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Timestamp does not include a timezone")
    return t.astimezone(timezone.utc)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_csv(path, required=()):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return fields, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_snapshot(base, pointer, metadata, season, statuses):
    meta = read_json(base / pointer)
    rid = meta["run_id"]
    if not RUN_RE.fullmatch(rid) or meta.get("season") != season or meta.get("status") not in statuses:
        raise ValueError(f"Invalid snapshot: {pointer}")
    snap = base / "snapshots" / rid
    if read_json(snap / metadata) != meta:
        raise ValueError(f"Snapshot metadata differs from {pointer}")
    return meta, snap


def reconcile(rows, rosters, mapping_meta, roster_meta, reconciled_at):
    roster_index = defaultdict(list)
    roster_ids = set()
    roster_teams = set()
    for r in rosters:
        pid, tid = valid_id(r["NBA_PLAYER_ID"]), valid_id(r["NBA_TEAM_ID"])
        if not pid or not tid or not key(r["PLAYER_NAME"]):
            raise ValueError("Invalid roster identity")
        if pid in roster_ids:
            raise ValueError(f"Duplicate roster player: {pid}")
        roster_ids.add(pid)
        roster_teams.add(tid)
        parse_time(r["COLLECTED_AT_UTC"])
        roster_index[(key(r["PLAYER_NAME"]), team_key(r["TEAM_NAME"]))].append(r)
    if len(roster_teams) != roster_meta["successful_teams"]:
        raise ValueError("Roster team coverage differs from metadata")

    # Preserve original mappings. Check their one-to-one ESPN ID relationships
    # before accepting any new proposals.
    e_to_n, n_to_e = {}, {}
    originals = 0
    for r in rows:
        if r["MAPPING_STATUS"] != "MAPPED":
            if r.get("NBA_PLAYER_ID"):
                raise ValueError("Unresolved record already contains a player ID")
            continue
        originals += 1
        n = valid_id(r["NBA_PLAYER_ID"])
        if not n:
            raise ValueError("Mapped record has invalid NBA ID")
        if r["SOURCE"] == "ESPN":
            e = valid_id(r["ESPN_PLAYER_ID"])
            if not e or (e in e_to_n and e_to_n[e] != n) or (n in n_to_e and n_to_e[n] != e):
                raise ValueError("Existing ESPN crosswalk is inconsistent")
            e_to_n[e], n_to_e[n] = n, e
    if originals != mapping_meta["mapped_rows"]:
        raise ValueError("Existing mapped count differs from metadata")

    results, proposals = [], {}
    for i, source in enumerate(rows):
        r = {**source, **dict.fromkeys(EXTRA, "")}
        results.append(r)
        injury_time = parse_time(r["COLLECTED_AT_UTC"])
        if r["MAPPING_STATUS"] == "MAPPED":
            r.update({
                "RECONCILIATION_STATUS": "PRESERVED",
                "RECONCILIATION_METHOD": "EXISTING_MAPPING",
                "IDENTITY_AVAILABLE_AT_UTC": parse_time(mapping_meta["mapped_at_utc"]).isoformat(),
                "RECONCILIATION_NOTE": "Original mapping retained; historical team evidence not a roster guarantee",
            })
            # Exact time of original identity evidence was not separately recorded.
            continue
        r["RECONCILIATION_STATUS"] = "UNRESOLVED"
        k = (key(r["PLAYER_NAME"]), team_key(r["TEAM_NAME"]))
        candidates = roster_index.get(k, [])
        if len(candidates) != 1:
            r["RECONCILIATION_NOTE"] = "No unique exact name and reported-team roster match"
            continue
        p = candidates[0]
        pid = p["NBA_PLAYER_ID"]
        prior = set(filter(None, r.get("CANDIDATE_NBA_PLAYER_IDS", "").split("|")))
        if prior and pid not in prior:
            r["RECONCILIATION_NOTE"] = "Roster identity conflicts with earlier candidate list"
            continue
        if r.get("NBA_TEAM_ID") and p["NBA_TEAM_ID"] != r["NBA_TEAM_ID"]:
            r["RECONCILIATION_NOTE"] = "Roster team ID differs from mapped NBA team ID"
            continue
        if r["SOURCE"] not in {"ESPN", "OFFICIAL_NBA"}:
            r["RECONCILIATION_NOTE"] = "Unrecognized injury source"
            continue
        if r["SOURCE"] == "ESPN" and not valid_id(r["ESPN_PLAYER_ID"]):
            r["RECONCILIATION_NOTE"] = "Invalid ESPN player ID"
            continue
        observed = parse_time(p["COLLECTED_AT_UTC"])
        if observed > parse_time(reconciled_at):
            raise ValueError("Roster evidence is future-dated relative to reconciliation")
        proposals[i] = p

    # Validate new crosswalk proposals as a set, not greedily.
    e_proposals, n_proposals = defaultdict(set), defaultdict(set)
    for i, p in proposals.items():
        r = results[i]
        if r["SOURCE"] == "ESPN":
            e, n = r["ESPN_PLAYER_ID"], p["NBA_PLAYER_ID"]
            e_proposals[e].add(n)
            n_proposals[n].add(e)
    for i, p in proposals.items():
        r = results[i]
        pid = p["NBA_PLAYER_ID"]
        if r["SOURCE"] == "ESPN":
            e = r["ESPN_PLAYER_ID"]
            if ((e in e_to_n and e_to_n[e] != pid) or (pid in n_to_e and n_to_e[pid] != e)
                    or len(e_proposals[e]) != 1 or len(n_proposals[pid]) != 1):
                r["RECONCILIATION_NOTE"] = "ESPN-to-NBA identity conflict; original mappings preserved"
                continue
        observed = parse_time(p["COLLECTED_AT_UTC"])
        injury_time = parse_time(r["COLLECTED_AT_UTC"])
        r.update({
            "NBA_PLAYER_ID": pid, "NBA_PLAYER_NAME": p["PLAYER_NAME"],
            "NBA_TEAM_ID": p["NBA_TEAM_ID"], "MAPPING_STATUS": "MAPPED",
            "MAPPING_METHOD": "EXACT_NAME_AND_OBSERVED_ROSTER",
            "TEAM_MATCH_STATUS": "ROSTER_MATCH_AT_OBSERVATION",
            "RECONCILIATION_STATUS": "RECONCILED",
            "RECONCILIATION_METHOD": "UNIQUE_EXACT_NAME_AND_TEAM",
            "IDENTITY_EVIDENCE_AT_UTC": observed.isoformat(),
            "IDENTITY_AVAILABLE_AT_UTC": reconciled_at,
            "ROSTER_OBSERVED_AT_UTC": observed.isoformat(),
            "ROSTER_SNAPSHOT_ID": roster_meta["run_id"],
            "ROSTER_EVIDENCE_AFTER_INJURY": str(observed > injury_time).upper(),
            "RECONCILIATION_NOTE": "Exact identity candidate corroborated by roster; observation is not retroactive",
            "MAPPING_NOTE": "Roster identity matched at observation time",
        })
    return results


def run(root, season):
    base = root / "data/processed/injuries" / season
    m, msnap = validate_snapshot(base / "mapping", "latest_mapping.json",
        "mapping_metadata.json", season, {"SUCCESS", "SUCCESS_WITH_REVIEW"})
    roster_base = root / "data/raw/current_season/rosters" / season
    rm, rsnap = validate_snapshot(roster_base, "latest_rosters.json",
        "roster_metadata.json", season, {"SUCCESS"})
    if rm.get("successful_teams") != 30 or rm.get("failed_teams") != 0 or rm.get("multi_team_player_conflicts") != 0:
        raise ValueError("Roster snapshot is incomplete or contains team conflicts")
    if rm.get("mapping_run_id") != m["run_id"]:
        raise ValueError("Roster snapshot does not reference latest mapping; rerun roster collection")
    mp = msnap / f"mapped_injuries_{season}.csv"
    tp = msnap / f"mapped_team_reports_{season}.csv"
    rp = rsnap / f"current_rosters_{season}.csv"
    fields, rows = read_csv(mp, [
        "SOURCE", "SOURCE_SNAPSHOT_ID", "ESPN_PLAYER_ID", "NBA_PLAYER_ID",
        "NBA_PLAYER_NAME", "NBA_TEAM_ID", "PLAYER_NAME", "TEAM_NAME", "MAPPING_STATUS",
        "MAPPING_METHOD", "COLLECTED_AT_UTC", "CANDIDATE_NBA_PLAYER_IDS", "TEAM_MATCH_STATUS",
    ])
    team_fields, team_rows = read_csv(tp, ["NBA_TEAM_ID", "REPORT_STATUS"])
    _, rosters = read_csv(rp, [
        "NBA_PLAYER_ID", "NBA_TEAM_ID", "PLAYER_NAME", "TEAM_NAME", "COLLECTED_AT_UTC"])
    if len(rows) != m["total_injury_rows"] or len(team_rows) != m["mapped_team_reports"]:
        raise ValueError("Mapping row counts differ from metadata")
    if any(r["SOURCE_SNAPSHOT_ID"] != m["source_snapshot_id"] for r in rows):
        raise ValueError("Mixed source snapshots")
    if len(rosters) != rm["roster_records"] or len(rosters) != rm["unique_players"]:
        raise ValueError("Roster row count differs from metadata")
    reconciled_at = now()
    result = reconcile(rows, rosters, m, rm, reconciled_at)
    preserved = sum(r["RECONCILIATION_STATUS"] == "PRESERVED" for r in result)
    new = sum(r["RECONCILIATION_STATUS"] == "RECONCILED" for r in result)
    unresolved = [r for r in result if r["MAPPING_STATUS"] != "MAPPED"]
    if preserved != m["mapped_rows"] or preserved + new + len(unresolved) != len(rows):
        raise ValueError("Reconciliation row count invariant failed")
    crosswalk = {}
    reverse = {}
    for r in result:
        if r["MAPPING_STATUS"] != "MAPPED" or r["SOURCE"] != "ESPN":
            continue
        e, n = r["ESPN_PLAYER_ID"], r["NBA_PLAYER_ID"]
        if (e in crosswalk and crosswalk[e]["NBA_PLAYER_ID"] != n) or (n in reverse and reverse[n] != e):
            raise ValueError("Final ESPN crosswalk conflict")
        crosswalk[e] = r
        reverse[n] = e
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = base / "reconciliation"
    snap = out / "snapshots" / run_id
    snap.mkdir(parents=True, exist_ok=False)
    final_fields = fields + [f for f in EXTRA if f not in fields]
    files = [
        (f"reconciled_injuries_{season}.csv", final_fields, result),
        (f"reconciled_team_reports_{season}.csv", team_fields, team_rows),
        ("unresolved_players.csv", final_fields, unresolved),
        ("espn_nba_player_crosswalk.csv", CROSSWALK, crosswalk.values()),
    ]
    for name, cols, data in files:
        write_csv(snap / name, cols, data)
    summary = {
        "run_id": run_id, "season": season, "status": "SUCCESS_WITH_REVIEW" if unresolved else "SUCCESS",
        "reconciled_at_utc": reconciled_at, "mapping_run_id": m["run_id"],
        "roster_run_id": rm["run_id"], "source_snapshot_id": m["source_snapshot_id"],
        "total_injury_rows": len(rows), "preserved_mappings": preserved,
        "new_roster_mappings": new, "mapped_rows": preserved + new,
        "unresolved_rows": len(unresolved),
        "mapping_coverage_pct": round(100 * (preserved + new) / len(rows), 2) if rows else None,
        "roster_evidence_after_injury_rows": sum(r["ROSTER_EVIDENCE_AFTER_INJURY"] == "TRUE" for r in result),
        "crosswalk_pairs": len(crosswalk), "team_report_rows": len(team_rows),
        "mapping_methods": dict(Counter(r["MAPPING_METHOD"] for r in result if r["MAPPING_STATUS"] == "MAPPED")),
        "snapshot": str(snap.relative_to(out)),
        "input_sha256": {str(p.relative_to(root)): digest(p) for p in [mp, tp, rp]},
        "output_sha256": {name: digest(snap / name) for name, _, _ in files},
    }
    write_json(snap / "reconciliation_metadata.json", summary)
    temp = out / f".latest_{run_id}.tmp"
    write_json(temp, summary)
    temp.replace(out / "latest_reconciled.json")
    LOG.info("=" * 65)
    LOG.info("FINAL INJURY PLAYER ID RECONCILIATION SUMMARY")
    for k, v in summary.items():
        if k not in {"input_sha256", "output_sha256"}:
            LOG.info("%s: %s", k.upper(), v)
    LOG.info("Output: %s", snap)
    LOG.info("RECONCILIATION COMPLETED")
    return 0


def self_test():
    old = "2026-12-24T09:27:35+00:00"
    observed = "2026-12-25T03:31:00+00:00"
    run_time = "2026-12-25T04:00:00+00:00"
    template = {"SOURCE": "ESPN", "PLAYER_NAME": "Test Player", "TEAM_NAME": "Miami Heat",
                "NBA_TEAM_ID": "10", "NBA_PLAYER_ID": "", "NBA_PLAYER_NAME": "",
                "MAPPING_STATUS": "REVIEW_REQUIRED", "MAPPING_METHOD": "",
                "TEAM_MATCH_STATUS": "UNVERIFIED", "CANDIDATE_NBA_PLAYER_IDS": "123",
                "COLLECTED_AT_UTC": old, "ESPN_PLAYER_ID": "999"}
    roster = [{"NBA_PLAYER_ID": "123", "NBA_TEAM_ID": "10",
               "PLAYER_NAME": "Test Player", "TEAM_NAME": "Miami Heat", "COLLECTED_AT_UTC": observed}]
    mm = {"mapped_rows": 0, "mapped_at_utc": observed}
    rm = {"successful_teams": 1, "run_id": "test"}
    r = reconcile([template], roster, mm, rm, run_time)[0]
    assert r["NBA_PLAYER_ID"] == "123"
    assert r["ROSTER_EVIDENCE_AFTER_INJURY"] == "TRUE" and r["IDENTITY_AVAILABLE_AT_UTC"] == run_time
    conflicting = dict(template, CANDIDATE_NBA_PLAYER_IDS="456")
    assert not reconcile([conflicting], roster, mm, rm, run_time)[0]["NBA_PLAYER_ID"]
    collision = dict(template, ESPN_PLAYER_ID="888")
    assert all(not row["NBA_PLAYER_ID"] for row in reconcile([template, collision], roster, mm, rm, run_time))
    existing = dict(template, NBA_PLAYER_ID="123", MAPPING_STATUS="MAPPED", MAPPING_METHOD="EXISTING")
    mm["mapped_rows"] = 1
    result = reconcile([existing, collision], roster, mm, rm, run_time)
    assert result[0]["NBA_PLAYER_ID"] == "123" and result[0]["MAPPING_METHOD"] == "EXISTING"
    assert not result[1]["NBA_PLAYER_ID"]
    print("SELF-TEST PASSED (synthetic reconciliation and timestamp checks)")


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
        parser.error("Expected season YYYY-YY")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            ROOT / "logs/injury_reconciliation.log", encoding="utf-8")])
    try:
        return run(ROOT, args.season)
    except Exception:
        LOG.exception("RECONCILIATION FAILED; previous successful snapshot retained")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

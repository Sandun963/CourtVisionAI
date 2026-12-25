"""CourtVisionAI 03.10.4: map injury records to NBA player identities.

Exact name + latest prior-season game-log team evidence is required for
automatic mapping. Fuzzy matches and stale/conflicting team evidence are
review suggestions, not assigned IDs. Optional manually verified ESPN IDs
can be supplied in config/injury_player_id_overrides.csv.
"""
import argparse
import csv
import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("injury_mapping")
ET = ZoneInfo("America/New_York")
RUN_RE = re.compile(r"\d{8}T\d{6}_\d{6}Z")
EXTRA = [
    "MAPPING_STATUS", "MAPPING_METHOD", "NBA_PLAYER_NAME",
    "TEAM_MATCH_STATUS", "LAST_PRIOR_GAME_DATE", "LAST_PRIOR_TEAM_ID",
    "CANDIDATE_NBA_PLAYER_IDS", "MAPPING_NOTE",
]
REVIEW_FIELDS = [
    "SOURCE", "ESPN_PLAYER_ID", "PLAYER_NAME", "TEAM_NAME", "STATUS",
    "COLLECTED_AT_UTC", "MAPPING_STATUS", "CANDIDATE_NBA_PLAYER_IDS", "MAPPING_NOTE",
]
CROSSWALK_FIELDS = [
    "ESPN_PLAYER_ID", "NBA_PLAYER_ID", "PLAYER_NAME",
    "MAPPING_METHOD", "TEAM_MATCH_STATUS", "SOURCE_SNAPSHOT_ID",
]
OVERRIDE_FIELDS = ["ESPN_PLAYER_ID", "NBA_PLAYER_ID", "NOTE"]


def key(s):
    s = unicodedata.normalize("NFKD", str(s or "")).casefold()
    return "".join(c for c in s if c.isalnum())


def team_key(s):
    k = key(s)
    return "laclippers" if k == "losangelesclippers" else k


def valid_id(value):
    s = str(value or "").strip()
    return s if s.isdigit() and int(s) > 0 else ""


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


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def hash_file(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def load_normalized(base, season):
    meta = read_json(base / "latest_normalized.json")
    run_id = meta["run_id"]
    if (meta.get("status") != "SUCCESS" or meta.get("season") != season
            or not RUN_RE.fullmatch(run_id)):
        raise ValueError("No valid successful normalization snapshot")
    snapshot = base / "snapshots" / run_id
    if read_json(snapshot / "normalization_metadata.json") != meta:
        raise ValueError("Normalization snapshot metadata mismatch")
    player_path = snapshot / f"normalized_injuries_{season}.csv"
    team_path = snapshot / f"normalized_team_report_status_{season}.csv"
    fields, rows = read_csv(player_path, [
        "SOURCE", "SOURCE_SNAPSHOT_ID", "PLAYER_NAME", "PLAYER_NAME_KEY",
        "TEAM_NAME", "NBA_PLAYER_ID", "NBA_TEAM_ID", "ESPN_PLAYER_ID",
        "COLLECTED_AT_UTC", "STATUS", "GAME_DATE",
    ])
    team_fields, team_rows = read_csv(team_path, ["TEAM_NAME", "REPORT_STATUS"])
    if len(rows) != meta["normalized_player_rows"] or len(team_rows) != meta["team_report_rows"]:
        raise ValueError("Normalization row counts do not match metadata")
    if any(r["SOURCE_SNAPSHOT_ID"] != meta["source_snapshot_id"] for r in rows):
        raise ValueError("Mixed source snapshots in player records")
    return meta, fields, rows, team_fields, team_rows, [player_path, team_path]


def build_index(profile_rows, detailed_rows, game_rows, team_rows):
    players = {}
    name_index = defaultdict(set)
    games = defaultdict(set)
    teams = {}

    def add_player(pid, name):
        pid = valid_id(pid)
        name = str(name or "").strip()
        if not pid or not key(name):
            return
        players.setdefault(pid, name)
        name_index[key(name)].add(pid)

    for r in profile_rows:
        add_player(r["PLAYER_ID"], r["PLAYER_NAME"])
        add_player(r["PLAYER_ID"], r.get("HISTORICAL_PLAYER_NAME"))
    for r in detailed_rows:
        add_player(r["PLAYER_ID"], r["DISPLAY_FIRST_LAST"])
    for r in team_rows:
        tid = valid_id(r["TEAM_ID"])
        k = team_key(r["TEAM_NAME"])
        if not tid or not k:
            raise ValueError("Invalid NBA team profile")
        if k in teams and teams[k] != tid:
            raise ValueError(f"Conflicting NBA team IDs for {k}")
        teams[k] = tid
    if len(set(teams.values())) != 30:
        raise ValueError("Expected 30 distinct NBA team IDs")
    for r in game_rows:
        pid, tid = valid_id(r["PLAYER_ID"]), valid_id(r["TEAM_ID"])
        if not pid or tid not in set(teams.values()):
            raise ValueError("Invalid player/team ID in current game logs")
        day = date.fromisoformat(r["GAME_DATE"][:10])
        add_player(pid, r["PLAYER_NAME"])
        games[pid].add((day, tid))
    return players, name_index, games, teams


def prior_team(games, pid, cutoff):
    # Date-only game logs cannot establish same-day order relative to a report.
    history = [(d, t) for d, t in games.get(pid, ()) if d < cutoff]
    if not history:
        return None, ""
    latest = max(d for d, _ in history)
    ids = {t for d, t in history if d == latest}
    return latest, next(iter(ids)) if len(ids) == 1 else ""


def read_overrides(path, players):
    if not path.exists():
        return {}
    _, rows = read_csv(path, OVERRIDE_FIELDS)
    result = {}
    reverse = {}
    for r in rows:
        e, n = valid_id(r["ESPN_PLAYER_ID"]), valid_id(r["NBA_PLAYER_ID"])
        if not e or n not in players or not r["NOTE"].strip():
            raise ValueError("Invalid verified override: require a valid ID pair and evidence in NOTE")
        if (e in result and result[e] != n) or (n in reverse and reverse[n] != e):
            raise ValueError("Conflicting manually verified IDs")
        result[e], reverse[n] = n, e
    return result


def map_players(rows, players, names, games, teams, overrides):
    results = []
    for row in rows:
        r = {**row, **dict.fromkeys(EXTRA, "")}
        r["NBA_PLAYER_ID"] = ""
        r["NBA_TEAM_ID"] = teams.get(team_key(r["TEAM_NAME"]), "")
        r["MAPPING_STATUS"] = "REVIEW_REQUIRED"
        espn = valid_id(r.get("ESPN_PLAYER_ID"))
        cut = datetime.fromisoformat(r["COLLECTED_AT_UTC"].replace("Z", "+00:00"))
        if cut.tzinfo is None:
            raise ValueError("Collection timestamp is missing timezone")
        cutoff = cut.astimezone(ET).date()
        candidates = names.get(r["PLAYER_NAME_KEY"] or key(r["PLAYER_NAME"]), set())
        r["CANDIDATE_NBA_PLAYER_IDS"] = "|".join(sorted(candidates))
        target = ""
        if r["SOURCE"] == "ESPN" and espn in overrides:
            target = overrides[espn]
            r["MAPPING_METHOD"] = "VERIFIED_MANUAL_OVERRIDE"
        elif not r["NBA_TEAM_ID"]:
            r["MAPPING_NOTE"] = "Reported team has no NBA team ID"
        elif len(candidates) == 1:
            candidate = next(iter(candidates))
            day, tid = prior_team(games, candidate, cutoff)
            if tid == r["NBA_TEAM_ID"]:
                target = candidate
                r["MAPPING_METHOD"] = "EXACT_NAME_AND_LAST_PRIOR_TEAM"
            else:
                r["MAPPING_NOTE"] = ("Exact name; no prior current-season game" if not day
                                     else "Exact name; last prior team differs or is ambiguous")
                r["LAST_PRIOR_GAME_DATE"] = day.isoformat() if day else ""
                r["LAST_PRIOR_TEAM_ID"] = tid
        elif len(candidates) > 1:
            r["MAPPING_NOTE"] = "Multiple exact-name candidates; manual review required"
        else:
            # Fuzzy suggestions are intentionally never accepted automatically.
            needle = key(r["PLAYER_NAME"])
            suggested = {}
            if needle:
                for n, ids in names.items():
                    score = SequenceMatcher(None, needle, n, autojunk=False).ratio()
                    if score >= 0.78:
                        for pid in ids:
                            suggested[pid] = max(score, suggested.get(pid, 0))
            best = sorted(suggested, key=lambda p: (-suggested[p], p))[:5]
            r["CANDIDATE_NBA_PLAYER_IDS"] = "|".join(best)
            r["MAPPING_NOTE"] = ("Fuzzy suggestions only; verify identity manually" if best
                                 else "No plausible name candidate")
            if not best:
                r["MAPPING_STATUS"] = "UNMATCHED"
        if target:
            day, tid = prior_team(games, target, cutoff)
            r.update({
                "NBA_PLAYER_ID": target, "NBA_PLAYER_NAME": players[target],
                "MAPPING_STATUS": "MAPPED",
                "LAST_PRIOR_GAME_DATE": day.isoformat() if day else "",
                "LAST_PRIOR_TEAM_ID": tid,
                "TEAM_MATCH_STATUS": ("LAST_PRIOR_GAME_MATCH" if tid and tid == r["NBA_TEAM_ID"]
                    else "LAST_PRIOR_GAME_MISMATCH" if tid else "NO_PRIOR_TEAM_EVIDENCE"),
                "MAPPING_NOTE": "Identity mapped; last played team is not a roster confirmation",
            })
        else:
            r["TEAM_MATCH_STATUS"] = "UNVERIFIED"
        results.append(r)

    # A provider ID must identify at most one NBA player, and vice versa.
    espn_to_nba, nba_to_espn = defaultdict(set), defaultdict(set)
    for r in results:
        if r["SOURCE"] == "ESPN" and r["NBA_PLAYER_ID"] and valid_id(r["ESPN_PLAYER_ID"]):
            e, n = r["ESPN_PLAYER_ID"], r["NBA_PLAYER_ID"]
            espn_to_nba[e].add(n)
            nba_to_espn[n].add(e)
    for r in results:
        if r["SOURCE"] != "ESPN" or not r["NBA_PLAYER_ID"]:
            continue
        e, n = r["ESPN_PLAYER_ID"], r["NBA_PLAYER_ID"]
        if len(espn_to_nba[e]) > 1 or len(nba_to_espn[n]) > 1:
            r.update({"MAPPING_STATUS": "REVIEW_REQUIRED", "NBA_PLAYER_ID": "",
                      "NBA_PLAYER_NAME": "", "MAPPING_METHOD": "",
                      "TEAM_MATCH_STATUS": "UNVERIFIED",
                      "MAPPING_NOTE": "Conflicting ESPN-to-NBA identity mapping"})
    return results


def run(root, season):
    base = root / "data/processed/injuries" / season
    meta, fields, rows, team_fields, team_rows, inputs = load_normalized(base, season)
    raw = root / "data/raw"
    profile_path = raw / "profiles/all_player_profiles.csv"
    detailed_path = raw / "profiles/detailed_players/all_detailed_player_profiles.csv"
    games_path = raw / "current_season/players" / f"current_players_{season}.csv"
    teams_path = raw / "profiles/team_profiles.csv"
    _, profiles = read_csv(profile_path, ["PLAYER_ID", "PLAYER_NAME"])
    _, game_rows = read_csv(games_path, ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_DATE"])
    _, nba_teams = read_csv(teams_path, ["TEAM_ID", "TEAM_NAME"])
    detailed = []
    inputs.extend([profile_path, games_path, teams_path])
    if detailed_path.exists():
        _, detailed = read_csv(detailed_path, ["PLAYER_ID", "DISPLAY_FIRST_LAST"])
        inputs.append(detailed_path)
    else:
        LOG.warning("Detailed player profiles absent; using basic profiles and game logs")
    if not game_rows or not profiles:
        raise ValueError("Current game logs or player profiles are empty")
    players, names, games, teams = build_index(profiles, detailed, game_rows, nba_teams)
    override_path = root / "config/injury_player_id_overrides.csv"
    overrides = read_overrides(override_path, players)
    if override_path.exists():
        inputs.append(override_path)
    result = map_players(rows, players, names, games, teams, overrides)
    out_fields = fields + [f for f in EXTRA if f not in fields]
    pending = [r for r in result if r["MAPPING_STATUS"] != "MAPPED"]
    questionable_team = [r for r in result if r["MAPPING_STATUS"] == "MAPPED"
                         and r["TEAM_MATCH_STATUS"] != "LAST_PRIOR_GAME_MATCH"]
    mapped = [r for r in result if r["MAPPING_STATUS"] == "MAPPED"]
    crosswalk = {}
    for r in mapped:
        e = r["ESPN_PLAYER_ID"]
        if r["SOURCE"] == "ESPN" and e:
            crosswalk[e] = {f: r.get(f, "") for f in CROSSWALK_FIELDS}
    for r in team_rows:
        r["NBA_TEAM_ID"] = teams.get(team_key(r["TEAM_NAME"]), "")
    if any(not r["NBA_TEAM_ID"] for r in team_rows):
        raise ValueError("Unmapped official NBA team report")
    if len(result) != len(rows):
        raise ValueError("Unexpected record count change")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = base / "mapping"
    snap = output / "snapshots" / run_id
    snap.mkdir(parents=True, exist_ok=False)
    write_csv(snap / f"mapped_injuries_{season}.csv", out_fields, result)
    write_csv(snap / "mapping_review.csv", REVIEW_FIELDS, pending + questionable_team)
    write_csv(snap / "espn_nba_player_crosswalk.csv", CROSSWALK_FIELDS, crosswalk.values())
    write_csv(snap / f"mapped_team_reports_{season}.csv",
              team_fields + (["NBA_TEAM_ID"] if "NBA_TEAM_ID" not in team_fields else []), team_rows)
    write_csv(snap / "manual_overrides_template.csv", OVERRIDE_FIELDS, [])
    summary = {
        "run_id": run_id, "season": season, "normalization_run_id": meta["run_id"],
        "source_snapshot_id": meta["source_snapshot_id"],
        "mapped_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SUCCESS_WITH_REVIEW" if pending or questionable_team else "SUCCESS",
        "total_injury_rows": len(result), "nba_reference_players": len(players),
        "mapped_rows": len(mapped), "review_required_rows": sum(
            r["MAPPING_STATUS"] == "REVIEW_REQUIRED" for r in pending),
        "unmatched_rows": sum(r["MAPPING_STATUS"] == "UNMATCHED" for r in pending),
        "mapped_team_review_rows": len(questionable_team),
        "mapping_coverage_pct": round(100 * len(mapped) / len(result), 2) if result else None,
        "mapping_methods": dict(Counter(r["MAPPING_METHOD"] for r in mapped)),
        "mapped_team_reports": len(team_rows), "crosswalk_pairs": len(crosswalk),
        "snapshot": str(snap.relative_to(output)),
        "input_sha256": {str(p.relative_to(root)): hash_file(p) for p in inputs},
    }
    write_json(snap / "mapping_metadata.json", summary)
    temp = output / f".latest_{run_id}.tmp"
    write_json(temp, summary)
    temp.replace(output / "latest_mapping.json")
    LOG.info("=" * 65)
    LOG.info("INJURY PLAYER ID MAPPING SUMMARY")
    for k, v in summary.items():
        if k != "input_sha256":
            LOG.info("%s: %s", k.upper(), v)
    LOG.info("Output: %s", snap)
    LOG.info("INJURY PLAYER ID MAPPING COMPLETED")
    return 0


def self_test():
    players = {"1": "Nikola Jović", "2": "Test Player", "3": "Test Player", "4": "Rookie Player"}
    names = {key("Nikola Jović"): {"1"}, key("Test Player"): {"2", "3"},
             key("Rookie Player"): {"4"}}
    games = {"1": {(date(2026, 12, 22), "10"), (date(2026, 12, 24), "20")},
             "2": {(date(2026, 12, 22), "10")}, "3": {(date(2026, 12, 22), "20")}}
    teams = {"miamiheat": "10", "bostonceltics": "20"}
    template = {"SOURCE": "ESPN", "TEAM_NAME": "Miami Heat", "COLLECTED_AT_UTC":
                "2026-12-24T09:27:33+00:00", "NBA_PLAYER_ID": "", "NBA_TEAM_ID": ""}
    def row(name, eid, team="Miami Heat"):
        return {**template, "PLAYER_NAME": name, "PLAYER_NAME_KEY": key(name),
                "ESPN_PLAYER_ID": eid, "TEAM_NAME": team}
    data = [row("Nikola Jovic", "101"), row("Test Player", "102"),
            row("Rookie Player", "103"), row("Nikola Jovic", "104", "Boston Celtics"),
            row("Nikola Jovik", "105")]
    result = map_players(data, players, names, games, teams, {})
    assert result[0]["NBA_PLAYER_ID"] == "1"
    assert result[0]["LAST_PRIOR_GAME_DATE"] == "2026-12-22"
    assert all(not r["NBA_PLAYER_ID"] for r in result[1:])
    assert result[4]["CANDIDATE_NBA_PLAYER_IDS"]
    verified = map_players([data[2]], players, names, games, teams, {"103": "4"})
    assert verified[0]["NBA_PLAYER_ID"] == "4"
    assert verified[0]["TEAM_MATCH_STATUS"] == "NO_PRIOR_TEAM_EVIDENCE"
    collision = map_players([data[0], row("Nikola Jovic", "999")],
                            players, names, games, teams, {})
    assert all(not r["NBA_PLAYER_ID"] for r in collision)
    print("SELF-TEST PASSED (synthetic identities; local player datasets not tested)")


def main():
    now = datetime.now(ET)
    year = now.year if now.month >= 7 else now.year - 1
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
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(
            ROOT / "logs/injury_player_mapping.log", encoding="utf-8")])
    LOG.info("COURTVISION AI - INJURY PLAYER ID MAPPING | %s", args.season)
    try:
        return run(ROOT, args.season)
    except Exception:
        LOG.exception("INJURY PLAYER ID MAPPING FAILED; previous successful pointer preserved")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

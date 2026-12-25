"""CourtVisionAI 03.10.5 - observable player contribution under injury reports.

Current snapshot analysis, NOT a calibrated absence/score model. Team-level
ESPN records are provisional; NBA player status overrides ESPN only for the
same scheduled game. No information from after the analysis cutoff is used
as status or roster evidence. Date-only box scores strictly precede the
cutoff's Eastern calendar date. Historical backtesting needs archived inputs.
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
LOG = logging.getLogger("injury_impact")
RUN_RE = re.compile(r"\d{8}T\d{6}_\d{6}Z")
METRICS = ("MIN", "PTS", "REB", "AST", "STL", "BLK", "EFF", "GAME_SCORE", "PIE_EST")
UNCERTAIN = {"DOUBTFUL", "QUESTIONABLE", "PROBABLE", "DAY_TO_DAY"}
STATUSES = ["OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "DAY_TO_DAY", "AVAILABLE", "UNKNOWN"]


def time_value(x):
    t = datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Timestamp lacks timezone")
    return t.astimezone(timezone.utc)


def number(x):
    try:
        value = float(x)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(base, pointer, metadata, season, statuses):
    meta = read_json(base / pointer)
    rid = meta["run_id"]
    if not RUN_RE.fullmatch(rid) or meta["season"] != season or meta["status"] not in statuses:
        raise ValueError(f"Invalid snapshot: {pointer}")
    p = base / "snapshots" / rid
    if read_json(p / metadata) != meta:
        raise ValueError(f"Metadata mismatch: {pointer}")
    return meta, p


def stat_index(path, ids, cutoff_day, minimum_day=None):
    # Stream the large history file and keep only relevant player appearances.
    out = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        needed = {"PLAYER_ID", "GAME_ID", "GAME_DATE", "TEAM_ID", *METRICS}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing columns {needed - set(reader.fieldnames or [])}")
        for r in reader:
            pid = r["PLAYER_ID"]
            if pid not in ids:
                continue
            day = datetime.fromisoformat(r["GAME_DATE"]).date()
            if day >= cutoff_day or (minimum_day and day < minimum_day):
                continue
            minutes = number(r["MIN"])
            if minutes is None or minutes <= 0:
                continue
            k = (pid, r["GAME_ID"])
            if k in seen:
                raise ValueError(f"Duplicate player game: {k}")
            seen.add(k)
            rec = {m: number(r[m]) for m in METRICS}
            for m, cols in {"PTS_SHARE": ("PTS_SHARE", "TEAM_PTS_SHARE"),
                            "REB_SHARE": ("REB_SHARE", "TEAM_REB_SHARE"),
                            "AST_SHARE": ("AST_SHARE", "TEAM_AST_SHARE")}.items():
                rec[m] = next((number(r[c]) for c in cols if c in r and number(r[c]) is not None), None)
            rec.update({"DAY": day, "GAME_ID": r["GAME_ID"], "TEAM_ID": r["TEAM_ID"]})
            out[pid].append(rec)
    for p in out:
        out[p].sort(key=lambda r: (r["DAY"], r["GAME_ID"]), reverse=True)
    return out


def mean_of(rows, metric):
    vals = [r.get(metric) for r in rows if r.get(metric) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def baseline(pid, current, historical, cutoff_day):
    now_rows, old_rows = current.get(pid, []), historical.get(pid, [])
    selected = now_rows or old_rows[:20]
    source = "CURRENT_SEASON" if now_rows else "HISTORICAL_LAST20" if old_rows else "NO_HISTORY"
    ans = {"BASELINE_SOURCE": source, "BASELINE_GAMES": len(selected),
           "CURRENT_SEASON_GAMES": len(now_rows),
           "LAST_STAT_GAME_DATE": selected[0]["DAY"].isoformat() if selected else "",
           "BASELINE_AGE_DAYS": (cutoff_day - selected[0]["DAY"]).days if selected else None,
           "BASELINE_LAST_TEAM_ID": selected[0]["TEAM_ID"] if selected else "",
           "SMALL_SAMPLE": int(0 < len(selected) < 5)}
    for metric in (*METRICS, "PTS_SHARE", "REB_SHARE", "AST_SHARE"):
        ans[f"BASELINE_{metric}"] = mean_of(selected, metric)
        for window in (5, 10, 20):
            ans[f"LAST{window}_{metric}"] = mean_of(selected[:window], metric)
    return ans


def freshness(row, cutoff, max_age):
    try:
        collected = time_value(row["COLLECTED_AT_UTC"])
        available = time_value(row["IDENTITY_AVAILABLE_AT_UTC"]) if row.get("IDENTITY_AVAILABLE_AT_UTC") else None
        source = time_value(row["SOURCE_TIMESTAMP_UTC"]) if row.get("SOURCE_TIMESTAMP_UTC") else collected
    except (ValueError, TypeError, KeyError):
        return "INVALID_TIMESTAMP"
    if collected > cutoff or source > cutoff or (available and available > cutoff):
        return "AFTER_CUTOFF"
    if cutoff - min(collected, source) > timedelta(hours=max_age):
        return "STALE"
    if not available:
        return "IDENTITY_UNAVAILABLE"
    return "FRESH"


def player_features(rows, roster, current, historical, cutoff, max_age):
    result = []
    day = cutoff.astimezone(ET).date()
    for row in rows:
        pid, tid = row.get("NBA_PLAYER_ID", ""), row.get("NBA_TEAM_ID", "")
        p = roster.get(pid)
        f = freshness(row, cutoff, max_age)
        team_ok = bool(p and p["NBA_TEAM_ID"] == tid and time_value(p["COLLECTED_AT_UTC"]) <= cutoff)
        # Retain all source rows for audit, but only eligible rows contribute.
        eligible = int(f == "FRESH" and team_ok and row["MAPPING_STATUS"] == "MAPPED")
        b = baseline(pid, current, historical, day) if pid else baseline("", {}, {}, day)
        status = row["STATUS"] if row["STATUS"] in STATUSES else "UNKNOWN"
        result.append({
            **row, "STATUS": status, "ANALYSIS_CUTOFF_UTC": cutoff.isoformat(),
            "INJURY_FRESHNESS": f, "CURRENT_ROSTER_MATCH": int(team_ok),
            "FEATURE_ELIGIBLE": eligible, **b,
        })
    return result


def select_rows(rows):
    """Resolve duplicates within a source; official game rows override general."""
    by_player = defaultdict(list)
    unmapped = []
    for r in rows:
        if r.get("NBA_PLAYER_ID"):
            by_player[r["NBA_PLAYER_ID"]].append(r)
        else:
            unmapped.append(r)
    selected = []
    for group in by_player.values():
        eligible = [r for r in group if r["FEATURE_ELIGIBLE"]]
        if not eligible:
            selected.append(group[0])
            continue
        primary = [r for r in eligible if r["SOURCE"] == "OFFICIAL_NBA"] or eligible
        if len({r["STATUS"] for r in primary}) > 1:
            r = dict(primary[0], STATUS="UNKNOWN", STATUS_CONFLICT=1)
        else:
            r = dict(primary[0], STATUS_CONFLICT=0)
        selected.append(r)
    return selected + unmapped


def aggregate(rows):
    selected = select_rows(rows)
    eligible = [r for r in selected if r["FEATURE_ELIGIBLE"]]
    counts = Counter(r["STATUS"] for r in eligible)
    out = {
        "REPORTED_PLAYER_ROWS": len(selected),
        "ELIGIBLE_PLAYER_ROWS": len(eligible),
        "EXCLUDED_PLAYER_ROWS": len(selected) - len(eligible),
        "STATUS_CONFLICT_PLAYERS": sum(r.get("STATUS_CONFLICT", 0) for r in eligible),
        **{f"{s}_COUNT": counts[s] for s in STATUSES},
    }
    for label, statuses in [("OUT", {"OUT"}), ("UNCERTAIN", UNCERTAIN)]:
        items = [r for r in eligible if r["STATUS"] in statuses]
        out[f"{label}_MISSING_BASELINE_COUNT"] = sum(r["BASELINE_SOURCE"] == "NO_HISTORY" for r in items)
        out[f"{label}_HISTORICAL_FALLBACK_COUNT"] = sum(r["BASELINE_SOURCE"] == "HISTORICAL_LAST20" for r in items)
        for metric in METRICS:
            vals = [r[f"BASELINE_{metric}"] for r in items if r[f"BASELINE_{metric}"] is not None]
            # No reported injured players is not proof everybody is available.
            out[f"{label}_{metric}_KNOWN_SUM"] = round(sum(vals), 4) if vals else None
            out[f"{label}_{metric}_KNOWN_COUNT"] = len(vals)
    return out


def build_game_rows(schedule, features, team_reports, cutoff, horizon, max_age):
    by_team_general, by_game = defaultdict(list), defaultdict(list)
    reports = {}
    for f in features:
        if f["SOURCE"] == "ESPN":
            by_team_general[f["NBA_TEAM_ID"]].append(f)
        elif f["SOURCE"] == "OFFICIAL_NBA":
            by_game[(f["GAME_DATE"], f["MATCHUP"], f["NBA_TEAM_ID"])].append(f)
    for r in team_reports:
        k = (r["GAME_DATE"], r["MATCHUP"], r["NBA_TEAM_ID"])
        if k in reports:
            raise ValueError(f"Duplicate team report key: {k}")
        reports[k] = r
    result = []
    seen = set()
    for g in schedule:
        tip = time_value(g["GAME_DATETIME_UTC"])
        if g["GAME_STATUS"] != "1" or not cutoff < tip <= cutoff + timedelta(hours=horizon):
            continue
        gid = g["GAME_ID"]
        if gid in seen:
            raise ValueError(f"Duplicate scheduled game: {gid}")
        seen.add(gid)
        matchup = f"{g['AWAY_TEAM_ABBREVIATION']}@{g['HOME_TEAM_ABBREVIATION']}"
        row = {"GAME_ID": gid, "GAME_DATE": g["GAME_DATE"], "GAME_DATETIME_UTC": tip.isoformat(),
               "ANALYSIS_CUTOFF_UTC": cutoff.isoformat(),
               "FEATURE_SCOPE": "PROVISIONAL_NEAR_TERM_SNAPSHOT"}
        for side in ("HOME", "AWAY"):
            tid = g[f"{side}_TEAM_ID"]
            k = (g["GAME_DATE"], matchup, tid)
            report = reports.get(k)
            state = report["REPORT_STATUS"] if report else "NO_OFFICIAL_REPORT"
            if report:
                collected = time_value(report["COLLECTED_AT_UTC"])
                issued = time_value(report["REPORT_TIMESTAMP_UTC"])
                if max(collected, issued) > cutoff or cutoff - min(collected, issued) > timedelta(hours=max_age):
                    state = "STALE_OR_AFTER_CUTOFF"
            row[f"{side}_TEAM_ID"] = tid
            row[f"{side}_OFFICIAL_REPORT_STATUS"] = state
            official = by_game[k] if state in {"PLAYER_ROWS_REPORTED", "NO_LISTED_INJURIES"} else []
            # ESPN is a supplemental general snapshot, never a game confirmation.
            a = aggregate(by_team_general[tid] + official)
            row.update({f"{side}_{key}": value for key, value in a.items()})
        result.append(row)
    return result


def run(root, season, max_age, horizon):
    cutoff = datetime.now(timezone.utc)
    day = cutoff.astimezone(ET).date()
    base = root / "data/processed/injuries" / season
    rm, rp = snapshot(base / "reconciliation", "latest_reconciled.json",
                      "reconciliation_metadata.json", season, {"SUCCESS", "SUCCESS_WITH_REVIEW"})
    roster_meta, roster_snap = snapshot(root / "data/raw/current_season/rosters" / season,
        "latest_rosters.json", "roster_metadata.json", season, {"SUCCESS"})
    if roster_meta["run_id"] != rm["roster_run_id"]:
        raise ValueError("Roster and reconciliation snapshots differ; rerun reconciliation")
    if time_value(rm["reconciled_at_utc"]) > cutoff or time_value(roster_meta["collected_at_utc"]) > cutoff:
        raise ValueError("Source snapshot after analysis cutoff")
    inj_path = rp / f"reconciled_injuries_{season}.csv"
    report_path = rp / f"reconciled_team_reports_{season}.csv"
    roster_path = roster_snap / f"current_rosters_{season}.csv"
    for p in (inj_path, report_path):
        if rm["output_sha256"].get(p.name) != digest(p):
            raise ValueError(f"Reconciled snapshot checksum mismatch: {p.name}")
    injuries = read_csv(inj_path, ["NBA_PLAYER_ID", "NBA_TEAM_ID", "PLAYER_NAME", "SOURCE", "STATUS",
        "MAPPING_STATUS", "IDENTITY_AVAILABLE_AT_UTC", "COLLECTED_AT_UTC", "GAME_DATE", "MATCHUP"])
    reports = read_csv(report_path, ["NBA_TEAM_ID", "GAME_DATE", "MATCHUP", "REPORT_STATUS",
                                    "COLLECTED_AT_UTC", "REPORT_TIMESTAMP_UTC"])
    raw_rosters = read_csv(roster_path, ["NBA_PLAYER_ID", "NBA_TEAM_ID", "TEAM_NAME", "COLLECTED_AT_UTC"])
    roster = {r["NBA_PLAYER_ID"]: r for r in raw_rosters}
    if len(roster) != len(raw_rosters) or len(roster) != roster_meta["unique_players"]:
        raise ValueError("Roster count or identity mismatch")
    if len(injuries) != rm["total_injury_rows"] or len(reports) != rm["team_report_rows"]:
        raise ValueError("Reconciled counts do not match metadata")
    ids = {r["NBA_PLAYER_ID"] for r in injuries if r["NBA_PLAYER_ID"]}
    cur_path = root / "data/processed/current_season/advanced_player_stats" / f"current_advanced_player_stats_{season}.csv"
    hist_path = root / "data/processed/advanced_player_stats/advanced_player_stats.csv"
    schedule_path = root / "data/raw/current_season/schedule" / f"upcoming_games_{season}.csv"
    current = stat_index(cur_path, ids, day)
    # Only recent historical performances, not arbitrarily old careers.
    historical = stat_index(hist_path, ids, day, day - timedelta(days=550))
    schedule = read_csv(schedule_path, ["GAME_ID", "GAME_DATE", "GAME_STATUS", "GAME_DATETIME_UTC",
        "HOME_TEAM_ID", "AWAY_TEAM_ID", "HOME_TEAM_ABBREVIATION", "AWAY_TEAM_ABBREVIATION"])
    features = player_features(injuries, roster, current, historical, cutoff, max_age)
    teams = {}
    for p in raw_rosters:
        teams[p["NBA_TEAM_ID"]] = p["TEAM_NAME"]
    if len(teams) != 30:
        raise ValueError("Expected 30 roster teams")
    team_rows = []
    for tid, name in sorted(teams.items()):
        general = [r for r in features if r["SOURCE"] == "ESPN" and r["NBA_TEAM_ID"] == tid]
        team_rows.append({"NBA_TEAM_ID": tid, "TEAM_NAME": name,
            "ANALYSIS_CUTOFF_UTC": cutoff.isoformat(), "FEATURE_SCOPE": "GENERAL_ESPN_SNAPSHOT",
            "TEAM_COVERAGE": "REPORTED_RECORDS_ONLY" if general else "NO_GENERAL_INJURY_RECORDS",
            **aggregate(general)})
    games = build_game_rows(schedule, features, reports, cutoff, horizon, max_age)
    run_id = cutoff.strftime("%Y%m%dT%H%M%S_%fZ")
    out = base / "impact"
    snap = out / "snapshots" / run_id
    snap.mkdir(parents=True, exist_ok=False)
    write_csv(snap / f"player_injury_impact_{season}.csv", features,
              list(dict.fromkeys(k for r in features for k in r)) or ["NBA_PLAYER_ID", "FEATURE_ELIGIBLE"])
    write_csv(snap / f"team_injury_impact_{season}.csv", team_rows)
    game_fields = ["GAME_ID", "GAME_DATE", "GAME_DATETIME_UTC", "ANALYSIS_CUTOFF_UTC", "FEATURE_SCOPE"]
    for side in ("HOME", "AWAY"):
        game_fields.extend([f"{side}_TEAM_ID", f"{side}_OFFICIAL_REPORT_STATUS"])
        game_fields.extend(f"{side}_{k}" for k in aggregate([]))
    write_csv(snap / f"upcoming_game_injury_features_{season}.csv", games, game_fields)
    elig = [r for r in features if r["FEATURE_ELIGIBLE"]]
    review = [r for r in features if not r["FEATURE_ELIGIBLE"] or r["BASELINE_SOURCE"] == "NO_HISTORY"]
    write_csv(snap / "impact_review.csv", review, list(features[0]) if features else ["NBA_PLAYER_ID"])
    meta = {
        "run_id": run_id, "season": season, "status": "SUCCESS_WITH_REVIEW" if review else "SUCCESS",
        "analysis_cutoff_utc": cutoff.isoformat(), "reconciliation_run_id": rm["run_id"],
        "roster_run_id": roster_meta["run_id"], "max_injury_age_hours": max_age,
        "forecast_horizon_hours": horizon, "player_rows": len(features), "eligible_rows": len(elig),
        "excluded_rows": len(features) - len(elig), "team_rows": len(team_rows),
        "upcoming_game_rows": len(games), "review_rows": len(review),
        "baseline_distribution": dict(Counter(r["BASELINE_SOURCE"] for r in features)),
        "eligible_baseline_distribution": dict(Counter(r["BASELINE_SOURCE"] for r in elig)),
        "freshness_distribution": dict(Counter(r["INJURY_FRESHNESS"] for r in features)),
        "snapshot": str(snap.relative_to(out)),
        "input_sha256": {str(p.relative_to(root)): digest(p) for p in
                         [inj_path, report_path, roster_path, cur_path, hist_path, schedule_path]},
        "note": "Observed contribution sums, not estimated causal score reduction or confirmed availability",
    }
    write_json(snap / "impact_metadata.json", meta)
    temp = out / f".latest_{run_id}.tmp"
    write_json(temp, meta)
    temp.replace(out / "latest_impact.json")
    LOG.info("=" * 65)
    LOG.info("INJURY IMPACT CALCULATION SUMMARY")
    for k, v in meta.items():
        if k != "input_sha256":
            LOG.info("%s: %s", k.upper(), v)
    LOG.info("Output: %s", snap)
    LOG.info("INJURY IMPACT CALCULATION COMPLETED")
    return 0


def self_test():
    cut = time_value("2026-12-25T09:00:00+00:00")
    rec = {"NBA_PLAYER_ID": "1", "NBA_TEAM_ID": "10", "SOURCE": "ESPN",
           "STATUS": "OUT", "MAPPING_STATUS": "MAPPED", "COLLECTED_AT_UTC": "2026-12-24T09:00:00+00:00",
           "IDENTITY_AVAILABLE_AT_UTC": "2026-12-25T03:00:00+00:00"}
    roster = {"1": {"NBA_TEAM_ID": "10", "COLLECTED_AT_UTC": "2026-12-25T03:00:00+00:00"}}
    stat = {"DAY": cut.astimezone(ET).date() - timedelta(days=1), "TEAM_ID": "10",
            **{m: 10.0 for m in METRICS}}
    f = player_features([rec], roster, {"1": [stat]}, {}, cut, 48)
    assert f[0]["FEATURE_ELIGIBLE"] == 1 and f[0]["BASELINE_PTS"] == 10
    assert aggregate(f)["OUT_PTS_KNOWN_SUM"] == 10
    official = dict(f[0], SOURCE="OFFICIAL_NBA", STATUS="AVAILABLE")
    a = aggregate(f + [official])
    assert a["OUT_COUNT"] == 0 and a["AVAILABLE_COUNT"] == 1 and a["OUT_PTS_KNOWN_SUM"] is None
    no_stats = player_features([rec], roster, {}, {}, cut, 48)
    assert aggregate(no_stats)["OUT_MISSING_BASELINE_COUNT"] == 1
    assert aggregate(no_stats)["OUT_PTS_KNOWN_SUM"] is None
    late = dict(rec, IDENTITY_AVAILABLE_AT_UTC="2026-12-26T00:00:00+00:00")
    assert player_features([late], roster, {"1": [stat]}, {}, cut, 48)[0]["FEATURE_ELIGIBLE"] == 0
    assert player_features([rec], roster, {}, {"1": [stat]}, cut, 48)[0]["BASELINE_SOURCE"] == "HISTORICAL_LAST20"
    print("SELF-TEST PASSED (synthetic baselines, status precedence and cutoff checks)")


def main():
    dt = datetime.now(ET)
    year = dt.year if dt.month >= 7 else dt.year - 1
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season", default=f"{year}-{(year + 1) % 100:02d}")
    p.add_argument("--max-injury-age-hours", type=float, default=48)
    p.add_argument("--forecast-horizon-hours", type=float, default=48)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return 0
    if not re.fullmatch(r"\d{4}-\d{2}", a.season) or not 0 < a.max_injury_age_hours <= 72 or not 0 < a.forecast_horizon_hours <= 72:
        p.error("Use YYYY-YY and freshness/horizon greater than 0 and at most 72 hours")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            ROOT / "logs/injury_impact.log", encoding="utf-8")])
    try:
        return run(ROOT, a.season, a.max_injury_age_hours, a.forecast_horizon_hours)
    except Exception:
        LOG.exception("INJURY IMPACT FAILED; previous successful pointer retained")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

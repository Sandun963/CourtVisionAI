"""CourtVisionAI 03.10.2 - collect auditable NBA / ESPN injury snapshots.

Run from the project root: python scripts/collect_current_injuries.py
Offline parser checks: python scripts/collect_current_injuries.py --self-test
"""
import argparse
import csv
import hashlib
import io
import json
import logging
import re
import shutil
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

NBA_URL = "https://www.nba.com/players/injury-report"
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "raw" / "current_season" / "injuries"
LOG = logging.getLogger("injuries")
TEAMS = """Atlanta Hawks|Boston Celtics|Brooklyn Nets|Charlotte Hornets|Chicago Bulls|Cleveland Cavaliers|Dallas Mavericks|Denver Nuggets|Detroit Pistons|Golden State Warriors|Houston Rockets|Indiana Pacers|LA Clippers|Los Angeles Clippers|Los Angeles Lakers|Memphis Grizzlies|Miami Heat|Milwaukee Bucks|Minnesota Timberwolves|New Orleans Pelicans|New York Knicks|Oklahoma City Thunder|Orlando Magic|Philadelphia 76ers|Phoenix Suns|Portland Trail Blazers|Sacramento Kings|San Antonio Spurs|Toronto Raptors|Utah Jazz|Washington Wizards""".split("|")
TEAM_RE = re.compile(r"^(" + "|".join(
    r"\s*".join(map(re.escape, team.split())) for team in sorted(TEAMS, key=len, reverse=True)
) + r")(?=\s|$)", re.I)
STATUS_RE = re.compile(
    r"(?<!\S)(NOT\s*YET\s*SUBMITTED|NO\s*INJURIES\s*REPORTED|"
    r"Out|Doubtful|Questionable|Probable|Available|None)(?=\s|$)", re.I
)
REPORT_RE = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{1,2})_(\d{2})(AM|PM)\.pdf$", re.I)
MATCH_RE = re.compile(r"^([A-Z0-9]{2,3})\s*@\s*([A-Z0-9]{2,3})(?=\s|$)")
NBA_FIELDS = ["GAME_DATE", "GAME_TIME_ET_RAW", "MATCHUP", "TEAM_NAME",
              "PLAYER_NAME_RAW", "STATUS_RAW", "REASON_RAW", "REPORT_TIMESTAMP_ET",
              "COLLECTED_AT_UTC", "SOURCE_URL", "PAGE", "RAW_LINE"]
TEAM_FIELDS = ["GAME_DATE", "GAME_TIME_ET_RAW", "MATCHUP", "TEAM_NAME",
               "REPORT_STATUS", "LISTED_PLAYER_COUNT", "REPORT_TIMESTAMP_ET",
               "COLLECTED_AT_UTC", "SOURCE_URL"]
ESPN_FIELDS = ["ESPN_PLAYER_ID", "ESPN_INJURY_ID", "PLAYER_NAME", "ESPN_TEAM_ID",
               "TEAM_NAME", "TEAM_ABBREVIATION", "STATUS_RAW", "INJURY_DETAIL",
               "INJURY_TYPE", "LOCATION", "SIDE", "RETURN_DATE_RAW", "INJURY_DATE_RAW",
               "SHORT_COMMENT", "LONG_COMMENT", "SOURCE_TIMESTAMP_RAW",
               "COLLECTED_AT_UTC", "SOURCE_URL"]
ISSUE_FIELDS = ["SOURCE", "DETAIL"]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fetch(url, accept):
    for attempt in range(1, 4):
        try:
            LOG.info("Request %s/3: %s", attempt, url)
            req = Request(url, headers={"User-Agent": "Mozilla/5.0 CourtVisionAI",
                                        "Accept": accept})
            with urlopen(req, timeout=45) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                body = response.read(30 * 1024 * 1024 + 1)
            if not body or len(body) > 30 * 1024 * 1024:
                raise ValueError("Empty response or response too large")
            return body
        except Exception as exc:
            LOG.warning("Attempt %s failed: %s", attempt, exc)
            if attempt == 3:
                raise
            time.sleep(10 * attempt)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def latest_report(html):
    parser = Links()
    parser.feed(html)
    candidates = []
    for href in parser.hrefs:
        url = urljoin(NBA_URL, href)
        parsed = urlparse(url)
        if parsed.scheme != "https" or not (
            parsed.hostname == "nba.com" or
            (parsed.hostname or "").endswith(".nba.com")
        ):
            continue
        match = REPORT_RE.search(parsed.path)
        if match:
            day, hour, minute, ampm = match.groups()
            stamp = datetime.strptime(f"{day} {hour}:{minute}{ampm.upper()}",
                                      "%Y-%m-%d %I:%M%p").replace(tzinfo=ET)
            # Ignore future-dated links (allow modest clock skew).
            if stamp.timestamp() <= time.time() + 300:
                candidates.append((stamp, url))
    if not candidates:
        raise ValueError("No dated NBA injury PDF links found")
    return max(candidates)


def canon_team(raw):
    compact = re.sub(r"\s+", "", raw).casefold()
    for name in TEAMS:
        if name.replace(" ", "").casefold() == compact:
            return "LA Clippers" if name == "Los Angeles Clippers" else name
    raise ValueError(f"Unknown team: {raw}")


def parse_nba(pages, report_stamp, collected, url):
    """Conservative line parser. Unexpected rows block publication, not archival."""
    players, teams, issues = [], {}, []
    day = game_time = matchup = team = None
    common = {"REPORT_TIMESTAMP_ET": report_stamp, "COLLECTED_AT_UTC": collected,
              "SOURCE_URL": url}
    for page_number, page in enumerate(pages, 1):
        for raw in page.splitlines():
            line = raw.strip()
            compact = re.sub(r"\s+", "", line).casefold()
            if not line or compact.startswith(("injuryreport:", "gamedategametime", "page")):
                continue
            date_match = re.match(r"^(\d{1,2}/\d{1,2}/\d{4})\s*", line)
            if date_match:
                day = datetime.strptime(date_match[1], "%m/%d/%Y").date().isoformat()
                line = line[date_match.end():]
                game_time = matchup = team = None
            time_match = re.match(r"^(\d{1,2}:\d{2}(?:\s*[AP]M)?\s*\(ET\))\s*", line, re.I)
            if time_match:
                game_time = time_match[1]
                line = line[time_match.end():]
                matchup = team = None
            match = MATCH_RE.match(line)
            if match:
                matchup = f"{match[1]}@{match[2]}"
                line = line[match.end():].strip()
                team = None
            match = TEAM_RE.match(line)
            if match:
                team = canon_team(match[1])
                line = line[match.end():].strip()
            if not line:
                continue
            if not all((day, matchup, team)):
                issues.append(f"Page {page_number}: missing game/team context: {raw}")
                continue
            status = STATUS_RE.search(line)
            if not status:
                issues.append(f"Page {page_number}: unparsed line: {raw}")
                continue
            player = line[:status.start()].strip()
            value = re.sub(r"\s+", "", status[1]).upper()
            reason = line[status.end():].strip()
            key = (day, matchup, team)
            common_row = {"GAME_DATE": day, "GAME_TIME_ET_RAW": game_time,
                          "MATCHUP": matchup, "TEAM_NAME": team, **common}
            prior = teams.get(key)
            if value in {"NOTYETSUBMITTED", "NOINJURIESREPORTED", "NONE"}:
                state = "NOT_YET_SUBMITTED" if value == "NOTYETSUBMITTED" else "NO_LISTED_INJURIES"
                if player or (prior and prior["REPORT_STATUS"] != state):
                    issues.append(f"Page {page_number}: conflicting team status: {raw}")
                    continue
                teams[key] = {**common_row, "REPORT_STATUS": state, "LISTED_PLAYER_COUNT": 0}
                continue
            if not player or (prior and prior["REPORT_STATUS"] != "PLAYER_ROWS_REPORTED"):
                issues.append(f"Page {page_number}: missing player or conflicting status: {raw}")
                continue
            if not prior:
                teams[key] = {**common_row, "REPORT_STATUS": "PLAYER_ROWS_REPORTED",
                              "LISTED_PLAYER_COUNT": 0}
            teams[key]["LISTED_PLAYER_COUNT"] += 1
            players.append({**common_row, "PLAYER_NAME_RAW": player,
                            "STATUS_RAW": status[1], "REASON_RAW": reason,
                            "PAGE": page_number, "RAW_LINE": raw})
    seen = set()
    for row in players:
        key = (row["GAME_DATE"], row["MATCHUP"], row["TEAM_NAME"],
               row["PLAYER_NAME_RAW"].casefold().replace(" ", ""))
        if key in seen:
            issues.append(f"Duplicate NBA player row: {key}")
        seen.add(key)
    if not teams:
        issues.append("No team report rows parsed")
    game_teams = {}
    for day, matchup, team in teams:
        game_teams.setdefault((day, matchup), set()).add(team)
    for game, names in game_teams.items():
        if len(names) != 2:
            issues.append(f"Expected two team reports for {game}; got {len(names)}")
    return players, list(teams.values()), issues


def espn_player_id(athlete):
    ids = set()
    direct = athlete.get("id")
    if direct is not None and str(direct).isdigit():
        ids.add(str(direct))
    for link in athlete.get("links") or []:
        if isinstance(link, dict):
            match = re.search(r"/(?:id|athletes)/(\d+)(?:/|$|\?)", str(link.get("href", "")))
            if match:
                ids.add(match[1])
    match = re.search(r"(?:^|~)a:(\d+)(?:~|$)", str(athlete.get("uid", "")))
    if match:
        ids.add(match[1])
    headshot = athlete.get("headshot")
    if isinstance(headshot, dict):
        match = re.search(r"/players/full/(\d+)\.png", str(headshot.get("href", "")))
        if match:
            ids.add(match[1])
    for note in (athlete.get("notes") or {}).get("items", []) if isinstance(athlete.get("notes"), dict) else []:
        if isinstance(note, dict) and isinstance(note.get("injury"), dict):
            match = re.search(r"/athletes/(\d+)/injuries/", str(note["injury"].get("$ref", "")))
            if match:
                ids.add(match[1])
    return next(iter(ids)) if len(ids) == 1 else None


def parse_espn(payload, collected):
    rows, issues = [], []
    groups = payload.get("injuries")
    if not isinstance(groups, list) or not groups:
        return rows, ["ESPN returned no injury groups; cannot distinguish healthy league from feed failure"]
    seen = set()
    for group in groups:
        if not isinstance(group, dict):
            issues.append("Malformed ESPN team group")
            continue
        records = group.get("injuries")
        group_team = group.get("team") or {}
        if not isinstance(records, list):
            issues.append("ESPN group missing injury list")
            continue
        for item in records:
            if not isinstance(item, dict):
                issues.append("Malformed ESPN injury record")
                continue
            athlete = item.get("athlete") or {}
            team = athlete.get("team") or group_team
            details = item.get("details") or {}
            if not isinstance(details, dict):
                details = {}
            kind = item.get("type") or {}
            pid = espn_player_id(athlete)
            name = athlete.get("displayName") or athlete.get("fullName")
            team_name = team.get("displayName") or group.get("displayName")
            status = item.get("status")
            row = dict(zip(ESPN_FIELDS, [
                pid, item.get("id"), name, team.get("id") or group.get("id"),
                team_name, team.get("abbreviation") or group.get("abbreviation"),
                status, details.get("detail"), kind.get("description") if isinstance(kind, dict) else kind,
                details.get("location"), details.get("side"), details.get("returnDate"),
                item.get("date"), item.get("shortComment"), item.get("longComment"),
                payload.get("timestamp"), collected, ESPN_URL
            ]))
            rows.append(row)
            if not all((pid, name, team_name, status)):
                issues.append(f"Incomplete ESPN record: injury ID={item.get('id')}, player={name}")
            key = (pid, item.get("id"))
            if key in seen:
                issues.append(f"Duplicate ESPN injury record: {key}")
            seen.add(key)
    if not rows:
        issues.append("No ESPN player injury rows extracted")
    return rows, issues


def csv_write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(season):
    import pdfplumber

    stamp = datetime.now(timezone.utc)
    collected = stamp.isoformat()
    run_id = stamp.strftime("%Y%m%dT%H%M%S_%fZ")
    snap = BASE / "snapshots" / run_id
    snap.mkdir(parents=True, exist_ok=False)
    issues = []
    nba, teams, espn = [], [], []
    report_stamp = report_url = None
    nba_ok = espn_ok = False

    LOG.info("OFFICIAL NBA INJURY REPORT")
    try:
        html = fetch(NBA_URL, "text/html")
        (snap / "official_nba_index.html").write_bytes(html)
        report_time, report_url = latest_report(html.decode("utf-8", errors="replace"))
        report_stamp = report_time.isoformat()
        pdf = fetch(report_url, "application/pdf")
        (snap / "official_nba_report.pdf").write_bytes(pdf)
        if not pdf.startswith(b"%PDF"):
            raise ValueError("NBA response is not a PDF")
        with pdfplumber.open(io.BytesIO(pdf)) as document:
            pages = [page.extract_text(x_tolerance=2, y_tolerance=3) or "" for page in document.pages]
        (snap / "official_nba_text.txt").write_text(
            "\n\n".join(f"--- PAGE {i} ---\n{p}" for i, p in enumerate(pages, 1)),
            encoding="utf-8")
        nba, teams, errors = parse_nba(pages, report_stamp, utc_now(), report_url)
        issues.extend({"SOURCE": "OFFICIAL_NBA", "DETAIL": e} for e in errors)
        nba_ok = not errors
    except Exception as exc:
        LOG.exception("NBA collection failed")
        issues.append({"SOURCE": "OFFICIAL_NBA", "DETAIL": str(exc)})

    LOG.info("ESPN INJURY FEED")
    try:
        body = fetch(ESPN_URL, "application/json")
        (snap / "espn_response.json").write_bytes(body)
        payload = json.loads(body)
        espn, errors = parse_espn(payload, utc_now())
        issues.extend({"SOURCE": "ESPN", "DETAIL": e} for e in errors)
        espn_ok = not errors
    except Exception as exc:
        LOG.exception("ESPN collection failed")
        issues.append({"SOURCE": "ESPN", "DETAIL": str(exc)})

    outputs = [
        (f"current_nba_injuries_{season}.csv", NBA_FIELDS, nba),
        (f"current_espn_injuries_{season}.csv", ESPN_FIELDS, espn),
        (f"team_report_status_{season}.csv", TEAM_FIELDS, teams),
        ("validation_issues.csv", ISSUE_FIELDS, issues),
    ]
    for name, fields, rows in outputs:
        csv_write(snap / name, fields, rows)
    success = nba_ok and espn_ok
    meta = {
        "run_id": run_id, "season": season, "collected_at_utc": collected,
        "official_nba_status": "SUCCESS" if nba_ok else "REVIEW_REQUIRED",
        "espn_status": "SUCCESS" if espn_ok else "REVIEW_REQUIRED",
        "nba_report_timestamp_et": report_stamp, "nba_report_url": report_url,
        "nba_player_rows": len(nba), "nba_team_report_rows": len(teams),
        "nba_not_yet_submitted": sum(r["REPORT_STATUS"] == "NOT_YET_SUBMITTED" for r in teams),
        "espn_injury_rows": len(espn),
        "espn_unique_player_ids": len({r["ESPN_PLAYER_ID"] for r in espn if r["ESPN_PLAYER_ID"]}),
        "validation_issues": len(issues),
        "status": "SUCCESS" if success else "REVIEW_REQUIRED",
        "snapshot": str(snap.relative_to(BASE)),
        "sha256": {p.name: sha256(p) for p in snap.iterdir() if p.is_file()},
    }
    json_write(snap / "collection_metadata.json", meta)

    if success:
        # Snapshot remains canonical. Publish a single atomic pointer to the complete run.
        # Convenience CSV copies are intentionally not the authoritative snapshot.
        for name, _, _ in outputs:
            temp = BASE / f".{name}.{run_id}.tmp"
            shutil.copyfile(snap / name, temp)
            temp.replace(BASE / name)
        temp = BASE / f".latest_{season}.{run_id}.tmp"
        json_write(temp, meta)
        temp.replace(BASE / f"latest_{season}.json")
    else:
        LOG.warning("Snapshot archived for review; previous successful latest files unchanged")
    LOG.info("=" * 65)
    LOG.info("INJURY COLLECTION SUMMARY")
    for key in ("official_nba_status", "espn_status", "nba_player_rows",
                "nba_team_report_rows", "nba_not_yet_submitted", "espn_injury_rows",
                "espn_unique_player_ids", "validation_issues", "status"):
        LOG.info("%s: %s", key.upper(), meta[key])
    for issue in issues[:10]:
        LOG.warning("%s | %s", issue["SOURCE"], issue["DETAIL"])
    LOG.info("Snapshot: %s", snap)
    LOG.info("INJURY COLLECTION %s", "COMPLETED" if success else "REVIEW REQUIRED")
    return 0 if success else 1


def self_test():
    sample = """Injury Report: 12/24/26 04:00 AM
GameDate GameTime Matchup Team PlayerName CurrentStatus Reason
12/25/2026 02:30(ET) MIA@BOS MiamiHeat NOTYETSUBMITTED
BostonCeltics NOTYETSUBMITTED
05:00(ET) PHI@LAL Philadelphia76ers Test Player Out Knee
LosAngelesLakers Another Player Questionable Ankle
Page1of1"""
    players, teams, issues = parse_nba([sample], "test", "test", "test")
    assert not issues, issues
    assert len(players) == 2 and len(teams) == 4
    assert teams[0]["REPORT_STATUS"] == "NOT_YET_SUBMITTED"
    _, _, issues = parse_nba([sample + "\nUnreadable line"], "test", "test", "test")
    assert issues
    payload = {"timestamp": "test", "injuries": [{"id": "1", "displayName": "Atlanta Hawks",
        "injuries": [{"id": "544519", "status": "Out", "athlete": {
            "displayName": "Test Player", "links": [{"href": "https://www.espn.com/nba/player/_/id/4397183/test"}]
        }}]}]}
    rows, issues = parse_espn(payload, "test")
    assert not issues, issues
    assert rows[0]["ESPN_PLAYER_ID"] == "4397183"
    assert rows[0]["ESPN_INJURY_ID"] == "544519"
    assert espn_player_id({"id": "123", "uid": "s:40~a:456"}) is None
    print("SELF-TEST PASSED (synthetic data; live PDF not tested)")


def main():
    now = datetime.now(ET)
    year = now.year if now.month >= 7 else now.year - 1
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", default=f"{year}-{(year + 1) % 100:02d}")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not re.fullmatch(r"\d{4}-\d{2}", args.season):
        parser.error("Season format must be YYYY-YY")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            ROOT / "logs" / "injury_collection.log", encoding="utf-8")])
    LOG.info("COURTVISION AI - CURRENT INJURY COLLECTION | %s", args.season)
    return collect(args.season)


if __name__ == "__main__":
    raise SystemExit(main())

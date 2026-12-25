
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from urllib.parse import urljoin
from io import BytesIO

import logging
import json
import re
import time

import requests
import pandas as pd
import pdfplumber

from bs4 import BeautifulSoup


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEASON = "2026-27"

OUTPUT_DIR = (
    ROOT
    / "data/raw/current_season/injuries/tests"
)

LOG_DIR = ROOT / "logs"

NBA_REPORT_URL = (
    "https://www.nba.com/players/injury-report"
)

ESPN_INJURY_URL = (
    "https://site.api.espn.com/apis/site/v2/"
    "sports/basketball/nba/injuries"
)

TIMEOUT = 60

MAX_RETRIES = 3

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 "
        "Safari/537.36"
    ),
    "Accept": "*/*"
}

for directory in [OUTPUT_DIR, LOG_DIR]:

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
            LOG_DIR / "injury_source_tests.log",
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


def request_url(url, params=None):

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            logger.info(
                f"Request attempt "
                f"{attempt}/{MAX_RETRIES}: {url}"
            )

            response = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=TIMEOUT
            )

            logger.info(
                f"HTTP status: "
                f"{response.status_code}"
            )

            response.raise_for_status()

            return response

        except requests.RequestException as error:

            last_error = str(error)

            logger.warning(last_error)

            if attempt < MAX_RETRIES:

                time.sleep(5 * attempt)

    raise RuntimeError(
        f"Request failed: {last_error}"
    )


# ==========================================
# PARSE REPORT TIMESTAMP
# ==========================================

def parse_report_timestamp(url):

    pattern = (
        r"Injury-Report_"
        r"(\d{4}-\d{2}-\d{2})_"
        r"(\d{1,2})"
        r"(?:_(\d{2}))?"
        r"(AM|PM)"
    )

    match = re.search(
        pattern,
        url,
        re.IGNORECASE
    )

    if not match:

        return None

    report_date = match.group(1)

    hour = match.group(2)

    minute = match.group(3) or "00"

    period = match.group(4).upper()

    value = (
        f"{report_date} "
        f"{hour}:{minute}{period}"
    )

    try:

        timestamp = datetime.strptime(
            value,
            "%Y-%m-%d %I:%M%p"
        )

        return timestamp.replace(
            tzinfo=ZoneInfo(
                "America/New_York"
            )
        )

    except ValueError:

        return None


# ==========================================
# TEST 01 - OFFICIAL NBA INJURY REPORT
# ==========================================

def test_official_nba():

    logger.info("=" * 65)

    logger.info(
        "TEST 01 - OFFICIAL NBA INJURY REPORT"
    )

    logger.info("=" * 65)

    response = request_url(
        NBA_REPORT_URL
    )

    html_file = (
        OUTPUT_DIR
        / "nba_injury_report_page.html"
    )

    html_file.write_text(
        response.text,
        encoding="utf-8"
    )

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    report_urls = set()

    for anchor in soup.find_all(
        "a",
        href=True
    ):

        href = anchor["href"]

        if (
            "injury-report" in href.lower()
            and ".pdf" in href.lower()
        ):

            report_urls.add(
                urljoin(
                    response.url,
                    href
                )
            )

    # Additional search for embedded PDF URLs.

    embedded_urls = re.findall(
        r'https?://[^"\'<>\s]+'
        r'Injury-Report_[^"\'<>\s]+\.pdf',
        response.text,
        flags=re.IGNORECASE
    )

    report_urls.update(
        embedded_urls
    )

    logger.info(
        f"PDF links found: {len(report_urls)}"
    )

    if not report_urls:

        raise ValueError(
            "No injury report PDF links found"
        )

    records = []

    for url in report_urls:

        timestamp = parse_report_timestamp(
            url
        )

        records.append({

            "REPORT_URL": url,

            "REPORT_TIMESTAMP_ET": (
                timestamp.isoformat()
                if timestamp else None
            ),

            "REPORT_TIMESTAMP_UTC": (
                timestamp.astimezone(
                    timezone.utc
                ).isoformat()
                if timestamp else None
            )

        })

    reports = pd.DataFrame(records)

    reports["SORT_TIMESTAMP"] = (
        pd.to_datetime(
            reports["REPORT_TIMESTAMP_UTC"],
            utc=True,
            errors="coerce"
        )
    )

    reports = reports.sort_values(
        "SORT_TIMESTAMP",
        ascending=False,
        na_position="last"
    )

    reports.drop(
        columns=["SORT_TIMESTAMP"]
    ).to_csv(

        OUTPUT_DIR
        / "nba_injury_report_links.csv",

        index=False

    )

    now = pd.Timestamp.now(tz="UTC")

    valid_reports = reports[
        reports["SORT_TIMESTAMP"].notna()
        & reports["SORT_TIMESTAMP"].le(now)
    ]

    if valid_reports.empty:

        raise ValueError(
            "No valid report timestamps found"
        )

    latest = valid_reports.iloc[0]

    latest_url = latest["REPORT_URL"]

    logger.info(
        f"Latest report URL: {latest_url}"
    )

    logger.info(
        f"Report timestamp ET: "
        f"{latest['REPORT_TIMESTAMP_ET']}"
    )

    pdf_response = request_url(
        latest_url
    )

    if not pdf_response.content.startswith(
        b"%PDF-"
    ):

        raise ValueError(
            "Downloaded file is not a valid PDF"
        )

    pdf_file = (
        OUTPUT_DIR
        / "latest_nba_injury_report.pdf"
    )

    pdf_file.write_bytes(
        pdf_response.content
    )

    text_pages = []

    extracted_tables = []

    with pdfplumber.open(
        BytesIO(pdf_response.content)
    ) as pdf:

        page_count = len(pdf.pages)

        logger.info(
            f"PDF pages: {page_count}"
        )

        for index, page in enumerate(
            pdf.pages,
            start=1
        ):

            text = page.extract_text() or ""

            text_pages.append(

                f"\n--- PAGE {index} ---\n"

                + text

            )

            tables = page.extract_tables()

            for table_index, table in enumerate(
                tables,
                start=1
            ):

                extracted_tables.append({

                    "PAGE": index,

                    "TABLE": table_index,

                    "ROWS": table

                })

    full_text = "\n".join(text_pages)

    full_text = re.sub(
        r"NOT\s*YET\s*SUBMITTED",
        "NOT YET SUBMITTED",
        full_text,
        flags=re.IGNORECASE
    )

    text_file = (
        OUTPUT_DIR
        / "latest_nba_injury_report.txt"
    )

    text_file.write_text(
        full_text,
        encoding="utf-8"
    )

    save_json(

        extracted_tables,

        OUTPUT_DIR
        / "nba_injury_extracted_tables.json"

    )

    if not full_text.strip():

        raise ValueError(
            "PDF text extraction failed"
        )

    # Diagnostic status mentions only.
    # These are not validated player counts.

    status_counts = {}

    for status in [

        "Out",

        "Doubtful",

        "Questionable",

        "Probable",

        "Available",

        "NOT YET SUBMITTED"

    ]:

        count = len(

            re.findall(

                rf"\b{re.escape(status)}\b",

                full_text,

                flags=re.IGNORECASE

            )

        )

        status_counts[status] = count

    logger.info(
        f"Extracted text characters: "
        f"{len(full_text)}"
    )

    logger.info(
        f"Extracted tables: "
        f"{len(extracted_tables)}"
    )

    logger.info(
        f"Status mentions: {status_counts}"
    )

    print("\nNBA INJURY REPORT TEXT SAMPLE:\n")

    print(full_text[:3500])

    logger.info(
        "OFFICIAL NBA INJURY SOURCE TEST PASSED"
    )

    return {

        "SOURCE": "OFFICIAL_NBA",

        "STATUS": "SUCCESS",

        "REPORT_URL": latest_url,

        "REPORT_TIMESTAMP_UTC":
            latest["REPORT_TIMESTAMP_UTC"],

        "PDF_LINKS_FOUND": len(report_urls),

        "PDF_PAGES": page_count,

        "EXTRACTED_TABLES":
            len(extracted_tables),

        "STATUS_MENTIONS": status_counts,

        "COLLECTED_AT_UTC": utc_now()

    }


def extract_espn_player_id(athlete):

    candidate_ids = set()

    # Method 01: Direct athlete ID
    direct_id = str(athlete.get("id") or "")

    if direct_id.isdigit():
        candidate_ids.add(direct_id)

    # Method 02: Athlete profile links
    for link in athlete.get("links", []):

        href = link.get("href", "")

        match = re.search(
            r"/nba/player/[^?]*?/id/(\d+)(?:/|$)",
            href
        )

        if match:
            candidate_ids.add(match.group(1))

        # ESPN mobile application athlete ID
        match = re.search(
            r"~a:(\d+)(?:&|$)",
            href
        )

        if match:
            candidate_ids.add(match.group(1))

    # Method 03: Athlete headshot
    headshot = athlete.get("headshot") or {}

    href = headshot.get("href", "")

    match = re.search(
        r"/players/full/(\d+)\.png",
        href
    )

    if match:
        candidate_ids.add(match.group(1))

    # Method 04: Injury reference URL
    notes = athlete.get("notes") or {}

    for item in notes.get("items", []):

        injury = item.get("injury") or {}

        reference = injury.get("$ref", "")

        match = re.search(
            r"/athletes/(\d+)/injuries/",
            reference
        )

        if match:
            candidate_ids.add(match.group(1))

    # Validate consistency
    if len(candidate_ids) == 1:
        return next(iter(candidate_ids))

    if len(candidate_ids) > 1:

        logger.warning(
            f"Conflicting ESPN player IDs for "
            f"{athlete.get('displayName')}: "
            f"{sorted(candidate_ids)}"
        )

    return None


# ==========================================
# TEST 02 - ESPN INJURY API
# ==========================================

def test_espn():

    logger.info("=" * 65)

    logger.info(
        "TEST 02 - ESPN NBA INJURY API"
    )

    logger.info("=" * 65)

    response = request_url(
        ESPN_INJURY_URL
    )

    raw = response.json()

    if not isinstance(raw, dict):

        raise ValueError(
            "Unexpected ESPN response structure"
        )

    save_json(

        raw,

        OUTPUT_DIR
        / "espn_injuries_raw.json"

    )

    logger.info(
        f"Top-level keys: {list(raw.keys())}"
    )

    team_groups = raw.get(
        "injuries"
    )

    if not isinstance(
        team_groups,
        list
    ):

        raise ValueError(
            "ESPN injuries list not found"
        )

    logger.info(
        f"Returned team groups: "
        f"{len(team_groups)}"
    )

    records = []

    collected_at = utc_now()

    for group in team_groups:

        if not isinstance(group, dict):

            raise ValueError(
                "Invalid ESPN team group"
            )

        team = group.get("team") or {}

        team_id = (
            group.get("id")
            or team.get("id")
        )

        team_name = (
            group.get("displayName")
            or team.get("displayName")
        )

        team_abbreviation = (
            group.get("abbreviation")
            or team.get("abbreviation")
        )

        injuries = group.get(
            "injuries",
            []
        )

        if not isinstance(injuries, list):

            raise ValueError(
                "Invalid ESPN injury list"
            )

        for injury in injuries:

            athlete = (
                injury.get("athlete") or {}
            )

            details = (
                injury.get("details") or {}
            )

            injury_type = injury.get(
                "type"
            )

            if isinstance(
                injury_type,
                dict
            ):

                injury_type = (
                    injury_type.get("description")
                    or injury_type.get("name")
                )

            status = injury.get("status")

            if isinstance(status, dict):

                status = (
                    status.get("name")
                    or status.get("description")
                )

            records.append({

                "ESPN_TEAM_ID": team_id,

                "TEAM_NAME": team_name,

                "TEAM_ABBREVIATION":
                    team_abbreviation,

                "ESPN_PLAYER_ID":
                    extract_espn_player_id(athlete),

                "PLAYER_NAME": (
                    athlete.get("displayName")
                    or athlete.get("fullName")
                ),

                "STATUS": status,

                "INJURY_TYPE": injury_type,

                "INJURY_DETAIL":
                    details.get("detail"),

                "BODY_LOCATION":
                    details.get("location"),

                "INJURY_SIDE":
                    details.get("side"),

                "RETURN_DATE":
                    details.get("returnDate"),

                "INJURY_DATE":
                    injury.get("date"),

                "SHORT_COMMENT":
                    injury.get("shortComment"),

                "LONG_COMMENT":
                    injury.get("longComment"),

                "SOURCE": "ESPN",

                "COLLECTED_AT_UTC":
                    collected_at

            })

    columns = [

        "ESPN_TEAM_ID",

        "TEAM_NAME",

        "TEAM_ABBREVIATION",

        "ESPN_PLAYER_ID",

        "PLAYER_NAME",

        "STATUS",

        "INJURY_TYPE",

        "INJURY_DETAIL",

        "BODY_LOCATION",

        "INJURY_SIDE",

        "RETURN_DATE",

        "INJURY_DATE",

        "SHORT_COMMENT",

        "LONG_COMMENT",

        "SOURCE",

        "COLLECTED_AT_UTC"

    ]

    df = pd.DataFrame(
        records,
        columns=columns
    )

    df.to_csv(

        OUTPUT_DIR
        / "espn_injuries_test.csv",

        index=False

    )

    logger.info(
        f"Total injury records: {len(df)}"
    )

    logger.info(
        f"Unique injured players: "
        f"{df['ESPN_PLAYER_ID'].nunique()}"
    )

    logger.info(
        f"Teams with injury records: "
        f"{df['ESPN_TEAM_ID'].nunique()}"
    )

    logger.info(
        f"Missing player IDs: "
        f"{df['ESPN_PLAYER_ID'].isna().sum()}"
    )

    logger.info(
        f"Missing player names: "
        f"{df['PLAYER_NAME'].isna().sum()}"
    )

    logger.info(
        f"Missing statuses: "
        f"{df['STATUS'].isna().sum()}"
    )

    status_counts = {

        str(key): int(value)

        for key, value in

        df["STATUS"].value_counts(
            dropna=False
        ).items()

    }

    print("\nESPN STATUS DISTRIBUTION:\n")

    print(status_counts)

    if not df.empty:

        print("\nESPN INJURY RECORD SAMPLE:\n")

        print(

            df[[

                "ESPN_PLAYER_ID",

                "PLAYER_NAME",

                "TEAM_NAME",

                "STATUS",

                "INJURY_DETAIL"

            ]]

            .head(20)

            .to_string(index=False)

        )

    if df.empty:

        logger.warning(
            "ESPN returned no injury records. "
            "Coverage remains unverified."
        )

        test_status = "EMPTY_RESPONSE"

    elif df[[
        "ESPN_PLAYER_ID",
        "PLAYER_NAME",
        "STATUS"
    ]].isna().any().any():

        logger.warning(
            "ESPN returned incomplete records"
        )

        test_status = "SCHEMA_REVIEW_REQUIRED"

    else:

        test_status = "SUCCESS"

        logger.info(
            "ESPN INJURY SOURCE TEST PASSED"
        )

    return {

        "SOURCE": "ESPN",

        "STATUS": test_status,

        "TEAM_GROUPS": len(team_groups),

        "INJURY_RECORDS": len(df),

        "UNIQUE_PLAYERS": int(
            df["ESPN_PLAYER_ID"].nunique()
        ),

        "STATUS_COUNTS": status_counts,

        "COLLECTED_AT_UTC": collected_at

    }


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    logger.info("=" * 65)

    logger.info(
        "COURTVISION AI - INJURY SOURCE TESTING"
    )

    logger.info("=" * 65)

    results = []

    tests = [

        ("OFFICIAL_NBA", test_official_nba),

        ("ESPN", test_espn)

    ]

    for source, test_function in tests:

        try:

            result = test_function()

        except Exception as error:

            logger.error(
                f"{source} TEST FAILED: {error}"
            )

            result = {

                "SOURCE": source,

                "STATUS": "FAILED",

                "ERROR": str(error),

                "COLLECTED_AT_UTC": utc_now()

            }

        results.append(result)

    successful = sum(

        result["STATUS"] == "SUCCESS"

        for result in results

    )

    summary = {

        "SEASON": SEASON,

        "TOTAL_SOURCES_TESTED": len(tests),

        "SUCCESSFUL_SOURCES": successful,

        "SOURCES_REQUIRING_REVIEW":
            len(tests) - successful,

        "ELAPSED_SECONDS": round(
            time.time() - start_time,
            2
        ),

        "RESULTS": results

    }

    save_json(

        summary,

        OUTPUT_DIR
        / "injury_source_test_summary.json"

    )

    logger.info("=" * 65)

    logger.info(
        "INJURY SOURCE TEST SUMMARY"
    )

    logger.info("=" * 65)

    for result in results:

        logger.info(

            f"{result['SOURCE']}: "

            f"{result['STATUS']}"

        )

    logger.info(
        f"Successful sources: "
        f"{successful}/{len(tests)}"
    )

    logger.info(
        f"Elapsed seconds: "
        f"{summary['ELAPSED_SECONDS']}"
    )

    logger.info(
        f"Output directory: {OUTPUT_DIR}"
    )

    if successful == len(tests):

        logger.info(
            "ALL INJURY SOURCE TESTS PASSED"
        )

    elif successful > 0:

        logger.warning(
            "INJURY SOURCE TESTS PARTIALLY PASSED"
        )

    else:

        logger.error(
            "ALL INJURY SOURCE TESTS FAILED"
        )

    return 0 if successful > 0 else 1


if __name__ == "__main__":

    raise SystemExit(main())

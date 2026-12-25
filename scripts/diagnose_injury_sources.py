
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]

TEST_DIR = (
    ROOT / "data/raw/current_season/injuries/tests"
)

ESPN_FILE = TEST_DIR / "espn_injuries_raw.json"

NBA_TEXT_FILE = (
    TEST_DIR / "latest_nba_injury_report.txt"
)

NBA_TABLE_FILE = (
    TEST_DIR / "nba_injury_extracted_tables.json"
)


def inspect_espn():

    print("\n" + "=" * 65)
    print("ESPN INJURY JSON SCHEMA")
    print("=" * 65)

    with open(
        ESPN_FILE,
        encoding="utf-8"
    ) as file:

        raw = json.load(file)

    print("\nTop-level keys:")
    print(list(raw.keys()))

    groups = raw.get("injuries", [])

    print(f"\nTeam groups: {len(groups)}")

    for group in groups:

        injuries = group.get("injuries", [])

        if not injuries:
            continue

        print("\nTEAM GROUP KEYS:")
        print(list(group.keys()))

        print("\nTEAM METADATA:")

        metadata = {
            key: value
            for key, value in group.items()
            if key != "injuries"
        }

        print(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False
            )
        )

        print("\nFIRST INJURY RECORD:")

        injury = injuries[0]

        print(
            json.dumps(
                injury,
                indent=2,
                ensure_ascii=False
            )
        )

        print("\nATHLETE OBJECT:")

        athlete = injury.get("athlete", {})

        print(
            json.dumps(
                athlete,
                indent=2,
                ensure_ascii=False
            )
        )

        print("\nATHLETE KEYS:")
        print(list(athlete.keys()))

        print("\nPOSSIBLE IDENTIFIER FIELDS:")

        inspect_identifiers(injury)

        break


def inspect_identifiers(
    obj,
    path="record"
):

    if isinstance(obj, dict):

        for key, value in obj.items():

            current_path = f"{path}.{key}"

            if key.lower() in [
                "id",
                "uid",
                "guid",
                "href",
                "$ref",
                "athleteid",
                "playerid"
            ]:

                print(
                    f"{current_path}: {value}"
                )

            inspect_identifiers(
                value,
                current_path
            )

    elif isinstance(obj, list):

        for index, value in enumerate(obj):

            inspect_identifiers(
                value,
                f"{path}[{index}]"
            )


def inspect_nba():

    print("\n" + "=" * 65)
    print("OFFICIAL NBA PDF SCHEMA")
    print("=" * 65)

    text = NBA_TEXT_FILE.read_text(
        encoding="utf-8"
    )

    normalized_text = re.sub(
        r"NOT\s*YET\s*SUBMITTED",
        "NOT YET SUBMITTED",
        text,
        flags=re.IGNORECASE
    )

    statuses = [
        "Out",
        "Doubtful",
        "Questionable",
        "Probable",
        "Available",
        "NOT YET SUBMITTED"
    ]

    print("\nCORRECTED STATUS MENTIONS:")

    for status in statuses:

        count = len(
            re.findall(
                rf"\b{re.escape(status)}\b",
                normalized_text,
                flags=re.IGNORECASE
            )
        )

        print(f"{status}: {count}")

    print("\nNORMALIZED PDF TEXT:")

    print(normalized_text[:5000])

    with open(
        NBA_TABLE_FILE,
        encoding="utf-8"
    ) as file:

        tables = json.load(file)

    print(f"\nExtracted tables: {len(tables)}")

    for table in tables:

        print("\nPAGE:", table.get("PAGE"))

        print("TABLE:", table.get("TABLE"))

        rows = table.get("ROWS", [])

        print("TOTAL ROWS:", len(rows))

        print("\nFIRST 15 ROWS:")

        for row in rows[:15]:

            print(row)


def main():

    print("=" * 65)
    print("COURTVISION AI - INJURY SCHEMA DIAGNOSTICS")
    print("=" * 65)

    inspect_espn()

    inspect_nba()

    print("\n" + "=" * 65)
    print("INJURY SCHEMA DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    main()

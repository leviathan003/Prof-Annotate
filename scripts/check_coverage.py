"""
scripts/check_coverage.py
CI coverage gate (plan, testing strategy): line coverage of
profannotate/core and profannotate/utils must stay at or above 70%, and of
profannotate/ui at or above 40%. A single --cov-fail-under can only gate the
total, so this reads coverage.py's JSON report and checks each area.

    pytest --cov=profannotate --cov-report=json
    python scripts/check_coverage.py coverage.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FLOORS = {"core": 70.0, "utils": 70.0, "ui": 40.0}


def area_of(path: str) -> str | None:
    parts = Path(path).as_posix().split("/")
    if len(parts) >= 3 and parts[0] == "profannotate" and parts[1] in FLOORS:
        return parts[1]
    return None


def main(report: str) -> int:
    files = json.loads(Path(report).read_text(encoding="utf-8"))["files"]
    totals: dict[str, list[int]] = {area: [0, 0] for area in FLOORS}
    for path, data in files.items():
        area = area_of(path)
        if area is None:
            continue
        summary = data["summary"]
        totals[area][0] += summary["num_statements"]
        totals[area][1] += summary["covered_lines"]
    failed = False
    for area, (stmts, covered) in totals.items():
        pct = 100.0 * covered / stmts if stmts else 100.0
        ok = pct >= FLOORS[area]
        failed |= not ok
        print(f"{'ok  ' if ok else 'FAIL'} profannotate/{area}: {pct:.1f}% (floor {FLOORS[area]:.0f}%)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "coverage.json"))

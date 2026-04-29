"""Deterministic CSV writer for atlas.csv."""
import csv
from pathlib import Path
from .atlas import ATLAS_COLUMNS


def write_atlas_rows(rows: list[dict], path: Path) -> None:
    sorted_rows = sorted(rows, key=lambda r: (
        r["review_id"], r["analysis_group"], r["analysis_number"],
        # NaN-safe subgroup ordering
        float("inf") if r["subgroup_number"] != r["subgroup_number"] else r["subgroup_number"],
    ))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ATLAS_COLUMNS), extrasaction="raise")
        w.writeheader()
        for r in sorted_rows:
            w.writerow(r)

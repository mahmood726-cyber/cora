"""Pairwise70 loader. Schema (verified 2026-04-29 against CD000028_pub4):
  Analysis.group, Analysis.number, Analysis.name, Subgroup, Subgroup.number,
  Applicability, Study, Study.year,
  GIV.Mean, GIV.SE,
  Experimental.mean, Experimental.SD, Experimental.cases, Experimental.N,
  Control.mean, Control.SD, Control.cases, Control.N,
  O.E, Variance, Weight, Mean, CI.start, CI.end, Footnotes,
  review_url, review_doi
"""
from pathlib import Path
import pyreadr
import pandas as pd
from .paths import resolve_pairwise70_root

REQUIRED_COLS = (
    "Analysis.group", "Analysis.number", "Analysis.name",
    "Subgroup.number", "Study", "Study.year",
    "Experimental.cases", "Experimental.N",
    "Control.cases", "Control.N",
    "GIV.Mean", "GIV.SE",
    "Experimental.mean", "Experimental.SD",
    "Control.mean", "Control.SD",
)


def list_review_ids() -> list[str]:
    """Return sorted Cochrane review IDs (e.g. 'CD000028_pub4') discovered as *_data.rda."""
    root = resolve_pairwise70_root()
    return sorted(p.stem.replace("_data", "") for p in root.glob("*_data.rda"))


def load_review(review_id: str) -> pd.DataFrame:
    """Load one Cochrane review's per-study rows from .rda. Fail closed
    on missing file or schema drift (per lessons.md confident-tone rule)."""
    root = resolve_pairwise70_root()
    path = root / f"{review_id}_data.rda"
    if not path.exists():
        raise FileNotFoundError(f"Pairwise70 review file not found: {path}")
    result = pyreadr.read_r(str(path))
    frames = list(result.values())
    if len(frames) != 1:
        raise ValueError(f"{review_id}: expected 1 data frame in .rda, got {len(frames)}")
    df = frames[0]
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise KeyError(f"{review_id}: schema drift — missing columns {missing}")
    return df

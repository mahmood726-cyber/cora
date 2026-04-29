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
from .paths import resolve_pairwise70_root


def list_review_ids() -> list[str]:
    """Return sorted Cochrane review IDs (e.g. 'CD000028_pub4') discovered as *_data.rda."""
    root = resolve_pairwise70_root()
    return sorted(p.stem.replace("_data", "") for p in root.glob("*_data.rda"))

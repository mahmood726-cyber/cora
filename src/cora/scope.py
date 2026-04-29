"""Scope filtering for CoRA. §4 of spec.

A Pairwise70 row group is a single MA (one Analysis.group + Analysis.number
+ Subgroup.number triple). is_binary_ma classifies whether the analysis is
binary-outcome-shaped: cases/N populated, mean/SD not.
"""
from dataclasses import dataclass
from typing import Iterator
import numpy as np
import pandas as pd

MIN_STUDIES_BINARY = 3


@dataclass(frozen=True)
class AnalysisKey:
    analysis_group: int
    analysis_number: int
    subgroup_number: float  # NaN for overall

    @classmethod
    def from_row(cls, row) -> "AnalysisKey":
        return cls(
            int(row["Analysis.group"]),
            int(row["Analysis.number"]),
            float(row["Subgroup.number"]) if pd.notna(row["Subgroup.number"]) else float("nan"),
        )


def is_binary_ma(rows: pd.DataFrame) -> bool:
    """Return True if `rows` (all from one MA) look binary-shaped.

    Raises ValueError if cases > N (data integrity failure).
    Returns False if fewer than MIN_STUDIES_BINARY rows have complete binary data,
    or if any continuous columns (mean/SD) are populated.
    """
    binary_cols = ["Experimental.cases", "Experimental.N", "Control.cases", "Control.N"]
    cont_cols = ["Experimental.mean", "Experimental.SD", "Control.mean", "Control.SD"]

    binary_complete = rows[binary_cols].notna().all(axis=1)

    if binary_complete.sum() < MIN_STUDIES_BINARY:
        return False

    if rows[cont_cols].notna().any().any():
        return False

    bad = rows[
        binary_complete
        & (
            (rows["Experimental.cases"] > rows["Experimental.N"])
            | (rows["Control.cases"] > rows["Control.N"])
        )
    ]
    if len(bad) > 0:
        raise ValueError(f"cases > N in {len(bad)} row(s); data integrity failure")

    return True


def baseline_risk_sd(rows: pd.DataFrame) -> float:
    """Sample SD (ddof=1) of per-study control-arm baseline risk (cases/N).

    Caller must pass rows from one MA. Drops rows missing Control.cases or N.
    Returns NaN if fewer than 2 valid rows.
    """
    valid = rows.dropna(subset=["Control.cases", "Control.N"])
    if len(valid) < 2:
        return float("nan")
    risks = valid["Control.cases"].astype(float) / valid["Control.N"].astype(float)
    return float(np.std(risks, ddof=1))


@dataclass(frozen=True)
class MaSlice:
    key: AnalysisKey
    rows: pd.DataFrame
    review_id: str = ""


def iter_ma_slices(review_df: pd.DataFrame, review_id: str = "") -> Iterator[MaSlice]:
    """Yield one MaSlice per unique (Analysis.group, Analysis.number, Subgroup.number) key."""
    grp_cols = ["Analysis.group", "Analysis.number", "Subgroup.number"]
    for keys, rows in review_df.groupby(grp_cols, dropna=False):
        ag, an, sn = keys
        ak = AnalysisKey(int(ag), int(an), float(sn) if pd.notna(sn) else float("nan"))
        yield MaSlice(key=ak, rows=rows.reset_index(drop=True), review_id=review_id)


@dataclass(frozen=True)
class Scope:
    min_baseline_risk_sd: float = 0.1

    def classify(self, rows: pd.DataFrame) -> str:
        """Return 'primary' | 'sensitivity' | 'out'."""
        try:
            if not is_binary_ma(rows):
                return "out"
        except ValueError:
            return "out"
        sd = baseline_risk_sd(rows)
        if pd.isna(sd):
            return "out"
        return "primary" if sd > self.min_baseline_risk_sd else "sensitivity"

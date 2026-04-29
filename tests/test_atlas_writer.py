from pathlib import Path
import pandas as pd
from cora.atlas_writer import write_atlas_rows
from cora.atlas import ATLAS_COLUMNS


def test_write_atlas_rows_writes_locked_header_and_sorts():
    rows = [
        {**{c: None for c in ATLAS_COLUMNS},
         "review_id": "CD000200_pub1", "analysis_group": 1,
         "analysis_number": 2, "subgroup_number": float("nan"),
         "k": 4, "baseline_risk_sd": 0.15, "scope_class": "primary",
         "sign_flip": False, "decision_flip": True,
         "ci_non_overlap": False, "magnitude_divergence": True},
        {**{c: None for c in ATLAS_COLUMNS},
         "review_id": "CD000028_pub4", "analysis_group": 1,
         "analysis_number": 1, "subgroup_number": float("nan"),
         "k": 3, "baseline_risk_sd": 0.08, "scope_class": "sensitivity",
         "sign_flip": False, "decision_flip": False,
         "ci_non_overlap": False, "magnitude_divergence": False},
    ]
    out = Path("outputs/atlas_test.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_atlas_rows(rows, out)
    df = pd.read_csv(out)
    assert list(df.columns) == list(ATLAS_COLUMNS)
    # CD000028 should sort before CD000200
    assert df.iloc[0]["review_id"] == "CD000028_pub4"
    assert df.iloc[1]["review_id"] == "CD000200_pub1"
    out.unlink()

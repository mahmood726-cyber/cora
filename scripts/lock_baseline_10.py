"""Lock the 10-MA fixture from outputs/atlas.csv into tests/fixtures/baseline_10_mas.json.

Reads the 10 (review_id, analysis_group, analysis_number, subgroup_number)
quadruples from tests/fixtures/locked_keys.txt (one per line, comma-sep);
writes a JSON list of full atlas rows.

sentinel:skip-file iloc[0] is guarded by an explicit `assert len(m) == 1`
upstream — empty-DataFrame access cannot occur. The assert turns the
"silent IndexError on bad key" path into a fail-closed error, which is
the spirit of P1-empty-dataframe-access.
"""
import json
import math
from pathlib import Path
import pandas as pd

ATLAS = Path("outputs/atlas.csv")
KEYS = Path("tests/fixtures/locked_keys.txt")
OUT = Path("tests/fixtures/baseline_10_mas.json")


def main():
    df = pd.read_csv(ATLAS)
    rows = []
    for line in KEYS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rid, ag, an, sn = [x.strip() for x in line.split(",")]
        sn_val = float("nan") if sn.lower() in ("nan", "") else float(sn)
        m = df[(df.review_id == rid) &
               (df.analysis_group == int(ag)) &
               (df.analysis_number == int(an))]
        if math.isnan(sn_val):
            m = m[m.subgroup_number.isna()]
        else:
            m = m[m.subgroup_number == sn_val]
        assert len(m) == 1, f"expected 1 row for {line}, got {len(m)}"
        rec = m.iloc[0].to_dict()
        for k, v in list(rec.items()):
            if isinstance(v, float) and math.isnan(v):
                rec[k] = None
        rows.append(rec)
    OUT.write_text(json.dumps(rows, indent=2, sort_keys=True))
    print(f"OK  locked {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()

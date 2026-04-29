"""CLI: `python -m cora scope-baseline` writes outputs/scope_baseline.json.

Counts Pairwise70 MAs by scope class. This is the artefact preregistration
locks against (spec §14 #1).
"""
import json
import sys
from pathlib import Path
from .io.pairwise70_loader import list_review_ids, load_review
from .scope import Scope, iter_ma_slices

OUT = Path("outputs/scope_baseline.json")


def main(argv):
    if len(argv) < 2 or argv[1] != "scope-baseline":
        print("usage: python -m cora scope-baseline", file=sys.stderr)
        sys.exit(2)
    s = Scope(min_baseline_risk_sd=0.1)
    counts = {"primary": 0, "sensitivity": 0, "out": 0}
    review_ids = list_review_ids()
    for rid in review_ids:
        try:
            df = load_review(rid)
        except Exception as e:
            print(f"WARN  {rid}: {e}", file=sys.stderr)
            continue
        for ma in iter_ma_slices(df, rid):
            counts[s.classify(ma.rows)] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"reviews_processed": len(review_ids), "ma_counts": counts,
                               "min_baseline_risk_sd": s.min_baseline_risk_sd}, indent=2))
    print(f"OK  wrote {OUT}: {counts}")


if __name__ == "__main__":
    main(sys.argv)

"""CLI for CoRA. Subcommands:
  scope-baseline   Write outputs/scope_baseline.json (Task 8 output).
  build-atlas      Write outputs/atlas.csv (Task 22 output).
"""
import json
import sys
from pathlib import Path
from .io.pairwise70_loader import list_review_ids, load_review
from .scope import Scope, iter_ma_slices
from .atlas import analyze_ma
from .atlas_writer import write_atlas_rows

OUT_DIR = Path("outputs")


def _scope_baseline():
    s = Scope(min_baseline_risk_sd=0.1)
    counts = {"primary": 0, "sensitivity": 0, "out": 0}
    review_ids = list_review_ids()
    for rid in review_ids:
        try:
            df = load_review(rid)
        except Exception as e:
            print(f"WARN  {rid}: {e}", file=sys.stderr); continue
        for ma in iter_ma_slices(df, rid):
            counts[s.classify(ma.rows)] += 1
    out = OUT_DIR / "scope_baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"reviews_processed": len(review_ids),
                               "ma_counts": counts,
                               "min_baseline_risk_sd": s.min_baseline_risk_sd}, indent=2))
    print(f"OK  wrote {out}: {counts}")


def _build_atlas(limit_reviews: int | None = None):
    s = Scope(min_baseline_risk_sd=0.1)
    review_ids = list_review_ids()
    if limit_reviews:
        review_ids = review_ids[:limit_reviews]
    rows = []
    for i, rid in enumerate(review_ids):
        try:
            df = load_review(rid)
        except Exception as e:
            print(f"WARN  {rid}: {e}", file=sys.stderr); continue
        for ma in iter_ma_slices(df, rid):
            cls = s.classify(ma.rows)
            if cls == "out":
                continue
            try:
                rows.append(analyze_ma(ma, scope_class=cls))
            except Exception as e:
                print(f"WARN  {rid} {ma.key}: {e}", file=sys.stderr)
        if (i+1) % 25 == 0:
            print(f"…  {i+1}/{len(review_ids)} reviews processed; rows so far: {len(rows)}")
    out = OUT_DIR / "atlas.csv"
    write_atlas_rows(rows, out)
    print(f"OK  wrote {out}: {len(rows)} rows")


def main(argv):
    if len(argv) < 2:
        print("usage: python -m cora <scope-baseline|build-atlas> [--limit N]", file=sys.stderr); sys.exit(2)
    cmd = argv[1]
    if cmd == "scope-baseline":
        _scope_baseline()
    elif cmd == "build-atlas":
        limit = None
        if "--limit" in argv:
            limit = int(argv[argv.index("--limit") + 1])
        _build_atlas(limit_reviews=limit)
    else:
        print(f"unknown subcommand: {cmd}", file=sys.stderr); sys.exit(2)


if __name__ == "__main__":
    main(sys.argv)

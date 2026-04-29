"""Propose the 10 numerical-baseline witness MAs from outputs/atlas.csv.

Selection criteria documented in tests/fixtures/baseline_selection.md.
Output: prints proposal table; user reviews + locks manually before Task 24.

The Plan-1 witness contract is about catching NUMERICAL REGRESSION (drift in
Tier (i)/(ii)/flip outputs), not about telling the headline-flip story. So
the 10 MAs are chosen to span the natural distribution of CoRA outputs:

  5 'stable-large': largest k, smallest |log(pooled) - log(causal)|.
                    Exercise the converged-RE-pooling path with negligible drift.
  5 'divergent-large': largest k, largest |log(pooled) - log(causal)|.
                       Exercise the case where Tier (ii) departs from pooled-IV
                       (regardless of whether decision_flip happens to fire).

Both groups require k >= 6. If the atlas lacks 5 candidates for either group
(e.g. partial atlas, tiny sample), the script reports what it has and the
fixture is locked smaller — the regression test still works.
"""
import math
import pandas as pd
from pathlib import Path

ATLAS = Path("outputs/atlas.csv")


def main():
    df = pd.read_csv(ATLAS)
    df = df[df.k >= 6].copy()
    df["mag_div"] = (df.tier_ii_marginal_or.apply(math.log)
                     - df.pooled_iv_or.apply(math.log)).abs()

    stable = df.sort_values(["mag_div", "k"], ascending=[True, False]).head(5)
    divergent = df.sort_values(["mag_div", "k"], ascending=[False, False]).head(5)

    out = pd.concat([stable.assign(witness_role="stable"),
                     divergent.assign(witness_role="divergent")])
    print(out[["review_id", "analysis_group", "analysis_number", "subgroup_number",
               "k", "baseline_risk_sd", "tier_i_implied_or", "tier_ii_marginal_or",
               "pooled_iv_or", "mag_div", "decision_flip", "sign_flip",
               "witness_role"]].to_string())


if __name__ == "__main__":
    main()

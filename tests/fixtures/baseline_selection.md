# 10-MA Numerical Baseline Witness Contract

Spec §10 / §15. These 10 MAs lock the engine's Tier (i) + Tier (ii) +
flip outputs bit-exact at every CoRA release tag. Drift = release blocker.

## Selection rule (revised at T23 from real-data experience)

Plan-1 originally specified "5 expected-flip + 5 expected-stable". When the
50-review smoke atlas was generated (224 atlas rows), only 1 of 224 MAs had
`decision_flip == True` and 0 had `sign_flip == True` — both at small k.
Decision flips are rare and small-k-dominated in this sample, so the
"5 expected-flip" criterion can't be satisfied at this atlas size.

**Revised criterion (still serves the regression-detection contract):**

The 10 MAs span the natural distribution of CoRA outputs at k≥6, locking the
engine on both ends of the divergence spectrum:

- **5 stable:** smallest `|log(pooled_iv_or) − log(tier_ii_marginal_or)|`,
  tie-broken by largest k. Exercise the converged-RE-pooling path with
  negligible Tier (i) ↔ Tier (ii) drift.
- **5 divergent:** largest `|log(pooled_iv_or) − log(tier_ii_marginal_or)|`,
  tie-broken by largest k. Exercise the case where Tier (ii) g-formula
  departs from pooled-IV — the headline "causally misleading" mechanism
  even when decision_flip happens not to fire (because CIs may still
  overlap null).

This criterion does NOT depend on `decision_flip` or `sign_flip` firing in
the sample atlas — those become headline numbers only at full Pairwise70
scale (Plan 3). The witness contract is about **numerical drift detection**,
not headline narrative.

## Locked picks (from 50-review smoke atlas, run 2026-04-29)

| review_id      | analysis_group | analysis_number | subgroup_number | k  | mag_div | role      |
|----------------|----------------|-----------------|-----------------|----|---------|-----------|
| CD002118_pub7  | 5              | 4               | 1.0             |  8 | 0.00007 | stable    |
| CD002042_pub6  | 1              | 30              | NaN             | 14 | 0.00041 | stable    |
| CD002118_pub7  | 5              | 3               | 1.0             | 19 | 0.00056 | stable    |
| CD002042_pub6  | 1              | 7               | 2.0             | 16 | 0.00106 | stable    |
| CD002118_pub7  | 5              | 3               | 3.0             |  6 | 0.00107 | stable    |
| CD002042_pub6  | 1              | 4               | 2.0             | 20 | 1.307   | divergent |
| CD002042_pub6  | 1              | 2               | 3.0             | 12 | 1.297   | divergent |
| CD002042_pub6  | 1              | 2               | 4.0             |  8 | 1.168   | divergent |
| CD002042_pub6  | 1              | 3               | 1.0             | 34 | 1.120   | divergent |
| CD002122_pub3  | 5              | 7               | 3.0             |  6 | 1.106   | divergent |

mag_div = `|log(pooled_iv_or) − log(tier_ii_marginal_or)|`.

A mag_div of ~1.3 corresponds to a ~3.7× difference between the pooled-IV OR
and the Tier (ii) g-formula marginal OR — a substantial divergence even
though the decision-flip CI test does not fire on these particular cases.

## Plan-1 partial-atlas note

Initial proposal generated from the first 50 Pairwise70 reviews
(`python -m cora build-atlas --limit 50`) for execution-time reasons
(full 595-review build ≈ 50 minutes; 50-review build ≈ 4 minutes).
A future full-atlas re-run may surface stronger witness candidates —
particularly higher-k divergent cases — and the locked picks may be
refreshed in a future minor release with a corresponding fixture update
and CHANGELOG note.

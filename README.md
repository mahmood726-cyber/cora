# CoRA — Causal Reproduction Atlas

The fifth Pairwise70 atlas. Quantifies how often Cochrane binary-outcome
meta-analyses report a pooled inverse-variance effect estimate that
disagrees in direction, decision, or magnitude with the average causal
effect, using a three-tier causal-estimand hierarchy.

**Status:** Plan 1 (engine) shipping at `v0.1.0-engine`. Plans 2 (validation γ→β→α)
and 3 (dashboard + paper + E156) follow.

**Spec:** [`docs/superpowers/specs/2026-04-29-cora-design.md`](docs/superpowers/specs/2026-04-29-cora-design.md)
**Plan:** [`docs/superpowers/plans/2026-04-29-cora-engine.md`](docs/superpowers/plans/2026-04-29-cora-engine.md)

## Quick start

```bash
pip install -e .[dev]
python scripts/preflight.py            # verify Pairwise70 + R + py deps
python -m cora scope-baseline          # writes outputs/scope_baseline.json
python -m cora build-atlas             # writes outputs/atlas.csv (full ≈ 50 min)
python -m cora build-atlas --limit 50  # writes outputs/atlas.csv (≈ 4 min)
pytest -q                              # full test suite (41 tests at v0.1.0-engine)
```

## Sibling atlases

- [repro-floor-atlas](https://github.com/mahmood726-cyber/repro-floor-atlas) — numerical reproducibility
- [pi-atlas](https://github.com/mahmood726-cyber/pi-atlas) — PI calibration
- [responder-floor-atlas](https://github.com/mahmood726-cyber/responder-floor-atlas) — empirical MID ratios
- [cochrane-modern-re](https://github.com/mahmood726-cyber/cochrane-modern-re) — DL→REML+HKSJ flip rate

## Cited as technique-prior

- [nur-cardiorenal-poc (NUR-PCE)](https://github.com/mahmood726-cyber/nur-cardiorenal-poc) — single-drug patient-conditional posterior

## Layout

```
src/cora/                # package
  scope.py               # binary + SD>0.1 filter, Scope.classify, MaSlice, AnalysisKey
  tier_i.py              # pooled risk-difference (lower bound)
  tier_ii.py             # g-formula on empirical baseline-risk dist (PRIMARY)
  tier_iii.py            # transportable target ATE (skeleton in Plan 1)
  flips.py               # 4-rung causally-misleading hierarchy
  atlas.py               # per-MA orchestrator + ATLAS_COLUMNS schema lock (33 cols)
  atlas_writer.py        # deterministic CSV writer
  __main__.py            # CLI: scope-baseline, build-atlas
  io/                    # Pairwise70 loader + path resolver
tests/                   # pytest suite (41 tests at v0.1.0-engine)
  fixtures/              # 10-MA bit-exact numerical witness contract (locked)
scripts/                 # preflight + R cross-validation + propose/lock helpers
outputs/                 # atlas.csv + scope_baseline.json (gitignored)
docs/superpowers/        # spec + plans
```

## Test contract

- 10-MA bit-exact numerical witness fixture (`tests/fixtures/baseline_10_mas.json`) at `abs_tol = 1e-9`
- R cross-validation of Tier (i) RD pooling against `meta::metabin(sm='RD', method='Inverse', method.tau='DL')` at `abs_tol = 1e-6` (observed agreement ≈ 1e-17)
- Sentinel pre-push hook installed; 0 BLOCK at every release tag
- Smoke test, schema-drift fail-closed, integrity (cases ≤ N), zero-cell-only-when-zero, seeded bootstrap reproducibility, schema-lock contract

## Citation

Crossref DOI minted at v1.0.0 release (Plan 3).

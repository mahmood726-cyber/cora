# Changelog

All notable changes to CoRA. Format: Keep a Changelog. Versioning: SemVer-ish
with atlas conventions (`v0.x.y` = development, `v1.0.0` = first release).

## [Unreleased]

## [0.1.0-engine] - 2026-04-29

First shippable engine. 27 plan tasks complete; 41 tests passing; Sentinel 0 BLOCK.

### Added

- **Plan 1 engine** (T0–T27):
  - `cora.io.paths.resolve_pairwise70_root` — env-var-priority candidate-root discovery; fail-closed on absence.
  - `cora.io.pairwise70_loader` — `list_review_ids()` and `load_review(review_id)` with REQUIRED_COLS schema-drift fail-closed.
  - `cora.scope` — `is_binary_ma`, `baseline_risk_sd`, `iter_ma_slices`, `Scope.classify` returning `primary | sensitivity | out`. `MaSlice` and `AnalysisKey` dataclasses.
  - `cora.tier_i` — `pool_rd` (DerSimonian-Laird RD pooling, validated bit-exact against `meta::metabin`); `implied_or_at_baseline`, `pool_rd_with_or`.
  - `cora.tier_ii` — `empirical_baseline_distribution`, `per_study_log_or` (zero-cell +0.5 only-if-zero), `pool_log_or`, `gformula_marginal_or`, `gformula_marginal_or_with_ci` (seeded parametric bootstrap).
  - `cora.tier_iii` — Plan-1 skeleton: returns `{transportable_or: None, mapping_flag: 'unmapped'}` per row. Plan 2 wires IHME mapping.
  - `cora.flips` — `sign_flip` (a), `decision_flip` (b PRIMARY), `ci_non_overlap` (c), `magnitude_divergence` (d), `compute_flips` aggregator, `FlipResult` frozen dataclass.
  - `cora.atlas` — `analyze_ma` orchestrator, `ATLAS_COLUMNS` (33-column frozen tuple).
  - `cora.atlas_writer.write_atlas_rows` — deterministic CSV writer.
  - CLI: `python -m cora scope-baseline`, `python -m cora build-atlas [--limit N]`.
- **Numerical witness contract** (T23–T25): 10-MA bit-exact regression fixture (5 stable + 5 divergent by `|log(pooled) - log(tier_ii)|`); `abs_tol = 1e-9`.
- **Tooling:** `scripts/preflight.py`, `scripts/xvalidate_tier_i.R`, `scripts/propose_baseline_10.py`, `scripts/lock_baseline_10.py`.
- Sentinel pre-push hook installed; 0 BLOCK policy.

### First-data preview (50-review smoke atlas)

- 50 reviews → 224 atlas rows.
- 1 of 224 (0.45%) had `decision_flip == True`; 0 had `sign_flip`.
- Magnitude divergence is the dominant divergence rung at this sample size — top divergent MAs show ~3.7× ratio difference between pooled-IV and Tier (ii) marginal OR.
- Decision-flip and sign-flip rates may climb at full Pairwise70 scale (Plan 3).

### Known limitations / follow-ups

- T21 commit message body says "37-column" but the actual `ATLAS_COLUMNS` count is 33. The schema-lock test asserts exact column-set equality, so the discrepancy is cosmetic; will be reconciled in a future minor release.
- Tier (iii) returns `mapping_flag='unmapped'` for every MA — full IHME enrichment is a Plan 2 deliverable.
- The 10-MA numerical witness was selected from a 50-review smoke atlas (full 595-review build is ~50 min). A future fixture refresh from a fuller atlas may surface higher-k divergent candidates.

### Deferred to Plan 2

- Tier (iii) IHME mapping enrichment.
- γ simulation validation panel.
- β IPD-subset validation panel.
- α AACT forward-validation panel (HEADLINE empirical falsification).

### Deferred to Plan 3

- `dashboard.html` (filterable Pages-hosted browser).
- Nature Medicine paper draft.
- E156 Methods Note (Synthēsis workbook entry).
- Crossref DOI mint at v1.0.0.

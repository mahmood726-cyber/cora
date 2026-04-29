# Causal Reproduction Atlas (CoRA) — Design Spec v0.1.0

**Status:** design lock (brainstorm-approved 2026-04-29). Plan and code do not yet exist.
**Project root:** `C:\Projects\cora\`
**Position:** fifth Pairwise70 atlas, sibling to repro-floor-atlas / pi-atlas / responder-floor-atlas / cochrane-modern-re.

---

## 1. One-line summary

Quantify how often Cochrane binary-outcome meta-analyses report a pooled inverse-variance effect estimate that disagrees in direction, decision, or magnitude with the average causal effect, using a three-tier causal-estimand hierarchy validated empirically against post-publication trials in AACT.

## 2. Motivation

- **arXiv:2505.20168** (logged in `advanced-stats.md`): pooled logOR/logRR is a causal contrast only under collapsibility. With baseline-risk SD across studies > 0.1, the pooled OR can flip sign relative to the average causal effect.
- **NUR-PCE** (`C:\Projects\nur-cardiorenal-poc\`) proved the patient-conditional posterior wins calibration 100% vs pooled-FE 60% on held-out FINEARTS (one drug).
- No portfolio-scale audit of how often the pooled-IV paradigm misleads exists. CoRA fills exactly that quadrant.
- The empty quadrant is **Pairwise70 × binary outcomes × pooled-IV-vs-causal-estimand × atlas form**. Verified empty 2026-04-29 by inspection of `meta-paradigm-shift`, `causal`, `hybrid-causal`, `nur-cardiorenal-poc`, `CausalFusion`, `PatientMA`, `TargetTrialMA`.

## 3. Position in the atlas family

- Sibling, not module of, every other atlas.
- Cites **NUR-PCE** as technique-demonstration prior (single-drug POC).
- Cites **meta-paradigm-shift** as a sister Pairwise70 effort exploring a *different* replacement direction (TDA / DP clustering / entropy ranking; CoRA compares pooling against a causal target rather than discarding pooling outright).
- Independent versioning, independent repo, independent submission.

## 4. Scope

**Primary subset (drives the headline):** Pairwise70 binary-outcome MAs with control-arm baseline-risk SD across studies > 0.1. Estimated 1,200–2,000 MAs (exact count from empirical Pairwise70 pull, recorded as a `scope_count` baseline).

**Sensitivity tier:** all Pairwise70 binary-outcome MAs (~3,500–4,500 estimated). Same pipeline, same outputs, lower SD threshold = 0. Reported in appendix to prove the headline isn't an artefact of the SD filter.

**Out of scope (separate atlases later):** continuous-outcome MAs (SMD is collapsible — no problem to audit), NMAs (different machinery), DTA (different machinery), time-to-event MAs (HR collapsibility partially addressed by Cox stratification), living MAs (CoRA is a snapshot).

## 5. Causal-estimand hierarchy (the comparator stack)

| Tier | Method | Role | Assumption load |
|---|---|---|---|
| (i) | Pooled risk-difference | Lower bound — collapsible, recovers average causal RD without Simpson's-paradox risk | Lowest. Same data, different scale. |
| (ii) | g-formula on empirical baseline-risk distribution | **PRIMARY**. Per-study counterfactual outcomes; pool risks separately; back-transform to marginal OR/RR on population-average baseline | Independence of treatment effect and baseline risk *within* studies |
| (iii) | Transportable target-population ATE | Upper bound — target = IHME-derived baseline risk for the condition. Uses `D:\Projects\ihme-data-lakehouse` | Target-population identifiability |
| (iv) | Patient-conditional NUR-PCE-style posterior | Worked exemplar in §6 of the paper — one CoRA row recast as a single-MA case study. Not run portfolio-wide. | Highest |

The atlas reports all three tiers (i, ii, iii) per MA. Where (i), (ii), (iii) agree on direction and pooled-IV disagrees, the flip is definitive. Where the three tiers disagree among themselves, that's a finding too — it means the causal estimand itself is sensitive to the framing, which is a separate row-level flag.

## 6. Headline definition: "causally misleading"

Reported as a four-rung hierarchy (most stringent first):

| Rung | Definition | Role |
|---|---|---|
| (a) Sign flip | Pooled-IV point estimate and Tier-(ii) causal point estimate point in opposite directions | Lead shock in the introduction |
| (b) Decision flip | Pooled-IV 95% CI crosses null and Tier-(ii) causal 95% CI does not, or vice versa | **PRIMARY ABSTRACT NUMBER** |
| (c) CI non-overlap | Tier-(ii) causal 95% CI excludes pooled-IV point estimate, or vice versa | Appendix robustness |
| (d) Magnitude divergence | \|log(pooled) − log(Tier-ii causal)\| > 0.10 | Appendix robustness |

All four are computed per MA and stored in `atlas.csv`. The dashboard supports filtering by any rung. **Rung (b) Decision flip is the single number that goes in the abstract.**

## 7. Validation strategy: γ → β → α stacked

| Stage | Method | Role |
|---|---|---|
| γ | Simulation. Synthetic data with known causal ATE, varying baseline-risk SD ∈ {0.05, 0.10, 0.20, 0.30}. Show Tier-(ii) recovers truth where pooled-IV does not. | Mandatory methods-paper validation |
| β | IPD-subset comparison. For Cochrane MAs with IPD-MA companion publications, compute IPD-derived ATE as ground truth; compare pooled-IV-on-AD and CoRA-Tier-(ii)-on-AD against IPD-truth. Generalises NUR-PCE's finerenone result | Mid-strength real-data validation |
| α | **HEADLINE EMPIRICAL FALSIFICATION**. For each MA with post-publication trials in `D:\AACT-storage` matching same intervention + outcome + population, predict next-trial result from pooled-IV vs CoRA-Tier-(ii); compare both predictions to actually-observed next-trial result; report which lands closer | Decisive empirical evidence |

α is the panel that lifts the paper to Nature Medicine. β generalises NUR-PCE. γ is mandatory infrastructure.

## 8. Architecture

```
Pairwise70 (C:\Projects\Pairwise70\)
    |
    | scope_filter (binary + control-arm risk + SD>0.1)
    v
cora.scope.MaScope  ----> scope_baseline.json (frozen)
    |
    +-- cora.tier_i.RiskDifferencePool       ---+
    +-- cora.tier_ii.GFormulaEmpirical (PRIMARY)+--> per-MA estimate triple
    +-- cora.tier_iii.TransportableATE       ---+
    |       (IHME mapping via D:\Projects\ihme-data-lakehouse)
    |
    +-- cora.flips.compute_four_rungs           --> atlas.csv row
    |
    +-- cora.validate.gamma_simulation          --> validation_gamma.json
    +-- cora.validate.beta_ipd                  --> validation_beta.csv
    +-- cora.validate.alpha_aact                --> validation_alpha.csv
            (AACT linkage via D:\AACT-storage; reuses DossierGap URL discovery + semantic scoring)
    |
    v
atlas.csv  --> dashboard.html (Pages-hosted, filterable, decision-flip headline)
            --> paper/ (Nature Medicine draft)
            --> E156 Methods Note (Synthēsis workbook entry)
```

## 9. Repo layout

```
C:\Projects\cora\
    cora\                          # Python package
        __init__.py
        scope.py                   # MA filtering + baseline-risk SD computation
        tier_i.py                  # pooled risk-difference
        tier_ii.py                 # g-formula on empirical baseline-risk
        tier_iii.py                # transportable target-population ATE
        flips.py                   # the four-rung "causally misleading" hierarchy
        aact_link.py               # AACT post-publication trial linkage
        ipd_link.py                # IPD-MA companion publication linkage
        validate\
            gamma_simulation.py
            beta_ipd.py
            alpha_aact.py
        io\
            pairwise70_loader.py   # reads C:\Projects\Pairwise70\data
            ihme_loader.py         # reads D:\Projects\ihme-data-lakehouse
            aact_loader.py         # reads D:\AACT-storage
    tests\                         # pytest suite (target ≥ 100 tests)
        fixtures\                  # 10 numerical-baseline MAs locked bit-exact
    outputs\
        atlas.csv                  # one row per MA
        scope_baseline.json
        validation_gamma.json
        validation_beta.csv
        validation_alpha.csv
        dashboard.html
    docs\
        superpowers\specs\         # this file
        E156-PROTOCOL.md           # Synthēsis Methods Note draft
        preregistration.md         # locked before α is computed
    paper\
        nature-medicine-draft.md
        figures\
    pytest.ini
    pyproject.toml
    README.md
    CHANGELOG.md
    .gitignore
    .github\workflows\             # CI: pytest + Sentinel scan
```

## 10. Test contract

- **Numerical-baseline witness contract:** 10 hand-verified Pairwise70 MAs (5 expected-to-flip, 5 expected-stable) with full Tier (i)+(ii)+(iii) outputs and all four flip rungs locked as `tests/fixtures/baseline_10_mas.json`. Bit-exact comparison; drift blocks the release tag.
- **γ simulation regression:** known-truth simulations with seeded PRNG (xoshiro128**); coverage / sign-recovery rates for Tier-(ii) regressed at `atol=0.05` per Monte Carlo rules.
- **Sentinel pre-push hook:** installed on first commit; 0 BLOCK required for every release.
- **R cross-validation:** Tier-(i) RD pooling validated against `meta` package at `tol=1e-6` per `advanced-stats.md` numerical conventions.
- **Field-name contract tests:** every module boundary (scope→tier→flips→io) has a contract test asserting input/output schemas, per the `effect_inference.py` lesson in `lessons.md`.

## 11. Deliverables (matches existing atlas pattern)

- `cora` Python package (pip-installable; `pyproject.toml`)
- `outputs/atlas.csv` — one row per MA, all tiers + all four flip rungs + AACT-link status + IPD-link status
- `outputs/dashboard.html` — Pages-hosted, filterable, headline = decision-flip rate
- 1 Nature Medicine paper draft (`paper/nature-medicine-draft.md`)
- 1 E156 Methods Note (Synthēsis; workbook entry; abstract ≤ 156 words / 7 sentences)
- Sentinel pre-push hook installed; 0 BLOCK at every tag
- Overmind nightly verifier integration; verdict = CERTIFIED at v1.0.0
- Crossref DOI at publication (per repo's standing DOI policy)
- Tags: `v0.0.1-spec` → `v0.0.2-OTS` → `v0.1.0-preregistration` → `v0.2.0-gamma-validated` → `v0.3.0-beta-validated` → `v0.4.0-alpha-validated` → `v1.0.0-release`

## 12. Submission cascade

- **Tier 1:** Nature Medicine. Requires α to land decisively (CoRA-Tier-(ii) beats pooled-IV at predicting next AACT-observed trial).
- **Tier 2:** BMJ. Same paper, same atlas; framing tweaks only. No rework.
- **Companion:** E156 Methods Note in Synthēsis. Workbook entry; ≤156-word body; cites the parent paper.
- **Future:** JAMA Cardiology cardio companion (the original "option D" — restricted to cardiology drug interventions, paired with NUR-PCE). Separate paper, after CoRA v1.0 ships.

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| AACT outcome harmonisation (linking Cochrane outcomes to AACT outcome strings is non-trivial) | Reuse DossierGap's URL discovery + semantic HR scoring patterns (already proven on registry→publication→effect-extraction) |
| IPD-subset size likely small (30–80 MAs); β may be underpowered | Report β as exploratory; let γ + α carry the headline. Document IPD-subset-size in preregistration before α runs. |
| α effect size unknown — pooled-IV and CoRA-causal may predict next-trial similarly | Tier-down to BMJ. No rework needed. |
| Tier-(iii) IHME mapping ambiguity | Tier (iii) reported only where IHME-condition mapping is unambiguous; flagged per row; never used to replace Tier (ii) |
| Tier (i)+(ii)+(iii) disagreement among themselves | Reported as a separate finding, not papered over; per-row flag |
| Multiple-testing across 1,200–2,000 MAs | Stratify headlines by k bucket (k≤5, 6–10, ≥11); require Tier (i)+(ii) agreement for "definitive" flips |
| Causal estimate criticised as "just another model" | The γ→β→α stack — particularly α empirical falsification — is the answer. If α fails, the paper accommodates by tier-down. |
| Hardcoded `C:\` and `D:\` paths in package code | Per `lessons.md`: paths come from config or candidate-root discovery; package fails closed if `Pairwise70` / `AACT-storage` / `ihme-data-lakehouse` not found. Sentinel `P0/P1-hardcoded-path` rule will catch leaks. |

## 14. Preregistration commitments

Locked before α is computed (i.e., at tag `v0.1.0-preregistration`):

1. Primary subset definition (binary + control-arm SD > 0.1) frozen against scope_baseline.json.
2. Headline statistic = decision-flip rate on Tier (ii) vs pooled-IV.
3. α prediction rule: predicted-next-trial estimate = mean of Tier-(ii) posterior; compared to AACT-observed next trial via signed log-distance.
4. Decision rule for journal cascade: Nature Medicine if α-win-rate vs pooled-IV is > 60% with 95% CI excluding 50%; BMJ otherwise.
5. No HARKing — these four are committed as a separate `docs/preregistration.md` file, OTS-stamped, before AACT-linked rows are scored.

## 15. Cross-rule compliance

- `advanced-stats.md`: τ² = REML; PI df = k−1; HKSJ floor = max(1, Q/(k−1)); Q-profile τ² CI; Fisher-z exact 1/(n−3); zero-cell only-if-≥1; OR↔SMD constant √3/π.
- `rules.md`: scope discipline; ingredient proof; verification preflight; numerical baseline contract; bounded verify-fix-rerun; idempotent edits.
- `lessons.md`: no hardcoded local paths in deployable code; field-name contract tests at every module boundary; substitution-on-missing-required → fail closed; codemod dry-run + test-first.
- `e156.md`: E156 body ≤156 words / 7 sentences; workbook YOUR REWRITE never touched; SUBMITTED toggled only by user.

## 16. Out of scope (explicit non-goals)

- Not a NMA atlas (separate atlas, separate machinery).
- Not a DTA atlas (separate atlas).
- Not a continuous-outcome atlas (SMD is collapsible).
- Not a living-MA system (CoRA is a snapshot atlas; future-trial integration only via α validation).
- Not a replacement for Cochrane's pooling — it's an audit of where pooling diverges from a causal target.
- Not a per-patient calculator (NUR-PCE is the per-patient calculator; CoRA cites it).

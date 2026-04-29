"""Atlas — orchestrator that turns one MaSlice into one atlas.csv row.

The schema is FROZEN here. Downstream consumers (Plan 2 validation,
Plan 3 dashboard) depend on these column names. Any addition is a v1.x
schema change; any removal/rename is a v2.x breaking change.
"""
from .scope import MaSlice, baseline_risk_sd
from .tier_i import pool_rd_with_or
from .tier_ii import gformula_marginal_or_with_ci
from .tier_iii import transportable_target_or
from .flips import compute_flips


ATLAS_COLUMNS = (
    "review_id", "analysis_group", "analysis_number", "subgroup_number",
    "scope_class", "k", "baseline_risk_sd",
    # Tier (i)
    "tier_i_rd", "tier_i_rd_se", "tier_i_rd_ci_low", "tier_i_rd_ci_high",
    "tier_i_implied_or", "tier_i_implied_or_low", "tier_i_implied_or_high",
    "tier_i_tau2",
    # Tier (ii) PRIMARY
    "tier_ii_marginal_or", "tier_ii_marginal_or_low", "tier_ii_marginal_or_high",
    "tier_ii_log_or_pooled", "tier_ii_log_or_se", "tier_ii_tau2",
    # Tier (iii) SKELETON in Plan 1
    "tier_iii_transportable_or", "tier_iii_transportable_or_low",
    "tier_iii_transportable_or_high", "tier_iii_mapping_flag", "tier_iii_ihme_condition",
    # Flips
    "pooled_iv_or", "pooled_iv_or_low", "pooled_iv_or_high",
    "sign_flip", "decision_flip", "ci_non_overlap", "magnitude_divergence",
)


def _exp_pool(log_or: float, log_or_se: float) -> tuple[float, float, float]:
    import math
    z = 1.959963984540054  # Φ^{-1}(0.975)
    return (math.exp(log_or),
            math.exp(log_or - z * log_or_se),
            math.exp(log_or + z * log_or_se))


def analyze_ma(ma: MaSlice, scope_class: str, n_boot: int = 2000, seed: int = 42) -> dict:
    rows = ma.rows
    sd = baseline_risk_sd(rows)
    tier1, t1_or, t1_or_lo, t1_or_hi = pool_rd_with_or(rows)
    tier2 = gformula_marginal_or_with_ci(rows, n_boot=n_boot, seed=seed)
    tier3 = transportable_target_or(ma.review_id, ma.key)
    pooled_or, pooled_or_lo, pooled_or_hi = _exp_pool(tier2["log_or_pooled"], tier2["log_or_se"])
    flips = compute_flips(
        pooled_or=pooled_or, pooled_low=pooled_or_lo, pooled_high=pooled_or_hi,
        causal_or=tier2["marginal_or"],
        causal_low=tier2["ci_low"], causal_high=tier2["ci_high"],
    )
    return {
        "review_id": ma.review_id,
        "analysis_group": ma.key.analysis_group,
        "analysis_number": ma.key.analysis_number,
        "subgroup_number": ma.key.subgroup_number,
        "scope_class": scope_class, "k": tier1.k, "baseline_risk_sd": sd,
        "tier_i_rd": tier1.rd, "tier_i_rd_se": tier1.se,
        "tier_i_rd_ci_low": tier1.ci_low, "tier_i_rd_ci_high": tier1.ci_high,
        "tier_i_implied_or": t1_or,
        "tier_i_implied_or_low": t1_or_lo, "tier_i_implied_or_high": t1_or_hi,
        "tier_i_tau2": tier1.tau2,
        "tier_ii_marginal_or": tier2["marginal_or"],
        "tier_ii_marginal_or_low": tier2["ci_low"], "tier_ii_marginal_or_high": tier2["ci_high"],
        "tier_ii_log_or_pooled": tier2["log_or_pooled"],
        "tier_ii_log_or_se": tier2["log_or_se"], "tier_ii_tau2": tier2["tau2"],
        "tier_iii_transportable_or": tier3["transportable_or"],
        "tier_iii_transportable_or_low": tier3["transportable_or_low"],
        "tier_iii_transportable_or_high": tier3["transportable_or_high"],
        "tier_iii_mapping_flag": tier3["mapping_flag"],
        "tier_iii_ihme_condition": tier3["ihme_condition"],
        "pooled_iv_or": pooled_or, "pooled_iv_or_low": pooled_or_lo, "pooled_iv_or_high": pooled_or_hi,
        "sign_flip": flips.sign_flip, "decision_flip": flips.decision_flip,
        "ci_non_overlap": flips.ci_non_overlap, "magnitude_divergence": flips.magnitude_divergence,
    }

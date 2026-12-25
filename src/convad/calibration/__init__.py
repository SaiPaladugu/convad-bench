"""Finite-sample risk control, SCRC audit, and subpopulation-aware prior-shift modules."""

from .alpha_spending_ltt import (
    AlphaSpendingResult,
    MarginalLttResult,
    select_alpha_spending_fdr_threshold,
    select_marginal_far_ltt_threshold,
)
from .prior_shift import (
    PriorShiftProjection,
    compute_clopper_pearson_bounds,
    project_production_fdr,
)
from .scrc_audit import (
    ScrcIAuditResult,
    ScrcTResult,
    audit_scrc_i_feasibility,
    run_scrc_t_stage2,
)

__all__ = [
    "AlphaSpendingResult",
    "MarginalLttResult",
    "PriorShiftProjection",
    "ScrcIAuditResult",
    "ScrcTResult",
    "audit_scrc_i_feasibility",
    "compute_clopper_pearson_bounds",
    "project_production_fdr",
    "run_scrc_t_stage2",
    "select_alpha_spending_fdr_threshold",
    "select_marginal_far_ltt_threshold",
]

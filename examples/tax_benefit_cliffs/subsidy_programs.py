"""Module B: Progressive income tax brackets, childcare voucher cliff, ACA taper, and saver match."""
from __future__ import annotations


def compute_federal_income_tax(magi: float) -> float:
    """Continuous 3-bracket progressive federal income tax schedule."""
    if magi <= 15000.0:
        return 0.0
    if magi <= 40000.0:
        return 0.12 * (magi - 15000.0)
    return 3000.0 + 0.22 * (magi - 40000.0)


def compute_childcare_voucher(
    magi: float,
    dependents: int,
    voucher_base: float,
    post_cliff_base: float,
    voucher_phaseout_rate: float,
) -> float:
    """Childcare assistance voucher with statutory eligibility threshold `42000 + 4000 * dependents`.

    When `post_cliff_base < voucher_base` (e.g. default `0.0`), crossing `eligibility_limit`
    triggers an immediate jump discontinuity ("benefit cliff"). When `post_cliff_base == voucher_base`
    with an overly steep `voucher_phaseout_rate`, stacking with federal tax + FICA + ACA creates
    an Effective Marginal Tax Rate (EMTR) > 100%.
    """
    eligibility_limit = 42000.0 + 4000.0 * dependents
    if magi <= eligibility_limit:
        return voucher_base
    return max(0.0, post_cliff_base - voucher_phaseout_rate * (magi - eligibility_limit))


def compute_aca_health_subsidy(magi: float) -> float:
    """Continuous ACA healthcare premium subsidy tapering at 18% between $36,000 and $51,555.56 MAGI."""
    if magi <= 36000.0:
        return 2800.0
    return max(0.0, 2800.0 - 0.18 * (magi - 36000.0))


def compute_super_saver_match(capped_retirement: float) -> float:
    """Saver match containing a dead tier (`>= 30000`) shadowed by Module A's $23,000 401(k) cap."""
    if capped_retirement >= 30000.0:
        return 1200.0
    if capped_retirement >= 5000.0:
        return 400.0
    return 0.0

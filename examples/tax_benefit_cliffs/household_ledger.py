"""Module C: Household net disposable income ledger composing Modules A and B."""
from __future__ import annotations

from .payroll_agi import (
    compute_capped_retirement,
    compute_modified_agi,
    compute_payroll_tax,
)
from .subsidy_programs import (
    compute_aca_health_subsidy,
    compute_childcare_voucher,
    compute_federal_income_tax,
    compute_super_saver_match,
)


def evaluate_household_net_income(
    earned_income: float = 48000.0,
    dependents: int = 2,
    retirement_contrib: float = 4000.0,
    childcare_deduction: float = 2000.0,
    voucher_base: float = 3600.0,
    post_cliff_base: float = 1800.0,
    voucher_phaseout_rate: float = 0.65,
) -> dict[str, float]:
    """Computes net household resources after taxes, deductions, and multi-program public benefits."""
    if earned_income < 0.0 or earned_income > 200000.0:
        raise ValueError("earned_income must stay within [0.0, 200000.0]")
    if dependents < 0 or dependents > 6:
        raise ValueError("dependents must stay within [0, 6]")
    if retirement_contrib < 0.0 or retirement_contrib > 40000.0:
        raise ValueError("retirement_contrib must stay within [0.0, 40000.0]")
    if childcare_deduction < 0.0 or childcare_deduction > 10000.0:
        raise ValueError("childcare_deduction must stay within [0.0, 10000.0]")
    if voucher_base < 0.0 or voucher_base > 6000.0:
        raise ValueError("voucher_base must stay within [0.0, 6000.0]")
    if post_cliff_base < 0.0 or post_cliff_base > 6000.0:
        raise ValueError("post_cliff_base must stay within [0.0, 6000.0]")
    if voucher_phaseout_rate < 0.05 or voucher_phaseout_rate > 0.90:
        raise ValueError("voucher_phaseout_rate must stay within [0.05, 0.90]")

    capped_ret = compute_capped_retirement(retirement_contrib)
    magi = compute_modified_agi(earned_income, retirement_contrib, childcare_deduction)
    payroll_tax = compute_payroll_tax(earned_income)
    federal_tax = compute_federal_income_tax(magi)

    childcare_voucher = compute_childcare_voucher(
        magi=magi,
        dependents=dependents,
        voucher_base=voucher_base,
        post_cliff_base=post_cliff_base,
        voucher_phaseout_rate=voucher_phaseout_rate,
    )
    aca_subsidy = compute_aca_health_subsidy(magi)
    saver_match = compute_super_saver_match(capped_ret)

    total_benefits = childcare_voucher + aca_subsidy + saver_match
    net_disposable_income = earned_income - payroll_tax - federal_tax + total_benefits

    return {
        "magi": magi,
        "payroll_tax": payroll_tax,
        "federal_tax": federal_tax,
        "total_benefits": total_benefits,
        "net_disposable_income": net_disposable_income,
    }

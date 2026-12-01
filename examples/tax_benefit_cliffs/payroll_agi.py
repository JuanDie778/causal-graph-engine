"""Module A: Payroll FICA taxes, IRS 401(k) statutory deduction caps, and Modified AGI."""
from __future__ import annotations

FICA_WAGE_BASE: float = 168600.0
FICA_FULL_RATE: float = 0.0765
MEDICARE_ABOVE_CAP_RATE: float = 0.0145
IRS_401K_STATUTORY_CAP: float = 23000.0
CHILDCARE_DEDUCTION_CAP: float = 5000.0


def compute_capped_retirement(retirement_contrib: float) -> float:
    """Clamps employee pre-tax 401(k) contributions to the statutory $23,000 IRS limit."""
    return min(max(0.0, retirement_contrib), IRS_401K_STATUTORY_CAP)


def compute_payroll_tax(earned_income: float) -> float:
    """Computes continuous FICA + Medicare payroll tax across the OASDI wage base."""
    if earned_income <= FICA_WAGE_BASE:
        return FICA_FULL_RATE * earned_income
    return (FICA_FULL_RATE * FICA_WAGE_BASE) + MEDICARE_ABOVE_CAP_RATE * (earned_income - FICA_WAGE_BASE)


def compute_modified_agi(
    earned_income: float,
    retirement_contrib: float,
    childcare_deduction: float,
) -> float:
    """Computes Modified Adjusted Gross Income (MAGI) after capped pre-tax deductions."""
    eff_ret = compute_capped_retirement(retirement_contrib)
    eff_cc = min(max(0.0, childcare_deduction), CHILDCARE_DEDUCTION_CAP)
    return max(0.0, earned_income - eff_ret - eff_cc)

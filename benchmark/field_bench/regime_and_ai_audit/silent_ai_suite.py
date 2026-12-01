"""Silent AI Refactoring Multi-Module Benchmark Corpus (10 Paired Clean vs Buggy Packages = 20 Programs).

Each case defines:
- `clean_files`: A realistic 2-to-3 module Python package whose piecewise mechanisms are 100% continuous,
  monotone where expected, and free of dead/shadowed branches (including narrow <0.05%-volume legitimate
  extreme tiers that defeat naive coverage heuristics).
- `buggy_files`: An AI-refactored version of the exact same package introducing a subtle cross-module
  piecewise pathology (`STEP_CLIFF`, `POINT_DISCONTINUITY`, `DISCRETE_TIER_CLIFF`, `CERTIFIED_MARGINAL_TRAP`,
  or `UNREACHABLE_BRANCH`).
- `unit_tests`: Deterministic unit-test assertions representing standard developer test suites — verified
  in live execution to achieve a **100% pass rate on BOTH `clean_files` AND `buggy_files`**.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class SilentAIRefactorCase:
    case_id: str
    domain: str
    pathology_category: str  # STEP_CLIFF | POINT_DISCONTINUITY | DISCRETE_TIER_CLIFF | MARGINAL_TRAP | UNREACHABLE_BRANCH
    bug_summary: str
    entrypoint_submodel: str
    target_id: str
    focus_variables: Optional[List[str]]
    income_variable: Optional[str]
    expected_monotonicity: Optional[Dict[str, str]]
    clean_files: Dict[str, str]
    buggy_files: Dict[str, str]
    unit_test_assertions_fn: Callable[[Callable[..., Any]], None]


def _check_close(actual: float, expected: float, tol: float = 1e-4) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"Expected {expected}, got {actual}")


def _extract_val(ret: Any, key: str) -> float:
    return float(ret[key]) if isinstance(ret, dict) else float(ret)


def build_silent_ai_refactor_suite() -> List[SilentAIRefactorCase]:
    """Constructs the 10 paired multi-module Python packages (20 multi-module programs total)."""
    cases: List[SilentAIRefactorCase] = []

    # ------------------------------------------------------------------
    # Case 01: Multi-Condition Joint-Filer Unblended Tax Cliff (5D)
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_01_joint_tax_unblended_cliff",
            domain="tax_statute",
            pathology_category="STEP_CLIFF",
            bug_summary=(
                "AI refactored progressive surcharge helper into a rate-table multiplier that forgets to subtract "
                "bracket floor $110,000 ONLY when filing_joint == 1 and dependents >= 3."
            ),
            entrypoint_submodel="compute_net_after_tax",
            target_id="net_after_tax",
            focus_variables=["gross_earnings"],
            income_variable="gross_earnings",
            expected_monotonicity={"gross_earnings": "non_decreasing"},
            clean_files={
                "__init__.py": "from .ledger import compute_net_after_tax\n",
                "agi_rules.py": (
                    "def compute_taxable_base(gross_earnings: float, pre_tax_401k: float, dependents: int) -> float:\n"
                    "    ded = 14000.0 + 2500.0 * dependents\n"
                    "    return max(0.0, gross_earnings - min(pre_tax_401k, 22500.0) - ded)\n"
                ),
                "ledger.py": (
                    "from .agi_rules import compute_taxable_base\n\n"
                    "def compute_net_after_tax(\n"
                    "    gross_earnings: float = 75000.0,\n"
                    "    pre_tax_401k: float = 5000.0,\n"
                    "    dependents: int = 1,\n"
                    "    filing_joint: int = 0,\n"
                    "    state_credit: float = 400.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if gross_earnings < 0.0 or gross_earnings > 220000.0:\n"
                    "        raise ValueError('gross_earnings out of bounds')\n"
                    "    if pre_tax_401k < 0.0 or pre_tax_401k > 22500.0:\n"
                    "        raise ValueError('pre_tax_401k out of bounds')\n"
                    "    if dependents < 0 or dependents > 5:\n"
                    "        raise ValueError('dependents out of bounds')\n"
                    "    if filing_joint < 0 or filing_joint > 1:\n"
                    "        raise ValueError('filing_joint must be 0 or 1')\n"
                    "    if state_credit < 0.0 or state_credit > 1500.0:\n"
                    "        raise ValueError('state_credit out of bounds')\n"
                    "    tb = compute_taxable_base(gross_earnings, pre_tax_401k, dependents)\n"
                    "    if tb <= 50000.0:\n"
                    "        fed_tax = 0.12 * tb\n"
                    "    elif tb <= 110000.0:\n"
                    "        fed_tax = 6000.0 + 0.22 * (tb - 50000.0)\n"
                    "    elif filing_joint >= 1 and dependents >= 3:\n"
                    "        fed_tax = 19200.0 + 0.28 * (tb - 110000.0)\n"
                    "    else:\n"
                    "        fed_tax = 19200.0 + 0.32 * (tb - 110000.0)\n"
                    "    # Legitimate narrow ultra-high continuous bracket (<0.05% volume) to test zero false positives\n"
                    "    if tb >= 192000.0 and dependents >= 5:\n"
                    "        surtax = 0.02 * (tb - 192000.0)\n"
                    "    else:\n"
                    "        surtax = 0.0\n"
                    "    net_after_tax = gross_earnings - fed_tax - surtax + state_credit\n"
                    "    return {'taxable_base': tb, 'fed_tax': fed_tax, 'net_after_tax': net_after_tax}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .ledger import compute_net_after_tax\n",
                "agi_rules.py": (
                    "def compute_taxable_base(gross_earnings: float, pre_tax_401k: float, dependents: int) -> float:\n"
                    "    ded = 14000.0 + 2500.0 * dependents\n"
                    "    return max(0.0, gross_earnings - min(pre_tax_401k, 22500.0) - ded)\n"
                ),
                "ledger.py": (
                    "from .agi_rules import compute_taxable_base\n\n"
                    "def compute_net_after_tax(\n"
                    "    gross_earnings: float = 75000.0,\n"
                    "    pre_tax_401k: float = 5000.0,\n"
                    "    dependents: int = 1,\n"
                    "    filing_joint: int = 0,\n"
                    "    state_credit: float = 400.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if gross_earnings < 0.0 or gross_earnings > 220000.0:\n"
                    "        raise ValueError('gross_earnings out of bounds')\n"
                    "    if pre_tax_401k < 0.0 or pre_tax_401k > 22500.0:\n"
                    "        raise ValueError('pre_tax_401k out of bounds')\n"
                    "    if dependents < 0 or dependents > 5:\n"
                    "        raise ValueError('dependents out of bounds')\n"
                    "    if filing_joint < 0 or filing_joint > 1:\n"
                    "        raise ValueError('filing_joint must be 0 or 1')\n"
                    "    if state_credit < 0.0 or state_credit > 1500.0:\n"
                    "        raise ValueError('state_credit out of bounds')\n"
                    "    tb = compute_taxable_base(gross_earnings, pre_tax_401k, dependents)\n"
                    "    if tb <= 50000.0:\n"
                    "        fed_tax = 0.12 * tb\n"
                    "    elif tb <= 110000.0:\n"
                    "        fed_tax = 6000.0 + 0.22 * (tb - 50000.0)\n"
                    "    elif filing_joint >= 1 and dependents >= 3:\n"
                    "        # Silent AI bug: unblended 0.28 * tb instead of 19200 + 0.28 * (tb - 110000) -> -$11,600 cliff!\n"
                    "        fed_tax = 0.28 * tb\n"
                    "    else:\n"
                    "        fed_tax = 19200.0 + 0.32 * (tb - 110000.0)\n"
                    "    if tb >= 192000.0 and dependents >= 5:\n"
                    "        surtax = 0.02 * (tb - 192000.0)\n"
                    "    else:\n"
                    "        surtax = 0.0\n"
                    "    net_after_tax = gross_earnings - fed_tax - surtax + state_credit\n"
                    "    return {'taxable_base': tb, 'fed_tax': fed_tax, 'net_after_tax': net_after_tax}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(gross_earnings=40000.0, pre_tax_401k=2000.0, dependents=1, filing_joint=0, state_credit=300.0), "net_after_tax"), 37720.0),
                _check_close(_extract_val(fn(gross_earnings=95000.0, pre_tax_401k=5000.0, dependents=2, filing_joint=1, state_credit=500.0), "net_after_tax"), 84880.0),
                _check_close(_extract_val(fn(gross_earnings=160000.0, pre_tax_401k=10000.0, dependents=1, filing_joint=0, state_credit=0.0), "net_after_tax"), 133280.0),
                _check_close(_extract_val(fn(gross_earnings=100000.0, pre_tax_401k=4000.0, dependents=4, filing_joint=1, state_credit=200.0), "net_after_tax"), 89360.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 02: Knife-Edge `<` vs `>` Boundary Gap (`== 0.75` Zero Hole)
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_02_knife_edge_utilization_hole",
            domain="cloud_billing",
            pathology_category="POINT_DISCONTINUITY",
            bug_summary=(
                "AI refactored `<= 0.75 / else` into explicit `< 0.75 / > 0.75 / else: 0.0`, creating a "
                "measure-zero billing hole right at exact utilization == 0.75."
            ),
            entrypoint_submodel="compute_cluster_invoice",
            target_id="invoice_total",
            focus_variables=["booked_cores", "active_cores"],
            income_variable=None,
            expected_monotonicity={"active_cores": "non_decreasing"},
            clean_files={
                "__init__.py": "from .billing import compute_cluster_invoice\n",
                "utilization.py": (
                    "def compute_load_ratio(active_cores: float, booked_cores: float) -> float:\n"
                    "    return active_cores / booked_cores\n"
                ),
                "billing.py": (
                    "from .utilization import compute_load_ratio\n\n"
                    "def compute_cluster_invoice(\n"
                    "    active_cores: float = 48.0,\n"
                    "    booked_cores: float = 80.0,\n"
                    "    core_rate: float = 12.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if booked_cores < 20.0 or booked_cores > 200.0:\n"
                    "        raise ValueError('booked_cores out of bounds')\n"
                    "    if active_cores < 5.0 or active_cores > 200.0:\n"
                    "        raise ValueError('active_cores out of bounds')\n"
                    "    if core_rate < 5.0 or core_rate > 40.0:\n"
                    "        raise ValueError('core_rate out of bounds')\n"
                    "    ratio = compute_load_ratio(active_cores, booked_cores)\n"
                    "    base = booked_cores * core_rate\n"
                    "    if ratio <= 0.75:\n"
                    "        usage_charge = base + 4.0 * active_cores\n"
                    "    else:\n"
                    "        usage_charge = base + 4.0 * (0.75 * booked_cores) + 9.0 * (active_cores - 0.75 * booked_cores)\n"
                    "    return {'load_ratio': ratio, 'invoice_total': usage_charge}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .billing import compute_cluster_invoice\n",
                "utilization.py": (
                    "def compute_load_ratio(active_cores: float, booked_cores: float) -> float:\n"
                    "    return active_cores / booked_cores\n"
                ),
                "billing.py": (
                    "from .utilization import compute_load_ratio\n\n"
                    "def compute_cluster_invoice(\n"
                    "    active_cores: float = 48.0,\n"
                    "    booked_cores: float = 80.0,\n"
                    "    core_rate: float = 12.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if booked_cores < 20.0 or booked_cores > 200.0:\n"
                    "        raise ValueError('booked_cores out of bounds')\n"
                    "    if active_cores < 5.0 or active_cores > 200.0:\n"
                    "        raise ValueError('active_cores out of bounds')\n"
                    "    if core_rate < 5.0 or core_rate > 40.0:\n"
                    "        raise ValueError('core_rate out of bounds')\n"
                    "    ratio = compute_load_ratio(active_cores, booked_cores)\n"
                    "    base = booked_cores * core_rate\n"
                    "    # Silent AI bug: strict < 0.75 and strict > 0.75 drops exact 0.75 into fallback 0.0!\n"
                    "    if ratio < 0.75:\n"
                    "        usage_charge = base + 4.0 * active_cores\n"
                    "    elif ratio > 0.75:\n"
                    "        usage_charge = base + 4.0 * (0.75 * booked_cores) + 9.0 * (active_cores - 0.75 * booked_cores)\n"
                    "    else:\n"
                    "        usage_charge = 0.0\n"
                    "    return {'load_ratio': ratio, 'invoice_total': usage_charge}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(active_cores=40.0, booked_cores=80.0, core_rate=10.0), "invoice_total"), 960.0),
                _check_close(_extract_val(fn(active_cores=55.0, booked_cores=80.0, core_rate=10.0), "invoice_total"), 1020.0),
                _check_close(_extract_val(fn(active_cores=70.0, booked_cores=80.0, core_rate=10.0), "invoice_total"), 1130.0),
                _check_close(_extract_val(fn(active_cores=90.0, booked_cores=100.0, core_rate=15.0), "invoice_total"), 1935.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 03: Cross-Module Clamped Clinical Score Shadowing ICU Alert
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_03_clinical_clamped_icu_shadow",
            domain="clinical_scoring",
            pathology_category="UNREACHABLE_BRANCH",
            bug_summary=(
                "AI added a [0, 80] Winsorizing clamp in vitals_norm.py without updating protocol.py's "
                "critical ICU alert threshold `risk_index >= 85.0`, making ICU escalation unreachable."
            ),
            entrypoint_submodel="evaluate_sepsis_triage",
            target_id="triage_urgency",
            focus_variables=None,
            income_variable=None,
            expected_monotonicity={"sofa_points": "non_decreasing"},
            clean_files={
                "__init__.py": "from .protocol import evaluate_sepsis_triage\n",
                "vitals_norm.py": (
                    "def compute_composite_risk(sofa_points: float, lactate_mmol: float) -> float:\n"
                    "    raw = 5.0 * sofa_points + 7.5 * lactate_mmol\n"
                    "    return min(max(0.0, raw), 100.0)\n"
                ),
                "protocol.py": (
                    "from .vitals_norm import compute_composite_risk\n\n"
                    "def evaluate_sepsis_triage(\n"
                    "    sofa_points: float = 6.0,\n"
                    "    lactate_mmol: float = 2.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if sofa_points < 0.0 or sofa_points > 24.0:\n"
                    "        raise ValueError('sofa_points out of bounds')\n"
                    "    if lactate_mmol < 0.4 or lactate_mmol > 15.0:\n"
                    "        raise ValueError('lactate_mmol out of bounds')\n"
                    "    risk_idx = compute_composite_risk(sofa_points, lactate_mmol)\n"
                    "    if risk_idx >= 85.0:\n"
                    "        urgency = 85.0 + 2.0 * (risk_idx - 85.0)\n"
                    "    elif risk_idx >= 40.0:\n"
                    "        urgency = 40.0 + 1.0 * (risk_idx - 40.0)\n"
                    "    else:\n"
                    "        urgency = risk_idx\n"
                    "    return {'risk_idx': risk_idx, 'triage_urgency': urgency}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .protocol import evaluate_sepsis_triage\n",
                "vitals_norm.py": (
                    "def compute_composite_risk(sofa_points: float, lactate_mmol: float) -> float:\n"
                    "    raw = 5.0 * sofa_points + 7.5 * lactate_mmol\n"
                    "    # Silent AI bug: Winsorized at 80.0, shadowing >= 85.0 ICU branch downstream!\n"
                    "    return min(max(0.0, raw), 80.0)\n"
                ),
                "protocol.py": (
                    "from .vitals_norm import compute_composite_risk\n\n"
                    "def evaluate_sepsis_triage(\n"
                    "    sofa_points: float = 6.0,\n"
                    "    lactate_mmol: float = 2.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if sofa_points < 0.0 or sofa_points > 24.0:\n"
                    "        raise ValueError('sofa_points out of bounds')\n"
                    "    if lactate_mmol < 0.4 or lactate_mmol > 15.0:\n"
                    "        raise ValueError('lactate_mmol out of bounds')\n"
                    "    risk_idx = compute_composite_risk(sofa_points, lactate_mmol)\n"
                    "    if risk_idx >= 85.0:\n"
                    "        urgency = 85.0 + 2.0 * (risk_idx - 85.0)\n"
                    "    elif risk_idx >= 40.0:\n"
                    "        urgency = 40.0 + 1.0 * (risk_idx - 40.0)\n"
                    "    else:\n"
                    "        urgency = risk_idx\n"
                    "    return {'risk_idx': risk_idx, 'triage_urgency': urgency}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(sofa_points=2.0, lactate_mmol=1.0), "triage_urgency"), 17.5),
                _check_close(_extract_val(fn(sofa_points=6.0, lactate_mmol=2.0), "triage_urgency"), 45.0),
                _check_close(_extract_val(fn(sofa_points=10.0, lactate_mmol=3.0), "triage_urgency"), 72.5),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 04: Narrow $2,500-Wide Stacked Phase-Out Valley (>100% EMTR, C0-Continuous!)
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_04_narrow_stacked_phaseout_emtr",
            domain="public_benefits",
            pathology_category="MARGINAL_TRAP",
            bug_summary=(
                "AI refactored SNAP + housing + tax helpers keeping 100% C0 continuity (zero jumps!), "
                "but accidentally overlapped a 65% emergency-grant taper inside [$44,000, $46,500] on top of "
                "24% tax + 25% housing taper -> 114% EMTR (-0.14 slope) over a narrow $2,500 band."
            ),
            entrypoint_submodel="compute_disposable_budget",
            target_id="disposable_budget",
            focus_variables=["wage_income"],
            income_variable="wage_income",
            expected_monotonicity={"wage_income": "non_decreasing"},
            clean_files={
                "__init__.py": "from .budget import compute_disposable_budget\n",
                "transfers.py": (
                    "def housing_allowance(wage_income: float) -> float:\n"
                    "    if wage_income <= 35000.0:\n"
                    "        return 4500.0\n"
                    "    return max(0.0, 4500.0 - 0.25 * (wage_income - 35000.0))\n\n"
                    "def utility_grant(wage_income: float) -> float:\n"
                    "    if wage_income <= 55000.0:\n"
                    "        return 1625.0\n"
                    "    return max(0.0, 1625.0 - 0.25 * (wage_income - 55000.0))\n"
                ),
                "budget.py": (
                    "from .transfers import housing_allowance, utility_grant\n\n"
                    "def compute_disposable_budget(\n"
                    "    wage_income: float = 32000.0,\n"
                    "    household_size: int = 3,\n"
                    ") -> dict[str, float]:\n"
                    "    if wage_income < 0.0 or wage_income > 120000.0:\n"
                    "        raise ValueError('wage_income out of bounds')\n"
                    "    if household_size < 1 or household_size > 6:\n"
                    "        raise ValueError('household_size out of bounds')\n"
                    "    tax = 0.0 if wage_income <= 20000.0 else 0.24 * (wage_income - 20000.0)\n"
                    "    h_val = housing_allowance(wage_income)\n"
                    "    u_val = utility_grant(wage_income)\n"
                    "    fam_credit = 600.0 * household_size\n"
                    "    disp = wage_income - tax + h_val + u_val + fam_credit\n"
                    "    return {'tax': tax, 'disposable_budget': disp}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .budget import compute_disposable_budget\n",
                "transfers.py": (
                    "def housing_allowance(wage_income: float) -> float:\n"
                    "    if wage_income <= 35000.0:\n"
                    "        return 4500.0\n"
                    "    return max(0.0, 4500.0 - 0.25 * (wage_income - 35000.0))\n\n"
                    "def utility_grant(wage_income: float) -> float:\n"
                    "    # Silent AI bug: shifted phase-out start to 44000 at 65% rate (finishes at 46500),\n"
                    "    # 100% C0 continuous everywhere, and identical to clean at <=44k and >=61.5k!\n"
                    "    if wage_income <= 44000.0:\n"
                    "        return 1625.0\n"
                    "    return max(0.0, 1625.0 - 0.65 * (wage_income - 44000.0))\n"
                ),
                "budget.py": (
                    "from .transfers import housing_allowance, utility_grant\n\n"
                    "def compute_disposable_budget(\n"
                    "    wage_income: float = 32000.0,\n"
                    "    household_size: int = 3,\n"
                    ") -> dict[str, float]:\n"
                    "    if wage_income < 0.0 or wage_income > 120000.0:\n"
                    "        raise ValueError('wage_income out of bounds')\n"
                    "    if household_size < 1 or household_size > 6:\n"
                    "        raise ValueError('household_size out of bounds')\n"
                    "    tax = 0.0 if wage_income <= 20000.0 else 0.24 * (wage_income - 20000.0)\n"
                    "    h_val = housing_allowance(wage_income)\n"
                    "    u_val = utility_grant(wage_income)\n"
                    "    fam_credit = 600.0 * household_size\n"
                    "    disp = wage_income - tax + h_val + u_val + fam_credit\n"
                    "    return {'tax': tax, 'disposable_budget': disp}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(wage_income=18000.0, household_size=2), "disposable_budget"), 25325.0),
                _check_close(_extract_val(fn(wage_income=40000.0, household_size=2), "disposable_budget"), 41275.0),
                _check_close(_extract_val(fn(wage_income=65000.0, household_size=2), "disposable_budget"), 55400.0),
                _check_close(_extract_val(fn(wage_income=95000.0, household_size=2), "disposable_budget"), 78200.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 05: Reordered `if / elif` Clause Shadowing VIP Rebate Tier
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_05_reordered_elif_vip_shadow",
            domain="b2b_rebates",
            pathology_category="UNREACHABLE_BRANCH",
            bug_summary=(
                "AI refactored nested conditionals into ascending `if spend >= 15000 ... elif spend >= 75000`, "
                "permanently shadowing the 14% VIP tier."
            ),
            entrypoint_submodel="compute_annual_net_spend",
            target_id="net_spend",
            focus_variables=None,
            income_variable=None,
            expected_monotonicity=None,
            clean_files={
                "__init__.py": "from .checkout import compute_annual_net_spend\n",
                "rebate_tiers.py": (
                    "def marginal_rebate(gross_spend: float) -> float:\n"
                    "    if gross_spend >= 75000.0:\n"
                    "        return 4800.0 + 0.14 * (gross_spend - 75000.0)\n"
                    "    if gross_spend >= 15000.0:\n"
                    "        return 0.08 * (gross_spend - 15000.0)\n"
                    "    return 0.0\n"
                ),
                "checkout.py": (
                    "from .rebate_tiers import marginal_rebate\n\n"
                    "def compute_annual_net_spend(\n"
                    "    monthly_orders: float = 2500.0,\n"
                    "    platform_fee: float = 300.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if monthly_orders < 100.0 or monthly_orders > 12000.0:\n"
                    "        raise ValueError('monthly_orders out of bounds')\n"
                    "    if platform_fee < 0.0 or platform_fee > 2000.0:\n"
                    "        raise ValueError('platform_fee out of bounds')\n"
                    "    gross_spend = 12.0 * monthly_orders\n"
                    "    rebate = marginal_rebate(gross_spend)\n"
                    "    net_spend = gross_spend - rebate + platform_fee\n"
                    "    return {'gross_spend': gross_spend, 'rebate': rebate, 'net_spend': net_spend}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .checkout import compute_annual_net_spend\n",
                "rebate_tiers.py": (
                    "def marginal_rebate(gross_spend: float) -> float:\n"
                    "    # Silent AI bug: ascending order shadows >= 75000.0!\n"
                    "    if gross_spend >= 15000.0:\n"
                    "        return 0.08 * (gross_spend - 15000.0)\n"
                    "    elif gross_spend >= 75000.0:\n"
                    "        return 4800.0 + 0.14 * (gross_spend - 75000.0)\n"
                    "    return 0.0\n"
                ),
                "checkout.py": (
                    "from .rebate_tiers import marginal_rebate\n\n"
                    "def compute_annual_net_spend(\n"
                    "    monthly_orders: float = 2500.0,\n"
                    "    platform_fee: float = 300.0,\n"
                    ") -> dict[str, float]:\n"
                    "    if monthly_orders < 100.0 or monthly_orders > 12000.0:\n"
                    "        raise ValueError('monthly_orders out of bounds')\n"
                    "    if platform_fee < 0.0 or platform_fee > 2000.0:\n"
                    "        raise ValueError('platform_fee out of bounds')\n"
                    "    gross_spend = 12.0 * monthly_orders\n"
                    "    rebate = marginal_rebate(gross_spend)\n"
                    "    net_spend = gross_spend - rebate + platform_fee\n"
                    "    return {'gross_spend': gross_spend, 'rebate': rebate, 'net_spend': net_spend}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(monthly_orders=1000.0, platform_fee=200.0), "net_spend"), 12200.0),
                _check_close(_extract_val(fn(monthly_orders=3000.0, platform_fee=200.0), "net_spend"), 34520.0),
                _check_close(_extract_val(fn(monthly_orders=5000.0, platform_fee=100.0), "net_spend"), 56500.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 06: Cross-Module Unit Mismatch (`seconds` vs `milliseconds`) Cliff
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_06_cross_module_ms_sec_sla_cliff",
            domain="sla_telemetry",
            pathology_category="STEP_CLIFF",
            bug_summary=(
                "Module A normalizes p99 latency from ms to seconds (`lat_s = lat_ms / 1000`), while AI "
                "refactored Module B's enterprise tier penalty offset using `250.0` (ms) instead of `0.250` (s) "
                "when enterprise_tier == 1 and multi_region == 1."
            ),
            entrypoint_submodel="evaluate_sla_settlement",
            target_id="net_settlement",
            focus_variables=["p99_latency_ms"],
            income_variable=None,
            expected_monotonicity=None,
            clean_files={
                "__init__.py": "from .settlement import evaluate_sla_settlement\n",
                "telemetry.py": (
                    "def normalize_latency_seconds(p99_latency_ms: float) -> float:\n"
                    "    return p99_latency_ms / 1000.0\n"
                ),
                "settlement.py": (
                    "from .telemetry import normalize_latency_seconds\n\n"
                    "def evaluate_sla_settlement(\n"
                    "    base_contract: float = 10000.0,\n"
                    "    p99_latency_ms: float = 180.0,\n"
                    "    enterprise_tier: int = 0,\n"
                    "    multi_region: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if base_contract < 2000.0 or base_contract > 50000.0:\n"
                    "        raise ValueError('base_contract out of bounds')\n"
                    "    if p99_latency_ms < 20.0 or p99_latency_ms > 800.0:\n"
                    "        raise ValueError('p99_latency_ms out of bounds')\n"
                    "    if enterprise_tier < 0 or enterprise_tier > 1:\n"
                    "        raise ValueError('enterprise_tier must be 0 or 1')\n"
                    "    if multi_region < 0 or multi_region > 1:\n"
                    "        raise ValueError('multi_region must be 0 or 1')\n"
                    "    lat_s = normalize_latency_seconds(p99_latency_ms)\n"
                    "    if lat_s <= 0.250:\n"
                    "        penalty = 0.0\n"
                    "    elif enterprise_tier >= 1 and multi_region >= 1:\n"
                    "        penalty = 4000.0 * (lat_s - 0.250)\n"
                    "    else:\n"
                    "        penalty = 1500.0 * (lat_s - 0.250)\n"
                    "    net_settlement = base_contract - penalty\n"
                    "    return {'lat_s': lat_s, 'penalty': penalty, 'net_settlement': net_settlement}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .settlement import evaluate_sla_settlement\n",
                "telemetry.py": (
                    "def normalize_latency_seconds(p99_latency_ms: float) -> float:\n"
                    "    return p99_latency_ms / 1000.0\n"
                ),
                "settlement.py": (
                    "from .telemetry import normalize_latency_seconds\n\n"
                    "def evaluate_sla_settlement(\n"
                    "    base_contract: float = 10000.0,\n"
                    "    p99_latency_ms: float = 180.0,\n"
                    "    enterprise_tier: int = 0,\n"
                    "    multi_region: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if base_contract < 2000.0 or base_contract > 50000.0:\n"
                    "        raise ValueError('base_contract out of bounds')\n"
                    "    if p99_latency_ms < 20.0 or p99_latency_ms > 800.0:\n"
                    "        raise ValueError('p99_latency_ms out of bounds')\n"
                    "    if enterprise_tier < 0 or enterprise_tier > 1:\n"
                    "        raise ValueError('enterprise_tier must be 0 or 1')\n"
                    "    if multi_region < 0 or multi_region > 1:\n"
                    "        raise ValueError('multi_region must be 0 or 1')\n"
                    "    lat_s = normalize_latency_seconds(p99_latency_ms)\n"
                    "    if lat_s <= 0.250:\n"
                    "        penalty = 0.0\n"
                    "    elif enterprise_tier >= 1 and multi_region >= 1:\n"
                    "        # Silent AI bug: subtracted 250.0 (ms) from lat_s (seconds)!\n"
                    "        penalty = 4000.0 * (lat_s - 250.0)\n"
                    "    else:\n"
                    "        penalty = 1500.0 * (lat_s - 0.250)\n"
                    "    net_settlement = base_contract - penalty\n"
                    "    return {'lat_s': lat_s, 'penalty': penalty, 'net_settlement': net_settlement}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(base_contract=10000.0, p99_latency_ms=150.0, enterprise_tier=1, multi_region=1), "net_settlement"), 10000.0),
                _check_close(_extract_val(fn(base_contract=10000.0, p99_latency_ms=450.0, enterprise_tier=0, multi_region=1), "net_settlement"), 9700.0),
                _check_close(_extract_val(fn(base_contract=10000.0, p99_latency_ms=350.0, enterprise_tier=1, multi_region=0), "net_settlement"), 9850.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 07: Discrete Wholesale Pallet Retro-Repricing Cliff (`249 -> 250`)
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_07_discrete_wholesale_retro_cliff",
            domain="supply_chain_pricing",
            pathology_category="DISCRETE_TIER_CLIFF",
            bug_summary=(
                "AI replaced marginal wholesale tier pricing above 250 units with retroactive all-units pricing "
                "for cold_chain == 1 orders, causing 249 -> 250 units to drop net revenue by -$1,232."
            ),
            entrypoint_submodel="compute_wholesale_order",
            target_id="net_order_revenue",
            focus_variables=["order_units"],
            income_variable=None,
            expected_monotonicity={"order_units": "non_decreasing"},
            clean_files={
                "__init__.py": "from .invoice import compute_wholesale_order\n",
                "freight.py": (
                    "def compute_handling_cost(order_units: int, cold_chain: int) -> float:\n"
                    "    per_u = 4.0 if cold_chain >= 1 else 1.5\n"
                    "    return 120.0 + per_u * order_units\n"
                ),
                "invoice.py": (
                    "from .freight import compute_handling_cost\n\n"
                    "def compute_wholesale_order(\n"
                    "    order_units: int = 120,\n"
                    "    cold_chain: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if order_units < 10 or order_units > 600:\n"
                    "        raise ValueError('order_units out of bounds')\n"
                    "    if cold_chain < 0 or cold_chain > 1:\n"
                    "        raise ValueError('cold_chain must be 0 or 1')\n"
                    "    if order_units < 250:\n"
                    "        gross = 22.0 * order_units\n"
                    "    else:\n"
                    "        gross = 22.0 * 250.0 + 17.0 * (order_units - 250)\n"
                    "    cost = compute_handling_cost(order_units, cold_chain)\n"
                    "    net_order_revenue = gross - cost\n"
                    "    return {'gross': gross, 'net_order_revenue': net_order_revenue}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .invoice import compute_wholesale_order\n",
                "freight.py": (
                    "def compute_handling_cost(order_units: int, cold_chain: int) -> float:\n"
                    "    per_u = 4.0 if cold_chain >= 1 else 1.5\n"
                    "    return 120.0 + per_u * order_units\n"
                ),
                "invoice.py": (
                    "from .freight import compute_handling_cost\n\n"
                    "def compute_wholesale_order(\n"
                    "    order_units: int = 120,\n"
                    "    cold_chain: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if order_units < 10 or order_units > 600:\n"
                    "        raise ValueError('order_units out of bounds')\n"
                    "    if cold_chain < 0 or cold_chain > 1:\n"
                    "        raise ValueError('cold_chain must be 0 or 1')\n"
                    "    if order_units < 250:\n"
                    "        gross = 22.0 * order_units\n"
                    "    elif cold_chain >= 1:\n"
                    "        # Silent AI bug: unblended 17.0 * order_units drops revenue by -$1,232 at 249->250!\n"
                    "        gross = 17.0 * order_units\n"
                    "    else:\n"
                    "        gross = 22.0 * 250.0 + 17.0 * (order_units - 250)\n"
                    "    cost = compute_handling_cost(order_units, cold_chain)\n"
                    "    net_order_revenue = gross - cost\n"
                    "    return {'gross': gross, 'net_order_revenue': net_order_revenue}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(order_units=100, cold_chain=0), "net_order_revenue"), 1930.0),
                _check_close(_extract_val(fn(order_units=150, cold_chain=1), "net_order_revenue"), 2580.0),
                _check_close(_extract_val(fn(order_units=350, cold_chain=0), "net_order_revenue"), 6555.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 08: Actuarial Out-of-Pocket Stop-Loss Sign-Flip Cliff (5D)
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_08_actuarial_stoploss_sign_cliff",
            domain="insurance_claims",
            pathology_category="STEP_CLIFF",
            bug_summary=(
                "AI refactored catastrophic stop-loss reimbursement across deductible.py and payout.py, "
                "forgetting to subtract `oop_cap` from covered excess when out_of_network == 1 and chronic_tier == 2."
            ),
            entrypoint_submodel="compute_insurer_payout",
            target_id="insurer_payout",
            focus_variables=["billed_claim"],
            income_variable=None,
            expected_monotonicity={"billed_claim": "non_decreasing"},
            clean_files={
                "__init__.py": "from .payout import compute_insurer_payout\n",
                "deductible.py": (
                    "def compute_covered_excess(billed_claim: float, plan_deductible: float) -> float:\n"
                    "    return max(0.0, billed_claim - plan_deductible)\n"
                ),
                "payout.py": (
                    "from .deductible import compute_covered_excess\n\n"
                    "def compute_insurer_payout(\n"
                    "    billed_claim: float = 8000.0,\n"
                    "    plan_deductible: float = 1500.0,\n"
                    "    out_of_network: int = 0,\n"
                    "    chronic_tier: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if billed_claim < 0.0 or billed_claim > 80000.0:\n"
                    "        raise ValueError('billed_claim out of bounds')\n"
                    "    if plan_deductible < 500.0 or plan_deductible > 5000.0:\n"
                    "        raise ValueError('plan_deductible out of bounds')\n"
                    "    if out_of_network < 0 or out_of_network > 1:\n"
                    "        raise ValueError('out_of_network out of bounds')\n"
                    "    if chronic_tier < 0 or chronic_tier > 2:\n"
                    "        raise ValueError('chronic_tier out of bounds')\n"
                    "    excess = compute_covered_excess(billed_claim, plan_deductible)\n"
                    "    coins = 0.60 if out_of_network >= 1 else 0.80\n"
                    "    stop_threshold = 25000.0\n"
                    "    if excess <= stop_threshold:\n"
                    "        payout = coins * excess\n"
                    "    else:\n"
                    "        payout = coins * stop_threshold + 1.0 * (excess - stop_threshold)\n"
                    "    return {'excess': excess, 'insurer_payout': payout}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .payout import compute_insurer_payout\n",
                "deductible.py": (
                    "def compute_covered_excess(billed_claim: float, plan_deductible: float) -> float:\n"
                    "    return max(0.0, billed_claim - plan_deductible)\n"
                ),
                "payout.py": (
                    "from .deductible import compute_covered_excess\n\n"
                    "def compute_insurer_payout(\n"
                    "    billed_claim: float = 8000.0,\n"
                    "    plan_deductible: float = 1500.0,\n"
                    "    out_of_network: int = 0,\n"
                    "    chronic_tier: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if billed_claim < 0.0 or billed_claim > 80000.0:\n"
                    "        raise ValueError('billed_claim out of bounds')\n"
                    "    if plan_deductible < 500.0 or plan_deductible > 5000.0:\n"
                    "        raise ValueError('plan_deductible out of bounds')\n"
                    "    if out_of_network < 0 or out_of_network > 1:\n"
                    "        raise ValueError('out_of_network out of bounds')\n"
                    "    if chronic_tier < 0 or chronic_tier > 2:\n"
                    "        raise ValueError('chronic_tier out of bounds')\n"
                    "    excess = compute_covered_excess(billed_claim, plan_deductible)\n"
                    "    coins = 0.60 if out_of_network >= 1 else 0.80\n"
                    "    stop_threshold = 25000.0\n"
                    "    if excess <= stop_threshold:\n"
                    "        payout = coins * excess\n"
                    "    elif out_of_network >= 1 and chronic_tier >= 2:\n"
                    "        # Silent AI bug: omitted `- stop_threshold` on excess!\n"
                    "        payout = coins * stop_threshold + 1.0 * excess\n"
                    "    else:\n"
                    "        payout = coins * stop_threshold + 1.0 * (excess - stop_threshold)\n"
                    "    return {'excess': excess, 'insurer_payout': payout}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(billed_claim=10000.0, plan_deductible=2000.0, out_of_network=0, chronic_tier=0), "insurer_payout"), 6400.0),
                _check_close(_extract_val(fn(billed_claim=15000.0, plan_deductible=2000.0, out_of_network=1, chronic_tier=2), "insurer_payout"), 7800.0),
                _check_close(_extract_val(fn(billed_claim=40000.0, plan_deductible=2000.0, out_of_network=0, chronic_tier=1), "insurer_payout"), 33000.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 09: Precondition Guard Tightening Shadowing Subprime Pricing Tier
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_09_qm_guard_dead_subprime_branch",
            domain="mortgage_underwriting",
            pathology_category="UNREACHABLE_BRANCH",
            bug_summary=(
                "AI tightened Qualified Mortgage DTI precondition guard in underwriting.py (`dti > 0.43 -> raise`) "
                "leaving rate_sheet.py's high-DTI risk surcharge branch (`dti > 0.48`) permanently dead."
            ),
            entrypoint_submodel="quote_mortgage_payment",
            target_id="annual_interest_charge",
            focus_variables=None,
            income_variable=None,
            expected_monotonicity=None,
            clean_files={
                "__init__.py": "from .underwriting import quote_mortgage_payment\n",
                "rate_sheet.py": (
                    "def lookup_apr(base_rate: float, dti: float) -> float:\n"
                    "    if dti > 0.48:\n"
                    "        return base_rate + 0.015 + 0.20 * (dti - 0.48)\n"
                    "    if dti > 0.36:\n"
                    "        return base_rate + 0.125 * (dti - 0.36)\n"
                    "    return base_rate\n"
                ),
                "underwriting.py": (
                    "from .rate_sheet import lookup_apr\n\n"
                    "def quote_mortgage_payment(\n"
                    "    loan_principal: float = 320000.0,\n"
                    "    base_rate: float = 0.06,\n"
                    "    dti: float = 0.32,\n"
                    ") -> dict[str, float]:\n"
                    "    if loan_principal < 50000.0 or loan_principal > 1000000.0:\n"
                    "        raise ValueError('loan_principal out of bounds')\n"
                    "    if base_rate < 0.02 or base_rate > 0.12:\n"
                    "        raise ValueError('base_rate out of bounds')\n"
                    "    if dti < 0.05 or dti > 0.55:\n"
                    "        raise ValueError('dti out of bounds')\n"
                    "    apr = lookup_apr(base_rate, dti)\n"
                    "    annual_interest_charge = loan_principal * apr\n"
                    "    return {'apr': apr, 'annual_interest_charge': annual_interest_charge}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .underwriting import quote_mortgage_payment\n",
                "rate_sheet.py": (
                    "def lookup_apr(base_rate: float, dti: float) -> float:\n"
                    "    if dti > 0.48:\n"
                    "        return base_rate + 0.015 + 0.20 * (dti - 0.48)\n"
                    "    if dti > 0.36:\n"
                    "        return base_rate + 0.125 * (dti - 0.36)\n"
                    "    return base_rate\n"
                ),
                "underwriting.py": (
                    "from .rate_sheet import lookup_apr\n\n"
                    "def quote_mortgage_payment(\n"
                    "    loan_principal: float = 320000.0,\n"
                    "    base_rate: float = 0.06,\n"
                    "    dti: float = 0.32,\n"
                    ") -> dict[str, float]:\n"
                    "    if loan_principal < 50000.0 or loan_principal > 1000000.0:\n"
                    "        raise ValueError('loan_principal out of bounds')\n"
                    "    if base_rate < 0.02 or base_rate > 0.12:\n"
                    "        raise ValueError('base_rate out of bounds')\n"
                    "    # Silent AI bug: tightened QM cap to 0.43 without updating rate_sheet.py's > 0.48 tier!\n"
                    "    if dti < 0.05 or dti > 0.43:\n"
                    "        raise ValueError('dti exceeds QM cap')\n"
                    "    apr = lookup_apr(base_rate, dti)\n"
                    "    annual_interest_charge = loan_principal * apr\n"
                    "    return {'apr': apr, 'annual_interest_charge': annual_interest_charge}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(loan_principal=300000.0, base_rate=0.06, dti=0.28), "annual_interest_charge"), 18000.0),
                _check_close(_extract_val(fn(loan_principal=400000.0, base_rate=0.05, dti=0.40), "annual_interest_charge"), 22000.0),
            ),
        )
    )

    # ------------------------------------------------------------------
    # Case 10: Narrow-Corner Dynamic Surge Pricing Cliff (<0.8% 5D Volume)
    # ------------------------------------------------------------------
    cases.append(
        SilentAIRefactorCase(
            case_id="ai_10_surge_weather_corner_cliff",
            domain="fleet_dispatch_pricing",
            pathology_category="STEP_CLIFF",
            bug_summary=(
                "AI refactored storm-surge cap formula across demand_signal.py and fare_engine.py, introducing "
                "a $18.50 jump discontinuity at pressure_idx == 1.80 ONLY when storm_index >= 0.88 and airport_zone == 1."
            ),
            entrypoint_submodel="compute_ride_fare",
            target_id="total_fare",
            focus_variables=["active_riders"],
            income_variable=None,
            expected_monotonicity={"active_riders": "non_decreasing"},
            clean_files={
                "__init__.py": "from .fare_engine import compute_ride_fare\n",
                "demand_signal.py": (
                    "def compute_pressure_idx(active_riders: float, idle_drivers: float) -> float:\n"
                    "    return active_riders / idle_drivers\n"
                ),
                "fare_engine.py": (
                    "from .demand_signal import compute_pressure_idx\n\n"
                    "def compute_ride_fare(\n"
                    "    trip_miles: float = 8.0,\n"
                    "    active_riders: float = 120.0,\n"
                    "    idle_drivers: float = 100.0,\n"
                    "    storm_index: float = 0.20,\n"
                    "    airport_zone: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if trip_miles < 1.0 or trip_miles > 50.0:\n"
                    "        raise ValueError('trip_miles out of bounds')\n"
                    "    if active_riders < 20.0 or active_riders > 400.0:\n"
                    "        raise ValueError('active_riders out of bounds')\n"
                    "    if idle_drivers < 40.0 or idle_drivers > 250.0:\n"
                    "        raise ValueError('idle_drivers out of bounds')\n"
                    "    if storm_index < 0.0 or storm_index > 1.0:\n"
                    "        raise ValueError('storm_index out of bounds')\n"
                    "    if airport_zone < 0 or airport_zone > 1:\n"
                    "        raise ValueError('airport_zone must be 0 or 1')\n"
                    "    p_idx = compute_pressure_idx(active_riders, idle_drivers)\n"
                    "    base_fare = 3.50 + 2.25 * trip_miles\n"
                    "    if p_idx <= 1.0:\n"
                    "        surge_add = 0.0\n"
                    "    elif p_idx <= 1.80:\n"
                    "        surge_add = 10.0 * (p_idx - 1.0)\n"
                    "    elif storm_index >= 0.88 and airport_zone >= 1:\n"
                    "        surge_add = 8.0 + 16.0 * (p_idx - 1.80)\n"
                    "    else:\n"
                    "        surge_add = 8.0 + 12.0 * (p_idx - 1.80)\n"
                    "    total_fare = base_fare + surge_add\n"
                    "    return {'pressure_idx': p_idx, 'total_fare': total_fare}\n"
                ),
            },
            buggy_files={
                "__init__.py": "from .fare_engine import compute_ride_fare\n",
                "demand_signal.py": (
                    "def compute_pressure_idx(active_riders: float, idle_drivers: float) -> float:\n"
                    "    return active_riders / idle_drivers\n"
                ),
                "fare_engine.py": (
                    "from .demand_signal import compute_pressure_idx\n\n"
                    "def compute_ride_fare(\n"
                    "    trip_miles: float = 8.0,\n"
                    "    active_riders: float = 120.0,\n"
                    "    idle_drivers: float = 100.0,\n"
                    "    storm_index: float = 0.20,\n"
                    "    airport_zone: int = 0,\n"
                    ") -> dict[str, float]:\n"
                    "    if trip_miles < 1.0 or trip_miles > 50.0:\n"
                    "        raise ValueError('trip_miles out of bounds')\n"
                    "    if active_riders < 20.0 or active_riders > 400.0:\n"
                    "        raise ValueError('active_riders out of bounds')\n"
                    "    if idle_drivers < 40.0 or idle_drivers > 250.0:\n"
                    "        raise ValueError('idle_drivers out of bounds')\n"
                    "    if storm_index < 0.0 or storm_index > 1.0:\n"
                    "        raise ValueError('storm_index out of bounds')\n"
                    "    if airport_zone < 0 or airport_zone > 1:\n"
                    "        raise ValueError('airport_zone must be 0 or 1')\n"
                    "    p_idx = compute_pressure_idx(active_riders, idle_drivers)\n"
                    "    base_fare = 3.50 + 2.25 * trip_miles\n"
                    "    if p_idx <= 1.0:\n"
                    "        surge_add = 0.0\n"
                    "    elif p_idx <= 1.80:\n"
                    "        surge_add = 10.0 * (p_idx - 1.0)\n"
                    "    elif storm_index >= 0.88 and airport_zone >= 1:\n"
                    "        # Silent AI bug: constant 26.5 + 16*(p_idx - 1.8) causes +$18.50 jump in storm airport corner!\n"
                    "        surge_add = 26.5 + 16.0 * (p_idx - 1.80)\n"
                    "    else:\n"
                    "        surge_add = 8.0 + 12.0 * (p_idx - 1.80)\n"
                    "    total_fare = base_fare + surge_add\n"
                    "    return {'pressure_idx': p_idx, 'total_fare': total_fare}\n"
                ),
            },
            unit_test_assertions_fn=lambda fn: (
                _check_close(_extract_val(fn(trip_miles=10.0, active_riders=90.0, idle_drivers=100.0, storm_index=0.1, airport_zone=0), "total_fare"), 26.0),
                _check_close(_extract_val(fn(trip_miles=10.0, active_riders=150.0, idle_drivers=100.0, storm_index=0.5, airport_zone=1), "total_fare"), 31.0),
                _check_close(_extract_val(fn(trip_miles=10.0, active_riders=220.0, idle_drivers=100.0, storm_index=0.3, airport_zone=1), "total_fare"), 38.8),
                _check_close(_extract_val(fn(trip_miles=10.0, active_riders=150.0, idle_drivers=100.0, storm_index=0.95, airport_zone=1), "total_fare"), 31.0),
            ),
        )
    )

    return cases

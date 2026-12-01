"""Module D: B2B SaaS unblended volume-tier cliff and upstream-clamped SLA bonus shadow."""
from __future__ import annotations


def clamp_monitored_uptime(raw_uptime_pct: float) -> float:
    """Telemetry normalizer that caps reported SLA uptime at 99.5%."""
    return min(max(90.0, raw_uptime_pct), 99.5)


def evaluate_b2b_tiered_contract(
    seats: int = 80,
    tier1_seat_price: float = 85.0,
    tier2_seat_price: float = 68.0,
    raw_uptime_pct: float = 99.2,
) -> dict[str, float]:
    """Evaluates net B2B SaaS contract billings with an unblended retro-discount cliff at 100 seats."""
    if seats < 1 or seats > 500:
        raise ValueError("seats must stay within [1, 500]")
    if tier1_seat_price < 20.0 or tier1_seat_price > 200.0:
        raise ValueError("tier1_seat_price must stay within [20.0, 200.0]")
    if tier2_seat_price < 15.0 or tier2_seat_price > 200.0:
        raise ValueError("tier2_seat_price must stay within [15.0, 200.0]")
    if raw_uptime_pct < 90.0 or raw_uptime_pct > 100.0:
        raise ValueError("raw_uptime_pct must stay within [90.0, 100.0]")

    # Unblended volume pricing: going from 99 -> 100 seats retroactively reprices all seats!
    if seats < 100:
        gross_arr = seats * tier1_seat_price
    else:
        gross_arr = seats * tier2_seat_price

    norm_uptime = clamp_monitored_uptime(raw_uptime_pct)
    # Shadowed tier: norm_uptime is capped at 99.5%, so >= 99.9% can never activate!
    if norm_uptime >= 99.9:
        sla_bonus = 500.0
    elif norm_uptime >= 99.0:
        sla_bonus = 100.0
    else:
        sla_bonus = -250.0

    net_contract_arr = gross_arr + sla_bonus
    return {
        "gross_arr": gross_arr,
        "sla_bonus": sla_bonus,
        "net_contract_arr": net_contract_arr,
    }

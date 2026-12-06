"""Assumptions for the policy-level IFRS 17 risk adjustment model.

All values are synthetic. The stresses follow the Solvency II standard formula
(Delegated Regulation (EU) 2015/35, Articles 136-142) and stand in for the
1-in-200 capital an insurer would hold for each non-financial risk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RISKS = ("mortality", "longevity", "lapse", "expense")
PRODUCTS = ("term", "annuity", "endowment")


@dataclass(frozen=True)
class Assumptions:
    # Economic and cost of capital
    discount_rate: float = 0.03          # flat risk-free rate
    cost_of_capital: float = 0.06        # Solvency II Art 39 (4.75% from 2027)
    horizon: int = 51                    # projection years (annuitants run to age 110)

    # Mortality: Gompertz-Makeham, q = 1 - exp(-(A + B * C**age)) x multiplier
    gm_a: float = 0.00022
    gm_b: float = 2.7e-6
    gm_c: float = 1.124
    max_age: int = 110

    # Expenses
    expense_inflation: float = 0.03

    # Endowment surrender basis
    sv_rate: float = 0.04                # discount rate in the surrender value formula
    sv_payout: float = 0.95              # 5% surrender penalty
    sv_min_duration: int = 2             # no surrender value in the first 2 policy years

    # Stresses (Solvency II standard formula)
    mortality_stress: float = 0.15       # Art 137: +15% mortality rates
    longevity_stress: float = 0.20       # Art 138: -20% mortality rates
    lapse_up: float = 0.50               # Art 142: lapse rates x 1.5 (capped at 100%)
    lapse_down: float = 0.50             # Art 142: lapse rates x 0.5 (fall capped at 20 points)
    lapse_down_cap: float = 0.20
    mass_lapse: float = 0.40             # Art 142: 40% instantaneous discontinuance
    expense_stress: float = 0.10         # Art 140: +10% expenses
    expense_inflation_stress: float = 0.01  # Art 140: +1 point expense inflation

    # Art 136 correlations between life sub-modules, ordered as RISKS
    correlation: tuple = (
        (1.00, -0.25, 0.00, 0.25),
        (-0.25, 1.00, 0.25, 0.25),
        (0.00, 0.25, 1.00, 0.50),
        (0.25, 0.25, 0.50, 1.00),
    )

    @property
    def v(self) -> float:
        return 1.0 / (1.0 + self.discount_rate)

    @property
    def corr(self) -> np.ndarray:
        return np.array(self.correlation)

    def q(self, age: np.ndarray, multiplier: np.ndarray) -> np.ndarray:
        base = 1.0 - np.exp(-(self.gm_a + self.gm_b * self.gm_c ** age))
        q = np.clip(base * multiplier, 0.0, 1.0)
        return np.where(age >= self.max_age, 1.0, q)


@dataclass(frozen=True)
class Basis:
    """One valuation basis: best estimate or one stressed basis."""
    name: str
    mortality_mult: float = 1.0
    lapse_mode: str = "be"              # be | up | down
    expense_mult: float = 1.0
    expense_infl_add: float = 0.0


def bases(a: Assumptions) -> dict[str, Basis]:
    return {
        "be": Basis("be"),
        "mortality": Basis("mortality", mortality_mult=1 + a.mortality_stress),
        "longevity": Basis("longevity", mortality_mult=1 - a.longevity_stress),
        "lapse_up": Basis("lapse_up", lapse_mode="up"),
        "lapse_down": Basis("lapse_down", lapse_mode="down"),
        "expense": Basis("expense", expense_mult=1 + a.expense_stress,
                         expense_infl_add=a.expense_inflation_stress),
    }


def stressed_lapse(w: np.ndarray, mode: str, a: Assumptions) -> np.ndarray:
    if mode == "up":
        return np.minimum(w * (1 + a.lapse_up), 1.0)
    if mode == "down":
        return w - np.minimum(w * a.lapse_down, a.lapse_down_cap)
    return w

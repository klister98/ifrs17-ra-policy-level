"""Independent checks on the model. Each check recomputes something a different way."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .assumptions import RISKS, Assumptions, bases
from .model import FullResult, run_full
from .projection import project, surrender_value


def forward_bel(book: pd.DataFrame, a: Assumptions) -> np.ndarray:
    """BEL at t = 0 by projecting expected cash flows forwards year by year and
    discounting them, with no recursion. Must equal the backward recursion."""
    be = project(book, a, bases(a)["be"])
    n, T = be.q.shape
    prod = book["product"].to_numpy()
    SA = book["sum_assured"].to_numpy(float)
    P = np.where(prod == "annuity", 0.0, book["premium"].to_numpy(float))
    A = book["annuity"].to_numpy(float)
    rem = book["term"].to_numpy() - book["duration"].to_numpy()
    total = np.zeros(n)
    alive = be.active[:, 0].astype(float)
    for k in range(T):
        live = alive * be.active[:, k]
        q, w = be.q[:, k], be.w[:, k]
        start = be.expense_level[:, k] - P
        deaths = np.where(prod == "annuity", 0.0, q * SA)
        ann = np.where(prod == "annuity", (1 - q) * A, 0.0)
        maturity = np.where((prod == "endowment") & (rem - k == 1), (1 - q) * SA, 0.0)
        surr = np.where(prod == "endowment", (1 - q) * w * be.sv_next[:, k], 0.0)
        total += live * (a.v ** k * start + a.v ** (k + 1) * (deaths + ann + maturity + surr))
        stay = np.where(prod == "annuity", 1 - q, (1 - q) * (1 - w))
        stay = np.where((prod == "endowment") & (rem - k == 1), 0.0, stay)
        alive = live * stay
    return total


def run_checks(res: FullResult, factor_sets: dict | None = None) -> pd.DataFrame:
    a, book, be = res.a, res.book, res.be
    rows = []

    def add(name, value, tol, note):
        rows.append({"check": name, "value": float(value), "tolerance": tol,
                     "pass": bool(abs(value) <= tol), "what it shows": note})

    fwd = forward_bel(book, a)
    add("BEL: backward recursion vs forward cash flows (max abs diff, EUR)",
        np.abs(fwd - be.bel[:, 0]).max(), 1e-6,
        "The BEL recursion equals discounting the expected cash flows directly")

    comp = (be.pv["expenses"] + be.pv["claims"] + be.pv["annuity"] + be.pv["maturity"]
            + be.pv["surrender"] - be.pv["premiums"])
    add("BEL equals the sum of its components (max abs diff)", np.abs(comp - be.bel).max(), 1e-6,
        "Premiums, expenses, claims, annuities, maturities and surrenders add up")

    a0 = replace(a, mortality_stress=0.0, longevity_stress=0.0, lapse_up=0.0, lapse_down=0.0,
                 mass_lapse=0.0, expense_stress=0.0, expense_inflation_stress=0.0)
    zero = run_full(book, a0)
    add("Zero stresses give zero capital (max, EUR)", zero.capital[list(RISKS)].to_numpy().max(), 1e-6,
        "Capital comes only from the stresses")

    add("Euler by risk adds up to the diversified capital (max abs diff)",
        np.abs(res.euler_risk.sum(1) - res.diversified).max(), 1e-6,
        "The allocation is complete each year")
    add("Euler by product adds up to the diversified capital (max abs diff)",
        np.abs(res.euler_product.sum(1) - res.diversified).max(), 1e-6,
        "Products share all of the diversified capital")
    ra_prod = res.ra[["term", "annuity", "endowment"]].sum(1)
    add("RA by product adds up to the total RA (max abs diff)", np.abs(ra_prod - res.ra["total"]).max(), 1e-6,
        "The RA allocation is complete")

    C = res.diversified.to_numpy()
    direct = a.cost_of_capital * (C * a.v ** (np.arange(len(C)) + 1)).sum()
    add("RA recursion vs direct sum of discounted capital costs (abs diff)",
        direct - res.ra["total"].iloc[0], 1e-6, "RA(0) = sum of CoC x C(t) x v^(t+1)")

    add("Diversified capital never exceeds the simple sum (max excess)",
        max(0.0, (C - res.capital[list(RISKS)].sum(1).to_numpy()).max()), 1e-6,
        "Correlations below 1 can only reduce capital")

    inf = be.inforce
    add("In-force probabilities never increase (max rise)", max(0.0, np.diff(inf, axis=1).max()), 1e-12,
        "Decrements only remove policies")

    end = book["product"].to_numpy() == "endowment"
    sv = surrender_value(book["duration"].to_numpy(), book["term"].to_numpy(), book["sum_assured"].to_numpy(float), a)
    early = end & (book["duration"].to_numpy() < a.sv_min_duration)
    add("Surrender value is zero in the first 2 policy years (max, EUR)", sv[early].max() if early.any() else 0.0, 0.0,
        "The surrender scale follows the product terms")
    add("Surrender value never exceeds the sum assured (max excess, EUR)",
        max(0.0, (sv[end] - book["sum_assured"].to_numpy(float)[end]).max()), 0.0, "Sanity check on the surrender scale")

    at_issue = book.assign(age=book["age"] - book["duration"], duration=0)
    bel_issue = project(at_issue, a, bases(a)["be"]).bel[:, 0]
    priced = book["product"].isin(["term", "endowment"]).to_numpy()
    add("Every term and endowment policy was profitable at issue (max BEL at issue, EUR)",
        max(0.0, bel_issue[priced].max()), 0.01, "Premiums include a profit loading, so BEL at issue < 0")

    if factor_sets is not None:
        from .factors import apply, full_components
        full0 = full_components(res).iloc[0]
        fl0 = apply(res, factor_sets["flat"]).iloc[0]
        add("Flat factors reproduce full-method capital at t = 0 (max abs diff, EUR)",
            np.abs(fl0[list(RISKS)] - full0[list(RISKS)]).max(), 1e-4,
            "Factors are calibrated at t = 0, so they must match there")

    return pd.DataFrame(rows)

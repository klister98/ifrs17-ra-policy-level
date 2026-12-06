"""Policy-level projection: one row per policyholder, one column per future year.

Timing (annual, from the valuation date t = 0):
- Premiums and expenses are paid at the start of each policy year.
- Death benefits, annuity payments, maturity values and surrender values are paid
  at the end of the year.
- Deaths happen before lapses within a year. There are no lapses in an
  endowment's final year, and annuities cannot lapse.

The BEL at time t is the value, per policy still in force at t, of all future cash
flows from t onwards. It is built by backward recursion:

    PV(t) = start-of-year flow(t) + v x end-of-year flow(t) + v x continue(t) x PV(t+1)

where continue(t) is the probability that the policy is still in force, and has
not matured, at t+1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .assumptions import Assumptions, Basis, stressed_lapse

COMPONENTS = ("premiums", "expenses", "claims", "annuity", "maturity", "surrender")


@dataclass
class Projection:
    basis: str
    pv: dict              # component -> array (n, T+1)
    bel: np.ndarray       # (n, T+1): expenses + claims + annuity + maturity + surrender - premiums
    q: np.ndarray         # (n, T)
    w: np.ndarray         # (n, T) lapse rates actually applied
    cont: np.ndarray      # (n, T) probability of continuing from t to t+1
    active: np.ndarray    # (n, T) policy in force and not yet matured at the start of year t
    sv: np.ndarray        # (n, T+1) surrender value available at t (endowments)
    inforce: np.ndarray   # (n, T+1) probability in force at t, from t = 0 on this basis
    expense_level: np.ndarray  # (n, T) expense paid at t on this basis
    sv_next: np.ndarray   # (n, T) surrender value paid at the end of year t to a lapser


def _arrays(book: pd.DataFrame):
    get = lambda c: (book[c].to_numpy(dtype=float) if c in book else np.zeros(len(book)))
    return {c: get(c) for c in ("age", "duration", "term", "sum_assured", "premium",
                                 "annuity", "lapse_rate", "mort_mult", "expense")}


def surrender_value(duration: np.ndarray, term: np.ndarray, sum_assured: np.ndarray,
                    a: Assumptions) -> np.ndarray:
    """Surrender value at policy duration D (years since inception) for an endowment:
    the discounted value of the sum assured earned so far, less a 5% penalty, and zero
    in the first two policy years."""
    d = np.asarray(duration, dtype=float)
    n = np.maximum(np.asarray(term, dtype=float), 1.0)
    earned = np.clip(d / n, 0.0, 1.0)
    value = a.sv_payout * sum_assured * earned * (1 + a.sv_rate) ** (-(n - d))
    return np.where((d >= a.sv_min_duration) & (d < n), value, 0.0)


def project(book: pd.DataFrame, a: Assumptions, basis: Basis,
            premium: np.ndarray | None = None) -> Projection:
    x = _arrays(book)
    if premium is not None:
        x["premium"] = np.asarray(premium, dtype=float)
    prod = book["product"].to_numpy()
    is_term, is_ann, is_end = prod == "term", prod == "annuity", prod == "endowment"
    n, T = len(book), a.horizon
    t = np.arange(T)
    v = a.v

    age_t = x["age"][:, None] + t[None, :]
    dur_t = x["duration"][:, None] + t[None, :]
    rem_t = x["term"][:, None] - dur_t                     # years left for term/endowment
    active = np.where(is_ann[:, None], age_t < a.max_age, rem_t > 0)

    q = a.q(age_t, x["mort_mult"][:, None] * basis.mortality_mult)
    w_base = np.where(is_ann, 0.0, x["lapse_rate"])[:, None] * np.ones((1, T))
    w = stressed_lapse(w_base, basis.lapse_mode, a)
    final_year = is_end[:, None] & (rem_t == 1)
    w = np.where(final_year, 0.0, w)

    cont = np.where(is_ann[:, None], 1 - q, (1 - q) * (1 - w))
    cont = np.where(final_year, 0.0, cont)
    cont = np.where(active, cont, 0.0)

    infl = (1 + a.expense_inflation + basis.expense_infl_add) ** t
    expense_level = (x["expense"] * basis.expense_mult)[:, None] * infl[None, :]

    sv_next = np.where(is_end[:, None],
                       surrender_value(dur_t + 1, x["term"][:, None], x["sum_assured"][:, None], a), 0.0)
    sv_now = np.zeros((n, T + 1))
    sv_now[:, :T] = np.where(is_end[:, None] & active,
                             surrender_value(dur_t, x["term"][:, None], x["sum_assured"][:, None], a), 0.0)

    start = {
        "premiums": np.where(is_ann[:, None], 0.0, x["premium"][:, None]) * np.ones((1, T)),
        "expenses": expense_level,
    }
    end = {
        "claims": np.where(is_ann[:, None], 0.0, q * x["sum_assured"][:, None]),
        "annuity": np.where(is_ann[:, None], (1 - q) * x["annuity"][:, None], 0.0),
        "maturity": np.where(final_year, (1 - q) * x["sum_assured"][:, None], 0.0),
        "surrender": np.where(is_end[:, None], (1 - q) * w * sv_next, 0.0),
    }
    pv = {}
    for c in COMPONENTS:
        flow_start = start.get(c, np.zeros((n, T)))
        flow_end = end.get(c, np.zeros((n, T)))
        out = np.zeros((n, T + 1))
        for k in range(T - 1, -1, -1):
            val = flow_start[:, k] + v * flow_end[:, k] + v * cont[:, k] * out[:, k + 1]
            out[:, k] = np.where(active[:, k], val, 0.0)
        pv[c] = out
    bel = (pv["expenses"] + pv["claims"] + pv["annuity"] + pv["maturity"] + pv["surrender"]
           - pv["premiums"])

    inforce = np.zeros((n, T + 1))
    inforce[:, 0] = active[:, 0]
    for k in range(T):
        inforce[:, k + 1] = inforce[:, k] * cont[:, k]

    sv_paid = np.where(is_end[:, None] & active, sv_next, 0.0)
    return Projection(basis.name, pv, bel, q, w, cont, active, sv_now, inforce, expense_level, sv_paid)


def expense_shock_bel(be: Projection, book: pd.DataFrame, a: Assumptions) -> np.ndarray:
    """BEL at each t after an instantaneous expense shock at t: expenses +10% from t,
    with inflation 1 point higher from t onwards (not from the valuation date).

    Expenses do not affect decrements, so only the PV of expenses changes:
    PV'(t) = 1.1 x expense(t) x G'(t), with G'(t) = 1 + v x g' x continue(t) x G'(t+1).
    """
    n, T = be.q.shape
    g = 1 + a.expense_inflation + a.expense_inflation_stress
    G = np.zeros((n, T + 1))
    for k in range(T - 1, -1, -1):
        G[:, k] = np.where(be.active[:, k], 1 + a.v * g * be.cont[:, k] * G[:, k + 1], 0.0)
    pv_exp_stressed = np.zeros((n, T + 1))
    pv_exp_stressed[:, :T] = (1 + a.expense_stress) * be.expense_level * G[:, :T]
    return be.bel + pv_exp_stressed - be.pv["expenses"]


def lapse_sensitivity(be: Projection, a: Assumptions) -> np.ndarray:
    """E(t): BEL released, net of surrender values paid, by the policies expected to lapse
    in each future year, per policy in force at t:

        E(t) = v (1 - q) w [BEL(t+1) - SV(t+1)] + v x continue(t) x E(t+1)

    E > 0: lapsing policies leave behind a liability bigger than what they are paid, so
    more lapses help and fewer lapses hurt. E < 0: lapsing policies take profit away.
    """
    n, T = be.q.shape
    E = np.zeros((n, T + 1))
    for k in range(T - 1, -1, -1):
        released = (1 - be.q[:, k]) * be.w[:, k] * (be.bel[:, k + 1] - be.sv_next[:, k])
        val = a.v * released + a.v * be.cont[:, k] * E[:, k + 1]
        E[:, k] = np.where(be.active[:, k], val, 0.0)
    return E


def price_premiums(book: pd.DataFrame, a: Assumptions, loading: dict) -> np.ndarray:
    """Office premium at inception = loading x (PV benefits + PV expenses) / PV of 1 a year,
    on the best-estimate basis, from the policy's inception age and full term."""
    from .assumptions import bases
    at_issue = book.assign(age=book["age"] - book["duration"], duration=0.0)
    unit = project(at_issue, a, bases(a)["be"], premium=np.ones(len(book)))
    cost = (unit.pv["expenses"] + unit.pv["claims"] + unit.pv["maturity"]
            + unit.pv["surrender"])[:, 0]
    ann = unit.pv["premiums"][:, 0]
    load = book["product"].map(loading).fillna(1.0).to_numpy()
    prem = np.where(ann > 0, load * cost / np.where(ann > 0, ann, 1.0), 0.0)
    return np.round(prem, 2)

"""Full method: capital for each non-financial risk at every future year, combined with
correlations, and the cost-of-capital risk adjustment.

For each policy and each future year t, every stress is applied as an instantaneous
shock at t to the remaining cash flows, and the capital is the increase in the BEL.
Following the Solvency II standard formula, a stress applies only to the policies it
hurts, and lapse capital is the worst of lapse up, lapse down and a 40% mass lapse.
Each future year is treated as a new valuation date, so the policies a stress hurts
are identified again at every t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .assumptions import PRODUCTS, RISKS, Assumptions, bases
from .projection import Projection, expense_shock_bel, lapse_sensitivity, project


@dataclass
class FullResult:
    book: pd.DataFrame
    be: Projection
    deltas: dict             # stress -> (n, T+1) BEL increase per policy in force at t
    in_set: dict             # stress -> (n,) bool: the stress hurts this policy at t = 0
    by_product: dict         # stress -> DataFrame (t x product) capital before flooring
    capital: pd.DataFrame    # t x risk (book level), plus lapse scenario detail
    lapse_binding: pd.Series
    product_capital: dict    # risk -> DataFrame (t x product) capital split by product
    diversified: pd.Series   # C(t)
    euler_risk: pd.DataFrame # t x risk
    euler_product: pd.DataFrame  # t x product
    ra: pd.DataFrame         # t x [total, by product, standalone by risk]
    exposures: dict          # name -> (n, T+1) per policy in force at t
    a: Assumptions


def diversify(c: np.ndarray, R: np.ndarray) -> np.ndarray:
    """C = sqrt(c' R c) row by row, for c of shape (T, k)."""
    return np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", c, R, c), 0.0))


def euler(c: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Euler allocation of sqrt(c' R c) to each risk: c_i (R c)_i / C."""
    C = diversify(c, R)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = c * (c @ R) / C[:, None]
    return np.nan_to_num(out)


def ra_path(capital: np.ndarray, a: Assumptions) -> np.ndarray:
    """RA(t) = CoC x C(t) x v + v x RA(t+1): the cost of holding the capital each year,
    paid at the end of that year."""
    T = len(capital)
    ra = np.zeros(T + 1)
    for k in range(T - 1, -1, -1):
        ra[k] = a.cost_of_capital * capital[k] * a.v + a.v * ra[k + 1]
    return ra[:T]


def run_full(book: pd.DataFrame, a: Assumptions | None = None) -> FullResult:
    a = a or Assumptions()
    B = bases(a)
    be = project(book, a, B["be"])
    T = a.horizon
    prod = book["product"].to_numpy()

    deltas = {name: project(book, a, B[name]).bel - be.bel
              for name in ("mortality", "longevity", "lapse_up", "lapse_down")}
    deltas["expense"] = expense_shock_bel(be, book, a) - be.bel
    strain = np.maximum(be.sv - be.bel, 0.0)                    # surrender strain per policy
    deltas["mass_lapse"] = a.mass_lapse * np.where(np.c_[be.active, np.zeros(len(book), bool)], strain, 0.0)

    # Policy-level identification (Arts 137, 138, 142): a stress applies to the policies it
    # hurts, so each policy contributes max(increase in BEL, 0). in_set records t = 0.
    in_set = {k: d[:, 0] > 0 for k, d in deltas.items()}

    w = be.inforce                                              # weight: in force at t, from t = 0
    by_product = {}
    for k, d in deltas.items():
        contrib = np.maximum(d, 0.0) * w
        by_product[k] = pd.DataFrame({p: contrib[prod == p, :T].sum(0) for p in PRODUCTS})

    tot = {k: v.sum(1).clip(lower=0) for k, v in by_product.items()}
    lapse_options = pd.DataFrame({"lapse_up": tot["lapse_up"], "lapse_down": tot["lapse_down"],
                                  "mass_lapse": tot["mass_lapse"]})
    lapse_binding = lapse_options.idxmax(axis=1).where(lapse_options.max(axis=1) > 0, "none")

    capital = pd.DataFrame({"mortality": tot["mortality"], "longevity": tot["longevity"],
                            "lapse": lapse_options.max(axis=1), "expense": tot["expense"]})
    capital.index.name = "t"

    def split(k: str, total: pd.Series) -> pd.DataFrame:
        bp = by_product[k].clip(lower=0)
        share = bp.div(bp.sum(1).replace(0, np.nan), axis=0).fillna(0)
        return share.mul(total, axis=0)

    product_capital = {"mortality": split("mortality", capital["mortality"]),
                       "longevity": split("longevity", capital["longevity"]),
                       "expense": split("expense", capital["expense"])}
    lapse_split = pd.DataFrame(0.0, index=capital.index, columns=list(PRODUCTS))
    for scen in ("lapse_up", "lapse_down", "mass_lapse"):
        rows = lapse_binding == scen
        lapse_split.loc[rows] = split(scen, capital["lapse"]).loc[rows]
    product_capital["lapse"] = lapse_split

    R = a.corr
    c = capital[list(RISKS)].to_numpy()
    C = diversify(c, R)
    eu = euler(c, R)
    euler_risk = pd.DataFrame(eu, columns=list(RISKS))
    eu_prod = np.zeros((T, len(PRODUCTS)))
    for i, r in enumerate(RISKS):
        cap_r = capital[r].replace(0, np.nan)
        share = product_capital[r].div(cap_r, axis=0).fillna(0).to_numpy()
        eu_prod += share * eu[:, [i]]
    euler_product = pd.DataFrame(eu_prod, columns=list(PRODUCTS))

    ra = pd.DataFrame({"total": ra_path(C, a)})
    for j, p in enumerate(PRODUCTS):
        ra[p] = ra_path(eu_prod[:, j], a)
    for r in RISKS:
        ra[f"standalone_{r}"] = ra_path(capital[r].to_numpy(), a)
    for p in PRODUCTS:                                         # each product on its own
        cp = np.column_stack([product_capital[r][p].to_numpy() for r in RISKS])
        ra[f"alone_{p}"] = ra_path(diversify(cp, R), a)
    ra.index.name = "t"

    E = lapse_sensitivity(be, a)
    exposures = {
        "pv_claims": be.pv["claims"], "pv_annuity": be.pv["annuity"],
        "pv_maturity": be.pv["maturity"], "pv_expenses": be.pv["expenses"],
        "lapse_hurt_by_up": np.maximum(-E, 0.0), "lapse_hurt_by_down": np.maximum(E, 0.0),
        "surrender_strain": np.where(np.c_[be.active, np.zeros(len(book), bool)], strain, 0.0),
        "lapse_sensitivity": E,
    }
    return FullResult(book, be, deltas, in_set, by_product, capital.assign(
        lapse_up=lapse_options["lapse_up"], lapse_down=lapse_options["lapse_down"],
        mass_lapse=lapse_options["mass_lapse"]), lapse_binding, product_capital,
        pd.Series(C, name="diversified"), euler_risk, euler_product, ra, exposures, a)


def summary(res: FullResult) -> dict:
    a, be, book = res.a, res.be, res.book
    prod = book["product"].to_numpy()
    bel0 = {p: float(be.bel[prod == p, 0].sum()) for p in PRODUCTS}
    ra0 = res.ra.iloc[0]
    standalone_sum = float(sum(ra0[f"standalone_{r}"] for r in RISKS))
    return {
        "policies": len(book),
        "bel": bel0, "bel_total": sum(bel0.values()),
        "capital_t0": res.capital.loc[0, list(RISKS)].to_dict(),
        "lapse_binding_t0": res.lapse_binding.iloc[0],
        "diversified_t0": float(res.diversified.iloc[0]),
        "ra_total": float(ra0["total"]),
        "ra_by_product": {p: float(ra0[p]) for p in PRODUCTS},
        "ra_alone_by_product": {p: float(ra0[f"alone_{p}"]) for p in PRODUCTS},
        "ra_standalone_sum": standalone_sum,
        "diversification_benefit": 1 - float(ra0["total"]) / standalone_sum if standalone_sum else 0.0,
        "ra_pct_bel": float(ra0["total"]) / sum(bel0.values()),
    }

"""Factor method: the shortcut insurers use so they don't re-run every stress every year.

Calibrate at t = 0: factor = capital / exposure, for each risk component and product
(and, for mortality and longevity, each attained-age band). Then project
capital(t) = factor x exposure(t) from the best-estimate projection only, combine the
risks with the correlation matrix each year, and build the RA as in the full method.

Factors are calibrated on standalone (undiversified) capital, so diversification is
applied each year outside the factors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .assumptions import PRODUCTS, RISKS, Assumptions
from .model import FullResult, diversify, ra_path

# Which best-estimate quantity drives each component, by product (None = no capital)
EXPOSURE = {
    "mortality": {"term": "pv_claims", "annuity": None, "endowment": "pv_claims"},
    "longevity": {"term": None, "annuity": "pv_annuity", "endowment": "pv_maturity"},
    "lapse_up": {p: "lapse_hurt_by_up" for p in PRODUCTS},
    "lapse_down": {p: "lapse_hurt_by_down" for p in PRODUCTS},
    "mass_lapse": {p: "surrender_strain" for p in PRODUCTS},
    "expense": {p: "pv_expenses" for p in PRODUCTS},
}
COMPONENTS = tuple(EXPOSURE)
BANDED = ("mortality", "longevity")
BAND_WIDTH = 5


def _band(age: np.ndarray) -> np.ndarray:
    return (np.asarray(age) // BAND_WIDTH) * BAND_WIDTH


def _policy_capital(res: FullResult, comp: str) -> np.ndarray:
    """Per policy, weighted by in-force: max(increase in BEL, 0) at every t."""
    return np.maximum(res.deltas[comp], 0.0) * res.be.inforce


def _policy_exposure(res: FullResult, name: str) -> np.ndarray:
    return res.exposures[name] * res.be.inforce


def calibrate(res: FullResult, banded: bool = False, run_off: bool = False) -> pd.DataFrame:
    """Factors from the full method.

    banded=False: one factor per component and product, from t = 0 (the flat method).
    banded=True: mortality and longevity factors by 5-year attained-age band, from the
        ages in the book at t = 0. Ages the book has not reached yet borrow the nearest band.
    run_off=True (with banded): the age-band factors pool every projection year of the
        yearly full-method run, so every age the book will reach has its own factor.
    """
    T = res.a.horizon
    prod = res.book["product"].to_numpy()
    age_t = res.book["age"].to_numpy()[:, None] + np.arange(T)[None, :]
    rows = []
    for comp in COMPONENTS:
        cap_all = _policy_capital(res, comp)[:, :T]
        for p in PRODUCTS:
            name = EXPOSURE[comp][p]
            if name is None:
                continue
            exp_all = _policy_exposure(res, name)[:, :T]
            m = prod == p
            if banded and comp in BANDED:
                cols = slice(None) if run_off else slice(0, 1)
                ages = _band(age_t[m][:, cols]).ravel()
                cap = cap_all[m][:, cols].ravel()
                exp = exp_all[m][:, cols].ravel()
                for b in np.unique(ages[exp > 0]):
                    mb = ages == b
                    rows.append((comp, p, int(b), cap[mb].sum(), exp[mb].sum()))
            else:
                rows.append((comp, p, -1, cap_all[m, 0].sum(), exp_all[m, 0].sum()))
    f = pd.DataFrame(rows, columns=["component", "product", "band", "capital_t0", "exposure_t0"])
    f["factor"] = np.where(f["exposure_t0"] > 0, f["capital_t0"] / f["exposure_t0"].where(f["exposure_t0"] > 0, 1), 0.0)
    f["exposure"] = [EXPOSURE[c][p] for c, p in zip(f["component"], f["product"])]
    return f


def _band_factor(table: pd.DataFrame, bands: np.ndarray) -> np.ndarray:
    """Factor for each attained-age band; bands never seen in calibration take the
    nearest calibrated band."""
    known = table["band"].to_numpy()
    vals = table["factor"].to_numpy()
    idx = np.abs(bands[..., None] - known[None, None, :]).argmin(-1)
    return vals[idx]


def apply(res: FullResult, factors: pd.DataFrame) -> pd.DataFrame:
    """Project capital by component with the factors; returns t x component (book level)
    plus the four risks and the diversified capital."""
    T = res.a.horizon
    prod = res.book["product"].to_numpy()
    age_t = res.book["age"].to_numpy()[:, None] + np.arange(T)[None, :]
    out = {}
    for comp in COMPONENTS:
        total = np.zeros(T)
        for p in PRODUCTS:
            ft = factors[(factors["component"] == comp) & (factors["product"] == p)]
            if ft.empty:
                continue
            m = prod == p
            exp = _policy_exposure(res, ft["exposure"].iloc[0])[m, :T]
            if (ft["band"] >= 0).any():
                fac = _band_factor(ft, _band(age_t[m]))
            else:
                fac = ft["factor"].iloc[0]
            total += (fac * exp).sum(0)
        out[comp] = total
    df = pd.DataFrame(out)
    df["lapse"] = df[["lapse_up", "lapse_down", "mass_lapse"]].max(axis=1)
    df["diversified"] = diversify(df[list(RISKS)].to_numpy(), res.a.corr)
    df.index.name = "t"
    return df


def factor_ra(res: FullResult, factors: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    cap = apply(res, factors)
    return cap, float(ra_path(cap["diversified"].to_numpy(), res.a)[0])


def full_components(res: FullResult) -> pd.DataFrame:
    """The full method's capital by component, on the same footing as apply()."""
    T = res.a.horizon
    df = pd.DataFrame({c: _policy_capital(res, c)[:, :T].sum(0) for c in COMPONENTS})
    df["lapse"] = df[["lapse_up", "lapse_down", "mass_lapse"]].max(axis=1)
    df["diversified"] = res.diversified.to_numpy()
    df.index.name = "t"
    return df


METHODS = {
    "flat": dict(banded=False),
    "banded_t0": dict(banded=True),
    "banded_run_off": dict(banded=True, run_off=True),
}
METHOD_LABELS = {
    "flat": "Flat factors (t = 0)",
    "banded_t0": "Age bands (t = 0 ages)",
    "banded_run_off": "Age bands (full run-off)",
}


def calibrate_all(res: FullResult) -> dict:
    return {k: calibrate(res, **kw) for k, kw in METHODS.items()}


def compare(res: FullResult, factor_sets: dict) -> dict:
    """RA and capital paths for each factor method against the full method."""
    full_ra = float(res.ra["total"].iloc[0])
    out = {"full_ra": full_ra, "cap_full": full_components(res), "methods": {}}
    for k, f in factor_sets.items():
        cap, ra0 = factor_ra(res, f)
        out["methods"][k] = {"ra": ra0, "error": ra0 / full_ra - 1, "capital": cap}
    return out

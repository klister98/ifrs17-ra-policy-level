"""Synthetic book of individual policyholders: one row per policy.

Entirely made up: no company data. Premiums are priced at inception on the
best-estimate basis with a profit loading, so the book looks like real priced
business: term assurance with a healthy margin, endowments (savings) with a thin one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .assumptions import Assumptions
from .projection import price_premiums

LOADING = {"term": 1.25, "endowment": 1.06}


def generate_book(a: Assumptions, n_term: int = 3000, n_annuity: int = 300,
                  n_endowment: int = 1200, seed: int = 2026,
                  loading: dict | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Term assurance
    t_term = rng.choice([10, 15, 20, 25, 30], n_term)
    t_age = rng.integers(25, 56, n_term)
    t_dur = np.array([rng.integers(0, min(n - 1, age - 20) + 1) for n, age in zip(t_term, t_age)])
    term = pd.DataFrame({
        "product": "term", "age": t_age, "duration": t_dur, "term": t_term,
        "sum_assured": rng.choice([50_000, 100_000, 200_000, 300_000, 500_000], n_term),
        "annuity": 0.0,
        "lapse_rate": rng.uniform(0.03, 0.08, n_term).round(4),
        "mort_mult": rng.uniform(0.8, 1.2, n_term).round(3),
        "expense": rng.uniform(40, 80, n_term).round(2),
    })

    # Immediate annuities (in payment)
    a_age = rng.integers(60, 86, n_annuity)
    ann = pd.DataFrame({
        "product": "annuity", "age": a_age,
        "duration": np.array([rng.integers(0, age - 59) for age in a_age]),
        "term": 0, "sum_assured": 0.0,
        "annuity": rng.choice([6_000, 9_000, 12_000, 18_000, 24_000], n_annuity),
        "lapse_rate": 0.0,
        "mort_mult": rng.uniform(0.65, 0.90, n_annuity).round(3),
        "expense": rng.uniform(70, 110, n_annuity).round(2),
    })

    # Endowments (savings with life cover): sum assured on death or at maturity,
    # surrender value on lapse
    e_term = rng.choice([10, 15, 20, 25], n_endowment)
    e_age = rng.integers(25, 61, n_endowment)
    e_dur = np.array([rng.integers(0, min(n - 1, age - 18) + 1) for n, age in zip(e_term, e_age)])
    endow = pd.DataFrame({
        "product": "endowment", "age": e_age, "duration": e_dur, "term": e_term,
        "sum_assured": rng.choice([20_000, 50_000, 75_000, 100_000, 150_000, 200_000], n_endowment),
        "annuity": 0.0,
        "lapse_rate": rng.uniform(0.02, 0.07, n_endowment).round(4),
        "mort_mult": rng.uniform(0.8, 1.2, n_endowment).round(3),
        "expense": rng.uniform(50, 90, n_endowment).round(2),
    })

    book = pd.concat([term, ann, endow], ignore_index=True)
    for c in ("age", "duration", "term"):
        book[c] = book[c].astype(int)
    for c in ("sum_assured", "annuity"):
        book[c] = book[c].astype(float)
    book.insert(0, "policy_id", [f"{p[0].upper()}{i:05d}" for i, p in enumerate(book["product"])])
    book["premium"] = price_premiums(book, a, loading or LOADING)
    cols = ["policy_id", "product", "age", "duration", "term", "sum_assured", "premium",
            "annuity", "lapse_rate", "mort_mult", "expense"]
    return book[cols]


def variant(book: pd.DataFrame, a: Assumptions, *, age_shift: int | dict = 0,
            products: tuple | None = None, loading: dict | None = None,
            lapse_mult: float = 1.0) -> pd.DataFrame:
    """A test book the factors never saw: older policyholders, a different product mix,
    thinner margins or different lapse rates. Premiums are re-priced when ages or
    loadings change; a change in lapse rates is treated as behaviour after issue."""
    b = book.copy()
    if products is not None:
        b = b[b["product"].isin(products)].reset_index(drop=True)
    shift = age_shift if isinstance(age_shift, dict) else {p: age_shift for p in b["product"].unique()}
    for p, k in shift.items():
        b.loc[b["product"] == p, "age"] += k
    if lapse_mult != 1.0:
        b["lapse_rate"] = (b["lapse_rate"] * lapse_mult).clip(upper=1.0).round(4)
    if any(shift.values()) or loading is not None:
        b["premium"] = price_premiums(b, a, loading or LOADING)
    return b

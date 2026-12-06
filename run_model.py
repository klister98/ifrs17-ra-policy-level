"""Run the policy-level RA model end to end and write the Excel output.

    python run_model.py [output.xlsx]
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from rafull.assumptions import Assumptions
from rafull.book import generate_book, variant
from rafull.checks import run_checks
from rafull.excel import write_workbook
from rafull.factors import calibrate_all, compare, factor_ra
from rafull.model import run_full, summary

TESTS = [
    ("Base book (in sample)", "The book the factors were calibrated on", {}),
    ("Policyholders 5 years older", "Every policyholder 5 years older; premiums re-priced", dict(age_shift=5)),
    ("Annuitants 10 years older", "Only the annuity book ages", dict(age_shift={"annuity": 10})),
    ("Lapse rates 50% higher", "Policyholders lapse more after issue; premiums unchanged", dict(lapse_mult=1.5)),
    ("Thinner margins", "Premium loadings: term 10% (was 25%), endowment 2% (was 6%)",
     dict(loading={"term": 1.10, "endowment": 1.02})),
    ("No term business", "Annuities and endowments only: less diversification", dict(products=("annuity", "endowment"))),
]


def main(out: str = "IFRS17_RA_Policy_Level_Model.xlsx") -> dict:
    a = Assumptions()
    book = generate_book(a)
    res = run_full(book, a)
    factor_sets = calibrate_all(res)
    comparison = compare(res, factor_sets)
    rows = []
    for name, change, kw in TESTS:
        b = variant(book, a, **kw) if kw else book
        r = run_full(b, a)
        row = {"test": name, "change": change, "full_ra": float(r.ra["total"].iloc[0]),
               "binding": str(r.lapse_binding.iloc[0]).replace("_", " ")}
        for m, f in factor_sets.items():
            row[m] = factor_ra(r, f)[1]
        rows.append(row)
    oos = pd.DataFrame(rows)
    checks = run_checks(res, factor_sets)
    write_workbook(out, res, factor_sets, comparison, oos, checks, a)
    s = summary(res)
    s["factor_errors"] = {m: v["error"] for m, v in comparison["methods"].items()}
    s["out_of_sample"] = oos.assign(**{f"{m}_error": oos[m] / oos["full_ra"] - 1 for m in factor_sets}).to_dict("records")
    s["checks_pass"] = bool(checks["pass"].all())
    return s


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "IFRS17_RA_Policy_Level_Model.xlsx"
    print(json.dumps(main(out), indent=1, default=float))

# IFRS 17 Risk Adjustment: Policy-Level Model

A cost-of-capital risk adjustment (IFRS 17 para 37, B86–B92) for a book of 4,500 individual policyholders across three products, with a factor-method study. Python runs the projections; the Excel output shows every step, with the diversification, allocation and RA recursions as live formulas.

> **Built with AI assistance** as a learning model. All data is synthetic: a 6% cost of capital, Solvency II-style stresses and a made-up book. Nothing here is any company's data or calibration.

## The book

| Product | Policies | What's modelled |
| --- | --- | --- |
| Term assurance | 3,000 | Ages 25–55, terms 10–30 years, sums assured €50k–500k, lapse 3–8%, priced with a 25% loading |
| Immediate annuities | 300 | Ages 60–85, €6k–24k a year, mortality 65–90% of the table |
| Endowments (savings) | 1,200 | Ages 25–60, terms 10–25 years, surrender values with a 5% penalty and none in the first 2 years, 6% loading |

Every policy has its own age, duration, term, sum assured, premium, lapse rate, mortality multiplier and expense.

## Method

1. **Project** each policy on the best-estimate basis and on each stressed basis (Solvency II Arts 137–142): mortality +15%, longevity −20%, lapse up ×1.5, lapse down ×0.5, a 40% mass lapse, and expenses +10% with inflation +1 point.
2. **Capital** at every future year t: each stress is a shock at t, applied to the policies it hurts. Risk capital = Σ policies (probability in force at t) × max(stressed BEL − BEL, 0). Lapse = the worst of up, down and mass.
3. **Diversify** each year with the Art 136 correlations, C(t) = √(cᵀRc), and allocate with Euler by risk and by product.
4. **RA**(t) = CoC × C(t) × v + v × RA(t+1).

## Results (base book)

| | EUR |
| --- | --- |
| BEL | 94.5m |
| Capital at t = 0: mortality / longevity / lapse / expense | 0.90m / 3.50m / 1.80m / 0.49m |
| Diversified capital at t = 0 | 4.48m |
| **RA** | **3.18m (3.4% of BEL)** |
| Diversification benefit vs standalone RAs | 25% |

Lapse down binds: endowment lapsers leave behind more BEL than the surrender value they're paid, so fewer lapses hurt.

## Factor method

Factor = capital ÷ exposure at calibration; capital(t) = factor × exposure(t) from the best-estimate projection only. Exposures: PV death claims (mortality), PV annuity payments and PV maturities (longevity), the lapse sensitivity of the BEL split into the parts lapse up and lapse down hurt, the surrender strain (mass lapse), and PV expenses.

| Method | RA error, base book | Range over 5 test books |
| --- | --- | --- |
| Flat factors, calibrated at t = 0 | −20.8% | −29.6% to −20.2% |
| Age bands, from the ages in the book at t = 0 | −5.0% | −9.4% to −4.7% |
| Age bands, pooled over the full run-off | +1.0% | +0.1% to +1.6% |

**Why:** longevity capital rises steeply relative to PV annuity payments with age (factor 4.6% at 60–64, 24.6% at 105–109). A flat factor misses that; bands from the t = 0 book can't see ages the book hasn't reached yet; bands pooled over the yearly full-method run cover every age the book will reach, and carry over to books they were never calibrated on (older policyholders, higher lapses, thinner margins, no term business).

## Files

```
rafull/assumptions.py   assumptions, stresses, correlations
rafull/book.py          synthetic book and test books
rafull/projection.py    policy-level projection (backward recursion), surrender values, pricing
rafull/model.py         full method: capital, diversification, Euler, RA
rafull/factors.py       factor calibration and projection
rafull/checks.py        independent checks (e.g. BEL recursion vs forward cash flows)
rafull/excel.py         Excel output
run_model.py            runs everything and writes the workbook
tests/                  pytest
```

## Run it

```bash
pip install numpy pandas openpyxl pytest
python run_model.py IFRS17_RA_Policy_Level_Model.xlsx
python -m pytest -q
```

## Limitations

Deterministic projections (expected decrements); a flat 3% discount rate; Solvency II stresses stand in for 1-in-200 capital; no catastrophe or morbidity risk; one currency; the para 119 confidence level is not included.

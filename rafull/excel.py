"""Write the model's inputs, policy-level results and RA calculations to Excel.

Projections and stresses are run in Python and written as values (blue = inputs,
black = values from the Python model). The aggregation steps are live Excel formulas:
the diversified capital, the Euler allocation, the RA recursions, the factor-method
RAs and the summary, so a reader can follow every step from capital to RA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as L

from .assumptions import PRODUCTS, RISKS, Assumptions
from .book import LOADING
from .factors import COMPONENTS, METHOD_LABELS

FONT = "Arial"
NAVY = "1F3A5F"
F_BASE = Font(name=FONT, size=10)
F_BOLD = Font(name=FONT, size=10, bold=True)
F_HEAD = Font(name=FONT, size=10, bold=True, color="FFFFFF")
F_TITLE = Font(name=FONT, size=14, bold=True, color=NAVY)
F_SUB = Font(name=FONT, size=10, italic=True, color="595959")
F_INPUT = Font(name=FONT, size=10, color="0000FF")
F_LINK = Font(name=FONT, size=10, color="008000")
FILL_HEAD = PatternFill("solid", start_color=NAVY)
FILL_KEY = PatternFill("solid", start_color="FFFF00")
FILL_SOFT = PatternFill("solid", start_color="EEF2F7")
THIN = Side(style="thin", color="BFBFBF")
EUR = '#,##0;(#,##0);"-"'
PCT = '0.0%;(0.0%);"-"'
FAC = '0.0000'


def _title(ws, title, sub=None):
    ws["A1"] = title
    ws["A1"].font = F_TITLE
    if sub:
        ws["A2"] = sub
        ws["A2"].font = F_SUB


def _header(ws, row, cols, start=1):
    for j, c in enumerate(cols):
        cell = ws.cell(row=row, column=start + j, value=c)
        cell.font, cell.fill = F_HEAD, FILL_HEAD
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 30


def _widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[L(i)].width = w


def _fmt_range(ws, r0, r1, c0, c1, fmt, font=F_BASE):
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            cell = ws.cell(row=r, column=c)
            cell.number_format = fmt
            cell.font = font


def _style_chart(ch, title, x_title=None, y_title=None):
    ch.title = title
    ch.roundedCorners = False
    ch.height, ch.width = 8.5, 18
    if ch.legend is not None:
        ch.legend.position = "b"
        ch.legend.overlay = False
    if x_title:
        ch.x_axis.title = x_title
    if y_title:
        ch.y_axis.title = y_title
    ch.x_axis.delete = False
    ch.y_axis.delete = False


def write_workbook(path: str, res, factor_sets: dict, comparison: dict, oos: pd.DataFrame,
                   checks: pd.DataFrame, a: Assumptions) -> None:
    wb = Workbook()
    book, be = res.book, res.be
    T = a.horizon
    prod = book["product"].to_numpy()

    # ------------------------------------------------------------------ Inputs
    wi = wb.active
    wi.title = "Inputs"
    _title(wi, "Inputs and assumptions", "Blue = input. All values are synthetic.")
    _header(wi, 4, ["Parameter", "Value", "Notes and source"])
    params = [
        ("Discount rate (flat)", a.discount_rate, PCT, "Simplified risk-free rate"),
        ("Cost of capital", a.cost_of_capital, PCT, "Solvency II Delegated Regulation Art 39 (4.75% from 30 Jan 2027)"),
        ("Projection years", a.horizon, "0", "Annuitants run to age 110"),
        ("Mortality A (Gompertz-Makeham)", a.gm_a, "0.000000", "q = 1 - exp(-(A + B x C^age)) x policy multiplier"),
        ("Mortality B", a.gm_b, "0.0000000", "Synthetic table"),
        ("Mortality C", a.gm_c, "0.000", "Synthetic table"),
        ("Maximum age", a.max_age, "0", "q = 1 at this age"),
        ("Expense inflation", a.expense_inflation, PCT, "Per-policy expenses grow at this rate"),
        ("Surrender value discount rate", a.sv_rate, PCT, "SV = 95% x SA x (D/N) x (1+rate)^-(N-D)"),
        ("Surrender value payout", a.sv_payout, PCT, "5% surrender penalty"),
        ("No surrender value before policy year", a.sv_min_duration, "0", "Endowments only"),
        ("Premium loading: term", LOADING["term"], "0.00", "Premium = loading x (PV benefits + PV expenses) / PV of 1 a year, at issue"),
        ("Premium loading: endowment", LOADING["endowment"], "0.00", "Thin margin, as for savings business"),
        ("Mortality stress", a.mortality_stress, PCT, "+15% mortality rates (Art 137)"),
        ("Longevity stress", a.longevity_stress, PCT, "-20% mortality rates (Art 138)"),
        ("Lapse up", a.lapse_up, PCT, "Lapse rates x 1.5, capped at 100% (Art 142)"),
        ("Lapse down", a.lapse_down, PCT, "Lapse rates x 0.5 (Art 142)"),
        ("Lapse down: maximum fall", a.lapse_down_cap, PCT, "Fall capped at 20 points (Art 142)"),
        ("Mass lapse", a.mass_lapse, PCT, "40% of policies with a surrender strain lapse at once (Art 142)"),
        ("Expense stress", a.expense_stress, PCT, "+10% expenses (Art 140)"),
        ("Expense inflation stress", a.expense_inflation_stress, PCT, "+1 point expense inflation (Art 140)"),
    ]
    cell_of = {}
    for i, (name, val, fmt, note) in enumerate(params):
        r = 5 + i
        wi.cell(row=r, column=1, value=name).font = F_BASE
        c = wi.cell(row=r, column=2, value=val)
        c.font, c.number_format = F_INPUT, fmt
        wi.cell(row=r, column=3, value=note).font = F_BASE
        cell_of[name] = f"Inputs!$B${r}"
    for key in ("Cost of capital", "Discount rate (flat)"):
        r = int(cell_of[key].split("$")[-1])
        wi.cell(row=r, column=2).fill = FILL_KEY
    CORR_ROW = 5 + len(params) + 2
    wi.cell(row=CORR_ROW - 1, column=1, value="Correlation between risks (Art 136)").font = F_BOLD
    _header(wi, CORR_ROW, [""] + [r.capitalize() for r in RISKS])
    for i, r in enumerate(RISKS):
        wi.cell(row=CORR_ROW + 1 + i, column=1, value=r.capitalize()).font = F_BOLD
        for j in range(4):
            c = wi.cell(row=CORR_ROW + 1 + i, column=2 + j, value=a.correlation[i][j])
            c.font, c.number_format = F_INPUT, "0.00"
    corr = f"Inputs!$B${CORR_ROW + 1}:$E${CORR_ROW + 4}"
    corr_row = {r: f"Inputs!$B${CORR_ROW + 1 + i}:$E${CORR_ROW + 1 + i}" for i, r in enumerate(RISKS)}
    _widths(wi, [38, 12, 80, 12, 12])
    COC, DR = cell_of["Cost of capital"], cell_of["Discount rate (flat)"]
    V = f"(1/(1+{DR}))"

    # ------------------------------------------------------------------ Policies
    wp = wb.create_sheet("Policies")
    _title(wp, "Policyholders: one row per policy", f"{len(book):,} synthetic policies. Premiums are priced at issue on the best-estimate basis.")
    pcols = ["Policy ID", "Product", "Age now", "Years in force", "Term (years)", "Sum assured (EUR)",
             "Annual premium (EUR)", "Annual annuity (EUR)", "Lapse rate", "Mortality multiplier", "Expense (EUR a year)"]
    _header(wp, 4, pcols)
    for i, row in enumerate(book.itertuples(index=False)):
        r = 5 + i
        vals = [row.policy_id, row.product, row.age, row.duration, row.term, row.sum_assured,
                row.premium, row.annuity, row.lapse_rate, row.mort_mult, row.expense]
        for j, v in enumerate(vals):
            c = wp.cell(row=r, column=1 + j, value=v)
            c.font = F_INPUT
        wp.cell(row=r, column=6).number_format = EUR
        wp.cell(row=r, column=7).number_format = '#,##0.00'
        wp.cell(row=r, column=8).number_format = EUR
        wp.cell(row=r, column=9).number_format = '0.00%'
        wp.cell(row=r, column=10).number_format = '0.000'
        wp.cell(row=r, column=11).number_format = '#,##0.00'
    wp.freeze_panes = "C5"
    _widths(wp, [11, 11, 9, 10, 10, 14, 14, 14, 10, 12, 13])
    PEND = 4 + len(book)

    # ------------------------------------------------------------------ Policy results (t = 0)
    wr = wb.create_sheet("Policy results")
    _title(wr, "Policy-level results at the valuation date (t = 0)",
           "Values from the Python model. Stress columns: increase in BEL per policy if the stress happened today (0 if it helps).")
    E = res.exposures["lapse_sensitivity"][:, 0]
    rcols = ["Policy ID", "Product", "BEL (EUR)", "PV premiums", "PV expenses", "PV death claims",
             "PV annuity payments", "PV maturity", "PV surrenders", "Surrender value now", "Surrender strain",
             "Mortality +15%", "Longevity -20%", "Lapse up", "Lapse down", "Mass lapse 40%", "Expense +10%/+1pt",
             "Lapse sensitivity E"]
    _header(wr, 4, rcols)
    cols_data = [be.bel[:, 0], be.pv["premiums"][:, 0], be.pv["expenses"][:, 0], be.pv["claims"][:, 0],
                 be.pv["annuity"][:, 0], be.pv["maturity"][:, 0], be.pv["surrender"][:, 0], be.sv[:, 0],
                 np.maximum(be.sv[:, 0] - be.bel[:, 0], 0)]
    for k in ("mortality", "longevity", "lapse_up", "lapse_down", "mass_lapse", "expense"):
        cols_data.append(np.maximum(res.deltas[k][:, 0], 0))
    cols_data.append(E)
    for i in range(len(book)):
        r = 5 + i
        wr.cell(row=r, column=1, value=f"=Policies!A{r}").font = F_LINK
        wr.cell(row=r, column=2, value=f"=Policies!B{r}").font = F_LINK
        for j, arr in enumerate(cols_data):
            c = wr.cell(row=r, column=3 + j, value=float(arr[i]))
            c.font, c.number_format = F_BASE, EUR
    wr.freeze_panes = "C5"
    _widths(wr, [11, 11] + [14] * (len(rcols) - 2))

    # ------------------------------------------------------------------ Projection by year
    wj = wb.create_sheet("Projection")
    _title(wj, "Best-estimate projection by year and product",
           "Sum over policies of (probability in force at t) x (value per policy in force). BEL at t covers cash flows from t onwards.")
    jcols = ["t"]
    blocks = [("Expected policies in force", lambda: be.inforce),
              ("BEL (EUR)", lambda: be.inforce * be.bel),
              ("PV death claims", lambda: be.inforce * be.pv["claims"]),
              ("PV annuity payments", lambda: be.inforce * be.pv["annuity"]),
              ("PV expenses", lambda: be.inforce * be.pv["expenses"])]
    for name, _ in blocks:
        jcols += [f"{name}: {p}" for p in PRODUCTS]
    _header(wj, 4, jcols)
    for t in range(T):
        r = 5 + t
        wj.cell(row=r, column=1, value=t).font = F_BASE
        col = 2
        for name, fn in blocks:
            arr = fn()
            for p in PRODUCTS:
                c = wj.cell(row=r, column=col, value=float(arr[prod == p, t].sum()))
                c.font = F_BASE
                c.number_format = '#,##0.0' if "policies" in name else EUR
                col += 1
    wj.freeze_panes = "B5"
    _widths(wj, [6] + [14] * (len(jcols) - 1))

    # ------------------------------------------------------------------ Capital by year
    wc = wb.create_sheet("Capital")
    _title(wc, "Full method: capital for each risk at every future year",
           "Risk capital = sum over policies of (in force at t) x max(stressed BEL - BEL, 0), re-stressed at every t. Columns J onwards are Excel formulas.")
    ccols = ["t", "Mortality", "Longevity", "Lapse (worst)", "Expense", "Lapse up", "Lapse down", "Mass lapse",
             "Lapse scenario that binds", "Diversified capital", "Euler: mortality", "Euler: longevity",
             "Euler: lapse", "Euler: expense", "Check: Euler sum - diversified",
             "Euler: term", "Euler: annuity", "Euler: endowment"]
    _header(wc, 4, ccols)
    cap = res.capital
    for t in range(T):
        r = 5 + t
        wc.cell(row=r, column=1, value=t).font = F_BASE
        for j, k in enumerate(("mortality", "longevity")):
            wc.cell(row=r, column=2 + j, value=float(cap.loc[t, k]))
        wc.cell(row=r, column=4, value=f"=MAX(F{r}:H{r})")
        wc.cell(row=r, column=5, value=float(cap.loc[t, "expense"]))
        for j, k in enumerate(("lapse_up", "lapse_down", "mass_lapse")):
            wc.cell(row=r, column=6 + j, value=float(cap.loc[t, k]))
        wc.cell(row=r, column=9, value=str(res.lapse_binding.iloc[t]).replace("_", " "))
        wc.cell(row=r, column=10, value=f"=SQRT(SUMPRODUCT(MMULT(B{r}:E{r},{corr}),B{r}:E{r}))")
        for j, risk in enumerate(RISKS):
            colL = L(2 + j)
            wc.cell(row=r, column=11 + j,
                    value=f"=IF($J{r}=0,0,{colL}{r}*SUMPRODUCT($B{r}:$E{r},{corr_row[risk]})/$J{r})")
        wc.cell(row=r, column=15, value=f"=SUM(K{r}:N{r})-J{r}")
        for j, p in enumerate(PRODUCTS):
            wc.cell(row=r, column=16 + j, value=float(res.euler_product.loc[t, p]))
    _fmt_range(wc, 5, 4 + T, 2, 8, EUR)
    _fmt_range(wc, 5, 4 + T, 10, 18, EUR)
    _fmt_range(wc, 5, 4 + T, 1, 1, "0")
    _fmt_range(wc, 5, 4 + T, 9, 9, "@")
    wc.freeze_panes = "B5"
    _widths(wc, [6] + [13] * 7 + [16] + [14] * 9)
    CEND = 4 + T

    # ------------------------------------------------------------------ RA
    wa = wb.create_sheet("RA")
    _title(wa, "Risk adjustment: cost of capital, built backwards from the last year",
           "RA(t) = CoC x C(t) x v + v x RA(t+1). All columns except 'Product on its own' are Excel formulas.")
    acols = ["t", "Diversified capital", "RA: total", "RA: term", "RA: annuity", "RA: endowment",
             "Check: products - total", "Term on its own", "Annuity on its own", "Endowment on its own",
             "Standalone: mortality", "Standalone: longevity", "Standalone: lapse", "Standalone: expense"]
    _header(wa, 4, acols)
    src = {3: "J", 4: "P", 5: "Q", 6: "R", 11: "B", 12: "C", 13: "D", 14: "E"}
    for t in range(T):
        r = 5 + t
        wa.cell(row=r, column=1, value=t).font = F_BASE
        wa.cell(row=r, column=2, value=f"=Capital!J{r}").font = F_LINK
        for col, cl in src.items():
            nxt = f"+{V}*{L(col)}{r + 1}" if t < T - 1 else ""
            wa.cell(row=r, column=col, value=f"={COC}*Capital!{cl}{r}*{V}{nxt}")
        wa.cell(row=r, column=7, value=f"=SUM(D{r}:F{r})-C{r}")
        for j, p in enumerate(PRODUCTS):
            wa.cell(row=r, column=8 + j, value=float(res.ra.loc[t, f"alone_{p}"]))
    _fmt_range(wa, 5, 4 + T, 2, 14, EUR)
    for r in range(5, 5 + T):
        wa.cell(row=r, column=2).font = F_LINK
    _fmt_range(wa, 5, 4 + T, 1, 1, "0")
    wa.freeze_panes = "B5"
    _widths(wa, [6] + [14] * 13)
    ch = BarChart()
    ch.type = "col"
    ch.grouping = "stacked"
    ch.overlap = 100
    ch.add_data(Reference(wa, min_col=4, max_col=6, min_row=4, max_row=4 + 40), titles_from_data=True)
    ch.set_categories(Reference(wa, min_col=1, min_row=5, max_row=4 + 40))
    _style_chart(ch, "RA by product over the run-off (EUR)", "Years from valuation date", "EUR")
    wa.add_chart(ch, "P4")

    # ------------------------------------------------------------------ Factors
    wf = wb.create_sheet("Factors")
    _title(wf, "Factor calibration", "Factor = calibration capital / calibration exposure (Excel formula). Band -1 = one factor for all ages.")
    r = 4
    for key, f in factor_sets.items():
        wf.cell(row=r, column=1, value=METHOD_LABELS[key]).font = F_BOLD
        r += 1
        _header(wf, r, ["Component", "Product", "Age band", "Exposure measure", "Calibration capital", "Calibration exposure", "Factor"])
        r += 1
        for row in f.itertuples(index=False):
            wf.cell(row=r, column=1, value=row.component.replace("_", " ")).font = F_BASE
            wf.cell(row=r, column=2, value=row.product).font = F_BASE
            wf.cell(row=r, column=3, value=int(row.band)).font = F_BASE
            wf.cell(row=r, column=4, value=row.exposure.replace("_", " ")).font = F_BASE
            for j, v in enumerate((row.capital_t0, row.exposure_t0)):
                c = wf.cell(row=r, column=5 + j, value=float(v))
                c.font, c.number_format = F_BASE, EUR
            c = wf.cell(row=r, column=7, value=f"=IF(F{r}>0,E{r}/F{r},0)")
            c.font, c.number_format = F_BASE, FAC
            r += 1
        r += 2
    _widths(wf, [14, 12, 10, 20, 18, 18, 10])

    # ------------------------------------------------------------------ Factor method
    wm = wb.create_sheet("Factor method")
    _title(wm, "Factor method vs full method",
           "Component capital = factor x exposure(t) from the best-estimate projection (values). Lapse, diversified capital and RA are Excel formulas.")
    methods = list(comparison["methods"])
    comp_cols = list(COMPONENTS)
    width = len(comp_cols) + 3                      # components + lapse + diversified + RA
    head = ["t", "Full method: diversified", "Full method: RA"]
    for m in methods:
        head += [f"{METHOD_LABELS[m]}: {c.replace('_', ' ')}" for c in comp_cols]
        head += [f"{METHOD_LABELS[m]}: lapse (worst)", f"{METHOD_LABELS[m]}: diversified", f"{METHOD_LABELS[m]}: RA"]
    SUMROW = 4
    HEADROW = 7
    _header(wm, HEADROW, head)
    for t in range(T):
        r = HEADROW + 1 + t
        wm.cell(row=r, column=1, value=t).font = F_BASE
        wm.cell(row=r, column=2, value=f"=Capital!J{5 + t}").font = F_LINK
        wm.cell(row=r, column=3, value=f"=RA!C{5 + t}").font = F_LINK
        for mi, m in enumerate(methods):
            c0 = 4 + mi * width
            capm = comparison["methods"][m]["capital"]
            for j, comp in enumerate(comp_cols):
                c = wm.cell(row=r, column=c0 + j, value=float(capm.loc[t, comp]))
                c.font, c.number_format = F_BASE, EUR
            col_m, col_l, col_lu = c0, c0 + 1, c0 + 2      # mortality, longevity, lapse_up
            col_ld, col_ml, col_e = c0 + 3, c0 + 4, c0 + 5
            lapse_c = c0 + len(comp_cols)
            div_c, ra_c = lapse_c + 1, lapse_c + 2
            wm.cell(row=r, column=lapse_c, value=f"=MAX({L(col_lu)}{r}:{L(col_ml)}{r})")
            vec = f"{L(col_m)}{r},{L(col_l)}{r},{L(lapse_c)}{r},{L(col_e)}{r}"
            # c'Rc written out for the four risks in RISKS order
            terms = []
            cells = [f"{L(col_m)}{r}", f"{L(col_l)}{r}", f"{L(lapse_c)}{r}", f"{L(col_e)}{r}"]
            for i in range(4):
                for j in range(4):
                    terms.append(f"INDEX({corr},{i + 1},{j + 1})*{cells[i]}*{cells[j]}")
            wm.cell(row=r, column=div_c, value="=SQRT(" + "+".join(terms) + ")")
            nxt = f"+{V}*{L(ra_c)}{r + 1}" if t < T - 1 else ""
            wm.cell(row=r, column=ra_c, value=f"={COC}*{L(div_c)}{r}*{V}{nxt}")
            for cc in (lapse_c, div_c, ra_c):
                wm.cell(row=r, column=cc).number_format = EUR
                wm.cell(row=r, column=cc).font = F_BASE
    _fmt_range(wm, HEADROW + 1, HEADROW + T, 2, 3, EUR, F_LINK)
    # summary row
    wm.cell(row=SUMROW, column=1, value="RA at t = 0").font = F_BOLD
    wm.cell(row=SUMROW + 1, column=1, value="Error vs full method").font = F_BOLD
    first = HEADROW + 1
    c = wm.cell(row=SUMROW, column=3, value=f"=C{first}")
    c.number_format, c.font = EUR, F_BOLD
    for mi, m in enumerate(methods):
        ra_c = 4 + mi * width + len(comp_cols) + 2
        c = wm.cell(row=SUMROW, column=ra_c, value=f"={L(ra_c)}{first}")
        c.number_format, c.font = EUR, F_BOLD
        c = wm.cell(row=SUMROW + 1, column=ra_c, value=f"={L(ra_c)}{first}/$C${first}-1")
        c.number_format, c.font = PCT, F_BOLD
        c.fill = FILL_SOFT
    wm.freeze_panes = wm.cell(row=HEADROW + 1, column=2)
    _widths(wm, [6] + [14] * (len(head) - 1))
    lc = LineChart()
    lc.add_data(Reference(wm, min_col=2, min_row=HEADROW, max_row=HEADROW + 45), titles_from_data=True)
    for mi in range(len(methods)):
        div_c = 4 + mi * width + len(comp_cols) + 1
        lc.add_data(Reference(wm, min_col=div_c, min_row=HEADROW, max_row=HEADROW + 45), titles_from_data=True)
    lc.set_categories(Reference(wm, min_col=1, min_row=HEADROW + 1, max_row=HEADROW + 45))
    _style_chart(lc, "Diversified capital: full method vs factor methods (EUR)", "Years from valuation date", "EUR")
    wm.add_chart(lc, f"{L(len(head) + 2)}{HEADROW}")
    FM = {m: 4 + mi * width + len(comp_cols) + 2 for mi, m in enumerate(methods)}

    # ------------------------------------------------------------------ Out of sample
    wo = wb.create_sheet("Out of sample")
    _title(wo, "Out-of-sample tests: factors frozen on the base book, applied to books they never saw",
           "Each test book is valued with the full method and with each factor method (values from the Python model). Error = factor RA / full RA - 1 (Excel formula).")
    ocols = ["Test book", "What changes", "Full method RA"] + [f"{METHOD_LABELS[m]}: RA" for m in methods] + \
            [f"{METHOD_LABELS[m]}: error" for m in methods] + ["Lapse scenario that binds (t = 0)"]
    _header(wo, 4, ocols)
    for i, row in enumerate(oos.itertuples(index=False)):
        r = 5 + i
        wo.cell(row=r, column=1, value=row.test).font = F_BOLD
        wo.cell(row=r, column=2, value=row.change).font = F_BASE
        c = wo.cell(row=r, column=3, value=row.full_ra)
        c.number_format, c.font = EUR, F_BASE
        for j, m in enumerate(methods):
            c = wo.cell(row=r, column=4 + j, value=getattr(row, m))
            c.number_format, c.font = EUR, F_BASE
            c = wo.cell(row=r, column=4 + len(methods) + j, value=f"={L(4 + j)}{r}/$C{r}-1")
            c.number_format, c.font = PCT, F_BASE
        wo.cell(row=r, column=4 + 2 * len(methods), value=row.binding).font = F_BASE
    _widths(wo, [36, 52, 15] + [16] * (2 * len(methods)) + [18])
    OEND = 4 + len(oos)

    # ------------------------------------------------------------------ Checks
    wk = wb.create_sheet("Checks")
    _title(wk, "Checks", "Python checks recompute each result a different way. Excel checks test the formulas in this workbook.")
    _header(wk, 4, ["Check", "Value", "Tolerance", "Pass", "What it shows"])
    for i, row in enumerate(checks.itertuples(index=False)):
        r = 5 + i
        wk.cell(row=r, column=1, value=row.check).font = F_BASE
        c = wk.cell(row=r, column=2, value=float(row.value))
        c.number_format, c.font = "0.00E+00", F_BASE
        wk.cell(row=r, column=3, value=row.tolerance).number_format = "0.0E+00"
        wk.cell(row=r, column=4, value=f"=IF(ABS(B{r})<=C{r},\"PASS\",\"FAIL\")").font = F_BOLD
        wk.cell(row=r, column=5, value=getattr(row, "_4")).font = F_BASE
    r = 5 + len(checks)
    excel_checks = [
        ("Excel: Euler by risk adds up to diversified capital (max abs diff)", f"=MAX(MAX(Capital!O5:O{CEND}),-MIN(Capital!O5:O{CEND}))", 1e-6, "The formula allocation is complete each year"),
        ("Excel: RA by product adds up to the total RA (max abs diff)", f"=MAX(MAX(RA!G5:G{CEND}),-MIN(RA!G5:G{CEND}))", 1e-6, "The product RAs add up"),
        ("Excel: diversified capital matches the Python model at t = 0 (abs diff)", f"=Capital!J5-{float(res.diversified.iloc[0])!r}", 1e-4, "Excel formulas reproduce Python"),
        ("Excel: total RA matches the Python model (abs diff)", f"=RA!C5-{float(res.ra['total'].iloc[0])!r}", 1e-4, "Excel formulas reproduce Python"),
        ("Excel: flat-factor RA matches the Python model (abs diff)", f"='Factor method'!{L(FM['flat'])}{HEADROW + 1}-{comparison['methods']['flat']['ra']!r}", 1e-4, "Factor-method formulas reproduce Python"),
    ]
    for name, f, tol, note in excel_checks:
        wk.cell(row=r, column=1, value=name).font = F_BASE
        c = wk.cell(row=r, column=2, value=f)
        c.number_format, c.font = "0.00E+00", F_BASE
        wk.cell(row=r, column=3, value=tol).number_format = "0.0E+00"
        wk.cell(row=r, column=4, value=f"=IF(ABS(B{r})<=C{r},\"PASS\",\"FAIL\")").font = F_BOLD
        wk.cell(row=r, column=5, value=note).font = F_BASE
        r += 1
    KEND = r - 1
    _widths(wk, [72, 12, 11, 8, 60])

    # ------------------------------------------------------------------ Summary (first sheet after Guide)
    ws = wb.create_sheet("Summary", 0)
    _title(ws, "IFRS 17 risk adjustment: policy-level model", "Cost-of-capital method on a synthetic book. Every number links to the sheet it comes from.")
    _header(ws, 4, ["Book at the valuation date", "Term", "Annuity", "Endowment", "Total"])
    labels = [("Policyholders", lambda p: f'=COUNTIF(Policies!$B$5:$B${PEND},"{p}")', "#,##0"),
              ("BEL (EUR)", lambda p: f"=SUMIF('Policy results'!$B$5:$B${PEND},\"{p}\",'Policy results'!$C$5:$C${PEND})", EUR),
              ("RA, Euler allocation (EUR)", lambda p: {"term": "=RA!D5", "annuity": "=RA!E5", "endowment": "=RA!F5"}[p], EUR),
              ("RA if the product stood alone (EUR)", lambda p: {"term": "=RA!H5", "annuity": "=RA!I5", "endowment": "=RA!J5"}[p], EUR)]
    for i, (lab, fn, fmt) in enumerate(labels):
        r = 5 + i
        ws.cell(row=r, column=1, value=lab).font = F_BOLD
        for j, p in enumerate(PRODUCTS):
            c = ws.cell(row=r, column=2 + j, value=fn(p))
            c.number_format, c.font = fmt, F_LINK
        c = ws.cell(row=r, column=5, value=f"=SUM(B{r}:D{r})")
        c.number_format, c.font = fmt, F_BOLD
    r = 11
    _header(ws, r, ["Capital at t = 0", "EUR", "Share of simple sum", "", ""])
    rows = [("Mortality", "=Capital!B5"), ("Longevity", "=Capital!C5"), ("Lapse (worst of up, down, mass)", "=Capital!D5"),
            ("Expense", "=Capital!E5"), ("Simple sum", "=SUM(B12:B15)"), ("Diversified (correlations)", "=Capital!J5")]
    for i, (lab, f) in enumerate(rows):
        rr = r + 1 + i
        ws.cell(row=rr, column=1, value=lab).font = F_BOLD if i >= 4 else F_BASE
        c = ws.cell(row=rr, column=2, value=f)
        c.number_format, c.font = EUR, F_LINK if f.startswith("=Capital") else F_BOLD
        c = ws.cell(row=rr, column=3, value=f"=B{rr}/$B$16")
        c.number_format, c.font = PCT, F_BASE
    ws.cell(row=18, column=1, value="Lapse scenario that binds at t = 0").font = F_BASE
    ws.cell(row=18, column=2, value="=Capital!I5").font = F_LINK
    r = 20
    _header(ws, r, ["Risk adjustment", "Value", "", "", ""])
    ra_rows = [("RA, full method (EUR)", "=RA!C5", EUR),
               ("Sum of standalone RAs by risk (EUR)", "=SUM(RA!K5:N5)", EUR),
               ("Diversification benefit", "=1-B21/B22", PCT),
               ("RA as % of BEL", "=B21/E6", PCT),
               ("Cost of capital", f"={COC}", PCT)]
    for i, (lab, f, fmt) in enumerate(ra_rows):
        rr = r + 1 + i
        ws.cell(row=rr, column=1, value=lab).font = F_BOLD if i == 0 else F_BASE
        c = ws.cell(row=rr, column=2, value=f)
        c.number_format, c.font = fmt, F_LINK if "!" in f else F_BOLD
    ws["B21"].fill = FILL_KEY
    r = 27
    _header(ws, r, ["Factor method (base book)", "RA (EUR)", "Error vs full", "", ""])
    rr = r + 1
    ws.cell(row=rr, column=1, value="Full method").font = F_BOLD
    c = ws.cell(row=rr, column=2, value="=RA!C5")
    c.number_format, c.font = EUR, F_LINK
    for i, m in enumerate(methods):
        rr = r + 2 + i
        ws.cell(row=rr, column=1, value=METHOD_LABELS[m]).font = F_BASE
        c = ws.cell(row=rr, column=2, value=f"='Factor method'!{L(FM[m])}{HEADROW + 1}")
        c.number_format, c.font = EUR, F_LINK
        c = ws.cell(row=rr, column=3, value=f"=B{rr}/$B${r + 1}-1")
        c.number_format, c.font = PCT, F_BOLD
    r = r + 3 + len(methods)
    _header(ws, r, ["Out of sample: worst error", "", "", "", ""])
    for i, m in enumerate(methods):
        rr = r + 1 + i
        col = L(4 + len(methods) + i)
        ws.cell(row=rr, column=1, value=METHOD_LABELS[m]).font = F_BASE
        c = ws.cell(row=rr, column=2, value=f"=MIN('Out of sample'!{col}5:{col}{OEND})")
        c.number_format, c.font = PCT, F_LINK
        c = ws.cell(row=rr, column=3, value=f"=MAX('Out of sample'!{col}5:{col}{OEND})")
        c.number_format, c.font = PCT, F_LINK
    ws.cell(row=r, column=2).value = "Lowest"
    ws.cell(row=r, column=3).value = "Highest"
    r = r + 2 + len(methods)
    ws.cell(row=r, column=1, value="All checks pass").font = F_BOLD
    c = ws.cell(row=r, column=2, value=f'=IF(COUNTIF(Checks!D5:D{KEND},"FAIL")=0,"YES","NO")')
    c.font = F_BOLD
    _widths(ws, [40, 16, 16, 16, 16])

    # ------------------------------------------------------------------ Guide
    wg = wb.create_sheet("Guide", 0)
    _title(wg, "IFRS 17 risk adjustment: policy-level cost-of-capital model")
    text = [
        ("What this is", ""),
        ("", "A cost-of-capital risk adjustment (IFRS 17 para 37, B86-B92) for a synthetic book of individual "
             "policyholders: term assurance, immediate annuities and endowments (savings with surrender values)."),
        ("", "Built with AI assistance as a learning model. All data is synthetic: nothing here is any company's data or calibration."),
        ("How it works", ""),
        ("1. Project", "Each policy is projected year by year on the best-estimate basis and on each stressed basis "
                       "(Solvency II standard formula stresses, Arts 137-142)."),
        ("2. Capital", "At every future year t, each stress is applied as a shock at t. Capital for a risk = sum over policies "
                       "of (probability in force at t) x max(stressed BEL - BEL, 0). Lapse = worst of lapse up, lapse down and a 40% mass lapse."),
        ("3. Diversify", "Risks are combined each year with the Art 136 correlations: C(t) = sqrt(c' R c). Euler allocation splits C(t) by risk and by product."),
        ("4. RA", "RA(t) = cost of capital x C(t) x v + v x RA(t+1), built backwards from the last year."),
        ("5. Factor method", "The shortcut: factor = capital / exposure at calibration, then capital(t) = factor x exposure(t) "
                             "from the best-estimate projection only. Three versions are compared with the full method, in sample and on test books the factors never saw."),
        ("Sheets", ""),
        ("Summary", "Key results, all linked to the sheets below"),
        ("Inputs", "Assumptions, stresses and correlations (blue = input)"),
        ("Policies", "One row per policyholder: the model's input data"),
        ("Policy results", "BEL, PV components and every stress per policy at t = 0"),
        ("Projection", "Best-estimate projection by year and product"),
        ("Capital", "Capital by risk at every year; diversification and Euler allocation as Excel formulas"),
        ("RA", "RA recursions as Excel formulas, total, by product and by risk"),
        ("Factors", "Calibrated factors for each factor method"),
        ("Factor method", "Factor-method capital paths and RAs against the full method, with a chart"),
        ("Out of sample", "Factor methods on test books they were not calibrated on"),
        ("Checks", "Independent recomputations and formula checks"),
        ("Colour key", ""),
        ("Blue text", "Input"),
        ("Black text", "Value from the Python model, or an Excel formula"),
        ("Green text", "Link to another sheet"),
        ("Yellow fill", "Key assumption or key result"),
        ("Limitations", ""),
        ("", "Deterministic projections (expected decrements); flat 3% discount rate; Solvency II stresses stand in for 1-in-200 capital; "
             "no catastrophe or morbidity risk; one currency; the confidence-level disclosure (para 119) is not included."),
    ]
    r = 3
    for a_, b_ in text:
        ca = wg.cell(row=r, column=1, value=a_)
        cb = wg.cell(row=r, column=2, value=b_)
        if b_ == "" and a_:
            ca.font = Font(name=FONT, size=11, bold=True, color=NAVY)
        else:
            ca.font, cb.font = F_BOLD, F_BASE
        cb.alignment = Alignment(wrap_text=True, vertical="top")
        ca.alignment = Alignment(vertical="top")
        r += 1
    wg["A25"].font = Font(name=FONT, size=10, bold=True, color="0000FF")
    wg["A27"].font = Font(name=FONT, size=10, bold=True, color="008000")
    wg["A28"].fill = FILL_KEY
    _widths(wg, [22, 120])

    for sh in wb.worksheets:
        sh.sheet_view.showGridLines = False
    wb.active = 0
    wb.save(path)

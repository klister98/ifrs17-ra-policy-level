import pytest

from rafull.assumptions import Assumptions
from rafull.book import generate_book, variant
from rafull.checks import run_checks
from rafull.factors import calibrate_all, compare, factor_ra
from rafull.model import run_full


@pytest.fixture(scope="module")
def base():
    a = Assumptions()
    book = generate_book(a)
    res = run_full(book, a)
    return a, book, res, calibrate_all(res)


def test_all_independent_checks_pass(base):
    a, book, res, fs = base
    checks = run_checks(res, fs)
    assert checks["pass"].all(), checks[~checks["pass"]]


def test_ra_is_positive_and_below_standalone_sum(base):
    _, _, res, _ = base
    ra0 = res.ra.iloc[0]
    standalone = sum(ra0[f"standalone_{r}"] for r in ("mortality", "longevity", "lapse", "expense"))
    assert 0 < ra0["total"] < standalone


def test_factor_methods_improve_in_order(base):
    _, _, res, fs = base
    err = {m: abs(v["error"]) for m, v in compare(res, fs)["methods"].items()}
    assert err["flat"] > err["banded_t0"] > err["banded_run_off"]
    assert err["banded_run_off"] < 0.03


@pytest.mark.parametrize("kw", [dict(age_shift=5), dict(age_shift={"annuity": 10}), dict(lapse_mult=1.5),
                                dict(loading={"term": 1.10, "endowment": 1.02}),
                                dict(products=("annuity", "endowment"))])
def test_run_off_bands_carry_over_to_new_books(base, kw):
    a, book, _, fs = base
    r = run_full(variant(book, a, **kw), a)
    full = r.ra["total"].iloc[0]
    assert abs(factor_ra(r, fs["banded_run_off"])[1] / full - 1) < 0.03

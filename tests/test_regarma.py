"""Regression with ARMA errors: RegARMA(p, q) fits y_t = c + beta' x_t + u_t with
ARMA(p, q) errors u_t."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scivol import ARMA, GARCH, Normal, RegARMA, Search, StudentT, stats
from scivol._fit import native_spec, spec_from_native

N = 3000
TRUTH = {"const": 1.0, "ar[1]": 0.6, "rate": 0.8, "ma[1]": 0.2, "omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.88}


@pytest.fixture(scope="module")
def regressor():
    rng = np.random.default_rng(12)
    return pd.DataFrame({"rate": np.cumsum(rng.standard_normal(N + 10)) * 0.1})


@pytest.fixture(scope="module")
def series(regressor):
    """Simulated independently of the library."""
    rng = np.random.default_rng(13)
    x = regressor["rate"].to_numpy()[:N]
    y, u, e, h = np.zeros(N), 0.0, 0.0, 1.0
    for t in range(N):
        h = TRUTH["omega"] + TRUTH["alpha[1]"] * e * e + TRUTH["beta[1]"] * h if t else 1.0
        shock = np.sqrt(h) * rng.standard_normal()
        u = TRUTH["ar[1]"] * u + TRUTH["ma[1]"] * e + shock
        e = shock
        y[t] = TRUTH["const"] + TRUTH["rate"] * x[t] + u
    return y


@pytest.fixture(scope="module")
def fitted(series, regressor):
    return (RegARMA(1, 1) + GARCH(1, 1)).fit(series, x=regressor.iloc[:N])


def test_the_coefficients_recover_the_truth(fitted):
    assert fitted.success
    assert list(fitted.params.index) == list(TRUTH)
    distance = np.abs(fitted.params - pd.Series(TRUTH)) / fitted.std_errors
    assert np.all(distance < 3.5), distance.round(2).to_dict()
    assert "RegARMA(1,1)" in str(fitted.summary())


def test_the_armax_equation_estimates_a_different_beta(series, regressor, fitted):
    armax = (ARMA(1, 1) + GARCH(1, 1)).fit(series, x=regressor.iloc[:N])
    # ARMAX's beta is the impact effect with the AR term on y: about (1 - phi) beta here.
    assert abs(armax.params["rate"] - fitted.params["rate"]) > 0.2
    assert fitted.log_likelihood > armax.log_likelihood


def test_without_ar_terms_it_is_the_armax_model(series, regressor):
    theta = {"const": 1.0, "rate": 0.8, "ma[1]": 0.2, "omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.88}
    x = regressor.iloc[:N]
    a = (RegARMA(0, 1) + GARCH(1, 1)).log_likelihood(series, list(theta.values()), x=x)
    b = (ARMA(0, 1) + GARCH(1, 1)).log_likelihood(series, list(theta.values()), x=x)
    assert a == pytest.approx(b, rel=1e-14)


def test_mean_forecasts_continue_the_errors(fitted, series, regressor):
    future = regressor.iloc[N:N + 4]
    forecast = fitted.forecast(4, x=future)
    p = fitted.params
    x = regressor["rate"].to_numpy()
    u_last = series[-1] - p["const"] - p["rate"] * x[N - 1]
    e_last = np.asarray(fitted.resid)[-1]
    u = p["ar[1]"] * u_last + p["ma[1]"] * e_last
    for k in range(4):
        assert forecast.mean[k] == pytest.approx(p["const"] + p["rate"] * x[N + k] + u, rel=1e-12)
        u *= p["ar[1]"]
    assert forecast.variance[1] == pytest.approx(
        forecast.residual_variance[1] + (p["ar[1]"] + p["ma[1]"]) ** 2 * forecast.residual_variance[0], rel=1e-12)


def test_simulated_paths_follow_the_equation(regressor):
    params = {"const": 0.5, "ar[1]": 0.7, "rate": 2.0, "sigma2": 1.0}
    x = regressor.iloc[:500]
    path = RegARMA(1, 0).simulate(500, params, x=x, burn=0, seed=4)
    u = np.asarray(path.data) - 0.5 - 2.0 * x["rate"].to_numpy()
    shocks = u[1:] - 0.7 * u[:-1]
    np.testing.assert_allclose(np.asarray(path.residuals)[1:], shocks, rtol=1e-10, atol=1e-12)


def test_dropping_the_ar_term_is_an_interior_restriction(series, regressor, fitted):
    x = regressor.iloc[:N]
    without = (RegARMA(0, 1) + GARCH(1, 1)).fit(series, x=x)
    test = stats.likelihood_ratio(without, fitted)
    assert test.details["restriction"] == "mean.ar"
    assert test.details["law"] == "chi_square"


def test_general_to_specific_keeps_the_errors_model(series, regressor):
    search = Search(mean=[RegARMA(1, 1)], volatility=[GARCH(1, 1)], density=[Normal()])
    selection = search.fit(series, x=regressor.iloc[:N])
    assert selection.selected.spec.components[0] == RegARMA(1, 1)


def test_components_round_trip_and_reject_what_they_cannot_be():
    spec = RegARMA(2, 1, constant=False) + GARCH(1, 1) + StudentT()
    assert spec_from_native(native_spec(spec)) == spec
    assert RegARMA(1, 0) != ARMA(1, 0)
    with pytest.raises(ValueError, match="non-negative"):
        RegARMA(-1, 0)


def test_the_unconditional_mean_is_the_constant():
    spec = RegARMA(2, 0) + GARCH(1, 1)
    model = native_spec(spec)
    from scivol import _scivolapi as api
    theta = np.array([0.7, 0.5, 0.2, 0.05, 0.1, 0.8])
    assert api.Model(model).unconditional_mean(theta) == pytest.approx(0.7, rel=1e-15)

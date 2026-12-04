"""The variance in the mean (ARCH-in-mean): ARMA(p, q, in_mean=...) adds
archm g(h_t) to the mean, with g(h) = sqrt(h) ("volatility") or h ("variance")."""
from __future__ import annotations

import numpy as np
import pytest

from scivol._fit import native_spec, spec_from_native
from scivol import ARMA, EGARCH, GARCH, GJRGARCH, HAR, Normal, Search, StudentT, stats

N = 3000
TRUTH = {"const": 0.0, "archm": 0.15, "omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.88}


@pytest.fixture(scope="module")
def series():
    spec = ARMA(0, 0, in_mean="volatility") + GARCH(1, 1)
    return spec.simulate(N, TRUTH, seed=3).data


@pytest.fixture(scope="module")
def fitted(series):
    return (ARMA(0, 0, in_mean="volatility") + GARCH(1, 1)).fit(series)


def test_the_coefficient_is_named_archm_and_recovers_the_truth(fitted):
    assert fitted.success
    assert list(fitted.params.index) == ["const", "archm", "omega", "alpha[1]", "beta[1]"]
    assert fitted.params["archm"] == pytest.approx(0.15, abs=0.08)
    assert "ARMA(0,0,in_mean=volatility)" in str(fitted.summary())


def test_simulated_paths_follow_the_equation():
    params = {"const": 0.1, "ar[1]": 0.3, "archm": 0.2, "omega": 0.1, "alpha[1]": 0.1, "beta[1]": 0.8}
    path = (ARMA(1, 0, in_mean="variance") + GARCH(1, 1)).simulate(400, params, seed=2)
    y, h = np.asarray(path.data), np.asarray(path.sigma2)
    e = y[1:] - 0.1 - 0.3 * y[:-1] - 0.2 * h[1:]
    np.testing.assert_allclose(h[2:], 0.1 + 0.1 * e[:-1] ** 2 + 0.8 * h[1:-1], rtol=1e-12)


def test_forecasts_are_exact_one_step_ahead_and_use_conditional_means_beyond(fitted, series):
    p = fitted.params
    forecast = fitted.forecast(6)
    h = forecast.residual_variance
    assert forecast.mean[0] == pytest.approx(p["const"] + p["archm"] * np.sqrt(h[0]), rel=1e-12)
    assert forecast.variance[0] == pytest.approx(h[0], rel=1e-12)
    # The residual variances stay exact; y's moments beyond one step come from
    # the paths' conditional means: E y = E mu, Var y = E h + Var mu.
    persistence = p["alpha[1]"] + p["beta[1]"]
    assert h[3] == pytest.approx(p["omega"] + persistence * h[2], rel=1e-12)
    assert np.all(forecast.variance[1:] > h[1:])
    assert np.all(np.abs(forecast.mean[1:] - p["const"] - p["archm"] * np.sqrt(h[1:])) < 0.01)
    again = fitted.forecast(6)
    np.testing.assert_array_equal(again.mean, forecast.mean)


def test_dropping_the_term_is_an_interior_restriction(series, fitted):
    without = (ARMA(0, 0) + GARCH(1, 1)).fit(series)
    test = stats.likelihood_ratio(without, fitted)
    assert test.details["restriction"] == "mean.archm"
    assert test.details["law"] == "chi_square"
    fixed = (ARMA(0, 0, in_mean="volatility") + GARCH(1, 1)).fit(series, fixed={"archm": 0.0})
    assert fixed.log_likelihood == pytest.approx(without.log_likelihood, rel=1e-9)


def test_general_to_specific_keeps_a_relevant_term(series):
    search = Search(mean=[ARMA(0, 0, in_mean="volatility")], volatility=[GARCH(1, 1)], density=[Normal()])
    selection = search.fit(series)
    assert "archm" in selection.selected.params.index


def test_components_round_trip_through_the_native_model():
    for component in (ARMA(1, 1, in_mean="variance"), HAR([1, 5], in_mean="volatility")):
        spec = component + EGARCH(1, 1) + StudentT()
        assert spec_from_native(native_spec(spec)) == spec
        assert component != type(component)(*([1, 1] if isinstance(component, ARMA) else [[1, 5]]))
    with pytest.raises(ValueError, match="in_mean must be"):
        ARMA(1, 0, in_mean="log")


def test_a_constant_variance_has_no_variance_in_the_mean(series):
    with pytest.raises(ValueError, match="needs a variance that moves"):
        ARMA(0, 0, in_mean="volatility").fit(series)


def test_the_variance_form_scales_with_the_data(series):
    spec = ARMA(0, 0, in_mean="variance") + GJRGARCH(1, 1)
    plain = spec.fit(series)
    scaled = spec.fit(series, scale=10.0)
    expected = plain.params.copy()
    expected["const"] *= 10.0
    expected["archm"] /= 10.0  # y scales by 10, h by 100
    expected["omega"] *= 100.0
    np.testing.assert_allclose(scaled.params.to_numpy(), expected.to_numpy(), rtol=1e-4, atol=1e-7)


def test_dropping_the_shocks_is_not_offered_while_the_variance_is_in_the_mean():
    model = native_model(ARMA(0, 0, in_mean="volatility") + GARCH(1, 1))
    names = [r.name for r in model.restrictions()]
    assert "mean.archm" in names and "volatility.shock" not in names
    assert "volatility.shock" in [r.name for r in native_model(ARMA(0, 0) + GARCH(1, 1)).restrictions()]


def native_model(spec):
    from scivol import _scivolapi as api
    return api.Model(native_spec(spec))

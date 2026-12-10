"""Results survive pickling, reports label their standard errors, regressors
must line up with the data, and selection refits keep the hold-back."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from scivol import ARMA, DCC, GARCH, EGARCH, Search, StudentT, settings, stats

TRUTH = {"omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.9}


@pytest.fixture(scope="module")
def returns():
    return GARCH(1, 1).simulate(1200, TRUTH, seed=11).data


@pytest.fixture(scope="module")
def fitted(returns):
    return GARCH(1, 1).fit(returns)


def test_a_fitted_result_survives_pickling(fitted, returns):
    again = pickle.loads(pickle.dumps(fitted))
    pd.testing.assert_series_equal(again.params, fitted.params)
    np.testing.assert_array_equal(again.forecast(5).variance, fitted.forecast(5).variance)
    restricted = GARCH(1, 0).fit(returns)
    assert stats.likelihood_ratio(restricted, again).statistic == pytest.approx(
        stats.likelihood_ratio(restricted, fitted).statistic, rel=1e-12)


def test_a_forecast_survives_pickling_with_its_paths(returns):
    forecast = (ARMA(1, 0) + EGARCH(1, 1)).fit(returns).forecast(4, simulations=500, seed=3)
    again = pickle.loads(pickle.dumps(forecast))
    np.testing.assert_array_equal(again.quantile(0.05), forecast.quantile(0.05))


def test_the_summary_names_the_standard_errors_it_reports(returns, fitted):
    assert "Standard errors: MLE (inverse Hessian)" in str(fitted.summary())
    assert "Standard errors: Robust (sandwich)" in str(fitted.summary(robust=True))
    qmle = GARCH(1, 1).fit(returns, method="qmle")
    assert "Standard errors: QMLE (sandwich)" in str(qmle.summary())


def test_a_renamed_fixed_parameter_is_still_reported_as_fixed(returns):
    result = GARCH(1, 1).fit(returns, fixed={"alpha[1]": 0.08})
    settings.names.alpha = "a"
    try:
        row = next(line for line in str(result.summary()).splitlines() if line.startswith("a[1]"))
    finally:
        settings.names.reset()
    assert "fixed" in row


def test_specifications_compare_equal_both_ways():
    assert GARCH(1, 1).spec == GARCH(1, 1) and GARCH(1, 1) == GARCH(1, 1).spec
    assert (GARCH(1, 1) + StudentT()).spec != GARCH(1, 1)


def test_regressors_must_share_the_index_of_the_data(returns):
    y = pd.Series(np.asarray(returns), index=pd.date_range("2000-01-03", periods=len(returns), freq="B"))
    x = pd.Series(np.random.default_rng(0).normal(size=len(y)), index=y.index, name="news")
    spec = ARMA(0, 0) + GARCH(1, 1)
    assert "news" in spec.fit(y, x=x).params.index
    with pytest.raises(ValueError, match="different indexes"):
        spec.fit(y, x=x.iloc[::-1])
    with pytest.raises(ValueError, match="different indexes"):
        spec.fit(y, x={"volatility": x.shift(1, freq="B")})
    with pytest.raises(ValueError, match="different indexes"):
        Search(mean=[ARMA(0, 0)], volatility=[GARCH(1, 1)]).fit(y, x=x.iloc[::-1])
    assert "x[1]" in spec.fit(y, x=x.to_numpy()).params.index  # a plain array is matched by position

    with pytest.raises(ValueError, match="different indexes"):
        spec.log_likelihood(y, spec.fit(y, x=x).params, x=x.iloc[::-1])


def test_the_selected_model_is_refitted_with_the_hold_back(returns):
    search = Search(mean=[ARMA.up_to(1)], volatility=[GARCH(1, 1)], constant_variance=False)
    selection = search.fit(returns, hold_back=50)
    assert selection.selected.fit_info.effective_hold_back == 50


def test_a_selection_survives_pickling(returns):
    selection = Search(mean=[ARMA.up_to(1)], volatility=[GARCH(1, 1)]).fit(returns)
    again = pickle.loads(pickle.dumps(selection))
    assert again.selected_model == selection.selected_model
    pd.testing.assert_series_equal(again.selected.params, selection.selected.params)
    np.testing.assert_array_equal(again.selected.forecast(3).variance, selection.selected.forecast(3).variance)


def test_a_result_at_supplied_parameters_has_no_bootstrap(returns, fitted):
    with pytest.raises(ValueError, match="supplied parameters"):
        GARCH(1, 1).fix(returns, fitted.params).bootstrap(replications=10)


def test_a_wald_test_at_an_open_bound_is_on_the_boundary(fitted):
    test = stats.wald(fitted, "omega", 0.0)
    assert test.status == "at_boundary"


def test_rolling_dcc_windows_take_their_rows_of_the_regressors():
    rng = np.random.default_rng(4)
    returns = rng.standard_normal((700, 2))
    x = rng.standard_normal(700)
    rolling = DCC(1, 1).fit_rolling(returns, window=600, step=50,
                                    univariate_spec=ARMA(0, 0) + GARCH(1, 1),
                                    univariate_fit_kwargs={"x": x})
    assert len(rolling) == 3

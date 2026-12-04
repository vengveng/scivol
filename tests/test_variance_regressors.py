"""Variance regressors (GARCH-X): x={"volatility": Z} adds delta' z_t to the
intercept of the variance recursion's state."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scivol import APARCH, ARMA, EGARCH, GARCH, GJRGARCH, Normal, Search, StudentT, stats

N = 2000


@pytest.fixture(scope="module")
def regressors():
    rng = np.random.default_rng(3)
    rv = pd.Series(np.exp(0.8 * rng.standard_normal(N + 10)), name="rv")
    return pd.DataFrame({"rv": rv, "noise": rng.uniform(0.0, 1.0, N + 10)})


@pytest.fixture(scope="module")
def garch_x(regressors):
    truth = {"omega": 0.05, "alpha[1]": 0.05, "beta[1]": 0.70, "rv": 0.30, "noise": 0.0}
    y = GARCH(1, 1).simulate(N, truth, x={"volatility": regressors.iloc[:N]}, burn=0, seed=8).data
    return y, regressors.iloc[:N]


def test_the_coefficients_take_the_regressor_names_and_recover_the_truth(garch_x):
    y, z = garch_x
    result = GARCH(1, 1).fit(y, x={"volatility": z})
    assert result.success
    assert list(result.params.index) == ["omega", "alpha[1]", "beta[1]", "rv", "noise"]
    assert result.params["rv"] == pytest.approx(0.30, abs=0.1)
    assert "Regressors:  rv, noise (volatility)" in str(result.summary())
    # A model without a mean puts a bare x in its variance.
    bare = GARCH(1, 1).fit(y, x=z)
    np.testing.assert_array_equal(bare.params.to_numpy(), result.params.to_numpy())
    unnamed = GARCH(1, 1).fit(y, x={"volatility": z.to_numpy()})
    assert list(unnamed.params.index[3:]) == ["z[1]", "z[2]"]


def test_the_variance_path_is_the_intercept_plus_the_regressor_term(regressors):
    z = regressors.iloc[:300]
    params = {"omega": 0.2, "rv": 0.5, "noise": 1.5}
    path = GARCH(0, 0).simulate(300, params, x={"volatility": z}, burn=0, seed=1)
    expected = 0.2 + 0.5 * z["rv"].to_numpy() + 1.5 * z["noise"].to_numpy()
    np.testing.assert_allclose(path.sigma2[1:], expected[1:], rtol=1e-14)


def test_regressors_must_be_nonnegative_except_in_egarch(garch_x):
    y, z = garch_x
    signed = z.assign(noise=z["noise"] - 0.5)
    for family in (GARCH, GJRGARCH, APARCH):
        with pytest.raises(ValueError, match="'noise' has negative values"):
            family(1, 1).fit(y, x={"volatility": signed})
    result = EGARCH(1, 1).fit(y, x={"volatility": signed.assign(rv=np.log(z["rv"]))})
    assert result.success and np.isfinite(result.params["noise"])


def test_egarch_recovers_a_signed_regressor(regressors):
    log_rv = pd.DataFrame({"log_rv": np.log(regressors["rv"].to_numpy()[:N])})
    truth = {"omega": -0.05, "alpha[1]": 0.12, "gamma[1]": -0.06, "beta[1]": 0.92, "log_rv": 0.3, "eta": 0.1}
    spec = EGARCH(1, 1) + StudentT()
    y = spec.simulate(N, truth, x={"volatility": log_rv}, burn=0, seed=4).data
    result = spec.fit(y, x={"volatility": log_rv})
    assert result.success and result.params["log_rv"] == pytest.approx(0.3, abs=0.08)


def test_forecasts_take_the_future_regressors(garch_x, regressors):
    y, z = garch_x
    result = GARCH(1, 1).fit(y, x={"volatility": z})
    future = regressors.iloc[N:N + 3]
    forecast = result.forecast(3, x={"volatility": future})
    p = result.params
    persistence = p["alpha[1]"] + p["beta[1]"]
    terms = p["rv"] * future["rv"].to_numpy() + p["noise"] * future["noise"].to_numpy()
    h = forecast.residual_variance
    for k in (1, 2):
        assert h[k] == pytest.approx(p["omega"] + terms[k] + persistence * h[k - 1], rel=1e-12)
    with pytest.raises(ValueError, match="need the regressors rv, noise"):
        result.forecast(3)
    # The one-step forecast is the filter's next variance.
    paths = result.forecast(1, x={"volatility": future.iloc[:1]})
    assert paths.residual_variance[0] == pytest.approx(h[0], rel=1e-14)


def test_dropping_a_regressor_is_a_boundary_restriction(garch_x):
    y, z = garch_x
    full = GARCH(1, 1).fit(y, x={"volatility": z})
    without = GARCH(1, 1).fit(y, x={"volatility": z[["rv"]]})
    test = stats.likelihood_ratio(without, full)
    assert test.details["law"] == "chi_bar_square"
    assert test.details["restriction"] == "volatility.noise"
    fixed = GARCH(1, 1).fit(y, x={"volatility": z}, fixed={"noise": 0.0})
    assert fixed.log_likelihood == pytest.approx(without.log_likelihood, rel=1e-10)


def test_general_to_specific_drops_an_irrelevant_variance_regressor(garch_x):
    y, z = garch_x
    search = Search(mean=[ARMA(0, 0)], volatility=[GARCH(1, 1)], density=[Normal()])
    selection = search.fit(y, x={"volatility": z})
    names = list(selection.selected.params.index)
    assert "rv" in names and "noise" not in names
    forecast = selection.selected.forecast(2, x={"volatility": z.iloc[:2]})
    assert np.all(np.isfinite(forecast.residual_variance))


def test_the_coefficients_scale_with_the_variance(garch_x):
    y, z = garch_x
    spec = GJRGARCH(1, 1) + StudentT()
    plain = spec.fit(y, x={"volatility": z})
    scaled = spec.fit(y, x={"volatility": z}, scale=10.0)
    expected = plain.params.copy()
    expected[["omega", "rv", "noise"]] *= 100.0  # h scales by 10^2, z does not
    np.testing.assert_allclose(scaled.params.to_numpy(), expected.to_numpy(), rtol=1e-4, atol=1e-7)


def test_aparch_and_mean_regressors_together(garch_x, regressors):
    y, z = garch_x
    x = pd.DataFrame({"monday": (np.arange(N) % 5 == 0).astype(float)})
    result = (ARMA(0, 0) + APARCH(1, 1)).fit(y, x={"mean": x, "volatility": z[["rv"]]})
    assert result.success
    assert list(result.params.index) == ["const", "monday", "omega", "alpha[1]", "gamma[1]", "beta[1]",
                                         "delta", "rv"]
    assert "Regressors:  monday (mean); rv (volatility)" in str(result.summary())
    forecast = result.forecast(2, x={"mean": x.iloc[:2], "volatility": z[["rv"]].iloc[:2]})
    assert np.all(np.isfinite(forecast.residual_variance))


def test_the_unconditional_variance_needs_the_regressors_means(garch_x):
    y, z = garch_x
    result = GARCH(1, 1).fit(y, x={"volatility": z})
    assert np.isnan(result._native_model.unconditional_variance(result._theta))
    boot = result.bootstrap(replications=3, m=800, seed=2, n_jobs=1)
    assert boot.failures == 0

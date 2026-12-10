"""The public surface: one fit signature, one table() name, named starts, and
the DCC results answering the same questions as univariate ones."""
from __future__ import annotations

import inspect
import os

import numpy as np
import pandas as pd
import pytest

import scivol
from scivol import (ARMA, CCC, DCC, GARCH, GeneralizedHyperbolic, Normal, Role, Search, StudentT,
                    VarianceGamma)
from scivol._validation import workers


@pytest.fixture(scope="module")
def y() -> np.ndarray:
    return (GARCH() + StudentT()).simulate(1500, [0.05, 0.08, 0.88, 0.15], seed=4).data


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    common = rng.standard_normal(1000)
    return pd.DataFrame(np.column_stack([0.6 * common + rng.standard_normal(1000) for _ in range(3)]),
                        columns=list("abc"), index=pd.bdate_range("2020-01-01", periods=1000))


def test_fit_names_its_options():
    names = list(inspect.signature(GARCH().fit).parameters)
    assert names == ["data", "x", "method", "coordinates", "starts", "initial_params", "maxiter", "accuracy",
                     "hold_back", "scale", "boundary", "fixed", "n_jobs", "show_progress"]
    with pytest.raises(TypeError):
        GARCH().fit(np.ones(10), max_iter=5)


def test_starts_take_parameters_by_name(y):
    spec = GARCH() + StudentT()
    first = spec.fit(y, starts=1)
    by_name = spec.fit(y, initial_params=first.params.to_dict(), maxiter=3)
    by_array = spec.fit(y, initial_params=first.params.to_numpy(), maxiter=3)
    assert by_name.params.equals(by_array.params)
    listed = spec.fit(y, starts=[{"omega": 0.05, "alpha": [0.05], "beta": [0.9], "eta": 0.1}, first])
    assert listed.fit_info.starts[1]["theta"] == pytest.approx(first.params.to_numpy(), rel=1e-12)
    with pytest.raises(TypeError, match="list of starting points"):
        spec.fit(y, starts={"omega": 0.05, "alpha[1]": 0.05, "beta[1]": 0.9, "eta": 0.1})


def test_n_jobs_minus_one_uses_every_core():
    assert workers(None) == min(4, os.cpu_count() or 1)
    assert workers(-1) == (os.cpu_count() or 1)
    assert workers(3) == 3
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError, match="n_jobs"):
            workers(bad)


def test_the_generalized_hyperbolic_index_is_passed_as_lambda_():
    gh = GeneralizedHyperbolic().distribution(rho=0.1, zeta=1.0, lambda_=-0.5)
    assert gh.shapes["lambda"] == -0.5
    assert VarianceGamma().distribution(rho=0.0, lambda_=2.0).shapes["lambda"] == 2.0
    with pytest.raises(TypeError, match="lambda_"):
        GeneralizedHyperbolic().distribution(rho=0.1, zeta=1.0)


def test_a_result_simulates_a_continuation(y):
    result = (ARMA(1) + GARCH()).fit(y)
    path = result.simulate(4, seed=2)
    assert path.data.shape == path.sigma2.shape == (4,)
    assert path.sigma2[0] == pytest.approx(result.forecast(1).residual_variance[0], rel=1e-12)
    assert np.array_equal(result.simulate(4, seed=2).data, path.data)


def test_search_keeps_the_index_and_takes_one_column(y):
    series = pd.Series(y[:600], index=pd.bdate_range("2021-01-01", periods=600), name="ret")
    selection = Search(volatility=[GARCH()], constant_variance=False).fit(series.to_frame())
    assert selection.selected.sigma2.index.equals(series.index)
    assert repr(selection).startswith("SelectionResult(selected, selected=GARCH(1,1)+Normal")
    with pytest.raises(ValueError, match="one column"):
        Search(volatility=[GARCH()]).fit(pd.concat([series, series], axis=1))


def test_every_dataframe_export_is_table(y, panel):
    spec = GARCH() + Normal()
    batch = spec.fit_many(panel, n_jobs=2)
    assert list(batch.table().index) == ["a", "b", "c"] and "log_likelihood" in batch.table()
    rolling = spec.fit_rolling(panel, window=800, step=100)
    frame = rolling.table()
    assert len(frame) == 3 * len(rolling) and list(frame.columns[:4]) == ["start", "stop", "label", "series"]
    assert len(spec.fit(y).diagnostics().table()) == 10
    for name in ("to_frame", "to_dataframe"):
        assert not hasattr(batch, name) and not hasattr(scivol.stats.Diagnostics, name)


def test_dcc_results_answer_as_univariate_ones(panel):
    result = DCC().fit(panel)
    assert result.fit_info.solver and result.fit_info.inference_status == "available"
    table = result.table()
    assert list(table.index) == ["a[1]", "b[1]"] and table["t_value"].equals(result.tvalues.rename("t_value"))
    assert np.isfinite(result.hqic) and result.pvalues.between(0, 1).all()
    record = result.to_dict()
    assert record["parameters"] == result.params.to_dict() and record["n_series"] == 3
    assert repr(result).startswith("DCCResult(DCC(1,1), N=3")
    ccc = CCC().fit(panel)
    assert ccc.table().empty and ccc.std_errors.empty and np.isfinite(ccc.hqic)


def test_dcc_standard_errors_are_none_without_inference(panel):
    result = DCC().fit(panel)
    result._cov_matrix = None
    assert result.std_errors is None and result.tvalues is None
    assert result.table()["std_error"].isna().all()


def test_correlation_forecasts_need_no_marginal_models(panel):
    fitted = DCC().fit(panel)
    residuals = np.column_stack([m.std_resid for m in fitted.univariate_results])
    bare = DCC().fit_from_residuals(residuals)
    np.testing.assert_allclose(bare.forecast_correlation(3, simulations=200, seed=1),
                               fitted.forecast_correlation(3, simulations=200, seed=1), rtol=1e-6)
    with pytest.raises(RuntimeError, match="marginal"):
        bare.forecast(3)


def test_dcc_starts_take_names_and_results(panel):
    fitted = DCC().fit(panel)
    eps = fitted._eps
    by_name = DCC().fit_from_residuals(eps, initial_params={"a[1]": 0.03, "b[1]": 0.9}, starts="auto")
    assert by_name.fit_info.warm_started
    with pytest.raises(ValueError, match="this model is DCC"):
        DCC(distribution="studentt").fit_from_residuals(eps, initial_params=fitted)


def test_result_classes_are_exported_with_short_reprs(y):
    for name in ("EstimationResult", "FixedResult", "FitMetadata", "ForecastResult", "FilteredState",
                 "SimulationResult", "BootstrapResult", "MultivariateForecastResult",
                 "MultivariateSimulationResult"):
        assert name in scivol.__all__ and hasattr(scivol, name)
    assert repr(GARCH() + StudentT()) == "GARCH(1,1)+StudentT"
    assert [role.name for role in Role] == ["MEAN", "VOLATILITY", "DENSITY"]
    boot = GARCH().fit(y[:600]).bootstrap(20, m=400, seed=1)
    assert repr(boot).startswith("BootstrapResult(m=400, n=")
    assert list(boot.std_errors.index) == ["omega", "alpha[1]", "beta[1]"]
    assert list(boot.intervals().columns) == ["lower", "upper"]

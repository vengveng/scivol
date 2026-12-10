# Python API

This page lists the public names of the `scivol` package with their signatures. Fitting, evaluation and simulation are methods of the model components, and the other pages explain what they compute. Arrays are NumPy `float64` arrays; wherever a function takes array input, it also accepts a list, a pandas Series or a DataFrame.

## Components

| Constructor | Role | Parameters |
| --- | --- | --- |
| `ARMA(p=0, q=0, *, constant=True, in_mean=None)` | mean | AR and MA orders 0 to 8; regressors come from `x`; `in_mean` is `None`, `"volatility"` or `"variance"` |
| `HAR(windows, q=0, *, constant=True, in_mean=None)` | mean | increasing window lengths from 1 to 256, MA order 0 to 8; regressors come from `x`; `in_mean` as in ARMA |
| `RegARMA(p=0, q=0, *, constant=True)` | mean | regression on `x` with ARMA(p, q) errors; orders 0 to 8 |
| `GARCH(p=1, q=1, stationarity="covariance")` | volatility | shock and variance orders 0 to 8; regressors come from `x={"volatility": Z}` |
| `GJRGARCH(p=1, q=1, stationarity="covariance")` | volatility | as GARCH |
| `EGARCH(p=1, q=1, stationarity="covariance")` | volatility | as GARCH |
| `APARCH(p=1, q=1, stationarity="covariance")` | volatility | as GARCH; the power `delta` is estimated |
| `MF2GARCH(m=63, window="rolling", stationarity="covariance")` | volatility | window length `m` from 1 to 2520, `window` `"rolling"` or `"block"`; regressors as GARCH |
| `Normal()` | density | none |
| `StudentT()` | density | `eta` |
| `SkewT()` | density | `eta`, `lam` |
| `GED()` | density | `nu` |
| `GeneralizedHyperbolic()` | density | `rho`, `zeta`, `lambda` |
| `NormalInverseGaussian()` | density | `rho`, `zeta` |
| `Hyperbolic()` | density | `rho`, `zeta` |
| `VarianceGamma()` | density | `rho`, `lambda` |

`stationarity` is `"covariance"`, `"integrated"` or `"none"`; EGARCH has no `"integrated"`. The equations, parameter names and domains are on the pages for [mean](models/mean.md), [volatility](models/volatility.md) and [density](models/densities.md) models. For model selection, `ARMA.up_to(p, q=0)`, `RegARMA.up_to(p, q=0)` and the `up_to(p, q, stationarity="covariance")` method of each volatility class declare a largest model (`MF2GARCH` has none); see [model selection](selection.md#declaring-the-candidates).

`a + b` combines components into a `CompositeSpec`, in any order of terms. A specification has at most one component per role. Without a density it uses `Normal()`, without a volatility component it has constant variance, and without a mean it has zero mean. Every component also works as a specification on its own, so `GARCH(1, 1).fit(y)` fits GARCH with Normal innovations. `Component` is the base class of all components.

## Specification methods

These methods exist on every component and `CompositeSpec`.

```text
spec.fit(data, *, x=None, method="mle", coordinates="automatic", starts="auto",
         initial_params=None, maxiter=1000, accuracy=1e-10, hold_back=0, scale=None,
         boundary="withhold", fixed=None, n_jobs=None, show_progress=None)
```

Fits the model and returns an `EstimationResult` (or a dict of results for a multi-column input). [Estimation](estimation.md#fit-options) describes the options. A starting point, in `initial_params` or in the list `starts`, is a parameter vector, a mapping by name like `params` below, or a result of the same model. `x` takes a DataFrame, named Series, or array (routed to the mean when present, else to the variance), or a mapping `{"mean": X, "volatility": Z}`; pandas inputs must share `data`'s index ([mean regressors](models/mean.md#regressors), [variance regressors](models/volatility.md#variance-regressors)). Every method below that takes `x` accepts the same forms.

```text
spec.fit_many(data, *, initial_results=None, n_jobs=None, timeout=None,
              on_error="record", show_progress=False, **fit_options)
spec.fit_rolling(data, *, window, step=1, expanding=False, initial_results=None,
                 n_jobs=None, timeout=None, on_error="record", **fit_options)
```

Fit each column, or each window of each column, and return a `BatchFitResult` or a `RollingFitResult`; see [multiple series](multiple-series.md). Wherever a method takes `n_jobs`, `None` uses up to four threads and `-1` one per core.

```text
spec.log_likelihood(data, params, *, x=None, hold_back=0, scale=None)  -> float
spec.score(data, params, ...)                                         -> array (k,)
spec.hessian(data, params, ...)                                       -> array (k, k)
spec.filter(data, params, ...)                                        -> FilteredState
spec.fix(data, params, ...)                                           -> FixedResult
spec.simulate(n_obs, params, *, burn=500, seed=None, x=None)          -> SimulationResult
```

The first five evaluate the model at given parameters: the log-likelihood, its gradient and Hessian, the fitted paths, and a result object with the methods of a fitted result. `params` is a parameter vector, a mapping by name in which lag blocks can be lists, such as `{"omega": 0.1, "alpha": [0.1], "beta": [0.8]}`, or a fitted result of the same specification. `simulate` generates a new series; see [forecasting and simulation](forecasting-and-simulation.md#simulating-new-series).

## Univariate results

`EstimationResult` holds a fit:

| Attribute | Contents |
| --- | --- |
| `params` | estimates, a pandas Series indexed by parameter name, in mean, volatility, density order |
| `success`, `warnings` | whether the fit passed its first-order check, and what failed if not |
| `log_likelihood`, `aic`, `bic`, `hqic` | fit statistics; the criteria count the estimated parameters |
| `fixed`, `n_estimated` | the parameters the fit held at given values, by name (`fit(fixed=...)`), and the number it estimated |
| `std_errors`, `std_errors_robust`, `tvalues`, `pvalues` | Series by parameter name; see [inference](inference.md) |
| `cov_matrix`, `cov_robust`, `hessian`, `opg` | DataFrames with the parameter names on both axes |
| `sigma2`, `resid`, `std_resid`, `conditional_mean` | fitted paths over the scored sample, as pandas Series when the data had an index |
| `components` | the factors of a multiplicative variance, a DataFrame with one column per factor (MF2-GARCH's `short_term` and `long_term`) and none for other models |
| `param_names` | the model's parameter names, in the order of `params` |
| `persistence`, `shapes` | the persistence the stationarity condition bounds, and the density's shapes by name, including fixed ones (NIG's `lambda`) and derived ones (the Student-t's `nu`) |
| `unconditional_mean`, `unconditional_variance` | model moments; `inf` for a divergent moment and NaN when unavailable |
| `innovations` | the fitted standardized innovation distribution, a `Distribution` |
| `pit` | the probability integral transforms of the standardized residuals under `innovations` |
| `method`, `n_obs`, `n_iter`, `time_elapsed`, `spec`, `data` | fit details |
| `fit_info` | optimizer record, described below |

| Method | Returns |
| --- | --- |
| `summary(robust=False)` | the estimation report, as a string that displays as text in notebooks |
| `table(robust=False)` | DataFrame of estimates, standard errors, t-statistics and p-values |
| `forecast(horizon=10, *, x=None, simulations=10000, seed=0)` | `ForecastResult` |
| `news_impact(residuals, *, variance=None)` | the next conditional variance at each latest residual in `residuals`; see [news impact curves](models/volatility.md#news-impact-curves) |
| `diagnostics(cells=40, lags=10, *, df_adjustment=None)` | `Diagnostics`, the battery of specification tests, printed as a report; see [diagnostics](diagnostics.md) |
| `filter()` | `FilteredState` at the estimates |
| `simulate(n_obs, *, seed=None, x=None)` | `SimulationResult`, one path continuing the sample from its end |
| `bootstrap(replications=499, *, m=None, seed=0, n_jobs=None)` | `BootstrapResult`, the m-out-of-n parametric bootstrap; see [inference](inference.md#standard-errors-at-a-boundary) |
| `to_dict()` | estimates, standard errors and metadata as a dictionary |

`fit_info` records how the estimate was computed: `solver` and `optimizer_phases` (the phases that ran), `optimization_space` (the coordinate path), `starts` (every starting point and its outcome), `inference_status`, `excluded_boundary`, `binding` (the closed conditions that bind), `kink_point` and `active_kink_rows`, `kkt_residual` and `kkt_tolerance`, iteration and evaluation counts, `internal_data_scale`, the hold-back and the scale. `fit_info.to_dict()` returns it as a dictionary.

A `FixedResult`, returned by `spec.fix`, has the same attributes and methods, with `method="FIXED"`, `parameter_source="supplied"` and no covariance matrix.

`FilteredState` holds the scored `data`, `mean`, `residuals`, `sigma2`, `std_resid` and `log_likelihood` at given parameters, plus the `score` and `hessian` of the log-likelihood when requested, and `components` and `component_names` as in `EstimationResult.components`. `ForecastResult` has `mean`, `variance`, `residual_variance` (alias `sigma2`), `volatility` and `residual_volatility`, and the methods `quantile(level)`, `var(level)` and `es(level)`. `SimulationResult` has `data`, `mean`, `residuals`, `sigma2` and `innovations`. `BootstrapResult` has `param_names`, `estimate`, `draws`, `m`, `n`, `replications` and `failures`, the Series `std_errors`, and `intervals(level=0.95)`, a DataFrame with the columns `lower` and `upper`. Each has a `to_dict()` method.

## Statistical tests

`scivol.stats` holds the tests. Each returns a `TestResult` with `name`, `statistic`, `p_value`, `df`, `status`, `log_p_value` and `details`, whose entries also read as attributes, and the method `rejects(level=0.05)`. Arrays may be lists, NumPy arrays or pandas Series without missing values.

```text
stats.jarque_bera(x)
stats.ljung_box(x, lags=10, *, df_adjustment=0)
stats.arch_lm(x, lags=10)
stats.sign_bias(standardized, residual=None)     # or sign_bias(result)
stats.dgt(pit, cells=40)
stats.berkowitz(pit)
stats.diebold_mariano(loss_a, loss_b, horizon=1, bandwidth=None)
stats.kupiec(returns, var, level)
stats.christoffersen(returns, var, level)
stats.dynamic_quantile(returns, var, level, lags=4)
stats.model_confidence_set(losses, *, confidence=0.90, block_length=None, draws=4999,
                           statistic="max", seed=None)          -> ConfidenceSetResult
stats.li_mak(result, lags=10)
stats.absolute_li_mak(result, lags=10)
stats.absolute_sign_bias(result)
stats.wald(result, names, values=0.0, *, robust=False)
stats.likelihood_ratio(restricted, unrestricted, *, level=0.05, max_steps=8)
```

[Diagnostics](diagnostics.md) describes the tests of series, PITs and forecasts, and [inference](inference.md#testing-parameters) the Wald and likelihood-ratio tests. `ConfidenceSetResult` has `included`, `eliminated`, `p_values` (a Series by model), `confidence`, `block_length` and `statistic`. `Diagnostics`, from `result.diagnostics()`, has one attribute per test (`residual_ljung_box`, `li_mak`, `sign_bias`, `dgt`, `pit_ljung_box`, `pit_normal_ljung_box`, `berkowitz`), plus `pit`, `n_obs`, `distribution`, `shapes`, `tests()` and `table()`.

## Innovation distributions

`Distribution` is a standardized innovation distribution (mean 0, variance 1) at given shapes. A fit returns its own as `result.innovations`, and each density builds one via `distribution(**shapes)`, such as `SkewT().distribution(eta=0.15, lam=-0.1)` The generalized hyperbolic index `lambda` is a Python keyword, so it is passed as `lambda_`, as in `VarianceGamma().distribution(rho=0.0, lambda_=2.0)`; elsewhere, as in `params` and `fixed`, it keeps the name `"lambda"`.

| Attribute or method | Contents |
| --- | --- |
| `name`, `shapes` | the density and its shapes by name, including fixed and derived ones |
| `pdf(z)`, `logpdf(z)`, `cdf(z)`, `sf(z)` | density, log density, and the lower and upper tail probabilities |
| `ppf(u)`, `isf(u)` | the quantile function and its upper-tail counterpart |
| `tail_mean(u)` | $E[Z\mid Z\le$ `ppf(u)`$]$, minus the expected shortfall at level `u` |
| `moment(k)` | $E[Z^k]$: `inf` for an even moment that diverges, NaN for an odd one that does not exist |
| `mean`, `variance`, `skewness`, `kurtosis` | 0, 1, $E[Z^3]$ and $E[Z^4]$ |
| `rvs(size=None, *, seed=None)` | random draws |

The functions take scalars, arrays or Series and return the same kind. [Densities](models/densities.md#distributions) shows an example.

## Correlation models

```text
DCC(p=1, q=1, distribution="gaussian")
CCC()

DCC.fit(returns, *, univariate_spec=None, univariate_results=None,
        univariate_initial_results=None, univariate_fit_kwargs=None,
        n_jobs=None, marginal_timeout=None, initial_params=None,
        starts="auto", maxiter=1000, accuracy=1e-10)                -> DCCResult
CCC.fit(returns, *, univariate_spec=None, univariate_results=None,
        univariate_initial_results=None, univariate_fit_kwargs=None,
        n_jobs=None, marginal_timeout=None)                         -> CCCResult

DCC.fit_from_residuals(eps, *, Qbar=None, marginals=None, initial_params=None,
                       starts="auto", maxiter=1000, accuracy=1e-10)  -> DCCResult
CCC.fit_from_residuals(eps, *, Qbar=None, marginals=None)            -> CCCResult

DCC.fit_rolling(returns, *, window, step=1, expanding=False, univariate_spec=None,
                initial_result=None, univariate_fit_kwargs=None, n_jobs=None,
                marginal_timeout=None, maxiter=1000)                -> RollingDCCResult
```

`distribution` is `"gaussian"` (or `"normal"`) or `"studentt"` (or `"t"`). `univariate_spec` defaults to `GARCH(1, 1) + Normal()`. `initial_params`, `starts`, `maxiter` and `accuracy` work as in univariate fits, and `initial_params` also takes a DCC result of the same model. [DCC and CCC](models/dcc.md) explains the two stages and the options.

`DCCResult` and `CCCResult` share these attributes and methods:

| Attribute or method | Contents |
| --- | --- |
| `params` | the estimates as a Series by parameter name (`a[1]`, `b[1]`, `eta`); empty for CCC |
| `theta` | the parameter vector, empty for CCC |
| `log_likelihood`, `aic`, `bic`, `hqic` | statistics of the correlation stage |
| `success`, `warnings`, `n_iter`, `time_elapsed`, `fit_info` | how the correlation fit went, recorded as for univariate fits |
| `std_errors`, `std_errors_robust`, `tvalues`, `pvalues` | Series by parameter name, or `None` where the correlation stage's inference is not available; empty for CCC |
| `table(robust=False)` | DataFrame of estimates, standard errors, t-statistics and p-values |
| `Rt` | conditional correlation matrices, shape `(T, N, N)` |
| `corr(i, j)` | the correlation path of one pair, by position or column name |
| `unconditional_corr` | the target $\overline Q$ normalized to a correlation matrix |
| `univariate_results` | the marginal fits, or `None` after `fit_from_residuals` |
| `summary()`, `to_dict()` | the estimation report, and the key results as a dictionary |
| `forecast_correlation(horizon=10, *, simulations=10000, seed=0)` | array `(horizon, N, N)`; works after `fit_from_residuals` too |
| `forecast(horizon=10, *, x=None, simulations=10000, seed=0)` | forecasts of marginal means, variances and covariances |
| `simulate(n_obs, *, seed=None, x=None)` | one continuation of the sample |
| `scenarios(n_draws, *, seed=None, x=None, innovations="parametric")` | `MultivariateScenarioResult` of one-step draws |

A `DCCResult` also has `persistence`, `shapes`, `param_names` and the DataFrames `cov_matrix`, `cov_robust`, `hessian` and `opg`; `fit_info.inference_status` gives the status of the correlation stage. `forecast`, `simulate` and `scenarios` need the marginal models, so they raise on a result from `fit_from_residuals`. A `CCCResult` has `average_correlation`, the mean of the off-diagonal correlations. [Forecasting and simulation](forecasting-and-simulation.md#multivariate-forecasts) gives the shapes of the forecast and simulation outputs.

### Innovation densities for DCC

`fit_from_residuals` takes Normal marginals unless you pass `marginals`, one `Distribution` per series:

```python
import numpy as np
from scivol import DCC, StudentT

rng = np.random.default_rng(17)
eps = rng.standard_t(8, size=(800, 3)) * np.sqrt(6 / 8)
marginals = [StudentT().distribution(eta=1 / 8)] * 3
result = DCC(distribution="studentt").fit_from_residuals(eps, marginals=marginals)
```

`DCC.fit` takes the distributions from the fitted marginal models.

## Model selection

```text
Search(*, mean=None, volatility=None, density=None, constant_variance=None, closure=True)
Search.fit(y, x=None, *, procedure=None, method="mle", n_jobs=None, hold_back=0,
           coordinates="automatic", maxiter=1000, accuracy=1e-10)  -> SelectionResult
Auto(*, max_mean_order=5, procedure=None)
Auto.fit(y, x=None, **search_fit_options)                           -> SelectionResult

GeneralToSpecific(reduction_level=0.01, encompassing_level=0.01, diagnostic_level=0.01,
                  prefer="fewest_parameters", tie_break=InformationCriterion(),
                  max_fits=256, max_mean_order=5)
InformationCriterion(name="bic", adequacy=None, max_fits=1000, diagnostic_level=0.01)
ConfidenceSet(reduction=GeneralToSpecific(), holdout=0.2, confidence=0.90,
              loss="log_score", refit_every=20, bootstrap_draws=4999, seed=None)
```

`constant_variance=None` adds the constant-variance candidates the model admits, which excludes them with variance regressors or a variance in the mean; `True` requires them and `False` leaves them out. `y` is an array, a Series or a one-column DataFrame, and the selected fit keeps a pandas index. `procedure=None` means `GeneralToSpecific()`. `InformationCriterion` used as a procedure needs `adequacy=True` or `False`, and `ConfidenceSet` needs a holdout of at least 500 observations. [Model selection](selection.md) describes the procedures and the `SelectionResult` attributes.

## Batch and rolling results

`BatchFitResult` maps series names to `EstimationResult` objects, and has `results`, `failures` (a mapping to `BatchFitFailure` records), `succeeded`, `failed`, `warnings`, `warning_summary`, `elapsed` and `table()`, one row per series. `BatchFitFailure` has the fields `series`, `error_type`, `message`, `elapsed` and `timed_out`.

`RollingFitResult` is a sequence of `RollingFitWindow(start, stop, label, batch)`, whose `result` is the window's fit when the data are one series, and `RollingDCCResult` a sequence of `RollingDCCWindow(start, stop, label, result)`. `start` and `stop` delimit the rows of the window, with `stop` exclusive, and `label` is the index label of its last row. `RollingFitResult.table()` has one row per window and series, and `RollingDCCResult.table()` one per window.

Every result class is importable from `scivol`: `EstimationResult`, `FixedResult`, `FitMetadata`, `ForecastResult`, `FilteredState`, `SimulationResult`, `BootstrapResult`, `BatchFitResult`, `RollingFitResult`, `SelectionResult`, `DCCResult`, `CCCResult`, `MultivariateForecastResult`, `MultivariateSimulationResult`, `MultivariateScenarioResult` and `RollingDCCResult`.

## Errors

`FitError`, a subclass of `RuntimeError`, is raised when a univariate or DCC fit finds no finite estimate inside the model's domain. Its message gives the reasons, including the share of exact zeros in the data when that is large. `FitTimeoutError`, a subclass of `TimeoutError`, records a batch fit that exceeded its `timeout`. With `on_error="record"`, batch fits record both like any other failure.

## Settings and version

`settings.show_progress` (default `True`) controls the progress bar of multi-column `.fit` calls. `settings.names` changes the parameter names shown in the summary report and the keys of `to_dict()`; `param_names`, the index of `params` and parameter mappings keep the model's names:

```python
from scivol import settings

settings.names.alpha = "a"
print(settings.names.resolve("alpha[1]"))  # a[1]
settings.names.reset()
```

`Role` enumerates the component roles `MEAN`, `VOLATILITY` and `DENSITY`, for use with `spec.get_component(Role.VOLATILITY)`. `scivol.__version__` is the package version.

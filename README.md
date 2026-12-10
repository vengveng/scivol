# scivol

scivol fits univariate conditional volatility models and dynamic conditional correlation (DCC) models in Python. Models are built from components (a mean, a volatility recursion and an innovation density) and estimated jointly by exact maximum likelihood, with analytical gradients and Hessians computed in a standalone C++20 library.

```bash
pip install scivol
```

Wheels are published for CPython 3.10–3.14 on Linux (x86-64), macOS (Apple Silicon) and Windows (x64); elsewhere pip builds from source (C++20 compiler, CMake, Ninja).

## Univariate fit, forecasts and risk

In the examples, `returns` is a pandas Series of daily returns, `returns_df` a DataFrame with one column per asset, and `factors` and `realized_vol` are regressors with the same index as `returns`.

```python
from scivol import ARMA, GJRGARCH, SkewT

result = (ARMA(1, 0) + GJRGARCH(1, 1) + SkewT()).fit(returns)
print(result.summary())
print(result.diagnostics())

forecast = result.forecast(10)
forecast.variance                       # forecast-error variance, 1 to 10 days ahead
forecast.var(0.01), forecast.es(0.01)   # 1% value at risk and expected shortfall
```

Daily returns of an equal-weighted portfolio of 1,381 US stocks (2015–2024) with ±2 conditional standard deviations from GJR-GARCH(1,1)-SkewT:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vengveng/scivol/main/docs/images/returns-volatility-dark.svg">
  <img alt="Daily portfolio returns, 2015 to 2024, inside a band of plus and minus two fitted conditional standard deviations that widens sharply in March 2020" src="https://raw.githubusercontent.com/vengveng/scivol/main/docs/images/returns-volatility-light.svg">
</picture>

## Regressors, QMLE and fixed parameters

```python
from scivol import ARMA, GARCH, StudentT

# Regressors in the mean, the variance, or both (column names become parameter names)
res = (ARMA(1, 0) + GARCH(1, 1) + StudentT()).fit(
    returns, x={"mean": factors, "volatility": realized_vol}
)

qmle = (GARCH(1, 1) + StudentT()).fit(returns, method="qmle")
ewma = GARCH(1, 1, stationarity="integrated").fit(returns, fixed={"omega": 0.0})
```

## Dynamic conditional correlations (DCC)

```python
from scivol import DCC, GJRGARCH, StudentT

dcc = DCC(1, 1, distribution="studentt").fit(
    returns_df, univariate_spec=GJRGARCH(1, 1) + StudentT()
)
dcc.forecast(10).correlation
```

Conditional correlations among five US stocks (2015–2024), average and interquartile band across the ten pairs:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vengveng/scivol/main/docs/images/dcc-correlation-dark.svg">
  <img alt="Average conditional correlation among five US stocks, 2015 to 2024, rising from about 0.3 to nearly 0.6 in March 2020" src="https://raw.githubusercontent.com/vengveng/scivol/main/docs/images/dcc-correlation-light.svg">
</picture>

## Model selection, batches and tests

```python
from scivol import Auto, GARCH, StudentT, stats

selection = Auto().fit(returns)                    # general-to-specific search
spec = GARCH(1, 1) + StudentT()
batch = spec.fit_many(returns_df)                  # one fit per column, in parallel
rolling = spec.fit_rolling(returns_df, window=500, step=20)

normal, student = GARCH(1, 1).fit(returns), spec.fit(returns)
stats.likelihood_ratio(normal, student)            # eta = 0 is on the boundary: chi-bar-square law
```

## Models

| Layer | Components |
| --- | --- |
| Mean | `ARMA`, `HAR` (each with optional regressors and `in_mean`), `RegARMA`, or zero mean |
| Volatility | `GARCH`, `GJRGARCH`, `EGARCH`, `APARCH`, `MF2GARCH` (each with optional variance regressors), or constant variance |
| Density | `Normal`, `StudentT`, `SkewT` (Hansen 1994), `GED`, `GeneralizedHyperbolic`, `NormalInverseGaussian`, `Hyperbolic`, `VarianceGamma` |
| Correlation | `DCC` (Gaussian or Student-t copula), `CCC` |

Every mean–volatility–density combination is one model with one exact likelihood, tested against an independent JAX reference. A fit reports `success=True` only when the first-order conditions hold in the model's parameter domain, not merely when the optimizer stops. Estimates on a boundary or at a likelihood kink come back with a status that says so, and without ordinary standard errors where those do not apply.

## Speed

On 500 liquid US stocks across ten models, fits took a median 1–6 ms, 4.9 times faster than `arch` and 53 times faster than `rugarch`, while missing their own likelihood maximum less often than either; DCC fits were 20–50 times faster than `rmgarch`. See [benchmarks](https://github.com/vengveng/scivol/blob/main/docs/benchmarks.md) for the method and its limits.

## Documentation

[Getting started](https://github.com/vengveng/scivol/blob/main/docs/getting-started.md) · [Models](https://github.com/vengveng/scivol/blob/main/docs/models/volatility.md) · [Estimation](https://github.com/vengveng/scivol/blob/main/docs/estimation.md) · [Inference](https://github.com/vengveng/scivol/blob/main/docs/inference.md) · [Forecasting](https://github.com/vengveng/scivol/blob/main/docs/forecasting-and-simulation.md) · [Diagnostics](https://github.com/vengveng/scivol/blob/main/docs/diagnostics.md) · [Model selection](https://github.com/vengveng/scivol/blob/main/docs/selection.md) · [API](https://github.com/vengveng/scivol/blob/main/docs/api.md) · [References](https://github.com/vengveng/scivol/blob/main/docs/references.md)

## License

MIT.

# Mean models and constant variance

Every univariate model in scivol has the same observation equation,

$$
y_t=m_t+e_t,\qquad e_t=\sqrt{h_t}\,z_t,\qquad E[z_t]=0,\quad E[z_t^2]=1,
$$

where $m_t$ is the conditional mean, $h_t$ the conditional variance of the residual $e_t$, and $z_t$ an innovation drawn from the [chosen density](densities.md). This page covers the mean components, which define $m_t$, and the constant-variance model, which applies when no volatility component is given. Without a mean component, $m_t=0$.

The parameter vector is ordered `[mean | volatility | density shapes]`. Parameter names use one-based lags: `const`, `ar[1]`, `har[5]` for the five-day average and `ma[1]`; each regressor's coefficient has the regressor's name. The same names appear in the summary report, as the index of `result.params` and in the parameter mappings passed to `fix` or `simulate`.

There are three mean components. `ARMA` and `HAR` put the autoregressive terms on $y_t$ and differ in how they parameterize them; `RegARMA` puts them on the errors of a regression. All three take MA terms and regressors, and `ARMA` and `HAR` can also take the conditional volatility or variance as a regressor ([variance in the mean](#variance-in-the-mean)).

## ARMA

`ARMA(p=0, q=0, *, constant=True, in_mean=None)` specifies

$$
m_t=c+\sum_{i=1}^{p}\phi_i y_{t-i}+x_t^{\mathsf T}\beta+\sum_{j=1}^{q}\vartheta_j e_{t-j},
$$

where the regressors $x_t$ are those passed to `fit` (see [Regressors](#regressors)); without them the term $x_t^{\mathsf T}\beta$ is absent. Its parameters are `const`, then `ar[1]` through `ar[p]`, then one coefficient per regressor, then `ma[1]` through `ma[q]`, and `constant=False` removes `const`. Both orders run from 0 to 8. `ARMA(0, 0)` is a constant mean and `ARMA(p)` an autoregression. The AR polynomial $1-\sum_i\phi_iL^i$ must be stationary and the MA polynomial $1+\sum_j\vartheta_jL^j$ invertible, which means that the roots of both lie outside the unit circle. The MA terms enter with a plus sign, which matters when you compare estimates with a library that uses the opposite convention.

```python
from scivol import ARMA, GARCH, StudentT

spec = ARMA(1, 1) + GARCH(1, 1) + StudentT()
```

The first $p$ observations supply lags, and residuals before the sample are zero. With no regressors the unconditional mean is $c/(1-\sum_i\phi_i)$, which the MA coefficients do not affect. Mean forecasts are exact at every horizon. The model is the ARMA model of [Box and Jenkins (1970)](../references.md#box-jenkins-1970). In unconstrained coordinates, scivol represents the stationary and invertible polynomials by their partial autocorrelations, which map the stationary region one-to-one onto a box ([Barndorff-Nielsen and Schou, 1973](../references.md#barndorff-nielsen-schou-1973)).

## Regression with ARMA errors

`RegARMA(p=0, q=0, *, constant=True)` is a regression on the regressors passed to `fit` whose errors follow an ARMA process:

$$
y_t=c+x_t^{\mathsf T}\beta+u_t,\qquad
u_t=\sum_{i=1}^{p}\phi_iu_{t-i}+\sum_{j=1}^{q}\vartheta_je_{t-j}+e_t.
$$

This is the model of R's `arima(xreg=)` and the regARIMA model of X-13ARIMA-SEATS without differencing. Its parameters have the names, order and domains of `ARMA(p, q)`, but $\beta$ is the whole effect of $x_t$ on $y_t$ and $c$ is the mean of $y_t$, whereas in `ARMA` the AR terms carry part of a regressor's effect into later periods ([Regressors](#regressors)). The example simulates a regression with AR(1) errors on a persistent regressor and fits both models:

```python
import numpy as np
import pandas as pd
from scivol import ARMA, RegARMA, GARCH

rng = np.random.default_rng(21)
x = pd.DataFrame({"rate": np.cumsum(rng.standard_normal(3000)) * 0.1})
truth = {"const": 1.0, "ar[1]": 0.8, "rate": 0.5, "omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.9}
y = (RegARMA(1, 0) + GARCH(1, 1)).simulate(3000, truth, x=x, burn=0, seed=4).data

errors = (RegARMA(1, 0) + GARCH(1, 1)).fit(y, x=x)
armax = (ARMA(1, 0) + GARCH(1, 1)).fit(y, x=x)
print(errors.params[["const", "ar[1]", "rate"]].round(3))
print(armax.params[["const", "ar[1]", "rate"]].round(3))
```

```text
parameter
const    1.126
ar[1]    0.801
rate     0.483
Name: params, dtype: float64
parameter
const    0.227
ar[1]    0.800
rate     0.097
Name: params, dtype: float64
```

`RegARMA` recovers $\beta=0.5$. The ARMA mean estimates about $(1-\phi_1)\beta=0.1$, the part of the effect that is new each period, because its AR term on $y_{t-1}$ already carries $\phi_1\beta x_{t-1}$, which is close to $\phi_1\beta x_t$ for a persistent regressor. Without AR terms the two models coincide. The first $p$ rows supply the lagged errors, residuals before the sample are zero, mean forecasts are exact at every horizon, and the unconditional mean is $c$ when there are no regressors. A variance in the mean is not available with `RegARMA`.

## HAR

`HAR(windows, q=0, *, constant=True, in_mean=None)` regresses on averages of past observations over several windows:

$$
\overline y_{t-1}^{(w)}=\frac1w\sum_{j=1}^{w}y_{t-j},\qquad
m_t=c+\sum_{w\in\mathcal W}\phi_w\overline y_{t-1}^{(w)}+x_t^{\mathsf T}\beta+\sum_{j=1}^{q}\vartheta_j e_{t-j}.
$$

`windows` is an increasing sequence of distinct window lengths between 1 and 256. `HAR([1, 5, 22])` has parameters `const`, `har[1]`, `har[5]` and `har[22]`, followed by the regressors' coefficients and `ma[1]` through `ma[q]`.

The model is an autoregression of order $\max\mathcal W$ whose coefficient at lag $j$ is $\sum_{w\ge j}\phi_w/w$; this implied polynomial must be stationary. HAR is therefore an autoregression with fewer free coefficients, and AR(p) is HAR(1, 2, ..., p), so a mean has AR lags or HAR windows but not both. Without regressors the unconditional mean is $c/(1-\sum_w\phi_w)$, and mean forecasts are exact at every horizon. The window structure is the heterogeneous autoregressive (HAR) model of [Corsi (2009)](../references.md#corsi-2009). scivol applies it to whatever series you fit, so a realized-volatility HAR needs the realized measure as its input.

```python
from scivol import HAR, GARCH

spec = HAR([1, 5, 22]) + GARCH()
```

## Regressors

Regressors are data, so they are passed with the data: `fit(y, x=X)` adds the columns of `X` to the mean equation, and the same specification without `x` has no regressors. A DataFrame's columns name the coefficients, a named Series is one regressor of that name, and the columns of an array are named `x[1]`, `x[2]` and so on. The example simulates a series with a Monday effect and one more regressor, then fits it:

```python
import numpy as np
import pandas as pd
from scivol import ARMA, GARCH, StudentT

dates = pd.bdate_range("2015-01-01", periods=2000)
x = pd.DataFrame({"monday": (dates.dayofweek == 0).astype(float),
                  "vix": np.random.default_rng(7).standard_normal(2000)}, index=dates)

spec = ARMA(1, 1) + GARCH(1, 1) + StudentT()
truth = {"const": 0.02, "ar[1]": 0.3, "monday": -0.15, "vix": 0.2, "ma[1]": 0.2,
         "omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.9, "eta": 0.15}
y = pd.Series(spec.simulate(2000, truth, x=x, burn=0, seed=3).data, index=dates)

result = spec.fit(y, x=x)
print(result.params.round(3))
```

```text
parameter
const       0.004
ar[1]       0.303
monday     -0.179
vix         0.217
ma[1]       0.188
omega       0.045
alpha[1]    0.079
beta[1]     0.905
eta         0.136
Name: params, dtype: float64
```

The summary lists the regressors under the model line, so a fit that left them out is easy to spot. scivol does not model the regressors, so forecasts and simulations need their rows over the horizon, and the unconditional mean of a model with regressors is NaN. A DataFrame is matched by column name, so its columns may come in any order; an array is taken by position:

```python
future = pd.DataFrame({"vix": [1.5, 0.0, -0.5], "monday": [1.0, 0.0, 0.0]})
print(result.forecast(3, x=future).mean.round(4))
print(result.forecast(3, x=future[["monday", "vix"]].to_numpy()).mean.round(4))
```

```text
[-0.1602 -0.0448 -0.1183]
[-0.1602 -0.0448 -0.1183]
```

`x` may also name the layer its regressors belong to: `x={"mean": X}` is the same as `x=X`, `x={"volatility": Z}` gives the variance recursion [regressors of its own](volatility.md#variance-regressors), and `x={"mean": X, "volatility": Z}` gives both. A bare `x` goes to the mean when the specification has one and to the variance otherwise. The two layers' regressors must have different names, and the mean's come first in the parameter vector.

In `ARMA` and `HAR` the regressors enter the equation for $y_t$ itself, as in the ARX model of the Python `arch` package. With AR terms, a change in $x_t$ therefore moves $y_t$ by $\beta$, $y_{t+1}$ by $\phi_1\beta$ and so on, and its long-run effect is $\beta/(1-\sum_i\phi_i)$. In `RegARMA` the AR terms act on the regression's errors instead, so $\beta$ is the whole effect and there is no carry-over; the [example above](#regression-with-arma-errors) fits both to the same data. Without AR terms the two are the same model.

In a [model search](../selection.md), each regressor's coefficient is a restriction the search can test: a candidate drops a regressor by name and keeps the others.

## Variance in the mean

`ARMA` and `HAR` take `in_mean="volatility"` or `in_mean="variance"`, which adds the conditional standard deviation or variance to the mean with the coefficient `archm`:

$$
m_t=\ldots+\lambda\,g(h_t),\qquad g(h)=\sqrt h\ \text{(volatility)}\quad\text{or}\quad g(h)=h\ \text{(variance)}.
$$

This is the ARCH-in-mean model of [Engle, Lilien and Robins (1987)](../references.md#engle-lilien-robins-1987), in which $\lambda$ prices risk. `archm` follows the regressors' coefficients and precedes the MA terms, and it may have either sign. The mean now depends on the variance, which depends on past residuals, so the gradient and Hessian include the derivatives of $h_t$ in every mean residual. The variance must move with the data, through shocks ($p\ge1$) or [variance regressors](volatility.md#variance-regressors); otherwise $g(h_t)$ would repeat the intercept, and a specification without a volatility component raises.

```python
from scivol import ARMA, GARCH, StudentT

spec = ARMA(0, 0, in_mean="volatility") + GARCH(1, 1) + StudentT()
truth = {"const": 0.0, "archm": 0.1, "omega": 0.02, "alpha[1]": 0.08, "beta[1]": 0.9, "eta": 0.15}
y = spec.simulate(3000, truth, seed=9).data

result = spec.fit(y)
print(result.params.round(3))
print(round(result.std_errors["archm"], 3))
```

```text
parameter
const      -0.058
archm       0.191
omega       0.025
alpha[1]    0.070
beta[1]     0.887
eta         0.139
Name: params, dtype: float64
0.103
```

The coefficient is estimated imprecisely even in 3000 observations, which is typical of the model. The one-step mean forecast $m_{T+1}$ is exact. Further ahead the mean depends on $E_T[g(h_{T+k})]$, which has no closed form for $\sqrt h$ and couples the mean to the variance path, so scivol computes the mean and variance of $y_{T+k}$ from simulated paths of the conditional mean $m_{T+k}$: $E_T[y_{T+k}]=E_T[m_{T+k}]$ and $\mathrm{Var}_T(y_{T+k})=E_T[h_{T+k}]+\mathrm{Var}_T(m_{T+k})$. The residual variance forecasts keep their closed forms. The unconditional mean is $(c+\lambda E[h_t])/(1-\sum_i\phi_i)$ with `in_mean="variance"` and NaN with `"volatility"`, where it would need $E[\sqrt{h_t}]$.

## Constant variance

A specification without a volatility component has a constant conditional variance,

$$h_t=\sigma^2,\qquad \sigma^2>0,$$

and its parameter `sigma2` follows the mean block and precedes any density shapes. There is no separate constant-variance component; you omit the volatility component instead:

```python
from scivol import ARMA, Normal

spec = ARMA() + Normal()  # parameters: const, sigma2
```

Variance forecasts equal `sigma2` at every horizon. `GARCH(0, 0)` is a different model with the same parameter count, because it starts its recursion from the variance seed described below.

## Sample and initialization

The likelihood scores observations from row $\max(\text{hold\_back}, c_0)$ on, counting from zero, where $c_0$ is the number of lags the mean needs ($p$ for ARMA, $\max\mathcal W$ for HAR). Earlier rows supply those lags and nothing else. Dynamic volatility models start their first scored variance at the mean of $y_t^2$ over the scored rows and the $c_0$ lag rows before them, and residuals before the sample are zero. The fitted paths in a result cover the scored rows.

`hold_back` lets several models score the same rows, which their likelihoods need to be comparable. [Model selection](../selection.md) sets this up automatically for all candidates.

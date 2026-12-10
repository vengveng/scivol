# Volatility models

A volatility component defines the conditional variance $h_t=\mathrm{Var}(e_t\mid\mathcal F_{t-1})$ of the residual $e_t=y_t-m_t$. The recursions below are written in terms of $e_t$ and the standardized innovation $z_t=e_t/\sqrt{h_t}$, which has zero mean and unit variance. Every component except MF2-GARCH takes the number of shock lags `p` and the number of variance lags `q`, each from 0 to 8, and every component takes a `stationarity` declaration that sets its parameter domain:

```text
GARCH(p=1, q=1, stationarity="covariance")
```

The default, `"covariance"`, is the textbook domain in which the variance process is covariance stationary. The [last section](#declaring-stationarity) describes the alternatives.

## Comparing two models on the same data

The example simulates a GJR-GARCH series with skewed Student-t innovations and fits both GJR-GARCH and EGARCH to it:

```python
from scivol import GJRGARCH, EGARCH, SkewT

true_model = GJRGARCH(1, 1) + SkewT()
y = true_model.simulate(2000, [0.05, 0.03, 0.1, 0.88, 0.12, -0.15], seed=11).data

gjr = true_model.fit(y)
egarch = (EGARCH(1, 1) + SkewT()).fit(y)
print(gjr.log_likelihood, gjr.persistence, gjr.unconditional_variance)
print(egarch.log_likelihood, egarch.persistence, egarch.unconditional_variance)
```

```text
-2802.2958522410854 0.9528537004160007 1.071142893790459
-2806.2780801843282 0.9556237462212616 inf
```

Both models have six parameters, and the GJR-GARCH model, which generated the data, has the higher likelihood. The two persistence measures are close, but they measure different things: for GJR-GARCH it is the density-weighted sum defined below, for EGARCH the sum of the beta coefficients of the log-variance recursion. EGARCH's unconditional variance is infinite here, because a Student-t innovation has no exponential moments. That is a property of the model, explained in the EGARCH section, and it is not a numerical failure.

## GARCH and ARCH

$$
h_t=\omega+\sum_{i=1}^{p}\alpha_i e_{t-i}^2+\sum_{j=1}^{q}\beta_jh_{t-j}
$$

`GARCH(p, q)` has parameters `omega`, `alpha[1]` through `alpha[p]` and `beta[1]` through `beta[q]`, in that order. Its default domain is

$$
\omega>0,\quad\alpha_i\ge0,\quad\beta_j\ge0,\quad
P=\sum_i\alpha_i+\sum_j\beta_j<1,
$$

and within it the unconditional variance is $E[h_t]=\omega/(1-P)$. `GARCH(p, 0)` is the ARCH model of [Engle (1982)](../references.md#engle-1982). GARCH is due to [Bollerslev (1986)](../references.md#bollerslev-1986), and [Bollerslev (1987)](../references.md#bollerslev-1987) combined it with Student-t innovations. Variance forecasts are exact at every horizon.

## GJR-GARCH

$$
h_t=\omega+\sum_{i=1}^{p}
[\alpha_i+\gamma_i I(e_{t-i}<0)]e_{t-i}^2
+\sum_{j=1}^{q}\beta_jh_{t-j}
$$

`GJRGARCH(p, q)` has parameters `omega`, then the blocks `alpha`, `gamma` and `beta`, each indexed by lag. The model is due to [Glosten, Jagannathan and Runkle (1993)](../references.md#glosten-jagannathan-runkle-1993). Its default domain is

$$
\omega>0,\quad\alpha_i\ge0,\quad\alpha_i+\gamma_i\ge0,\quad\beta_j\ge0,\qquad
P=\sum_i\alpha_i+\kappa\sum_i\gamma_i+\sum_j\beta_j<1,
$$

where $\kappa=E[z^2I(z<0)]$ is the share of the innovation variance that comes from negative values. A negative `gamma` is allowed as long as the response to negative shocks, $\alpha_i+\gamma_i$, stays nonnegative. For a symmetric density $\kappa=1/2$. For a skewed density scivol computes $\kappa$ from the shape parameters, so the persistence condition, the unconditional variance $E[h_t]=\omega/(1-P)$ and the variance forecasts all use the density actually fitted. Variance forecasts are exact at every horizon.

## EGARCH

$$
\log h_t=\omega+\sum_{i=1}^{p}\alpha_i(|z_{t-i}|-m_1)
+\sum_{i=1}^{p}\gamma_i z_{t-i}
+\sum_{j=1}^{q}\beta_j\log h_{t-j},\qquad m_1=E|z|
$$

`EGARCH(p, q)` has parameters `omega`, then the blocks `alpha`, `gamma` and `beta`. The model is due to [Nelson (1991)](../references.md#nelson-1991). Because the recursion is in logarithms, the coefficients need no sign restrictions. Under the default declaration the beta polynomial $1-\sum_j\beta_jL^j$ must be stable, which makes $\log h_t$ stationary. The centering constant $m_1$ is computed for the fitted density, so the density's shape parameters enter the variance path.

A stationary log variance does not by itself give a finite variance. Let $a_k$ and $b_k$ be the coefficients of the alpha and gamma polynomials after division by the beta polynomial. Then

$$
E[h_t]=\exp\!\left(\frac{\omega}{1-\sum_j\beta_j}\right)
\prod_{k\ge1}\exp(-a_km_1)\,M(a_k,b_k),\qquad M(a,b)=E[\exp(a|z|+bz)],
$$

which is finite only when every factor $M(a_k,b_k)$ is. Student-t and skewed-t innovations with `eta > 0` have no positive exponential moments, so with the usual positive `alpha` their EGARCH variance is infinite, as in the example above, and `unconditional_variance` reports `inf`. Normal, GED and generalized hyperbolic innovations have finite moments for slopes inside a range that depends on their shape. The same moments give the variance forecasts, which are exact at every horizon where they exist; a forecast that would need an infinite moment raises an error. The one-step forecast is always available, because it depends only on observed data.

## APARCH

The recursion is for a power $\delta$ of the conditional standard deviation $\sigma_t=\sqrt{h_t}$:

$$
\sigma_t^\delta=\omega+\sum_{i=1}^{p}\alpha_i
(|e_{t-i}|-\gamma_i e_{t-i})^\delta
+\sum_{j=1}^{q}\beta_j\sigma_{t-j}^\delta.
$$

`APARCH(p, q)` has parameters `omega`, the blocks `alpha`, `gamma` and `beta`, then `delta`. The model is due to [Ding, Granger and Engle (1993)](../references.md#ding-granger-engle-1993). Its default domain is

$$
\omega>0,\quad\alpha_i\ge0,\quad\beta_j\ge0,\quad|\gamma_i|<1,\quad\delta>0,\qquad
P=\sum_i\alpha_iE[(|z|-\gamma_i z)^\delta]+\sum_j\beta_j<1.
$$

The condition on $P$ makes $E[\sigma_t^\delta]$ finite. With Student-t or skewed-t innovations the power moment additionally requires $\delta\eta<1$. At general $\delta$ the persistence condition says nothing exact about $E[h_t]$, so `unconditional_variance` is reported only at $\delta=2$, where the recursion is a variance recursion, and is NaN otherwise. One-step variance forecasts are exact; later horizons average simulated paths.

## MF2-GARCH

The multiplicative two-component model of [Conrad and Engle (2025)](../references.md#conrad-engle-2025) writes the variance as the product of a short-term component $g_t$, whose mean is one, and a long-term component $\tau_t$:

$$
h_t=g_t\tau_t,\qquad
g_t=1-\phi+\bigl(\alpha+\gamma I(e_{t-1}<0)\bigr)\frac{e_{t-1}^2}{\tau_{t-1}}+\beta g_{t-1},
$$

$$
\tau_t=\lambda_0+\lambda_1V_{t-1}+\lambda_2\tau_{t-1},\qquad
V_{t-1}=\frac1m\sum_{j=1}^{m}\frac{e_{t-j}^2}{g_{t-j}},
$$

where $\phi=\alpha+\kappa\gamma+\beta$ and $\kappa=E[z^2I(z<0)]$ as in GJR-GARCH. The short-term component is a GJR-GARCH(1,1) recursion for $e_t^2/\tau_t$. The long-term component follows the average of the last $m$ shocks after the short-term component is divided out. `MF2GARCH(m=63, window="rolling")` has parameters `alpha`, `gamma`, `beta`, `lambda0`, `lambda1` and `lambda2`; the window length $m$ is part of the declaration, not a parameter. With `window="rolling"`, $\tau_t$ changes every row. With `window="block"`, it changes only at the first row of each block of $m$ rows, from the average over the block just ended, and is constant within a block. Variance regressors are added to $\lambda_0$.

The example simulates a series with a one-month window and fits both windows and GJR-GARCH to it:

```python
from scivol import MF2GARCH, GJRGARCH, Normal

truth = {"alpha": 0.01, "gamma": 0.14, "beta": 0.84,
         "lambda0": 0.03, "lambda1": 0.15, "lambda2": 0.82}
returns = (MF2GARCH(21) + Normal()).simulate(5000, truth, seed=3).data

rolling = MF2GARCH(21).fit(returns)
block = MF2GARCH(21, window="block").fit(returns)
one_component = GJRGARCH(1, 1).fit(returns)
print(rolling.params.round(4))
print([round(r.log_likelihood, 2) for r in (rolling, block, one_component)])
print(rolling.components.tail(3).round(4))
print(round(rolling.persistence, 4), round(rolling.unconditional_variance, 4))
```

```text
parameter
alpha      0.0128
gamma      0.1317
beta       0.8442
lambda0    0.0432
lambda1    0.1411
lambda2    0.8254
Name: params, dtype: float64
[-7402.12, -7408.95, -7414.55]
      short_term  long_term
4997      1.1251     0.7753
4998      1.0778     0.8002
4999      0.9918     0.8226
0.8384 1.3809
```

`result.components` holds both components for every row, and their product is the conditional variance. The likelihoods of models with different $m$ or windows use the same rows and can be compared directly. The default domain is

$$
\alpha\ge0,\quad\alpha+\gamma\ge0,\quad\beta\ge0,\quad\lambda_0>0,\quad\lambda_1,\lambda_2\ge0,\quad
\phi<1,\quad\lambda_1+\lambda_2<1,\quad\Gamma<1.
$$

The conditions on $\phi$ and $\lambda_1+\lambda_2$ make each component stationary on its own. They do not bound the variance, because the long-term component feeds on the shocks of the short-term one. The returns are covariance stationary when the persistence

$$
\Gamma=\lambda_2\phi+\lambda_1\phi_4\,\frac1m\sum_{j=1}^{m}\phi^{j-1}\ \ \text{(rolling)},\qquad
\Gamma=\phi^{m-1}(\lambda_2\phi+\lambda_1\phi_4)\ \ \text{(block)},
$$

is below one, with $\phi_4=\alpha E[z^4]+\gamma E[z^4I(z<0)]+\beta$. `result.persistence` is $\Gamma$. Because $\Gamma$ contains the fourth moment of the innovations, a Student-t or skewed-t density with `eta` of 1/4 or more makes it infinite whenever $\lambda_1>0$. This is the condition of the paper's Theorem 1. The authors' MATLAB toolbox subtracts the window term in $\Gamma$ instead of adding it, and reports 0.778 at their S&P 500 estimates, where the formula above gives 0.834. At a point where the subtracted value is below one and the formula above exceeds one, a simulated variance grows without bound.

Variance forecasts are exact at every horizon, and `unconditional_variance` is the exact $E[h_t]$; with blocks it is the average over the positions in a block. At $\lambda_1=\lambda_2=0$ the model is GJR-GARCH(1,1) with $\omega=\lambda_0(1-\phi)$, and $m$ and the window then have no effect. Model selection therefore does not test MF2-GARCH down to GJR-GARCH. Unlike the other components, MF2-GARCH has fixed orders and no `up_to`; list `MF2GARCH(m)` itself in a [search](../selection.md).

## Variance regressors

Regressors $z_t$ passed as `x={"volatility": Z}` enter each recursion beside its intercept, $\omega+\delta^{\mathsf T}z_t$, in the equation the recursion is written in:

$$
h_t=\omega+\delta^{\mathsf T}z_t+\ldots\ \text{(GARCH, GJR-GARCH)},\qquad
\log h_t=\omega+\delta^{\mathsf T}z_t+\ldots\ \text{(EGARCH)},\qquad
\sigma_t^\delta=\omega+\delta^{\mathsf T}z_t+\ldots\ \text{(APARCH)}.
$$

This is the GARCH-X model, used, for example, to add a realized variance to a daily GARCH. Each coefficient takes its regressor's name, as a column of a DataFrame or a named Series, and an array's columns are named `z[1]`, `z[2]` and so on. The coefficients follow the recursion's own parameters, after `delta` in APARCH. Because $z_t$ enters $h_t$, the conditional variance given the past, it must be known one period before $y_t$: pass a lagged measure aligned with $y_t$, such as yesterday's realized variance in today's row.

In GARCH, GJR-GARCH and APARCH an additive term can make the variance negative, so there the coefficients are $\delta_k\ge0$ and the regressors must be nonnegative; `fit` checks the data and names a column with negative values. In EGARCH the term is in the logarithm, so both the coefficients and the regressors may have any sign, and a log realized variance is the usual choice. The example simulates a GARCH-X series with a realized variance and fits both forms:

```python
import numpy as np
import pandas as pd
from scivol import GARCH, EGARCH

rng = np.random.default_rng(5)
rv = pd.Series(np.exp(0.8 * rng.standard_normal(2003)), name="rv")
z = rv.to_frame()

truth = {"omega": 0.05, "alpha[1]": 0.05, "beta[1]": 0.70, "rv": 0.30}
y = GARCH(1, 1).simulate(2000, truth, x={"volatility": z.iloc[:2000]}, burn=0, seed=8).data

result = GARCH(1, 1).fit(y, x={"volatility": z.iloc[:2000]})
print(result.params.round(3))
print(EGARCH(1, 1).fit(y, x={"volatility": np.log(z.iloc[:2000])}).params.round(3))
```

```text
parameter
omega       0.101
alpha[1]    0.062
beta[1]     0.640
rv          0.272
Name: params, dtype: float64
parameter
omega       0.088
alpha[1]    0.108
gamma[1]   -0.015
beta[1]     0.788
rv          0.209
Name: params, dtype: float64
```

The persistence condition does not involve $\delta$. scivol does not model the regressors, so the unconditional variance of a model with variance regressors is NaN, forecasts and simulations take the regressors' future rows, and the news impact curve below holds them at zero. Forecasts add $\delta^{\mathsf T}z_{T+k}$ at each step, exactly where the recursion's forecast is exact:

```python
print(result.forecast(3, x={"volatility": z.iloc[2000:]}).residual_variance.round(3))
```

```text
[2.17  1.799 1.43 ]
```

Dropping a regressor is a restriction that [model selection](../selection.md) can test. With a nonnegative coefficient its null lies on the boundary of the domain, so the likelihood-ratio test uses the chi-bar-square law; in EGARCH it is an ordinary chi-square test.

## News impact curves

The news impact curve of [Engle and Ng (1993)](../references.md#engle-ng-1993) shows how the next variance responds to the latest residual $e_t$ when everything else is at its usual level. `result.news_impact(e)` evaluates it, continuing the example at the top of the page:

```python
import numpy as np

shocks = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])
print(gjr.news_impact(shocks).round(3))
print(egarch.news_impact(shocks).round(3))
```

```text
[1.913 1.221 0.991 1.088 1.381]
[1.592 1.171 0.861 1.031 1.235]
```

Both models respond more to negative residuals than to positive ones of the same size. Every lagged variance is held at a level $v$, and the earlier residuals enter through their expectation given it: $e^2$ as $v$ and $e^2I(e<0)$ as $\kappa v$ in GJR-GARCH, $(|e|-\gamma_ie)^\delta$ as $v^{\delta/2}E[(|z|-\gamma_iz)^\delta]$ in APARCH, and the EGARCH shock terms as zero. The EGARCH residual is standardized as $z=e/\sqrt v$. By default $v$ is the stationary level of the recursion, the one a simulation starts from: $E[h_t]$ for GARCH and GJR-GARCH, $\exp(E\log h_t)$ for EGARCH and $(E\sigma_t^\delta)^{2/\delta}$ for APARCH. The EGARCH curve is lower at zero here because $\exp(E\log h_t)$ is below $E[h_t]$. `news_impact(e, variance=v)` holds the lagged variances at a given $v$ instead, which a nonstationary estimate needs, since it has no stationary level. Variance regressors are held at zero.

## Declaring stationarity

The `stationarity` argument is part of the model, because it sets which parameter values the likelihood is maximized over:

| Declaration | GARCH, GJR-GARCH and APARCH | EGARCH | MF2-GARCH |
| --- | --- | --- | --- |
| `"covariance"` (default) | Persistence $P<1$, and $\delta\eta<1$ for APARCH with a t density | Stable beta polynomial | $\phi<1$, $\lambda_1+\lambda_2<1$ and $\Gamma<1$ |
| `"integrated"` | Persistence $P\le1$, and $\delta\eta<1$ for APARCH with a t density | Not available | $\phi<1$, $\lambda_1+\lambda_2<1$ and $\Gamma\le1$ |
| `"none"` | Only the positivity conditions | Any finite coefficients | $\phi<1$ and $\lambda_1+\lambda_2<1$ |

```python
from scivol import GARCH, GJRGARCH, EGARCH, StudentT, SkewT

integrated = GARCH(1, 1, stationarity="integrated") + StudentT()
unrestricted = GJRGARCH(1, 1, stationarity="none") + SkewT()
unrestricted_log_variance = EGARCH(1, 1, stationarity="none")
```

`"integrated"` allows persistence up to and including one, and estimates it; to fix persistence at one, as in the integrated GARCH model of [Engle and Bollerslev (1986)](../references.md#engle-bollerslev-1986), you would impose the restriction on the parameters yourself. Under the default declaration an estimate at persistence one is reported with the status `at_excluded_boundary`, as shown under [estimation](../estimation.md#what-success-means). Outside the covariance-stationary domain, `unconditional_variance` is `inf` for GARCH, GJR-GARCH, APARCH and MF2-GARCH and NaN for an EGARCH model whose beta polynomial is unstable, and `simulate` refuses parameters for which no stationary starting point exists.

## Initialization and kinks

Every dynamic model starts its first scored variance at the mean square described in [mean models](mean.md#sample-and-initialization), and residuals before the sample are zero. For GARCH, GJR-GARCH and APARCH the missing variance lags are zero as well, while EGARCH sets missing log-variance lags to the logarithm of the starting value. MF2-GARCH starts its long-term component at its stationary level $\lambda_0/(1-\lambda_1-\lambda_2)$, fills the window with that level and sets $g_0$ so that the first variance equals the starting value.

With an estimated mean, a residual can pass through exactly zero as the mean parameters change. EGARCH's absolute value then makes the likelihood non-differentiable at that point, APARCH with $\delta\le1$ has a cusp there, and Hansen's skewed t has no second derivative at the point where its two halves join. [Estimation](../estimation.md#likelihood-kinks) explains how scivol fits and reports such points.

"""MF2-GARCH: AD oracle with every mean and density, windows, nesting, moments, forecasts."""

from __future__ import annotations

import numpy as np
import pytest

api = pytest.importorskip("scivol._scivolapi")
from tests._oracle import _density_nll, _jax_modules, _jax_negative_second_moment  # noqa: E402
from tests.test_scivolapi_mean import (  # noqa: E402
    DENSITY_INDEX,
    ORACLE_NAMES,
    SHAPES,
    assert_close,
    design,
    in_mean,
    mean_point,
    mean_spec,
)

VOLATILITY = [0.03, 0.12, 0.82, 0.05, 0.12, 0.80]  # alpha, gamma, beta, lambda0, lambda1, lambda2


def mf2_model(mean, density="normal", m=5, block=False, variance_exog=0, stationarity="covariance"):
    spec = api.ModelSpec()
    spec.mean = mean
    spec.volatility = api.VolatilityKind.mf2
    spec.window = m
    spec.window_kind = api.Window.block if block else api.Window.rolling
    spec.density = getattr(api.DensityKind, density)
    spec.stationarity = getattr(api.Stationarity, stationarity)
    spec.variance_exog = [f"z[{i}]" for i in range(1, variance_exog + 1)]
    return api.Model(spec)


@pytest.fixture(scope="module")
def data():
    """A series with slowly moving volatility, two mean regressors and nonnegative variance regressors."""
    rng = np.random.default_rng(23)
    n = 160
    x = rng.standard_normal((n, 2))
    level = np.exp(np.cumsum(rng.normal(0, 0.08, n)))
    y = 0.05 + x @ [0.3, -0.2] + np.sqrt(level) * rng.standard_t(7, n) * 0.9
    z = np.column_stack([x[:, 0] ** 2, np.abs(x[:, 1])])
    return y, x, z


def mf2_terms(y, x, mean, density, m, block, z=None, return_paths=False):
    """Each scored row's negative log-likelihood as a JAX function of theta,
    written from the model's equations: tau_0 = L_0 / (1 - lambda1 - lambda2),
    g_0 = seed / tau_0, pre-sample x = tau_0, the window as an explicit buffer
    of the last m values of e^2 / g, its plain mean as V."""
    jax, jnp, jsp = _jax_modules()
    d = DENSITY_INDEX[density]
    lags, rows = design(y, x, mean)
    scored = jnp.asarray(y[lags:])
    archm = int(in_mean(mean))
    root = mean.in_mean == api.InMean.volatility
    k = rows.shape[1]
    w = k + archm + mean.ma
    n = len(y) - lags
    h0 = float(np.mean(y * y))
    kv = 0 if z is None else z.shape[1]
    exog_rows = jnp.zeros((n, 1)) if z is None else jnp.asarray(z[lags:])
    name = ORACLE_NAMES[d]

    def objective(par):
        b, ma = par[:k], par[k + archm:w]
        if mean.arma_errors:
            c, kx = int(mean.constant), len(mean.exog)
            phi, beta_x = b[c:c + mean.ar], b[c + mean.ar:]
            u = jnp.asarray(y) - (b[0] if c else 0.0) - (jnp.asarray(x[:, :kx]) @ beta_x if kx else 0.0)
            base = u[lags:]
            for i in range(1, mean.ar + 1):
                base = base - phi[i - 1] * u[lags - i:len(y) - i]
        else:
            base = scored - jnp.asarray(rows) @ b
        alpha, gamma, beta, lambda0, lambda1, lambda2 = (par[w + i] for i in range(6))
        zeta, shape = par[w + 6:w + 6 + kv], par[w + 6 + kv:]
        kappa = _jax_negative_second_moment(jnp, jsp, shape if len(shape) else jnp.zeros(1), name)
        level = lambda t: lambda0 + (jnp.dot(zeta, exog_rows[t]) if kv else 0.0)
        tau0 = level(0) / (1.0 - lambda1 - lambda2)
        g0 = h0 / tau0

        def row_step(carry, inputs):
            g_prev, tau_prev, window, errors = carry
            t, value = inputs
            e = errors[0]
            shifted = jnp.concatenate([(e * e / g_prev)[None], window[:-1]])
            V = jnp.mean(shifted)
            update = level(t) + lambda1 * V + lambda2 * tau_prev
            if block:
                update = jnp.where(t % m == 0, update, tau_prev)
            g_next = (1.0 - alpha - kappa * gamma - beta + (alpha + gamma * (e < 0)) * e * e / tau_prev
                      + beta * g_prev)
            first = t == 0
            g = jnp.where(first, g0, g_next)
            tau = jnp.where(first, tau0, update)
            window = jnp.where(first, window, shifted)
            variance = jnp.where(first, h0, g * tau)
            residual = value
            if archm:
                residual = residual - par[k] * (jnp.sqrt(variance) if root else variance)
            for j in range(mean.ma):
                residual = residual - ma[j] * errors[j]
            errors = jnp.concatenate([residual[None], errors[:-1]])
            return (g, tau, window, errors), (variance, residual, g, tau)

        carry = (g0, tau0, jnp.full(m, tau0), jnp.zeros(max(1, mean.ma)))
        _, (variance, residuals, g, tau) = jax.lax.scan(row_step, carry, (jnp.arange(n), base))
        if return_paths:
            return jnp.stack([variance, residuals, g, tau])
        zs = residuals / jnp.sqrt(variance)
        one = np.zeros(1, dtype=bool)
        density_terms = jax.vmap(lambda value: _density_nll(jnp, jsp, value[None], shape, d, one))(zs)
        return 0.5 * jnp.log(variance) + density_terms

    return objective


def oracle(theta, *args, **kwargs):
    jax, jnp, _ = _jax_modules()
    rows = mf2_terms(*args, **kwargs)

    def objective(par):
        return jnp.sum(rows(par))

    point = jnp.asarray(theta)
    return float(objective(point)), np.asarray(jax.grad(objective)(point)), np.asarray(jax.hessian(objective)(point))


def jet_inputs(data, mean, variance_exog):
    y, x, z = data
    columns = [x[:, : len(mean.exog)]] + ([z[:, :variance_exog]] if variance_exog else [])
    columns = np.column_stack(columns)
    return y, (np.ascontiguousarray(columns) if columns.shape[1] else None)


CASES = [  # (mean, density, m, block, variance regressors)
    (dict(constant=False), "normal", 5, False, 0),
    (dict(), "student_t", 1, False, 0),
    (dict(ar=1, ma=1), "student_t", 7, False, 0),
    (dict(ar=1, exog=2), "skew_t", 4, True, 0),
    (dict(har=(1, 5)), "ged", 3, True, 0),
    (dict(ma=1, in_mean="variance"), "normal", 6, False, 0),
    (dict(ar=1, in_mean="volatility"), "student_t", 5, True, 0),
    (dict(ar=1, exog=1, errors=True), "normal", 5, False, 0),
    (dict(ar=1), "student_t", 5, False, 2),
    (dict(constant=False), "normal", 4, True, 1),
    (dict(), "nig", 5, False, 0),
    (dict(ma=1), "skew_t", 1, True, 1),
]


@pytest.mark.parametrize("mean,density,m,block,k", CASES)
def test_mf2_jet_matches_ad_oracle(data, mean, density, m, block, k):
    mean = mean_spec(**mean)
    y, columns = jet_inputs(data, mean, k)
    model = mf2_model(mean, density, m, block, k)
    theta = np.array(mean_point(mean) + VOLATILITY + [0.02, 0.01][:k] + SHAPES[density])
    assert model.feasible(theta)
    value, gradient, hessian = oracle(theta, y, data[1], mean, density, m, block, data[2][:, :k] if k else None)
    out = api.Jet(model, y, columns).theta(theta, api.VALUE | api.GRADIENT | api.HESSIAN | api.PATHS)
    assert out["status"] == "ok"
    assert out["value"] == pytest.approx(value, rel=1e-11)
    assert_close(out["gradient"], gradient, 1e-10)
    assert_close(out["hessian"], hessian, 1e-9)
    paths = np.asarray(mf2_terms(y, data[1], mean, density, m, block, data[2][:, :k] if k else None,
                                 return_paths=True)(theta))
    assert np.allclose(out["variance"], paths[0], rtol=1e-12)
    assert np.allclose(out["components"], paths[2:].T, rtol=1e-12)
    assert np.allclose(np.prod(out["components"], axis=1)[1:], out["variance"][1:], rtol=1e-14)


def test_every_sparse_request_equals_the_full_request(data):
    mean = mean_spec(ar=1, ma=1)
    y, columns = jet_inputs(data, mean, 0)
    jet = api.Jet(mf2_model(mean, "student_t", 6), y, columns)
    theta = np.array(mean_point(mean) + VOLATILITY + SHAPES["student_t"])
    full = jet.theta(theta, 15)
    for mask in range(1, 16):
        part = jet.theta(theta, mask)
        for key, bit in (("value", 1), ("gradient", 2), ("hessian", 4), ("variance", 8)):
            if mask & bit:
                assert np.array_equal(part[key], full[key])


@pytest.mark.parametrize("block", [False, True])
def test_long_rolling_window_keeps_exact_sums(block):
    """A window refreshed over thousands of rows matches a direct-sum oracle."""
    rng = np.random.default_rng(4)
    y = rng.standard_normal(1500) * np.repeat(rng.uniform(0.5, 2.0, 15), 100)
    mean = mean_spec(constant=False)
    theta = np.array(VOLATILITY)
    value, gradient, hessian = oracle(theta, y, np.zeros((len(y), 0)), mean, "normal", 63, block)
    out = api.Jet(mf2_model(mean, "normal", 63, block), y).theta(theta, 7)
    assert out["value"] == pytest.approx(value, rel=1e-12)
    assert_close(out["gradient"], gradient, 1e-10)
    assert_close(out["hessian"], hessian, 1e-9)


def test_without_a_long_term_component_mf2_is_gjr(data):
    """lambda1 = lambda2 = 0: tau = lambda0 and sigma2 = lambda0 g is GJR(1,1) with omega = lambda0 (1 - phi)."""
    y = data[0]
    gjr = api.ModelSpec()
    gjr.volatility = api.VolatilityKind.gjr
    alpha, gamma, beta, lambda0 = 0.03, 0.12, 0.82, 0.7
    omega = lambda0 * (1 - alpha - 0.5 * gamma - beta)
    reference = api.Jet(api.Model(gjr), y).theta(np.array([omega, alpha, gamma, beta]), api.VALUE | api.PATHS)
    for block in (False, True):
        out = api.Jet(mf2_model(mean_spec(constant=False), m=5, block=block), y).theta(
            np.array([alpha, gamma, beta, lambda0, 0.0, 0.0]), api.VALUE | api.PATHS)
        assert out["value"] == pytest.approx(reference["value"], rel=1e-13)
        assert np.allclose(out["variance"], reference["variance"], rtol=1e-13)


def gamma_m(alpha, gamma, beta, lambda1, lambda2, m, kurtosis, block=False):
    """Theorem 1 of Conrad and Engle (2025) for a symmetric density, and its block analogue."""
    phi, phi4 = alpha + gamma / 2 + beta, (alpha + gamma / 2) * kurtosis + beta
    if block:
        return phi ** (m - 1) * (lambda2 * phi + lambda1 * phi4)
    return lambda1 * phi4 / m + lambda2 * phi + lambda1 * phi4 / m * sum(phi ** (j - 1) for j in range(2, m + 1))


@pytest.mark.parametrize("block", [False, True])
def test_persistence_is_gamma_with_its_gradient(block):
    mean = mean_spec(constant=False)
    theta = np.array(VOLATILITY + [1 / 8])  # Student-t, nu = 8: E z^4 = 3 + 6 / (nu - 4)
    model = mf2_model(mean, "student_t", 63, block)
    expected = gamma_m(*VOLATILITY[:3], *VOLATILITY[4:], 63, 4.5, block)
    assert model.persistence(theta) == pytest.approx(expected, rel=1e-12)
    values, jacobian = model.constraints(theta)
    row = list(model.constraint_names).index("persistence < 1")
    step = 1e-6
    for i in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[i] += step
        down[i] -= step
        slope = (model.persistence(up) - model.persistence(down)) / (2 * step)
        assert -jacobian[row][i] == pytest.approx(slope, rel=1e-6, abs=1e-9)


def test_paper_estimates_give_gamma_with_the_window_term_added():
    """At Conrad and Engle's S&P 500 estimates (m = 63, kurtosis 5.441) Gamma is 0.834.
    The authors' code subtracts the window term lambda1 phi4 / m sum_{j>=2} phi^(j-1)
    and prints 0.778; the moment recursion adds it (the forecasts that follow from it
    match simulated paths, test_exact_forecasts_match_simulated_paths)."""
    alpha, gamma, beta, lambda1, lambda2 = 0.0032236, 0.16169, 0.83956, 0.11183, 0.87014
    phi, phi4 = alpha + gamma / 2 + beta, (alpha + gamma / 2) * 5.441 + beta
    window = lambda1 * phi4 / 63 * sum(phi ** (j - 1) for j in range(2, 64))
    assert gamma_m(alpha, gamma, beta, lambda1, lambda2, 63, 5.441) == pytest.approx(0.8336, abs=1e-4)
    assert gamma_m(alpha, gamma, beta, lambda1, lambda2, 63, 5.441) - 2 * window == pytest.approx(0.778, abs=5e-4)


def test_heavy_tails_without_a_fourth_moment_are_not_covariance_stationary():
    model = mf2_model(mean_spec(constant=False), "student_t", 10)
    theta = np.array(VOLATILITY + [0.3])  # nu = 3.3: E z^4 diverges
    assert model.persistence(theta) == np.inf
    assert not model.feasible(theta)
    free = mf2_model(mean_spec(constant=False), "student_t", 10, stationarity="none")
    assert free.feasible(theta)


@pytest.mark.parametrize("block", [False, True])
def test_long_horizon_forecast_reaches_the_unconditional_variance(data, block):
    """Two derivations agree: the forecast recursion's limit and the closed-form E[g tau]
    (for the block window, its average over a block)."""
    model = mf2_model(mean_spec(constant=False), "student_t", 5, block)
    theta = np.array(VOLATILITY + [0.1])
    unconditional = model.unconditional_variance(theta)
    assert np.isfinite(unconditional)
    out = api.forecast(model, theta, data[0], 4000)
    tail = np.asarray(out["residual_variance"])[-100:]
    assert not out["simulated"]
    assert np.mean(tail) == pytest.approx(unconditional, rel=1e-6)


@pytest.mark.parametrize("block", [False, True])
def test_exact_forecasts_match_simulated_paths(data, block):
    model = mf2_model(mean_spec(constant=False), "student_t", 4, block)
    theta = np.array(VOLATILITY + [0.1])
    horizon, paths, nu = 12, 200_000, 10.0
    exact = np.asarray(api.forecast(model, theta, data[0], horizon)["residual_variance"])
    z = np.random.default_rng(8).standard_t(nu, (paths, horizon)) * np.sqrt((nu - 2) / nu)
    simulated = api.simulate(model, theta, data[0], np.ascontiguousarray(z))
    average = np.asarray(simulated["variance"]).mean(axis=0)
    assert average[0] == pytest.approx(exact[0], rel=1e-10)  # the filter's next variance on every path
    assert np.allclose(average, exact, rtol=0.02)


def test_qmle_with_a_skewed_density_keeps_the_gaussian_variance_path(data):
    """kappa != 1/2 moves the short-term intercept; lambda0 rescales so the paths agree."""
    import scivol as sv

    y = data[0]
    gaussian = sv.MF2GARCH(5).fit(y)
    skewed = (sv.MF2GARCH(5) + sv.SkewT()).fit(y, method="qmle")
    assert gaussian.success and skewed.success
    assert np.allclose(np.asarray(skewed.sigma2), np.asarray(gaussian.sigma2), rtol=1e-5)

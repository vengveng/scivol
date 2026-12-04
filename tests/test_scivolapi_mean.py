"""scivolapi joint mean-volatility models: AD oracle, masks, charts, kinks, domain, fits."""

from __future__ import annotations

import numpy as np
import pytest

api = pytest.importorskip("scivol._scivolapi")
from tests._oracle import (  # noqa: E402
    _egarch_skewt_quadrature_rule,
    _jax_aparch_power_moment,
    _jax_hansen_skewt_abs_moment,
    _jax_modules,
    _jax_student_log_normalizer,
    _jax_vg_abs_moment,
)
from tests._oracle import _density_nll  # noqa: E402

FAMILY = {"garch": 0, "gjr": 1, "egarch": 2, "aparch": 3, "constant": 4}
DENSITY_INDEX = {
    "normal": 0, "student_t": 1, "skew_t": 2, "ged": 3,
    "generalized_hyperbolic": 4, "nig": 5, "hyperbolic": 6, "variance_gamma": 7,
}
ORACLE_NAMES = ("normal", "studentt", "skewt", "ged", "gh", "nig", "hyperbolic", "vg")
SHAPES = {
    "normal": [], "student_t": [1/6.0], "skew_t": [1/6.0, -0.25], "ged": [1.5],
    "generalized_hyperbolic": [-0.3, 1.4, -0.7], "nig": [-0.2, 1.1], "hyperbolic": [0.4, 0.6],
    "variance_gamma": [-0.3, 2.5],
}


def mean_spec(constant=True, ar=0, har=(), exog=0, ma=0, in_mean="none", errors=False) -> "api.MeanSpec":
    spec = api.MeanSpec()
    spec.constant, spec.ar, spec.har, spec.ma = constant, ar, list(har), ma
    spec.arma_errors = errors
    spec.exog = [f"x[{i}]" for i in range(1, exog + 1)]
    spec.in_mean = getattr(api.InMean, in_mean)
    return spec


def in_mean(mean) -> bool:
    return mean.in_mean != api.InMean.none


def model_for(mean, volatility="garch", density="normal", p=1, q=1, variance_exog=0) -> "api.Model":
    spec = api.ModelSpec()
    spec.mean = mean
    spec.volatility = getattr(api.VolatilityKind, volatility)
    spec.p, spec.q = p, q
    spec.density = getattr(api.DensityKind, density)
    spec.variance_exog = [f"z[{i}]" for i in range(1, variance_exog + 1)]
    return api.Model(spec)


def mean_point(mean) -> list[float]:
    point = [0.05] if mean.constant else []
    point += [0.3, -0.1, 0.05, 0.02][: mean.ar]
    point += [0.2, 0.1, 0.05][: len(mean.har)]
    point += [0.5, -0.3, 0.2][: len(mean.exog)]
    point += [0.2] if in_mean(mean) else []
    point += [0.25, -0.1, 0.05][: mean.ma]
    return point


def volatility_point(volatility, p, q, density, variance_exog=0) -> list[float]:
    shape = SHAPES[density]
    # Variance regressor coefficients end the volatility block; EGARCH's are free.
    zeta = ([0.12, -0.07, 0.05] if volatility == "egarch" else [0.03, 0.02, 0.01])[:variance_exog]
    if volatility == "garch":
        return [0.08] + [0.10 / p for _ in range(p)] + [0.80 / q for _ in range(q)] + zeta + shape
    if volatility == "gjr":
        return [0.08] + [0.05 / p] * p + [0.10 / p] * p + [0.80 / q] * q + zeta + shape
    if volatility == "egarch":
        return [0.02] + [0.15 / p] * p + [-0.08 / p] * p + [0.90 / q] * q + zeta + shape
    if volatility == "constant":
        return [0.6] + shape
    return [0.05] + [0.08 / p] * p + [0.3 / p] * p + [0.85 / q] * q + [1.6] + zeta + shape


@pytest.fixture(scope="module")
def data():
    """An AR(1)-GARCH(1,1) series with t innovations and two exogenous columns."""
    rng = np.random.default_rng(11)
    n = 180
    x = rng.standard_normal((n, 2))
    y = np.zeros(n)
    h, e = 1.0, 0.0
    for t in range(n):
        h = 0.05 + 0.1 * e * e + 0.85 * h
        e = np.sqrt(h) * rng.standard_t(6) * np.sqrt(4 / 6)
        y[t] = 0.1 + 0.3 * (y[t - 1] if t else 0.0) + x[t] @ [0.4, -0.2] + e
    return y, x


def design(y, x, mean):
    """Regressor rows of the scored rows, built independently of the library."""
    lags = max([mean.ar] + list(mean.har)) if (mean.ar or mean.har) else 0
    rows = []
    for t in range(lags, len(y)):
        row = [1.0] if mean.constant else []
        row += [y[t - i] for i in range(1, mean.ar + 1)]
        row += [np.mean(y[t - w:t]) for w in mean.har]
        row += list(x[t, : len(mean.exog)])
        rows.append(row)
    return lags, np.array(rows).reshape(len(y) - lags, -1)


def row_terms(y, x, mean, volatility, p, q, density, *, z=None, return_paths=False):
    """Each scored row's negative log-likelihood as a JAX function of theta.

    Scored rows start after the mean's largest y lag; the variance of the first
    scored row is mean(y^2) over all rows; pre-sample residuals are zero.
    Variance regressors z (rows x k) add zeta' z_t to the state's intercept
    from the second scored row on; their coefficients end the volatility block.
    With the variance in the mean, archm g(h_t) (after the regressors' terms)
    joins row t's mean, so each row steps the variance, then the residual.
    With ARMA errors the AR lags act on u = y - c - beta' x instead of y.
    """
    jax, jnp, jsp = _jax_modules()
    family, d = FAMILY[volatility], DENSITY_INDEX[density]
    lags, rows = design(y, x, mean)
    scored = jnp.asarray(y[lags:])
    archm = int(in_mean(mean))
    root = mean.in_mean == api.InMean.volatility
    k, m = rows.shape[1], rows.shape[1] + archm + mean.ma
    n = len(y) - lags
    h0 = float(np.mean(y * y))
    beta_start = m + 1 + (1 if family == 0 else 2) * p
    kv = 0 if z is None else z.shape[1]
    exog_rows = jnp.zeros((n, 1)) if z is None else jnp.asarray(z[lags:])
    end = beta_start + q + int(family == 3)
    name = ORACLE_NAMES[d]

    def objective(par):
        b, ma = par[:k], par[k + archm:m]
        if mean.arma_errors:
            c, kx = int(mean.constant), len(mean.exog)
            phi, beta = b[c:c + mean.ar], b[c + mean.ar:]
            u = jnp.asarray(y) - (b[0] if c else 0.0) - (jnp.asarray(x[:, :kx]) @ beta if kx else 0.0)
            base = u[lags:]
            for i in range(1, mean.ar + 1):
                base = base - phi[i - 1] * u[lags - i:len(y) - i]
        else:
            base = scored - jnp.asarray(rows) @ b
        alpha = par[m + 1: m + 1 + p]
        gamma = par[m + 1 + p: beta_start]
        beta, zeta, shape = par[beta_start: beta_start + q], par[end:end + kv], par[end + kv:]
        if family == 3:
            delta = par[end - 1]
            seed = jnp.asarray(h0) ** (delta / 2)
        elif family == 2:
            if d == 1:
                moment = 2 * jnp.exp(_jax_student_log_normalizer(jnp, jsp, shape[0])) * (1-2*shape[0])/(1-shape[0])
            elif d == 2:
                nodes, weights = _egarch_skewt_quadrature_rule()
                moment = _jax_hansen_skewt_abs_moment(jnp, jsp, *shape, jnp.asarray(nodes), jnp.asarray(weights))
            elif d == 7:
                moment = _jax_vg_abs_moment(jnp, jsp, *shape)
            else:
                moment = _jax_aparch_power_moment(jnp, jsp, 0.0, 1.0, shape, name)
            seed = jnp.log(h0)
        else:
            seed = jnp.asarray(h0)

        def recursion(states, errors, t):
            """Row t's variance state from the earlier states and residuals."""
            state = par[m] + (jnp.dot(zeta, exog_rows[t]) if kv else 0.0)
            for lag in range(p):
                def shock_term(lag=lag):
                    e = errors[lag]
                    if family == 0:
                        return alpha[lag]*e*e
                    if family == 1:
                        return (alpha[lag]+gamma[lag]*(e<0))*e*e
                    if family == 2:
                        z = e/jnp.sqrt(jnp.exp(states[lag]))
                        return alpha[lag]*(jnp.abs(z)-moment)+gamma[lag]*z
                    shock = (jnp.where(e>=0,1.0,-1.0)-gamma[lag])*e
                    return alpha[lag]*shock**delta
                state = state+jax.lax.cond(t>lag,shock_term,lambda:jnp.asarray(0.0))
            for lag in range(q):
                # EGARCH's missing log-variance lags are log seed; the others are omitted.
                missing = beta[lag]*seed if family == 2 else jnp.asarray(0.0)
                state = state+jax.lax.cond(t>lag,lambda lag=lag:beta[lag]*states[lag],lambda:missing)
            return state

        def row_step(carry, inputs):
            states, errors = carry  # states[0], errors[0]: row t-1
            t, value, row = inputs
            if family == 4:
                state, variance = par[m], par[m]
            else:
                state = jax.lax.cond(t == 0, lambda: seed, lambda: recursion(states, errors, t))
                variance = jax.lax.cond(
                    t == 0, lambda: jnp.asarray(h0),
                    lambda: jnp.exp(state) if family == 2 else state**(2/delta) if family == 3 else state)
            residual = value
            if archm:
                residual = residual-par[k]*(jnp.sqrt(variance) if root else variance)
            for j in range(mean.ma):
                residual = residual-ma[j]*errors[j]
            carry = (jnp.concatenate([jnp.asarray(state)[None],states[:-1]]),
                     jnp.concatenate([residual[None],errors[:-1]]))
            return carry, (variance, residual)

        carry = (jnp.zeros(max(1, p, q)), jnp.zeros(max(1, p, mean.ma)))
        _, (variance, residuals) = jax.lax.scan(row_step, carry, (jnp.arange(n), base, jnp.asarray(rows)))
        if return_paths:
            return jnp.stack([jnp.log(variance), residuals])
        z = residuals / jnp.sqrt(variance)
        one = np.zeros(1, dtype=bool)
        density_terms = jax.vmap(lambda value: _density_nll(jnp,jsp,value[None],shape,d,one))(z)
        return 0.5*jnp.log(variance)+density_terms

    return objective


def oracle(theta, y, x, mean, volatility, p, q, density, z=None):
    """Joint negative log-likelihood, gradient and Hessian by JAX."""
    jax, jnp, _ = _jax_modules()
    rows = row_terms(y, x, mean, volatility, p, q, density, z=z)

    def objective(par):
        return jnp.sum(rows(par))

    point = jnp.asarray(theta)
    return float(objective(point)), np.asarray(jax.grad(objective)(point)), np.asarray(jax.hessian(objective)(point))


def oracle_scores(theta, y, x, mean, volatility, p, q, density):
    """Each scored row's gradient (rows x dimension) by JAX."""
    jax, jnp, _ = _jax_modules()
    return np.asarray(jax.jacfwd(row_terms(y, x, mean, volatility, p, q, density))(jnp.asarray(theta)))


def assert_close(actual, expected, rtol):
    scale = max(1.0, float(np.max(np.abs(expected))))
    assert float(np.max(np.abs(np.asarray(actual) - expected))) <= rtol * scale


def variance_regressors(data, volatility, k):
    """k variance regressor columns: nonnegative ones, or signed ones for EGARCH."""
    _, x = data
    signed = np.column_stack([x[:, 1], x[:, 0], np.roll(x[:, 1], 1)])
    columns = signed if volatility == "egarch" else np.column_stack([x[:, 0] ** 2, np.abs(x[:, 1]), np.zeros(len(x))])
    return np.ascontiguousarray(columns[:, :k])


def check_against_oracle(data, mean, volatility, density, p=1, q=1, tolerance=1e-11, variance_exog=0):
    y, x = data
    model = model_for(mean, volatility, density, p, q, variance_exog)
    theta = np.array(mean_point(mean) + volatility_point(volatility, p, q, density, variance_exog))
    assert model.feasible(theta)
    z = variance_regressors(data, volatility, variance_exog) if variance_exog else None
    value, gradient, hessian = oracle(theta, y, x, mean, volatility, p, q, density, z)
    columns = np.column_stack([x[:, : len(mean.exog)]] + ([z] if variance_exog else []))
    out = api.Jet(model, y, np.ascontiguousarray(columns) if columns.shape[1] else None).theta(theta, 7)
    assert out["status"] == "ok"
    assert out["value"] == pytest.approx(value, rel=tolerance)
    assert_close(out["gradient"], gradient, tolerance)
    assert_close(out["hessian"], hessian, tolerance)


CASES = [  # (mean, volatility, density, p, q)
    (dict(ar=1, ma=1), "garch", "normal", 1, 1),
    (dict(ar=2, ma=1), "gjr", "student_t", 1, 1),
    (dict(ar=1, exog=2), "egarch", "skew_t", 1, 1),
    (dict(har=(1, 5)), "aparch", "ged", 1, 1),
    (dict(ma=2), "garch", "skew_t", 2, 1),
    (dict(constant=False, ar=1, ma=1), "egarch", "normal", 1, 2),
    (dict(har=(1, 3), exog=1, ma=1), "gjr", "ged", 1, 2),
    (dict(ma=1), "aparch", "student_t", 2, 1),
    (dict(), "garch", "nig", 1, 1),
    (dict(ar=1, ma=1), "egarch", "student_t", 2, 1),
    (dict(ar=2, exog=1), "aparch", "normal", 1, 2),
]


@pytest.mark.parametrize("mean,volatility,density,p,q", CASES)
def test_joint_jet_matches_ad_oracle(data, mean, volatility, density, p, q):
    check_against_oracle(data, mean_spec(**mean), volatility, density, p, q)


VARIANCE_REGRESSOR_CASES = [  # (mean, volatility, density, p, q, variance regressors)
    (dict(constant=False), "garch", "normal", 1, 1, 1),
    (dict(ar=1), "garch", "student_t", 1, 1, 2),
    (dict(ar=1, exog=1, ma=1), "gjr", "skew_t", 2, 1, 2),
    (dict(), "egarch", "student_t", 1, 1, 2),
    (dict(ar=1, ma=1), "egarch", "ged", 1, 2, 1),
    (dict(ar=1), "aparch", "normal", 1, 1, 2),
    (dict(ma=1), "aparch", "student_t", 1, 2, 1),
    (dict(), "gjr", "normal", 1, 1, 3),
]


@pytest.mark.parametrize("mean,volatility,density,p,q,k", VARIANCE_REGRESSOR_CASES)
def test_variance_regressors_match_ad_oracle(data, mean, volatility, density, p, q, k):
    check_against_oracle(data, mean_spec(**mean), volatility, density, p, q, variance_exog=k)


@pytest.mark.slow
@pytest.mark.parametrize("density", list(DENSITY_INDEX))
@pytest.mark.parametrize("volatility", list(FAMILY))
def test_joint_jet_matches_ad_oracle_everywhere(data, volatility, density):
    tolerance = 1e-10 if DENSITY_INDEX[density] >= 4 else 1e-11  # the GH oracle's quadrature
    order = 0 if volatility == "constant" else 1
    check_against_oracle(data, mean_spec(ar=1, exog=1, ma=1), volatility, density, order, order, tolerance)


def test_every_sparse_request_equals_the_full_request(data):
    y, x = data
    mean = mean_spec(ar=1, exog=2, ma=1)
    model = model_for(mean, "gjr", "skew_t")
    theta = np.array(mean_point(mean) + volatility_point("gjr", 1, 1, "skew_t"))
    jet = api.Jet(model, y, x)
    full = jet.theta(theta, 15)
    for request in range(1, 16):
        out = jet.theta(theta, request)
        assert out["valid"] == request
        for key in ("value", "gradient", "hessian", "residual", "variance"):
            if key in out:
                assert np.array_equal(out[key], full[key]), (request, key)


def test_scored_rows_start_after_the_largest_lag(data):
    y, x = data
    mean = mean_spec(har=(1, 5))
    jet = api.Jet(model_for(mean), y)
    assert jet.first_scored == 5
    theta = np.array(mean_point(mean) + volatility_point("garch", 1, 1, "normal"))
    out = jet.theta(theta, api.PATHS)
    assert len(out["residual"]) == len(y) - 5
    assert out["variance"][0] == pytest.approx(np.mean(y * y), rel=1e-15)


def test_a_mean_without_coefficients_is_the_volatility_model(data):
    y, _ = data
    theta = np.array(volatility_point("egarch", 1, 1, "student_t"))
    plain = api.Jet(model_for(mean_spec(constant=False), "egarch", "student_t"), y).theta(theta, 7)
    constant = api.Jet(model_for(mean_spec(), "egarch", "student_t"), y).theta(np.r_[0.0, theta], 7)
    assert constant["value"] == pytest.approx(plain["value"], rel=1e-14)
    assert_close(constant["gradient"][1:], plain["gradient"], 1e-13)
    assert_close(constant["hessian"][1:, 1:], plain["hessian"], 1e-13)


def test_z_jet_includes_the_reflection_charts(data):
    jax, jnp, _ = _jax_modules()
    y, x = data
    mean = mean_spec(ar=2, exog=1, ma=2)
    model = model_for(mean, "garch", "student_t")
    jet = api.Jet(model, y, np.ascontiguousarray(x[:, :1]))
    theta = np.array([0.05, 0.3, -0.1, 0.5, 0.25, -0.1] + volatility_point("garch", 1, 1, "student_t"))
    z = model.to_z(theta)
    assert np.allclose(model.to_theta(z), theta, rtol=1e-13, atol=1e-15)
    bound = np.nextafter(1.0, 0.0)

    def levinson2(u):
        k1, k2 = bound * jnp.tanh(u[0]), bound * jnp.tanh(u[1])
        return jnp.stack([k1 - k2 * k1, k2])

    def chart(u):
        ar, ma = levinson2(u[1:3]), -levinson2(u[4:6])
        omega = np.finfo(float).tiny + jnp.exp(u[6])
        logits = jnp.r_[u[7:9], 0.0]
        persistence = (1 - 8 * 3 * np.finfo(float).eps) * jax.nn.softmax(logits)[:-1]
        eta = np.nextafter(.5,0.)*jax.nn.sigmoid(u[9])
        return jnp.concatenate([u[:1], ar, u[3:4], ma, omega[None], persistence, eta[None]])

    assert np.allclose(np.asarray(chart(jnp.asarray(z))), theta, rtol=1e-12)
    full = jet.theta(theta, api.GRADIENT | api.HESSIAN)
    jac = np.asarray(jax.jacfwd(chart)(jnp.asarray(z)))
    curvature = np.asarray(jax.hessian(lambda u: jnp.dot(jnp.asarray(full["gradient"]), chart(u)))(jnp.asarray(z)))
    out = jet.z(z, api.GRADIENT | api.HESSIAN)
    assert_close(out["gradient"], jac.T @ full["gradient"], 1e-12)
    assert_close(out["hessian"], jac.T @ full["hessian"] @ jac + curvature, 1e-11)


def test_a_mean_has_ar_lags_or_har_windows_not_both():
    with pytest.raises(ValueError, match="either AR lags or HAR windows"):
        model_for(mean_spec(ar=1, har=(5,)))


def test_regressor_names_are_the_coefficient_names_and_must_be_distinct():
    mean = mean_spec(ar=1)
    mean.exog = ["monday", "vix"]
    assert model_for(mean).parameter_names[:4] == ["const", "ar[1]", "monday", "vix"]
    for names in (["omega", "vix"], ["vix", "vix"], [""]):
        mean.exog = names
        with pytest.raises(ValueError):
            model_for(mean)


def test_domain_is_stationary_ar_and_har_with_invertible_ma():
    arma = model_for(mean_spec(ar=2, ma=1))
    tail = volatility_point("garch", 1, 1, "normal")
    assert arma.feasible(np.array([0.0, 1.2, -0.4, 0.5] + tail))
    assert not arma.feasible(np.array([0.0, 0.5, 0.6, 0.5] + tail))  # an AR root inside the unit circle
    assert not arma.feasible(np.array([0.0, 0.3, 0.1, 1.2] + tail))  # MA not invertible
    assert arma.feasible(np.array([0.0, 0.3, 0.1, -0.9] + tail))
    har = model_for(mean_spec(har=(1, 5, 22)))
    assert har.feasible(np.array([0.0, 0.3, 0.3, 0.3] + tail))
    assert not har.feasible(np.array([0.0, 0.4, 0.4, 0.4] + tail))  # implied AR sums past one
    lower, upper = model_for(mean_spec(ar=1, ma=1)).bounds()
    assert upper[1] == upper[2] == np.nextafter(1.0, 0.0) and np.isnan(lower[0])


def test_exact_data_scaling(data):
    y, x = data
    mean = mean_spec(ar=1, exog=2, ma=1)
    for volatility in FAMILY:
        order = 0 if volatility == "constant" else 1
        model = model_for(mean, volatility, "student_t", order, order)
        theta = np.array(mean_point(mean) + volatility_point(volatility, order, order, "student_t"))
        factor = 3.7
        scaled = model.rescale(theta, factor)
        base = api.Jet(model, y, x).theta(theta, api.VALUE)["value"]
        moved = api.Jet(model, factor * y, x).theta(scaled, api.VALUE)["value"]
        assert moved == pytest.approx(base + (len(y) - 1) * np.log(factor), rel=1e-12)


# --------------------------------------------------------------------------- #
# Kinks: an exact zero residual
# --------------------------------------------------------------------------- #


def zero_residual_case(volatility, density, tail):
    """A constant-mean model whose constant equals one observation exactly."""
    y = np.random.default_rng(3).standard_normal(60)
    model = model_for(mean_spec(), volatility, density)
    theta = np.array([y[20]] + tail)
    return api.Jet(model, y).theta(theta, 7)


def test_gjr_hessian_does_not_exist_at_a_zero_residual():
    out = zero_residual_case("gjr", "normal", [0.08, 0.05, 0.10, 0.80])
    assert out["valid"] == api.VALUE | api.GRADIENT and out["status"] == "numerical_range"
    smooth = zero_residual_case("gjr", "normal", [0.08, 0.05, 0.0, 0.80])  # no leverage: smooth
    assert smooth["valid"] == 7


def test_egarch_derivatives_do_not_exist_at_a_zero_residual():
    out = zero_residual_case("egarch", "normal", [0.02, 0.15, -0.08, 0.90])
    assert out["valid"] == api.VALUE


@pytest.mark.parametrize("delta,valid", [(2.5, 7), (1.6, 3), (0.9, 1)])
def test_aparch_derivatives_at_a_zero_residual_follow_delta(delta, valid):
    out = zero_residual_case("aparch", "normal", [0.05, 0.08, 0.3, 0.85, delta])
    assert out["valid"] == valid


@pytest.mark.parametrize("nu,valid", [(2.5, 7), (2.0, 7), (1.5, 3), (0.8, 1)])
def test_ged_derivatives_at_a_zero_residual_follow_nu(nu, valid):
    out = zero_residual_case("garch", "ged", [0.08, 0.10, 0.80, nu])
    assert out["valid"] == valid


def test_ged_curvature_at_nu_two_is_the_normal_one():
    y = np.random.default_rng(3).standard_normal(60)
    tail = [0.08, 0.10, 0.80]
    theta = np.array([y[20]] + tail)
    ged = api.Jet(model_for(mean_spec(), "garch", "ged"), y).theta(np.r_[theta, 2.0], 7)
    normal = api.Jet(model_for(mean_spec(), "garch", "normal"), y).theta(theta, 7)
    assert_close(ged["hessian"][:-1, :-1], normal["hessian"], 1e-12)


# --------------------------------------------------------------------------- #
# Fits
# --------------------------------------------------------------------------- #


def simulate_arma_garch(n, seed):
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    h, e_prev, y_prev = 0.1, 0.0, 0.0
    for t in range(n):
        h = 0.02 + 0.08 * e_prev ** 2 + 0.88 * h
        e = np.sqrt(h) * rng.standard_normal()
        y[t] = 0.05 + 0.4 * y_prev + e + 0.2 * e_prev
        e_prev, y_prev = e, y[t]
    return y


def test_arma_garch_fit_recovers_the_parameters():
    y = simulate_arma_garch(4000, 7)
    model = model_for(mean_spec(ar=1, ma=1))
    result = api.fit(model, y)
    assert result.success, result.warnings
    np.testing.assert_allclose(result.theta, [0.05, 0.4, 0.2, 0.02, 0.08, 0.88], atol=0.06)
    assert result.scored == len(y) - 1
    for coordinates in (api.Coordinates.theta, api.Coordinates.z):
        options = api.FitOptions()
        options.coordinates = coordinates
        other = api.fit(model, y, options)
        assert other.success, (coordinates, other.warnings)
        assert other.log_likelihood == pytest.approx(result.log_likelihood, abs=1e-6)


@pytest.mark.parametrize("components", ["arma", "arx", "harx"])
def test_public_fits_recover_the_simulation(components):
    """ARMA(1,1)-GARCH(1,1) data; ARMA and HAR nest its AR part, with an irrelevant regressor."""
    from scivol import ARMA, GARCH, HAR

    rng = np.random.default_rng(23)
    y = simulate_arma_garch(2500, 29)
    x = rng.standard_normal((len(y), 1))
    if components == "arma":
        spec, kwargs, truth = ARMA(1, 1) + GARCH(1, 1), {}, {0: 0.05, 1: 0.4, 2: 0.2, 4: 0.08, 5: 0.88}
    elif components == "arx":
        spec, kwargs, truth = ARMA(1) + GARCH(1, 1), {"x": x}, {2: 0.0, 5: 0.88}
    else:
        spec, kwargs, truth = HAR([1, 5]) + GARCH(1, 1), {"x": x}, {3: 0.0, 6: 0.88}
    result = spec.fit(y, **kwargs)
    assert result.optimization_result.success, result.optimization_result.message
    assert len(result.sigma2) == len(result.resid) == len(result.data)
    for i, value in truth.items():
        assert abs(result.params.iloc[i] - value) < 4.0 * result.std_errors.iloc[i], (i, result.params.iloc[i])


def test_public_fit_keeps_the_index_aligned_with_the_scored_rows():
    import pandas as pd
    from scivol import ARMA, GARCH

    y = simulate_arma_garch(800, 31)
    series = pd.Series(y, index=pd.date_range("2020-01-01", periods=len(y), freq="D"))
    result = (ARMA(3) + GARCH(1, 1)).fit(series, hold_back=10)  # held rows supply the lags
    assert len(result.sigma2) == len(y) - 10
    assert result.sigma2.index[0] == series.index[10]
    short = (ARMA(3) + GARCH(1, 1)).fit(series)
    assert short.sigma2.index[0] == series.index[3]


@pytest.mark.parametrize("mean,density", [(dict(ar=1, ma=1), "normal"), (dict(har=(1, 5), exog=1), "skew_t"),
                                          (dict(ma=2), "nig")])
def test_constant_variance_matches_the_oracle(data, mean, density):
    check_against_oracle(data, mean_spec(**mean), "constant", density, p=0, q=0)


def test_mean_only_fits_recover_the_simulation():
    from scivol import ARMA, Normal, StudentT

    rng = np.random.default_rng(0)
    n = 2000
    e = rng.standard_t(5, n) * 0.5
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.2 + 0.5 * y[t - 1] + e[t] + 0.3 * e[t - 1]
    normal = (ARMA(1, 1) + Normal()).fit(y)
    assert normal._get_param_names() == ["const", "ar[1]", "ma[1]", "sigma2"]
    assert normal.params.iloc[3] == pytest.approx(np.mean(normal.resid ** 2), rel=1e-6)  # the sigma2 FOC
    t = (ARMA(1, 1) + StudentT()).fit(y)
    truth = [0.2, 0.5, 0.3, 0.25 * 5 / 3, 0.2]  # sigma2 = Var(0.5 t_5)
    for i, value in enumerate(truth):
        assert abs(t.params.iloc[i] - value) < 4.0 * t.std_errors.iloc[i], (i, t.params.iloc[i])
    assert t.shapes["eta"] == pytest.approx(t.params.iloc[-1])
    with pytest.raises(ValueError, match="p and q must be 0"):
        model_for(mean_spec(), "constant", "normal", 1, 1)


def har_reflections_jax(a, windows):
    """Reflection coefficients of the HAR model's implied AR polynomial, by JAX (step-down)."""
    jax, jnp, _ = _jax_modules()
    order = windows[-1]
    phi = sum(jnp.concatenate([jnp.full(w, a[k] / w), jnp.zeros(order - w)]) for k, w in enumerate(windows))
    kappa = [None] * order
    for k in range(order - 1, -1, -1):
        c = phi[k]
        kappa[k] = c
        phi = jnp.array([(phi[j] + c * phi[k - 1 - j]) / (1 - c * c) for j in range(k)])
    return jnp.stack(kappa)


@pytest.mark.parametrize("windows,a", [((1, 5, 22), [0.3, 0.4, 0.2]), ((2, 3), [-0.5, 0.9])])
def test_har_stationarity_constraints_are_the_reflection_coefficients(windows, a):
    jax, jnp, _ = _jax_modules()
    mean = mean_spec(constant=True, har=windows)
    model = model_for(mean)
    theta = np.array([0.1] + a + [0.05, 0.1, 0.8])
    values, jacobian = model.constraints(theta)
    order = windows[-1]
    kappa = np.asarray(har_reflections_jax(jnp.asarray(a), windows))
    np.testing.assert_allclose(values[:order], 1 - kappa ** 2, rtol=1e-12, atol=1e-14)
    reference = np.asarray(jax.jacfwd(lambda v: 1 - har_reflections_jax(v, windows) ** 2)(jnp.asarray(a)))
    np.testing.assert_allclose(jacobian[:order, 1:1 + len(windows)], reference, rtol=1e-10, atol=1e-12)
    assert model.feasible(theta) == bool(np.all(np.abs(kappa) < 1))


def test_har_fits_stay_stationary_on_a_near_unit_root():
    from scivol import GARCH, HAR, Normal

    rng = np.random.default_rng(4)
    n = 1500
    y = np.cumsum(0.1 * rng.standard_normal(n)) * 0.2 + rng.standard_normal(n)
    y = y - y.mean()
    x = rng.standard_normal((n, 1))
    spec = HAR([1, 5, 22]) + GARCH(1, 1) + Normal()
    for coordinates in ("theta", "automatic"):
        result = spec.fit(y, x=x, coordinates=coordinates)
        assert result.success, (coordinates, result.fit_info.warnings)
        assert result._native()[0].feasible(np.asarray(result.params))


def test_har_fits_hold_the_stationarity_boundary_on_explosive_data():
    from scivol import GARCH, HAR, Normal

    rng = np.random.default_rng(1)
    n = 600
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 1.004 * y[t - 1] + rng.standard_normal()
    x = rng.standard_normal((n, 1))
    for coordinates in ("theta", "automatic"):  # automatic is the theta path for HAR means
        result = (HAR([1, 5, 22]) + GARCH(1, 1) + Normal()).fit(y, x=x, coordinates=coordinates)
        # At the sharp unit-root face the trust region may hand over to SLSQP.
        phases = result.fit_info.solver.split("+")
        assert phases[0] == "theta:trust" and phases[-1] == "theta:newton" and result.success
        assert result._native()[0].feasible(np.asarray(result.params))
        assert sum(result.params.iloc[1:4]) == pytest.approx(1.0, abs=1e-6)  # at the unit-root boundary


IN_MEAN_CASES = [  # (mean, volatility, density, p, q, variance regressors)
    (dict(in_mean="volatility"), "garch", "normal", 1, 1, 0),
    (dict(in_mean="variance"), "garch", "student_t", 1, 1, 0),
    (dict(ar=1, ma=1, in_mean="volatility"), "gjr", "skew_t", 1, 1, 0),
    (dict(constant=False, exog=1, in_mean="variance"), "gjr", "normal", 2, 1, 0),
    (dict(in_mean="volatility"), "egarch", "student_t", 1, 1, 0),
    (dict(ar=1, ma=1, in_mean="variance"), "egarch", "ged", 1, 2, 0),
    (dict(in_mean="volatility"), "aparch", "normal", 1, 1, 0),
    (dict(ma=2, in_mean="variance"), "aparch", "student_t", 2, 1, 0),
    (dict(ar=1, in_mean="volatility"), "garch", "ged", 1, 1, 2),
    (dict(ma=1, in_mean="variance"), "egarch", "normal", 1, 1, 1),
]


@pytest.mark.parametrize("mean,volatility,density,p,q,k", IN_MEAN_CASES)
def test_variance_in_mean_matches_ad_oracle(data, mean, volatility, density, p, q, k):
    check_against_oracle(data, mean_spec(**mean), volatility, density, p, q, variance_exog=k)


def test_variance_in_mean_requests_scores_and_paths_match(data):
    y, x = data
    mean = mean_spec(ar=1, exog=1, ma=1, in_mean="volatility")
    model = model_for(mean, "gjr", "student_t")
    theta = np.array(mean_point(mean) + volatility_point("gjr", 1, 1, "student_t"))
    jet = api.Jet(model, y, np.ascontiguousarray(x[:, :1]))
    keys = ("value", "gradient", "hessian", "residual", "variance", "scores", "terms")
    full = jet.theta(theta, api.VALUE | api.GRADIENT | api.HESSIAN | api.PATHS | api.SCORES | api.TERMS)
    for request in range(1, 16):
        out = jet.theta(theta, request)
        assert out["valid"] == request
        for key in keys:
            if key in out:
                assert np.array_equal(out[key], full[key]), (request, key)
    jax, jnp, _ = _jax_modules()
    log_variance, residuals = np.asarray(
        row_terms(y, x, mean, "gjr", 1, 1, "student_t", return_paths=True)(jnp.asarray(theta)))
    np.testing.assert_allclose(full["residual"], residuals, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.log(full["variance"]), log_variance, rtol=1e-13, atol=1e-13)
    expected = np.asarray(jax.jacfwd(row_terms(y, x, mean, "gjr", 1, 1, "student_t"))(jnp.asarray(theta)))
    constant = (full["gradient"] - expected.sum(0)) / len(residuals)  # each row's share of the constants
    assert_close(full["scores"], expected + constant, 1e-11)
    assert_close(full["scores"].sum(0), full["gradient"], 1e-11)


def test_variance_in_mean_scales_with_the_data(data):
    y, x = data
    for form in ("volatility", "variance"):
        mean = mean_spec(ar=1, in_mean=form)
        model = model_for(mean, "garch", "student_t")
        theta = np.array(mean_point(mean) + volatility_point("garch", 1, 1, "student_t"))
        scaled = model.rescale(theta, 3.7)
        base = api.Jet(model, y).theta(theta, api.VALUE)["value"]
        moved = api.Jet(model, 3.7 * y).theta(scaled, api.VALUE)["value"]
        assert moved == pytest.approx(base + (len(y) - 1) * np.log(3.7), rel=1e-12)


def test_variance_in_mean_needs_a_variance_recursion():
    with pytest.raises(ValueError, match="needs a variance that moves"):
        model_for(mean_spec(in_mean="variance"), "constant", "normal", 0, 0)
    assert not model_for(mean_spec(in_mean="volatility"), "aparch", "normal").capabilities.residual_kink_decomposition


ARMA_ERRORS_CASES = [  # (mean, volatility, density, p, q)
    (dict(ar=1, exog=2, errors=True), "garch", "normal", 1, 1),
    (dict(ar=2, exog=1, ma=1, errors=True), "gjr", "student_t", 1, 1),
    (dict(constant=False, ar=1, exog=2, ma=2, errors=True), "egarch", "skew_t", 1, 1),
    (dict(ar=3, exog=1, errors=True), "aparch", "ged", 1, 1),
    (dict(ar=1, ma=1, errors=True), "garch", "student_t", 2, 1),
    (dict(ar=2, exog=2, errors=True), "constant", "normal", 0, 0),
]


@pytest.mark.parametrize("mean,volatility,density,p,q", ARMA_ERRORS_CASES)
def test_arma_errors_match_ad_oracle(data, mean, volatility, density, p, q):
    check_against_oracle(data, mean_spec(**mean), volatility, density, p, q)

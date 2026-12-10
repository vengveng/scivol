"""Fixed-parameter evaluation, filtering, forecasting and simulation.

The likelihood, its derivatives, the filtered paths, forecasts, distribution
functions and simulated paths all come from the native library; this module
translates arguments, packs parameters and draws the uniforms that simulations
invert through the native quantile functions.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from . import _scivolapi as api
from .roles import Role

if TYPE_CHECKING:
    from .result import EstimationResult


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

@dataclass(slots=True)
class FilteredState:
    data: NDArray[np.float64]
    mean: NDArray[np.float64]
    residuals: NDArray[np.float64]
    sigma2: NDArray[np.float64]
    log_likelihood: float
    score: Optional[NDArray[np.float64]]
    hessian: Optional[NDArray[np.float64]]
    distribution: str
    shapes: dict[str, float]  # the density's shapes by name, fixed and derived ones included
    # The variance's multiplicative components (rows x names), whose product is
    # sigma2; no columns for a single recursion.
    components: NDArray[np.float64]
    component_names: tuple[str, ...]

    @property
    def residual_variance(self) -> NDArray[np.float64]:
        return self.sigma2

    @property
    def std_resid(self) -> NDArray[np.float64]:
        return self.residuals / np.sqrt(self.sigma2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_likelihood": self.log_likelihood,
            "mean": self.mean.copy(),
            "residuals": self.residuals.copy(),
            "sigma2": self.sigma2.copy(),
            "std_resid": self.std_resid.copy(),
            "distribution": self.distribution,
            "shapes": dict(self.shapes),
            "score": None if self.score is None else self.score.copy(),
            "hessian": None if self.hessian is None else self.hessian.copy(),
            "components": dict(zip(self.component_names, self.components.T.copy())),
        }


@dataclass(slots=True)
class ForecastResult(Mapping[str, NDArray[np.float64]]):
    """Forecasts of the mean, its variance and the residual variance h steps ahead.

    One step ahead y_{T+1} = mean + sqrt(h_{T+1}) z exactly, so its quantiles are
    the innovation density's. Beyond one step y_{T+k} mixes over the random
    path of h and the mean's lags; its quantiles are those of simulated paths.
    """

    mean: NDArray[np.float64]
    variance: NDArray[np.float64]
    residual_variance: NDArray[np.float64]
    distribution: str
    shapes: dict[str, float]  # the density's shapes by name, fixed and derived ones included
    density: Any = None  # api.InnovationDensity
    simulated_paths: Optional[Callable[[], NDArray[np.float64]]] = None

    def __getitem__(self, key: str) -> NDArray[np.float64]:
        if key in ("mean", "variance", "residual_variance", "sigma2", "volatility"):
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(("mean", "variance", "residual_variance", "sigma2", "volatility"))

    def __len__(self) -> int:
        return 5

    @property
    def sigma2(self) -> NDArray[np.float64]:
        return self.residual_variance

    @property
    def volatility(self) -> NDArray[np.float64]:
        return np.sqrt(self.variance)

    @property
    def residual_volatility(self) -> NDArray[np.float64]:
        return np.sqrt(self.residual_variance)

    def quantile(self, level: float | NDArray[np.float64]) -> NDArray[np.float64]:
        levels = np.asarray(level, dtype=np.float64)
        flat = np.atleast_1d(levels)
        if np.any((flat <= 0.0) | (flat >= 1.0)):
            raise ValueError("Quantile levels must lie strictly between 0 and 1.")
        out = np.empty((len(self.mean), flat.size))
        out[0] = api.location_scale_quantiles(float(self.mean[0]), float(self.residual_variance[0]),
                                              self.density, np.ascontiguousarray(flat))
        if len(self.mean) > 1:
            paths = self.simulated_paths()
            for horizon in range(1, len(self.mean)):
                out[horizon] = np.quantile(paths[:, horizon], flat)
        return out[:, 0] if levels.ndim == 0 else out

    def var(self, level: float | NDArray[np.float64]) -> NDArray[np.float64]:
        """Value at risk, -quantile(level): a positive number for a loss on a return series."""
        return -self.quantile(level)

    def es(self, level: float | NDArray[np.float64]) -> NDArray[np.float64]:
        """Expected shortfall, -E[y | y <= quantile(level)]: the average loss beyond the
        value at risk. Exact one step ahead; the mean of the simulated paths below their
        quantile afterwards."""
        levels = np.asarray(level, dtype=np.float64)
        flat = np.atleast_1d(levels)
        if np.any((flat <= 0.0) | (flat >= 1.0)):
            raise ValueError("Expected shortfall levels must lie strictly between 0 and 1.")
        out = np.empty((len(self.mean), flat.size))
        out[0] = api.location_scale_tail_means(float(self.mean[0]), float(self.residual_variance[0]),
                                               self.density, np.ascontiguousarray(flat))
        if len(self.mean) > 1:
            paths = self.simulated_paths()
            for horizon in range(1, len(self.mean)):
                column = paths[:, horizon]
                for j, cutoff in enumerate(np.quantile(column, flat)):
                    out[horizon, j] = column[column <= cutoff].mean()
        out = -out
        return out[:, 0] if levels.ndim == 0 else out

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "variance": self.variance.copy(),
            "residual_variance": self.residual_variance.copy(),
            "sigma2": self.sigma2.copy(),
            "volatility": self.volatility.copy(),
            "distribution": self.distribution,
            "shapes": dict(self.shapes),
        }


@dataclass(slots=True)
class SimulationResult:
    data: NDArray[np.float64]
    mean: NDArray[np.float64]
    residuals: NDArray[np.float64]
    sigma2: NDArray[np.float64]
    innovations: NDArray[np.float64]

    def to_dict(self) -> dict[str, NDArray[np.float64]]:
        return {
            "data": self.data.copy(),
            "mean": self.mean.copy(),
            "residuals": self.residuals.copy(),
            "sigma2": self.sigma2.copy(),
            "innovations": self.innovations.copy(),
        }


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #

def parameters(spec: Any, model: "api.Model", params: Any) -> NDArray[np.float64]:
    """theta in the model's order from an array, a mapping by parameter name
    ("alpha[1]", or "alpha" with one value per lag), or a result of this
    specification (its estimates)."""
    names = list(model.parameter_names)
    if params is None:
        raise ValueError(f"Parameters are required: {', '.join(names)}.")
    source = getattr(params, "spec", None)
    if source is not None and hasattr(params, "params"):
        if str(source) != str(spec):
            raise ValueError(f"The result is for {source}; this specification is {spec}.")
        params = params.params
    if hasattr(params, "index") and hasattr(params, "to_dict") and not isinstance(params.index[0] if len(params) else 0, (int, np.integer)):
        params = params.to_dict()  # a Series by parameter name
    if isinstance(params, Mapping):
        flat: dict[str, float] = {}
        for key, value in params.items():
            base, bracket, rest = str(key).partition("[")
            values = np.atleast_1d(np.asarray(value, dtype=np.float64))
            if bracket or values.size == 1 and f"{base}[1]" not in names:
                flat[base + bracket + rest] = float(values[0])
            else:
                for i, v in enumerate(values, start=1):
                    flat[f"{base}[{i}]"] = float(v)
        missing = [name for name in names if name not in flat]
        if missing:
            raise ValueError(f"Parameters missing: {', '.join(missing)}.")
        unknown = [name for name in flat if name not in names]
        if unknown:
            raise ValueError(f"Unknown parameters: {', '.join(unknown)}.")
        theta = np.array([flat[name] for name in names])
    else:
        theta = np.asarray(params, dtype=np.float64).ravel()
    if theta.size != len(names):
        raise ValueError(f"Expected {len(names)} parameters ({', '.join(names)}), received {theta.size}.")
    return np.ascontiguousarray(theta)


# --------------------------------------------------------------------------- #
# Densities and innovations
# --------------------------------------------------------------------------- #

def density_name(spec: Any) -> str:
    density = spec.get_component(Role.DENSITY)
    return "Normal" if density is None else density.signature


def shapes(model: "api.Model", theta: NDArray[np.float64]) -> dict[str, float]:
    """The density's shapes by name: the estimated ones, those its definition
    fixes (NIG: lambda = -1/2) and derived ones (Student-t: nu = 1/eta)."""
    density = model.innovation_density(theta)
    return {**density.named, **density.derived}


def uniforms(rng: np.random.Generator, size: Any) -> NDArray[np.float64]:
    """Uniform draws on the midpoints of a 2^-53 grid: strictly inside (0, 1)."""
    return (rng.integers(0, 2 ** 53, size=size) + 0.5) * 2.0 ** -53


def innovations(density: "api.InnovationDensity", paths: int, horizon: int, seed: Any) -> NDArray[np.float64]:
    """paths x horizon standardized innovations by inversion of the native distribution function."""
    u = uniforms(np.random.default_rng(seed), paths * horizon)
    return np.ascontiguousarray(api.quantiles(density.density, density.shape, u).reshape(paths, horizon))


def model_regressors(spec: Any, model: "api.Model", x: Any, rows: int, *,
                     purpose: str) -> Optional[NDArray[np.float64]]:
    """The rows of the regressors `model` names, taken from `x` by name (or an
    unnamed array of exactly the model's width, in order)."""
    from ._regressors import layers, model_columns

    if not tuple(model.spec.regressors):
        if layers(x) and not hasattr(spec, "_native_definition"):
            raise ValueError("x was passed, but the model has no regressors.")
        return None
    return model_columns(model.spec, x, rows, purpose=purpose)


# --------------------------------------------------------------------------- #
# Fixed-parameter evaluation
# --------------------------------------------------------------------------- #

class _Bound:
    """A spec at fixed parameters on the rows fit() would use."""

    def __init__(self, spec: Any, data: Any, params: Any, x: Any = None, hold_back: int = 0,
                 scale: Optional[float] = None) -> None:
        from ._fit import prepare_sample
        self.sample = prepare_sample(spec, data, x, hold_back, scale)
        self.y, self.x = self.sample.y, self.sample.x
        self.model = api.Model(self.sample.native)
        self.theta = parameters(spec, self.model, params)
        self.jet = api.Jet(self.model, self.y, self.x)

    def evaluate(self, request: int) -> dict[str, Any]:
        out = self.jet.theta(self.theta, request)
        if out["status"] != "ok":
            raise ValueError(f"The likelihood is not available at these parameters ({out['status']}).")
        return out


def log_likelihood(spec: Any, data: Any, params: Any, *, x: Any = None, hold_back: int = 0,
                  scale: Optional[float] = None) -> float:
    return -float(_Bound(spec, data, params, x, hold_back, scale).evaluate(api.VALUE)["value"])


def score(spec: Any, data: Any, params: Any, *, x: Any = None, hold_back: int = 0,
          scale: Optional[float] = None) -> NDArray[np.float64]:
    return -np.asarray(_Bound(spec, data, params, x, hold_back, scale).evaluate(api.GRADIENT)["gradient"])


def hessian(spec: Any, data: Any, params: Any, *, x: Any = None, hold_back: int = 0,
            scale: Optional[float] = None) -> NDArray[np.float64]:
    return -np.asarray(_Bound(spec, data, params, x, hold_back, scale).evaluate(api.HESSIAN)["hessian"])


def filter_state(spec: Any, data: Any, params: Any, *, x: Any = None, hold_back: int = 0,
                 scale: Optional[float] = None) -> FilteredState:
    bound = _Bound(spec, data, params, x, hold_back, scale)
    return state(spec, bound.model, bound.jet, bound.y, bound.theta)


def fixed_result(spec: Any, data: Any, params: Any, *, x: Any = None, hold_back: int = 0,
                 scale: Optional[float] = None, index: Any = None, name: Optional[str] = None) -> "EstimationResult":
    """A result at supplied parameters: the fitted paths, likelihood and Hessian without optimization."""
    from .result import FitMetadata, FixedResult

    bound = _Bound(spec, data, params, x, hold_back, scale)
    filtered = state(spec, bound.model, bound.jet, bound.y, bound.theta)
    first = bound.sample.skip + bound.jet.first_scored
    result = FixedResult(
        spec, _SuppliedParameters(bound.theta.copy(), -filtered.log_likelihood), filtered.data,
        sigma2=filtered.sigma2.copy(), hessian=None if filtered.hessian is None else -filtered.hessian,
        fit_info=FitMetadata(likelihood_n_obs=len(filtered.data),
                             requested_hold_back=bound.sample.hold_back, effective_hold_back=first,
                             original_n_obs=bound.sample.original_n_obs, effective_n_obs=len(bound.y),
                             scale=bound.sample.scale),
        method="FIXED", parameter_source="supplied", index=None if index is None else index[first:], name=name,
    )
    result._resid = filtered.residuals.copy()
    result._fit_x = bound.x
    result.attach_sample(bound.model, bound.y, bound.x, bound.sample.skip)
    result._filtered_state_cache = filtered
    return result


class _SuppliedParameters:
    def __init__(self, x: NDArray[np.float64], fun: float) -> None:
        self.x = x
        self.fun = fun
        self.success = True
        self.nit = 0
        self.message = "Parameters supplied by user."


def domain_violations(model: "api.Model", theta: NDArray[np.float64]) -> list[str]:
    """The conditions of the model's domain that theta violates, as the model names them."""
    names = model.parameter_names
    lower, upper = model.bounds()
    open_lower, open_upper = model.open_bounds()

    def shown(bound: float, strict: bool) -> float:
        # An open bound at zero is held as the smallest positive double.
        return 0.0 if strict and abs(bound) <= np.finfo(np.float64).tiny else bound

    out = []
    for i, value in enumerate(theta):
        if np.isfinite(lower[i]) and (value < lower[i] or (open_lower[i] and value == lower[i])):
            out.append(f"{names[i]} {'>' if open_lower[i] else '>='} {shown(lower[i], open_lower[i]):g} "
                       f"(it is {value:g})")
        if np.isfinite(upper[i]) and (value > upper[i] or (open_upper[i] and value == upper[i])):
            out.append(f"{names[i]} {'<' if open_upper[i] else '<='} {shown(upper[i], open_upper[i]):g} "
                       f"(it is {value:g})")
    if not out and model.constraint_names:
        values = np.asarray(model.constraints(np.ascontiguousarray(theta))[0])
        for name, value, strict in zip(model.constraint_names, values, model.open_constraints()):
            if value < 0.0 or (strict and value == 0.0):
                out.append(name)
    return out


def state(spec: Any, model: "api.Model", jet: "api.Jet", y: NDArray[np.float64],
          theta: NDArray[np.float64]) -> FilteredState:
    """Paths, log-likelihood, score and Hessian of the log-likelihood on the scored rows."""
    out = jet.theta(theta, api.VALUE | api.GRADIENT | api.HESSIAN | api.PATHS)
    if not out["valid"] & api.PATHS:
        violated = domain_violations(model, theta)
        if violated:
            raise ValueError("The parameters lie outside the model's domain, which requires "
                             + "; ".join(violated) + ".")
        raise ValueError(f"The model cannot be filtered at these parameters ({out['status']}).")
    scored = y[jet.first_scored:]
    distribution = density_name(spec)
    return FilteredState(
        data=scored.copy(),
        mean=scored - out["residual"],
        residuals=np.asarray(out["residual"]),
        sigma2=np.asarray(out["variance"]),
        log_likelihood=-float(out["value"]),
        score=-np.asarray(out["gradient"]) if "gradient" in out else None,
        hessian=-np.asarray(out["hessian"]) if "hessian" in out else None,
        distribution=distribution,
        shapes=shapes(model, theta),
        components=np.asarray(out["components"]),
        component_names=tuple(model.component_names),
    )


# --------------------------------------------------------------------------- #
# Forecasts and simulations
# --------------------------------------------------------------------------- #

class _ForecastPaths:
    """The simulated forecast paths of y, drawn once on first use (picklable, unlike a closure)."""

    def __init__(self, model, theta, y, x, future, density, simulations, horizon, seed):
        self.args = (model, theta, y, x, future, density, simulations, horizon, seed)
        self.y: Optional[NDArray[np.float64]] = None

    def __call__(self) -> NDArray[np.float64]:
        if self.y is None:
            model, theta, y, x, future, density, simulations, horizon, seed = self.args
            self.y = api.simulate(model, theta, y, innovations(density, simulations, horizon, seed), x, future)["y"]
        return self.y


def forecast(spec: Any, model: "api.Model", theta: NDArray[np.float64], y: NDArray[np.float64],
             x: Optional[NDArray[np.float64]], horizon: int, future_x: Any = None, *,
             simulations: int = 10_000, seed: Any = 0) -> ForecastResult:
    """Forecasts after the sample (y, x).

    Exact for the residual variances up to the model's exact variance horizon,
    and for the mean and its variance up to its exact mean horizon (every
    horizon, one with the variance in the mean); beyond them, and quantiles
    beyond one step, `simulations` paths drawn with `seed` give the moments.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    future = model_regressors(spec, model, future_x, horizon, purpose="Forecasts")
    distribution = density_name(spec)
    density = model.innovation_density(theta)
    def draws() -> NDArray[np.float64]:
        return innovations(density, int(simulations), horizon, seed)

    capabilities = model.capabilities
    simulated = horizon > min(capabilities.exact_variance_horizon, capabilities.exact_mean_horizon)
    out = api.forecast(model, theta, y, horizon, x, future, draws() if simulated else None)
    paths = _ForecastPaths(model, theta, y, x, future, density, int(simulations), horizon, seed)
    return ForecastResult(
        mean=np.asarray(out["mean"]),
        variance=np.asarray(out["variance"]),
        residual_variance=np.asarray(out["residual_variance"]),
        distribution=distribution,
        shapes=shapes(model, theta),
        density=density,
        simulated_paths=paths,
    )


def simulate(spec: Any, n_obs: int, params: Any, *, burn: int = 500, seed: Any = None,
             x: Any = None) -> SimulationResult:
    """A series of n_obs rows after `burn` discarded rows, started at the stationary
    values. Regressors cover all n_obs + burn rows."""
    from ._fit import native_spec
    from ._regressors import route

    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    burn = max(int(burn), 0)
    total = n_obs + burn
    definition = getattr(spec, "_native_definition", None)
    if definition is None:
        routed = route(spec, x, total)
        model = api.Model(native_spec(spec, routed.names()))
        x = routed.combined()
    else:
        model = api.Model(definition)
    rows = model_regressors(spec, model, x, total, purpose="Simulations")
    theta = parameters(spec, model, params)
    if not model.feasible(theta):
        raise ValueError("theta is outside the model's domain")
    z = innovations(model.innovation_density(theta), 1, total, seed)
    out = api.simulate_series(model, theta, z, rows)
    keep = slice(burn, total)
    return SimulationResult(
        data=np.asarray(out["y"][0, keep]),
        mean=np.asarray(out["mean"][0, keep]),
        residuals=np.asarray(out["residual"][0, keep]),
        sigma2=np.asarray(out["variance"][0, keep]),
        innovations=np.asarray(z[0, keep]),
    )


def oos_losses(result: "EstimationResult", full_data: Any, *, full_x: Any, start: int, stop: int,
               loss: str) -> NDArray[np.float64]:
    """Native predictive losses on a specified slice of the observed series.

    The recursions start as in the fit: the same conditioning rows and the fit
    sample's variance seed, so rows after the fit sample do not enter it."""
    skip = result._native_skip
    scale = float(result.fit_info.scale or 1.0)
    model = result._native_model
    y = np.ascontiguousarray(np.asarray(full_data, dtype=np.float64)[skip:stop] * scale)
    from ._regressors import rows

    x = model_regressors(result.spec, model, rows(full_x, skip, stop), len(y), purpose="Losses")
    names = list(model.spec.regressors) if x is not None else None
    conditioning = model.spec.mean.conditioning
    seed = float(np.mean(np.square(result._native_y)))
    jet = api.Jet(model, api.ComparisonPlan(y, conditioning, x, names, variance_seed=seed))
    first = skip + jet.first_scored
    if start < first or stop <= start:
        raise ValueError("The OOS slice must lie after the rows that condition the fit.")
    values = api.predictive_losses(jet, result._theta,
                                   "log_score" if loss == "logscore" else loss)
    return np.ascontiguousarray(values[start-first:stop-first])

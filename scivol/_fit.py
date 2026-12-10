"""Fitting: a composition becomes a native model specification, the native
library estimates it, and the result is presented as an EstimationResult.

No mathematics lives here: likelihoods, derivatives, paths, stationarity and
inference all come from the native library.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from collections.abc import Mapping
from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from . import _scivolapi as api
from .result import EstimationResult, FitMetadata
from .roles import Role

_COORDINATES = {
    None: api.Coordinates.automatic,
    "automatic": api.Coordinates.automatic,
    "z": api.Coordinates.z,
    "theta": api.Coordinates.theta,
}


@dataclass(frozen=True, slots=True)
class NativeOptimizationResult:
    x: NDArray[np.float64]
    fun: float
    success: bool
    nit: int
    message: str
    nfev: int
    njev: int


LAYER = {Role.MEAN: "mean", Role.VOLATILITY: "volatility"}


def native_spec(spec: Any, regressors: Any = None) -> api.ModelSpec:
    """The native specification of a composition whose layers take the
    regressors `regressors` (a mapping from layer, "mean" or "volatility", to
    names; a bare sequence of names is the mean's). Each component declares its
    own part; without a volatility component the variance is constant. A model
    whose regressors are already named (a search candidate) is its own definition."""
    if hasattr(spec, "_native_definition"):
        return spec._native_definition
    if regressors is None or isinstance(regressors, (int, np.integer)):
        regressors = {}
    elif not isinstance(regressors, Mapping):
        regressors = {"mean": regressors}
    native = api.ModelSpec()
    native.volatility, native.p, native.q = api.VolatilityKind.constant, 0, 0
    for component in spec.components:
        layer = LAYER.get(component.role)
        component.declare(native, tuple(regressors.get(layer, ())) if layer else ())
    return native


@dataclass(frozen=True)
class PreparedSample:
    """The rows a model sees: y and x from row `skip` on (scaled), so that the
    first scored row is max(hold_back, lags)."""

    native: Any
    y: NDArray[np.float64]
    x: Optional[NDArray[np.float64]]
    skip: int
    hold_back: int
    original_n_obs: int
    scale: float


def fit_spec_on_plan(spec: Any, plan: api.ComparisonPlan, *,
                     options: Optional[api.FitOptions] = None,
                     regressors: Any = None) -> api.FitResult:
    """Fit a candidate on an immutable native comparison plan.

    Returns the native fit for restriction testing. ``regressors`` names the
    plan columns each layer of this candidate takes (see native_spec),
    defaulting to all of them in the mean.
    """
    native = native_spec(spec, {"mean": plan.names} if regressors is None else regressors)
    return api.fit(api.Model(native), plan, api.FitOptions() if options is None else options)


def prepare_sample(spec: Any, data: Any, x: Any = None, hold_back: int = 0,
                   scale: Optional[float] = None) -> PreparedSample:
    from ._regressors import model_columns, route
    from ._validation import validate_data, validate_hold_back, validate_scale

    y = validate_data(np.asarray(data, dtype=np.float64))
    held = validate_hold_back(hold_back)
    if held >= len(y):
        raise ValueError("hold_back leaves no observations to estimate on")
    scale_factor = validate_scale(scale)
    definition = getattr(spec, "_native_definition", None)
    if definition is None:
        routed = route(spec, x, len(y))
        native = native_spec(spec, routed.names())
        combined = routed.combined()
        x_all = None if combined is None else combined.values
    else:
        native = definition
        x_all = model_columns(definition, x, len(y), purpose="Fits")
    skip = max(held - native.mean.conditioning, 0)  # rows before the lag rows of the first scored row
    return PreparedSample(
        native=native,
        y=np.ascontiguousarray(y[skip:] * scale_factor, dtype=np.float64),
        x=None if x_all is None else np.ascontiguousarray(x_all[skip:]),
        skip=skip,
        hold_back=held,
        original_n_obs=len(y),
        scale=scale_factor,
    )


class FitError(RuntimeError):
    """A fit that produced no finite, feasible estimate."""


def failure_message(warnings: Any, y: Optional[NDArray[np.float64]] = None) -> str:
    """The reasons for a fit failure, and the sample's share of exact zeros when it is large."""
    message = "no finite, feasible estimate: " + "; ".join(warnings)
    if y is not None and y.size:
        zeros = float(np.mean(np.asarray(y) == 0.0))
        if zeros >= 0.05:
            message += (f". {zeros:.0%} of the observations are exactly zero; with exact zeros, peaked densities"
                        " and collapsing variances can leave the likelihood without a maximum")
    return message


def selected_path(native_result: api.FitResult) -> list[str]:
    """The phases of the start that produced the estimate (fit_info.solver); every
    start's phases, labelled "start k: ", stay in optimizer_phases."""
    chosen = next((k for k, s in enumerate(native_result.starts) if s.selected), 0)
    label = f"start {chosen + 1}: "
    names = [phase.name for phase in native_result.phases]
    if chosen == 0:
        return [n for n in names if not n.startswith("start ")]
    return [n[len(label):] for n in names if n.startswith(label)]


def set_starts(options: api.FitOptions, starts: Any, model: Any, explicit: bool = False,
               point: Any = None) -> None:
    """Apply a `starts` choice to native fit options (see fit_spec); `point`
    reads one starting point (an array, a mapping by name or a result)."""
    if isinstance(starts, str):
        if starts != "auto":
            raise ValueError("starts must be 'auto', a positive number of starts, or a list of parameter vectors")
        return
    if explicit:
        raise ValueError("initial_params is a single explicit start; pass starts='auto' with it, or use starts alone")
    if isinstance(starts, (int, np.integer)) and not isinstance(starts, bool):
        if starts < 1:
            raise ValueError("the number of starts must be at least 1")
        options.start_count = int(starts)
        return
    if isinstance(starts, Mapping) or hasattr(starts, "spec"):
        raise TypeError("starts takes a list of starting points; pass one point as initial_params")
    points = [point(s) for s in starts]
    if not points:
        raise ValueError("starts needs at least one starting point")
    options.starts = [[float(v) for v in p] for p in points]


def fit_spec(
    spec: Any,
    data: NDArray[np.float64],
    *,
    x: Any = None,
    hold_back: int = 0,
    scale: Optional[float] = None,
    method: str = "mle",
    coordinates: str = "automatic",
    maxiter: int = 1000,
    accuracy: float = 1e-10,
    initial_params: Any = None,
    starts: Any = "auto",
    boundary: str = "withhold",
    fixed: Any = None,
    index: Any = None,
    name: Optional[str] = None,
    **unknown: Any,
) -> EstimationResult:
    """Fit a composition.

    The likelihood scores the rows from max(hold_back, lags) on, where lags is
    the mean's largest y lag: held-back rows are not scored but still supply the
    mean's lags, so every model with the same hold_back scores the same rows.
    Paths and the index cover the scored rows. `method="qmle"` fits the mean and variance
    parameters by Gaussian quasi-maximum likelihood with sandwich covariance;
    with a non-Normal density the shape parameters follow in a second stage.

    `starts` chooses the starting points: "auto" (the model's candidate starts,
    each beyond the first probed briefly and finished only if the probe already
    beats the best finished start), a number n (the first n candidates, each in
    full; 1 is a single start), or explicit parameter vectors (each in full).
    `initial_params` is a single explicit start.

    `boundary` chooses the standard errors of an estimate at which closed
    bounds or constraints bind: "withhold" (none, the default) or "restricted"
    (those of the model restricted to the binding faces, the conditions held as
    equalities; parameters the faces fix get NaN).

    `fixed` holds parameters at given values, a mapping by parameter name
    ({"eta": 0.2, "alpha[2]": 0.0}): the fit estimates the others, and the
    fixed ones are part of the model (no standard errors, not counted by the
    information criteria). A fixed value may lie on the boundary of its domain
    (omega = 0) where the likelihood is defined. Fixed fits are solved in theta
    coordinates.
    """
    if unknown:
        raise TypeError(f"fit() got unexpected keyword argument(s) {', '.join(map(repr, unknown))}; its estimation "
                        "options are method, coordinates, maxiter, accuracy, initial_params, starts, boundary "
                        "and fixed")
    if boundary not in ("withhold", "restricted"):
        raise ValueError("boundary must be 'withhold' or 'restricted'")
    sample = prepare_sample(spec, data, x, hold_back, scale)
    native, y, x_arr, skip, held = sample.native, sample.y, sample.x, sample.skip, sample.hold_back
    original_n_obs, scale_factor = sample.original_n_obs, sample.scale
    if coordinates not in _COORDINATES:
        raise ValueError("coordinates must be 'automatic', 'z' or 'theta'")
    estimator = {"mle": api.Estimator.mle, "qmle": api.Estimator.qmle}.get(str(method).lower())
    if estimator is None:
        raise ValueError("method must be 'mle' or 'qmle'")

    model = api.Model(native)
    options = api.FitOptions()
    options.estimator = estimator
    options.coordinates = _COORDINATES[coordinates]
    options.maximum_iterations = int(maxiter)
    options.accuracy = float(accuracy)
    options.boundary = getattr(api.Boundary, boundary)
    held = fixed_values(model, fixed)
    if held:
        options.fixed = [held.get(name, np.nan) for name in model.parameter_names]
    from ._evaluation import parameters

    def point(value: Any) -> NDArray[np.float64]:
        return parameters(spec, model, value)

    if initial_params is not None:  # parameters, or a previous result to warm start from
        options.start = [float(v) for v in point(initial_params)]
    set_starts(options, starts, model, explicit=initial_params is not None, point=point)

    started = time.perf_counter()
    native_result = api.fit(model, y, options, x_arr)
    elapsed = time.perf_counter() - started
    return present_fit(spec, sample, native_result, maxiter=maxiter,
                       warm_started=initial_params is not None, elapsed=elapsed,
                       index=index, name=name)


def fixed_values(model: api.Model, fixed: Any) -> dict[str, float]:
    """`fixed` as {parameter name: value}, checked against the model's names."""
    if fixed is None:
        return {}
    if hasattr(fixed, "to_dict"):  # a Series by parameter name
        fixed = fixed.to_dict()
    if not hasattr(fixed, "items"):
        raise TypeError("fixed must map parameter names to values, as in fixed={\"eta\": 0.2}")
    names = list(model.parameter_names)
    unknown = [str(k) for k in fixed if k not in names]
    if unknown:
        raise ValueError(f"fixed names unknown parameters {', '.join(unknown)}; the parameters are {', '.join(names)}.")
    out = {}
    for name, value in fixed.items():
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"the fixed value of {name} must be finite")
        out[name] = value
    return out


def fit_record(fit: Any) -> Any:
    """A native fit's fields as a plain, picklable record with the same
    attribute names (it no longer identifies the comparison plan it came from)."""
    def plain(value: Any) -> Any:
        if isinstance(value, list):
            return [plain(item) for item in value]
        if type(value).__module__ == api.__name__ and not isinstance(value, Enum):
            return SimpleNamespace(**{name: plain(getattr(value, name)) for name in dir(value)
                                      if not name.startswith("_") and not callable(getattr(value, name))})
        return value

    return plain(fit)


def spec_from_native(definition: api.ModelSpec):
    """Present a native child with its ordinary component representation."""
    from . import components
    from .spec import CompositeSpec

    model = api.Model(definition)
    parts = [getattr(components, name)(*args, **kwargs)
             for name, args, kwargs in model.components]
    spec = CompositeSpec(*parts)
    spec._native_definition = definition
    return spec


def _with_hints(native_result: api.FitResult) -> list[str]:
    """The native warnings, with the options that give standard errors at a boundary."""
    out = []
    for warning in native_result.warnings:
        if warning.startswith("the estimate is at the excluded boundary") and any(
                c.startswith("persistence") for c in native_result.excluded_boundary):
            warning += ("; to estimate on it, declare stationarity=\"integrated\" (persistence <= 1) and fit with "
                        "boundary=\"restricted\"")
        elif warning == "the estimate is on the boundary of the domain; standard errors are not reported":
            warning += ("; fit(boundary=\"restricted\") gives those of the model restricted to the binding conditions, "
                        "and result.bootstrap() the m-out-of-n bootstrap")
        out.append(warning)
    return out


def optimizer_record(native_result: api.FitResult, *, maxiter: int, warm_started: bool) -> dict[str, Any]:
    """The fit_info fields every native fit reports: what the optimizer ran and how the estimate qualified."""
    phases = tuple(native_result.phases)
    return dict(
        solver="+".join(selected_path(native_result)),
        optimization_space="+".join(name.removeprefix("probe ").split(":")[0] for name in selected_path(native_result)),
        optimizer_phases=tuple(phase.name for phase in phases),
        optimizer_terminated=native_result.termination == api.Termination.converged,
        stationarity_status="stationary" if native_result.stationary else "not_stationary",
        inference_status=native_result.inference.name,
        kink_point=bool(native_result.kink_point),
        excluded_boundary=tuple(native_result.excluded_boundary),
        binding=tuple(native_result.binding),
        starts=tuple(dict(theta=np.array(s.theta), candidate=s.candidate, finished=s.finished,
                          log_likelihood=s.log_likelihood, success=s.success, selected=s.selected)
                     for s in native_result.starts),
        kkt_residual=float(native_result.kkt_residual),
        kkt_tolerance=float(native_result.kkt_tolerance),
        function_evaluations=sum(phase.value_requests + phase.gradient_requests for phase in phases),
        gradient_evaluations=sum(phase.gradient_requests for phase in phases),
        hessian_evaluations=sum(phase.hessian_requests for phase in phases),
        maxiter=int(maxiter),
        warm_started=warm_started,
        likelihood_n_obs=int(native_result.scored),
    )


def present_fit(spec, sample: PreparedSample, native_result: api.FitResult, *,
                maxiter: int, warm_started: bool, elapsed: float,
                index=None, name=None) -> EstimationResult:
    """One result presenter for ordinary fits and identical comparison-plan fits."""
    native, y, x_arr = sample.native, sample.y, sample.x
    skip, held = sample.skip, sample.hold_back
    original_n_obs, scale_factor = sample.original_n_obs, sample.scale
    model = api.Model(native)
    if not native_result.estimate_available:
        raise FitError(failure_message(native_result.warnings, y))

    theta = np.array(native_result.theta)
    phases = tuple(native_result.phases)
    message = "; ".join(native_result.warnings) or "Converged and stationary."
    optimization = NativeOptimizationResult(
        x=theta,
        fun=-native_result.log_likelihood,
        success=native_result.success,
        nit=sum(phase.iterations for phase in phases),
        message=message,
        nfev=sum(phase.value_requests + phase.gradient_requests for phase in phases),
        njev=sum(phase.gradient_requests for phase in phases),
    )
    fit_info = FitMetadata(
        **optimizer_record(native_result, maxiter=maxiter, warm_started=warm_started),
        active_kink_rows=tuple(skip+row for row in native_result.active_kink_rows),
        internal_data_scale=float(native_result.data_scale),
        requested_hold_back=held,
        effective_hold_back=skip + native.mean.conditioning,  # rows before the first scored row
        original_n_obs=original_n_obs,
        effective_n_obs=len(y),
        scale=scale_factor,
        warnings=tuple(_with_hints(native_result)),
    )
    def matrix(values: Any) -> Optional[NDArray[np.float64]]:
        return np.array(values) if values.size else None

    qmle = native_result.estimator == api.Estimator.qmle
    first = skip + native.mean.conditioning
    result = EstimationResult(
        spec=spec,
        optimization_result=optimization,
        data=y[native.mean.conditioning:],
        sigma2=np.array(native_result.variance),
        time_elapsed=elapsed,
        hessian=matrix(native_result.hessian),
        cov_matrix=matrix(native_result.covariance),
        opg=matrix(native_result.opg),
        cov_robust=matrix(native_result.robust_covariance),
        std_errors=np.array(native_result.std_errors) if native_result.std_errors.size else None,
        std_errors_robust=np.array(native_result.robust_std_errors) if native_result.robust_std_errors.size else None,
        fit_info=fit_info,
        method="QMLE" if qmle else "MLE",
        index=None if index is None else index[first:],
        name=name,
        fixed={n: float(theta[i]) for i, (n, held) in enumerate(zip(model.parameter_names, native_result.fixed)) if held},
    )
    result._resid = np.array(native_result.residual)
    result._native_fit = native_result  # dropped on pickling
    result._fitted = True
    result._fit_x = x_arr
    result.attach_sample(model, y, x_arr, skip)
    return result

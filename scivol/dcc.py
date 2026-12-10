"""
Multivariate correlation models: CCC (constant) and DCC(p, q).

Both fit a copula to fixed marginal probabilities from standardized residuals.
The target Qbar is the copula scores' second moment. Native derivatives include
its dependence on the copula tail parameter; inference treats the marginal
estimates as given. Simulated copula draws are mapped through each marginal's
quantile function, then every marginal continues natively.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import _scivolapi as api
from ._evaluation import model_regressors
from ._summary import Summary
from .result import FitMetadata, _p_value
from .components import GARCH, Normal

if TYPE_CHECKING:
    from ._evaluation import ForecastResult
    from .result import EstimationResult
    from .spec import CompositeSpec


def _normalize_correlation(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    scale = np.sqrt(np.diag(matrix))
    return matrix / np.outer(scale, scale)


def _extract_multivariate_input(
    returns: Any,
) -> Tuple[NDArray[np.float64], Optional[Any], Optional[List[Any]]]:
    index = None
    columns = None
    try:
        import pandas as pd

        if isinstance(returns, pd.DataFrame):
            index = returns.index
            columns = list(returns.columns)
    except ImportError:
        pass

    returns_np = np.asarray(returns, dtype=np.float64)
    if returns_np.ndim != 2:
        raise ValueError("returns must be 2-D (T, N)")
    return np.ascontiguousarray(returns_np, dtype=np.float64), index, columns


def _prepare_univariate_results(
    returns_np: NDArray[np.float64],
    univariate_spec: Optional["CompositeSpec"],
    univariate_results: Optional[List["EstimationResult"]],
    *,
    returns_source: Any = None,
    initial_results: Any = None,
    n_jobs: Optional[int] = None,
    timeout: Optional[float] = None,
    fit_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[NDArray[np.float64], List["EstimationResult"]]:
    n_series = returns_np.shape[1]

    if univariate_results is not None:
        if len(univariate_results) != n_series:
            raise ValueError(f"Expected {n_series} univariate results, got {len(univariate_results)}")
        lengths = {int(np.asarray(r.std_resid).shape[0]) for r in univariate_results}
        if len(lengths) != 1:
            raise ValueError("All univariate results must share a common sample length.")
        std_resid_cols = [np.asarray(r.std_resid, dtype=np.float64) for r in univariate_results]
        return np.ascontiguousarray(np.column_stack(std_resid_cols), dtype=np.float64), list(univariate_results)

    if univariate_spec is None:
        univariate_spec = GARCH(1, 1) + Normal()

    batch = univariate_spec.fit_many(
        returns_np if returns_source is None else returns_source,
        initial_results=initial_results,
        n_jobs=n_jobs,
        timeout=timeout,
        on_error="record",
        **(fit_kwargs or {}),
    )
    if batch.failures:
        details = "; ".join(
            f"{name}: {failure.message}" for name, failure in batch.failures.items()
        )
        raise RuntimeError(f"Univariate marginal fitting failed: {details}")

    fitted = list(batch.results.values())
    std_resid_cols = [np.asarray(result.std_resid, dtype=np.float64) for result in fitted]
    return np.ascontiguousarray(np.column_stack(std_resid_cols), dtype=np.float64), fitted


@contextmanager
def _naming_series(columns: Optional[List[Any]], i: int) -> Iterator[None]:
    """Prefix a marginal's error with the series it belongs to."""
    try:
        yield
    except ValueError as error:
        raise ValueError(f"series {columns[i] if columns is not None else i}: {error}") from error


def _resolve_per_series_inputs(
    x: Any,
    n_series: int,
    columns: Optional[List[Any]],
    *,
    label: str,
) -> List[Any]:
    if x is None:
        return [None] * n_series

    if isinstance(x, Mapping):
        # Series without regressors may be left out of the mapping.
        resolved: List[Any] = []
        used: set = set()
        for i in range(n_series):
            keys: List[Any] = [columns[i]] if columns is not None else []
            keys.extend((i, str(i)))
            key = next((k for k in keys if k in x), None)
            resolved.append(None if key is None else x[key])
            if key is not None:
                used.add(key)
        unknown = [str(k) for k in x if k not in used]
        if unknown:
            names = [str(c) for c in columns] if columns is not None else [str(i) for i in range(n_series)]
            raise KeyError(f"{label} mapping names unknown series {unknown}; the series are {names}.")
        return resolved

    if isinstance(x, (list, tuple)):
        if len(x) != n_series:
            raise ValueError(f"{label} must contain one entry per series ({n_series}).")
        return list(x)

    raise TypeError(
        f"{label} must be None, a mapping keyed by series name/index, or a "
        f"sequence with one entry per series."
    )


def _window_rows(x: Any, start: int, stop: int) -> Any:
    """Rows start:stop of the marginals' regressors: one block, or a mapping from layer to block."""
    if x is None:
        return None
    if isinstance(x, Mapping):
        return {key: _window_rows(value, start, stop) for key, value in x.items()}
    if hasattr(x, "iloc"):
        return x.iloc[start:stop]
    return np.asarray(x)[start:stop]


def _stack_marginal_forecasts(
    results: List["EstimationResult"],
    horizon: int,
    x: Any,
    columns: Optional[List[Any]],
    simulations: int = 10_000,
    seed: Any = 0,
) -> Tuple[List["ForecastResult"], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    per_series_x = _resolve_per_series_inputs(x, len(results), columns, label="x")
    forecasts = []
    for i, result in enumerate(results):
        with _naming_series(columns, i):
            forecasts.append(result.forecast(horizon=horizon, x=per_series_x[i], simulations=simulations, seed=seed))
    mean = np.column_stack([np.asarray(fc.mean, dtype=np.float64) for fc in forecasts])
    variance = np.column_stack([np.asarray(fc.variance, dtype=np.float64) for fc in forecasts])
    residual_variance = np.column_stack([np.asarray(fc.residual_variance, dtype=np.float64) for fc in forecasts])
    return forecasts, mean, variance, residual_variance


@dataclass(slots=True)
class MultivariateForecastResult(Mapping[str, NDArray[np.float64]]):
    mean: NDArray[np.float64]
    variance: NDArray[np.float64]
    residual_variance: NDArray[np.float64]
    correlation: NDArray[np.float64]
    residual_covariance: NDArray[np.float64]
    marginals: Tuple["ForecastResult", ...] = ()
    columns: Optional[List[Any]] = None

    def __getitem__(self, key: str) -> NDArray[np.float64]:
        if key == "mean":
            return self.mean
        if key == "variance":
            return self.variance
        if key == "residual_variance":
            return self.residual_variance
        if key == "sigma2":
            return self.sigma2
        if key == "correlation":
            return self.correlation
        if key == "residual_covariance":
            return self.residual_covariance
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(
            ("mean", "variance", "residual_variance", "sigma2", "correlation", "residual_covariance")
        )

    def __len__(self) -> int:
        return 6

    @property
    def sigma2(self) -> NDArray[np.float64]:
        return self.residual_variance

    @property
    def volatility(self) -> NDArray[np.float64]:
        return np.sqrt(self.variance)

    @property
    def residual_volatility(self) -> NDArray[np.float64]:
        return np.sqrt(self.residual_variance)

    def _resolve_pair(self, series_i: Union[int, str], series_j: Union[int, str]) -> Tuple[int, int]:
        def _resolve(key: Union[int, str]) -> int:
            if isinstance(key, int):
                if key < 0 or key >= self.mean.shape[1]:
                    raise IndexError(f"Series index {key} out of range [0, {self.mean.shape[1]})")
                return key
            if self.columns is None:
                raise ValueError("Name-based access requires stored column names.")
            try:
                return self.columns.index(key)
            except ValueError as exc:
                raise KeyError(f"Series '{key}' not found. Available: {self.columns}") from exc

        return _resolve(series_i), _resolve(series_j)

    def corr(self, series_i: Union[int, str], series_j: Union[int, str]) -> NDArray[np.float64]:
        i, j = self._resolve_pair(series_i, series_j)
        return self.correlation[:, i, j]

    def residual_cov(self, series_i: Union[int, str], series_j: Union[int, str]) -> NDArray[np.float64]:
        i, j = self._resolve_pair(series_i, series_j)
        return self.residual_covariance[:, i, j]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "variance": self.variance.copy(),
            "residual_variance": self.residual_variance.copy(),
            "sigma2": self.sigma2.copy(),
            "correlation": self.correlation.copy(),
            "residual_covariance": self.residual_covariance.copy(),
            "marginals": tuple(fc.to_dict() for fc in self.marginals),
        }


@dataclass(slots=True)
class MultivariateSimulationResult:
    data: NDArray[np.float64]
    mean: NDArray[np.float64]
    residuals: NDArray[np.float64]
    sigma2: NDArray[np.float64]
    innovations: NDArray[np.float64]
    correlation: NDArray[np.float64]
    residual_covariance: NDArray[np.float64]
    copula_distribution: str = "gaussian"
    copula_eta: Optional[float] = None
    columns: Optional[List[Any]] = None

    @property
    def std_resid(self) -> NDArray[np.float64]:
        return self.innovations

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": self.data.copy(),
            "mean": self.mean.copy(),
            "residuals": self.residuals.copy(),
            "sigma2": self.sigma2.copy(),
            "innovations": self.innovations.copy(),
            "correlation": self.correlation.copy(),
            "residual_covariance": self.residual_covariance.copy(),
            "copula_distribution": self.copula_distribution,
            "copula_eta": self.copula_eta,
        }


@dataclass(slots=True)
class MultivariateScenarioResult:
    data: NDArray[np.float64]
    mean: NDArray[np.float64]
    residuals: NDArray[np.float64]
    residual_variance: NDArray[np.float64]
    innovations: NDArray[np.float64]
    correlation: NDArray[np.float64]
    residual_covariance: NDArray[np.float64]
    innovation_method: str
    copula_distribution: str = "gaussian"
    copula_eta: Optional[float] = None
    columns: Optional[List[Any]] = None

    @property
    def sigma2(self) -> NDArray[np.float64]:
        return self.residual_variance

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": self.data.copy(),
            "mean": self.mean.copy(),
            "residuals": self.residuals.copy(),
            "residual_variance": self.residual_variance.copy(),
            "sigma2": self.sigma2.copy(),
            "innovations": self.innovations.copy(),
            "correlation": self.correlation.copy(),
            "residual_covariance": self.residual_covariance.copy(),
            "innovation_method": self.innovation_method,
            "copula_distribution": self.copula_distribution,
            "copula_eta": self.copula_eta,
        }


@dataclass(frozen=True)
class RollingDCCWindow:
    start: int
    stop: int
    label: Any
    result: "DCCResult"


@dataclass(frozen=True)
class RollingDCCResult(Sequence[RollingDCCWindow]):
    windows: tuple[RollingDCCWindow, ...]

    def __getitem__(self, index):
        return self.windows[index]

    def __len__(self) -> int:
        return len(self.windows)

    def table(self) -> pd.DataFrame:
        """One row per window: its rows and label, success, log-likelihood and the estimates."""
        rows = [{"start": w.start, "stop": w.stop, "label": w.label, "success": w.result.success,
                 "log_likelihood": w.result.log_likelihood, **w.result.params.to_dict()} for w in self.windows]
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        return f"RollingDCCResult({len(self.windows)} windows)"


def correlation_model(p: int, q: int, distribution: str) -> "api.CorrelationModel":
    spec = api.CorrelationSpec()
    spec.p, spec.q = int(p), int(q)
    spec.density = api.CorrelationDensity.student_t if distribution == "studentt" else api.CorrelationDensity.normal
    return api.CorrelationModel(spec)


def _densities(marginals: Optional[Sequence[Any]]) -> List["api.InnovationDensity"]:
    """Marginal densities as native descriptions; a Distribution passes its own."""
    return [getattr(m, "_law", m) for m in (marginals or [])]


def _marginal_density(result: "EstimationResult") -> "api.InnovationDensity":
    return result._native()[0].innovation_density(result._theta)


class _CorrelationResultMixin:
    """Shared by CCC and DCC results: a native correlation model at `_dynamics`
    (the DCC coefficients; zeros for CCC) on the residuals `_eps` with target `Qbar`."""

    N: int
    T: int
    Qbar: NDArray[np.float64]
    log_likelihood: float
    fit_info: FitMetadata
    univariate_results: Optional[List["EstimationResult"]]
    distribution: str
    _eps: Optional[NDArray[np.float64]]
    _marginals: Optional[List[api.InnovationDensity]]
    _index: Optional[Any]
    _columns: Optional[List[Any]]

    def _model_name(self) -> str:
        return type(self).__name__.replace("Result", "")

    # Estimates, inference and the parameter table -------------------------- #
    @property
    def K(self) -> int:
        return int(self.theta.size)

    def _names(self) -> pd.Index:
        return pd.Index(self.param_names, name="parameter", dtype=object)

    def _vector(self, values: Optional[NDArray[np.float64]], name: str) -> Optional[pd.Series]:
        return None if values is None else pd.Series(values, index=self._names(), name=name, dtype=np.float64)

    def _matrix(self, values: Optional[NDArray[np.float64]]) -> Optional[pd.DataFrame]:
        return None if values is None else pd.DataFrame(values, index=self._names(), columns=self._names())

    @property
    def params(self) -> pd.Series:
        return pd.Series(self.theta, index=self._names(), name="params", dtype=np.float64)

    @property
    def hessian(self) -> Optional[pd.DataFrame]:
        """Hessian of the correlation stage's negative log-likelihood."""
        return self._matrix(getattr(self, "_hessian", None))

    @property
    def opg(self) -> Optional[pd.DataFrame]:
        return self._matrix(getattr(self, "_opg", None))

    @property
    def cov_matrix(self) -> Optional[pd.DataFrame]:
        return self._matrix(getattr(self, "_cov_matrix", None))

    @property
    def cov_robust(self) -> Optional[pd.DataFrame]:
        return self._matrix(getattr(self, "_cov_robust", None))

    def _errors(self, robust: bool = False) -> Optional[NDArray[np.float64]]:
        if self.K == 0:
            return np.zeros(0)
        covariance = getattr(self, "_cov_robust" if robust else "_cov_matrix", None)
        return None if covariance is None else np.sqrt(np.diag(covariance))

    @property
    def std_errors(self) -> Optional[pd.Series]:
        """Standard errors of the correlation stage, or None where its inference is not available."""
        return self._vector(self._errors(), "std_errors")

    @property
    def std_errors_robust(self) -> Optional[pd.Series]:
        return self._vector(self._errors(robust=True), "std_errors_robust")

    def _coefficient_tests(self, robust: bool = False) -> Optional[list[dict]]:
        se = self._errors(robust)
        if se is None:
            return None
        nan = {"statistic": np.nan, "p_value": np.nan, "status": "not_estimable"}
        return [api.coefficient_test(float(c), float(e), self.T - self.K) if np.isfinite(e) and e > 0 else nan
                for c, e in zip(self.theta, se)]

    @property
    def tvalues(self) -> Optional[pd.Series]:
        tests = self._coefficient_tests()
        return None if tests is None else self._vector(np.array([t["statistic"] for t in tests]), "tvalues")

    @property
    def pvalues(self) -> Optional[pd.Series]:
        tests = self._coefficient_tests()
        return None if tests is None else self._vector(np.array([_p_value(t) for t in tests]), "pvalues")

    def table(self, robust: bool = False) -> pd.DataFrame:
        """The parameter table: estimate, standard error, t-statistic and p-value
        (robust=True: from the sandwich covariance)."""
        se = self._errors(robust)
        tests = self._coefficient_tests(robust)
        nan = np.full(self.K, np.nan)
        return pd.DataFrame({
            "estimate": self.theta,
            "std_error": nan if se is None else se,
            "t_value": nan if tests is None else [t["statistic"] for t in tests],
            "p_value": nan if tests is None else [_p_value(t) for t in tests],
        }, index=self._names(), dtype=np.float64)

    def _criteria(self) -> Any:
        return api.information_criteria(self.log_likelihood, self.K, self.T)

    @property
    def aic(self) -> float:
        return self._criteria()[0]

    @property
    def bic(self) -> float:
        return self._criteria()[1]

    @property
    def hqic(self) -> float:
        return self._criteria()[2]

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(self.fit_info.warnings)

    def _warning_lines(self) -> List[str]:
        if not self.warnings:
            return []
        return ["-" * 72, "  Warnings:"] + [f"  * {w}" for w in self.warnings]

    def to_dict(self) -> dict[str, Any]:
        """Key results as plain values."""
        out: dict[str, Any] = {
            "model": self._model_name() if self.K == 0 else f"DCC({self.p},{self.q})",
            "distribution": self.distribution, "log_likelihood": self.log_likelihood,
            "aic": self.aic, "bic": self.bic, "hqic": self.hqic, "n_obs": self.T, "n_series": self.N,
            "n_params": self.K, "success": self.success, "n_iter": self.n_iter,
            "time_elapsed": self.time_elapsed, "fit_info": self.fit_info.to_dict(),
            "warnings": list(self.warnings), "parameters": dict(zip(self.param_names, map(float, self.theta))),
            "unconditional_corr": _normalize_correlation(self.Qbar).tolist(),
        }
        for key, robust in (("std_errors", False), ("std_errors_robust", True)):
            errors = self._errors(robust)
            if errors is not None:
                out[key] = errors.tolist()
        return out

    def __repr__(self) -> str:
        model = "CCC" if self.K == 0 else f"DCC({self.p},{self.q})"
        copula = "" if self.distribution == "gaussian" else ", Student-t copula"
        status = "success" if self.success else "failed"
        return f"{type(self).__name__}({model}{copula}, N={self.N}, LL={self.log_likelihood:.4f}, {status})"

    def _resolve_pair(self, series_i: Union[int, str], series_j: Union[int, str]) -> Tuple[int, int]:
        def _resolve(key: Union[int, str]) -> int:
            if isinstance(key, int):
                if key < 0 or key >= self.N:
                    raise IndexError(f"Series index {key} out of range [0, {self.N})")
                return key
            if self._columns is None:
                raise ValueError(
                    f"Cannot look up series by name '{key}' — no column names stored. "
                    f"Pass a pandas DataFrame to {self._model_name()}.fit() to enable name-based access."
                )
            try:
                return self._columns.index(key)
            except ValueError as exc:
                raise KeyError(f"Series '{key}' not found. Available: {self._columns}") from exc

        return _resolve(series_i), _resolve(series_j)

    def corr(self, series_i: Union[int, str], series_j: Union[int, str]) -> Any:
        i, j = self._resolve_pair(series_i, series_j)
        rho = self.Rt[:, i, j]
        if self._index is not None:
            import pandas as pd

            i_name = self._columns[i] if self._columns is not None else str(i)
            j_name = self._columns[j] if self._columns is not None else str(j)
            return pd.Series(rho, index=self._index, name=f"rho_{i_name}_{j_name}")
        return rho

    @property
    def unconditional_corr(self) -> Any:
        corr = _normalize_correlation(self.Qbar)
        if self._columns is not None:
            import pandas as pd

            return pd.DataFrame(corr, index=self._columns, columns=self._columns)
        return corr

    def _require_univariate_results(self, method: str) -> List["EstimationResult"]:
        if self.univariate_results is None:
            raise RuntimeError(
                f"{self._model_name()}Result.{method}() requires stored univariate marginal fits. "
                f"Create the result via {self._model_name()}.fit(...) or pass "
                f"`univariate_results=` into {self._model_name()}.fit(...)."
            )
        return self.univariate_results

    # Native model and paths ------------------------------------------------- #
    def _correlation(self) -> tuple["api.CorrelationModel", NDArray[np.float64]]:
        raise NotImplementedError

    def _copula_eta(self) -> Optional[float]:
        return None

    @property
    def Rt(self) -> NDArray[np.float64]:
        if self._Rt_cache is None:
            model, theta = self._correlation()
            out = api.CorrelationJet(model, self._eps, self.Qbar, self._marginals or []).theta(theta, api.PATHS)
            if out["status"] != "ok":
                raise ValueError(f"The correlation path is not available ({out['status']}).")
            object.__setattr__(self, "_Rt_cache", np.asarray(out["correlations"]))
        return self._Rt_cache

    def _marginal_laws(self) -> List["api.InnovationDensity"]:
        """The marginal densities the copula was fitted with; Normal where none were given."""
        if self._marginals:
            return list(self._marginals)
        return [api.InnovationDensity(api.DensityKind.normal, [])] * self.N

    def _correlation_paths(self, paths: int, horizon: int, seed: Any) -> dict[str, NDArray[np.float64]]:
        """Simulated correlations and copula innovations: paths x horizon (x series)."""
        rng = np.random.default_rng(seed)
        normals = rng.standard_normal((paths, horizon, self.N))
        eta = self._copula_eta()
        chi2 = None if eta is None or eta == 0.0 else rng.gamma(0.5 / eta, 2.0 * eta, (paths, horizon))
        model, theta = self._correlation()
        return api.simulate_correlation(model, theta, self._eps, self._marginal_laws(), normals, chi2, self.Qbar)

    def _joint_paths(self, paths: int, horizon: int, seed: Any, x: Any, method: str) -> dict[str, NDArray[np.float64]]:
        """Correlation-driven innovations and every marginal continued along them: paths x horizon (x series)."""
        marginals = self._require_univariate_results(method)
        correlation = self._correlation_paths(paths, horizon, seed)
        future = _resolve_per_series_inputs(x, self.N, self._columns, label="x")
        columns = {key: np.empty((paths, horizon, self.N)) for key in ("y", "mean", "residual", "variance")}
        for i, marginal in enumerate(marginals):
            z = np.ascontiguousarray(correlation["innovation"][:, :, i])
            with _naming_series(self._columns, i):
                future_x = model_regressors(marginal.spec, marginal._native_model, future[i], horizon,
                                            purpose="Simulations")
                out = api.simulate(marginal._native_model, marginal._theta, marginal._native_y, z,
                                   marginal._native_x, future_x)
            for key in columns:
                columns[key][:, :, i] = out[key]
        columns["innovation"] = correlation["innovation"]
        columns["correlation"] = correlation["correlation"]
        return columns

    def forecast_correlation(self, horizon: int = 10, *, simulations: int = 10_000,
                             seed: Any = 0) -> NDArray[np.float64]:
        """E[R_{T+h}]: exact one step ahead, an average over `simulations` paths beyond."""
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        paths = 1 if horizon == 1 else int(simulations)
        return np.mean(self._correlation_paths(paths, horizon, seed)["correlation"], axis=0)

    def forecast(self, horizon: int = 10, *, x: Any = None, simulations: int = 10_000,
                 seed: Any = 0) -> MultivariateForecastResult:
        """Marginal forecasts, E[R_{T+h}] and the residual covariance E[e_{T+h} e_{T+h}'],
        the last two averaged over `simulations` joint paths (exact one step ahead for R)."""
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        marginals = self._require_univariate_results("forecast")
        forecasts, mean, variance, residual_variance = _stack_marginal_forecasts(marginals, horizon, x, self._columns, simulations, seed)
        paths = self._joint_paths(int(simulations), horizon, seed, x, "forecast")
        e = paths["residual"]
        return MultivariateForecastResult(
            mean=mean, variance=variance, residual_variance=residual_variance,
            correlation=np.mean(paths["correlation"], axis=0),
            residual_covariance=np.einsum("phi,phj->hij", e, e) / len(e),
            marginals=tuple(forecasts), columns=self._columns,
        )

    def simulate(self, n_obs: int, *, seed: Optional[int] = None, x: Any = None) -> MultivariateSimulationResult:
        """One path of n_obs rows continuing the sample: correlations, copula innovations, marginals."""
        if n_obs <= 0:
            raise ValueError("n_obs must be positive")
        paths = self._joint_paths(1, n_obs, seed, x, "simulate")
        sigma = np.sqrt(paths["variance"][0])
        return MultivariateSimulationResult(
            data=paths["y"][0], mean=paths["mean"][0], residuals=paths["residual"][0], sigma2=paths["variance"][0],
            innovations=paths["innovation"][0], correlation=paths["correlation"][0],
            residual_covariance=paths["correlation"][0] * sigma[:, :, None] * sigma[:, None, :],
            copula_distribution=self.distribution, copula_eta=self._copula_eta(), columns=self._columns,
        )

    def scenarios(self, n_draws: int, *, seed: Optional[int] = None, x: Any = None,
                  innovations: str = "parametric") -> MultivariateScenarioResult:
        """n_draws one-step outcomes from the forecast origin.

        parametric: the copula draws mapped through each marginal's density.
        empirical: the same copula probabilities mapped through the empirical
        quantiles of each marginal's standardized residuals.
        """
        if not isinstance(n_draws, (int, np.integer)) or int(n_draws) <= 0:
            raise ValueError("n_draws must be a positive integer")
        if innovations not in {"parametric", "empirical"}:
            raise ValueError("innovations must be 'parametric' or 'empirical'.")
        paths = self._joint_paths(int(n_draws), 1, seed, x, "scenarios")
        mean, variance, correlation = paths["mean"][0, 0], paths["variance"][0, 0], paths["correlation"][0, 0]
        z = paths["innovation"][:, 0]
        if innovations == "empirical":
            z = self._empirical_innovations(z)
        sigma = np.sqrt(variance)
        residuals = z * sigma
        return MultivariateScenarioResult(
            data=mean + residuals, mean=mean, residuals=residuals, residual_variance=variance, innovations=z,
            correlation=correlation, residual_covariance=correlation * np.outer(sigma, sigma),
            innovation_method=innovations, copula_distribution=self.distribution, copula_eta=self._copula_eta(),
            columns=self._columns,
        )

    def _empirical_innovations(self, parametric: NDArray[np.float64]) -> NDArray[np.float64]:
        """Each marginal's copula probability u = F_i(z_i), mapped through the empirical
        quantiles of its standardized residuals (centred and scaled to unit variance)."""
        out = np.empty_like(parametric)
        for i, marginal in enumerate(self._require_univariate_results("scenarios")):
            density = _marginal_density(marginal)
            u, _ = api.distribution(density.density, density.shape, np.ascontiguousarray(parametric[:, i]))
            empirical = np.asarray(marginal.std_resid, dtype=np.float64)
            if empirical.size < 10:
                raise ValueError(f"Series {i} has fewer than 10 finite standardized residuals.")
            out[:, i] = np.quantile((empirical - empirical.mean()) / empirical.std(), u)
        return out


@dataclass(repr=False)
class CCCResult(_CorrelationResultMixin):
    """Result of a CCC estimation: R = Qbar normalized to a correlation matrix
    (`unconditional_corr`). CCC has no estimated correlation parameters."""

    log_likelihood: float
    T: int
    N: int
    Qbar: NDArray[np.float64]
    time_elapsed: float
    fit_info: FitMetadata = field(default_factory=FitMetadata)
    distribution: str = "gaussian"
    univariate_results: Optional[List["EstimationResult"]] = None
    _eps: Optional[NDArray[np.float64]] = field(default=None, repr=False)
    _marginals: Optional[List[api.InnovationDensity]] = field(default=None, repr=False)
    _index: Optional[Any] = field(default=None, repr=False)
    _columns: Optional[List[Any]] = field(default=None, repr=False)
    _Rt_cache: Optional[NDArray[np.float64]] = field(default=None, repr=False)

    @property
    def theta(self) -> NDArray[np.float64]:
        return np.zeros(0, dtype=np.float64)

    @property
    def param_names(self) -> tuple[str, ...]:
        return ()

    @property
    def success(self) -> bool:
        """CCC is computed in closed form."""
        return True

    @property
    def n_iter(self) -> int:
        return 0

    @property
    def average_correlation(self) -> float:
        """The mean of the off-diagonal entries of the correlation matrix."""
        corr = _normalize_correlation(self.Qbar)
        return 1.0 if corr.shape[0] <= 1 else float(np.mean(corr[np.triu_indices_from(corr, k=1)]))

    def _correlation(self) -> tuple["api.CorrelationModel", NDArray[np.float64]]:
        # DCC(1,1) at a = b = 0: Q_t = Qbar for every row.
        return correlation_model(1, 1, "gaussian"), np.zeros(2)

    def summary(self) -> Summary:
        lines = ["=" * 72, f"{'CCC Estimation Results':^72}", "=" * 72,
                 "  Model: CCC", "  Method: Closed-form constant correlation",
                 f"  Obs: {self.T}  Series: {self.N}",
                 f"  Time: {self.time_elapsed:.4f}s",
                 f"  Log-lik: {self.log_likelihood:.4f}  AIC: {self.aic:.4f}  BIC: {self.bic:.4f}  "
                 f"HQIC: {self.hqic:.4f}",
                 f"  Marginals stored: {'Yes' if self.univariate_results is not None else 'No'}",
                 "-" * 72, f"  Average pairwise correlation: {self.average_correlation:.6f}"]
        lines += self._warning_lines()
        lines.append("=" * 72)
        return Summary("\n".join(lines))


@dataclass(repr=False)
class DCCResult(_CorrelationResultMixin):
    """Result of a DCC estimation. `params`, the standard errors and the
    covariance matrices are indexed by the correlation model's parameter names
    (a[1], b[1] and, for the Student-t copula, eta); `fit_info` records the
    optimizer phases, the starts and the inference status as for univariate fits."""

    theta: NDArray[np.float64]
    log_likelihood: float
    p: int
    q: int
    T: int
    N: int
    Qbar: NDArray[np.float64]
    success: bool
    n_iter: int
    time_elapsed: float
    fit_info: FitMetadata = field(default_factory=FitMetadata)
    distribution: str = "gaussian"
    _hessian: Optional[NDArray[np.float64]] = field(default=None, repr=False)
    _opg: Optional[NDArray[np.float64]] = field(default=None, repr=False)
    _cov_matrix: Optional[NDArray[np.float64]] = field(default=None, repr=False)
    _cov_robust: Optional[NDArray[np.float64]] = field(default=None, repr=False)
    univariate_results: Optional[List["EstimationResult"]] = None
    _eps: Optional[NDArray[np.float64]] = field(default=None, repr=False)
    _marginals: Optional[List[api.InnovationDensity]] = field(default=None, repr=False)
    _index: Optional[Any] = field(default=None, repr=False)
    _columns: Optional[List[Any]] = field(default=None, repr=False)
    _Rt_cache: Optional[NDArray[np.float64]] = field(default=None, repr=False)

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(correlation_model(self.p, self.q, self.distribution).parameter_names)

    @property
    def persistence(self) -> float:
        """The sum of the a and b coefficients."""
        return float(np.sum(self.theta[:self.p + self.q]))

    @property
    def shapes(self) -> dict[str, float]:
        """The Student-t copula's eta and nu = 1/eta; empty for the Gaussian copula."""
        model, theta = self._correlation()
        law = model.innovation_density(theta)
        return {**law.named, **law.derived}

    def _correlation(self) -> tuple["api.CorrelationModel", NDArray[np.float64]]:
        return correlation_model(self.p, self.q, self.distribution), np.ascontiguousarray(self.theta)

    def _copula_eta(self) -> Optional[float]:
        return self.shapes.get("eta")

    def summary(self, robust: bool = False) -> Summary:
        """The estimation report; robust=True takes the t-statistics from the sandwich standard errors."""
        model, theta = self._correlation()
        se = self._errors()
        se_r = self._errors(robust=True)
        tests = self._coefficient_tests(robust)
        method = "Student-t copula correlation MLE" if self.distribution == "studentt" else "Gaussian correlation MLE"
        lines = ["=" * 72, f"{'DCC(' + str(self.p) + ',' + str(self.q) + ') Estimation Results':^72}", "=" * 72,
                 f"  Model: DCC({self.p},{self.q})", f"  Method: {method}",
                 f"  Obs: {self.T}  Series: {self.N}  Success: {self.success}",
                 f"  Time: {self.time_elapsed:.4f}s  Iterations: {self.n_iter}",
                 f"  Log-lik: {self.log_likelihood:.4f}  AIC: {self.aic:.4f}  BIC: {self.bic:.4f}  "
                 f"HQIC: {self.hqic:.4f}",
                 f"  Marginals stored: {'Yes' if self.univariate_results is not None else 'No'}",
                 "-" * 72, f"{'Param':<8} {'Estimate':>10} {'MLE SE':>10} {'Rob SE':>10} {'t-stat':>10}", "-" * 72]
        nan = np.full(self.K, np.nan)
        for i, name in enumerate(model.parameter_names):
            t_stat = np.nan if tests is None else tests[i]["statistic"]
            lines.append(f"{name:<8} {self.theta[i]:>10.6f} {(nan if se is None else se)[i]:>10.6f} "
                         f"{(nan if se_r is None else se_r)[i]:>10.6f} {t_stat:>10.2f}")
        for name, value in model.innovation_density(theta).derived.items():
            lines.append(f"  {name}: {value:.6g}")
        lines.append(f"\n  Persistence: {self.persistence:.6f}  Inference: {self.fit_info.inference_status}")
        lines += self._warning_lines()
        lines.append("=" * 72)
        return Summary("\n".join(lines))


def _residual_input(eps: Any) -> NDArray[np.float64]:
    eps = np.ascontiguousarray(eps, dtype=np.float64)
    if eps.ndim != 2:
        raise ValueError("eps must be 2-D (T, N)")
    return eps


class CCC:
    """CCC() - Constant Conditional Correlation baseline / diagnostic model."""

    @property
    def signature(self) -> str:
        return "CCC"

    def fit(
        self,
        returns: Any,
        *,
        univariate_spec: Optional["CompositeSpec"] = None,
        univariate_results: Optional[List["EstimationResult"]] = None,
        univariate_initial_results: Any = None,
        univariate_fit_kwargs: Optional[Dict[str, Any]] = None,
        n_jobs: Optional[int] = None,
        marginal_timeout: Optional[float] = None,
    ) -> CCCResult:
        returns_np, index, columns = _extract_multivariate_input(returns)
        std_resid, marginals = _prepare_univariate_results(
            returns_np, univariate_spec, univariate_results, returns_source=returns,
            initial_results=univariate_initial_results, n_jobs=n_jobs, timeout=marginal_timeout,
            fit_kwargs=univariate_fit_kwargs,
        )
        result = self.fit_from_residuals(std_resid, marginals=[_marginal_density(m) for m in marginals])
        result.univariate_results = marginals
        result._index = None if index is None else index[-result.T:]
        result._columns = columns
        return result

    def fit_from_residuals(
        self, eps: NDArray[np.float64], *, Qbar: Optional[NDArray[np.float64]] = None,
        marginals: Optional[Sequence[api.InnovationDensity]] = None,
    ) -> CCCResult:
        """Fit constant Gaussian copula correlation; omitted marginals are Normal."""
        eps = _residual_input(eps)
        t_count, n_series = eps.shape
        started = time.perf_counter()
        target = None if Qbar is None else np.ascontiguousarray(Qbar, dtype=np.float64)
        jet = api.CorrelationJet(correlation_model(1, 1, "gaussian"), eps, target, _densities(marginals))
        out = jet.theta(np.zeros(2), api.VALUE)
        if out["status"] != "ok":
            raise ValueError(f"The constant correlation likelihood is not available ({out['status']}).")
        return CCCResult(
            log_likelihood=-float(out["value"]), T=t_count, N=n_series, Qbar=np.asarray(jet.target(np.zeros(2))),
            time_elapsed=time.perf_counter() - started, fit_info=FitMetadata(likelihood_n_obs=t_count),
            _eps=eps, _marginals=_densities(marginals),
        )

    def __repr__(self) -> str:
        return self.signature


class DCC:
    """
    DCC(p, q) - Dynamic Conditional Correlation model.

    Parameters
    ----------
    p : int
        Number of ARCH-type lags for correlation dynamics.
    q : int
        Number of GARCH-type lags for correlation dynamics.
    distribution : str
        "gaussian" or "studentt" (the Student-t copula's correlation likelihood).
    """

    def __init__(self, p: int = 1, q: int = 1, distribution: str = "gaussian") -> None:
        if p < 1 or q < 1:
            raise ValueError("DCC requires p >= 1 and q >= 1")
        distribution_key = distribution.lower().replace("-", "").replace("_", "")
        aliases = {"gaussian": "gaussian", "normal": "gaussian", "studentt": "studentt", "t": "studentt"}
        if distribution_key not in aliases:
            raise ValueError("distribution must be 'gaussian' or 'studentt'.")
        self.p = p
        self.q = q
        self.distribution = aliases[distribution_key]

    @property
    def signature(self) -> str:
        suffix = "" if self.distribution == "gaussian" else "+StudentT"
        return f"DCC({self.p},{self.q}){suffix}"

    def fit(
        self,
        returns: Any,
        *,
        univariate_spec: Optional["CompositeSpec"] = None,
        univariate_results: Optional[List["EstimationResult"]] = None,
        univariate_initial_results: Any = None,
        univariate_fit_kwargs: Optional[Dict[str, Any]] = None,
        n_jobs: Optional[int] = None,
        marginal_timeout: Optional[float] = None,
        initial_params: Any = None,
        starts: Any = "auto",
        maxiter: int = 1000,
        accuracy: float = 1e-10,
    ) -> DCCResult:
        """Fit the marginals (or take `univariate_results`), then the correlation
        model on their standardized residuals; the correlation options are those
        of fit_from_residuals."""
        returns_np, index, columns = _extract_multivariate_input(returns)
        std_resid, marginals = _prepare_univariate_results(
            returns_np, univariate_spec, univariate_results, returns_source=returns,
            initial_results=univariate_initial_results, n_jobs=n_jobs, timeout=marginal_timeout,
            fit_kwargs=univariate_fit_kwargs,
        )
        result = self.fit_from_residuals(std_resid, marginals=[_marginal_density(m) for m in marginals],
                                         initial_params=initial_params, starts=starts, maxiter=maxiter,
                                         accuracy=accuracy)
        result.univariate_results = marginals
        result._index = None if index is None else index[-result.T:]
        result._columns = columns
        return result

    def _point(self, model: "api.CorrelationModel", value: Any) -> NDArray[np.float64]:
        """A starting point from an array, a mapping by parameter name or a result of this model."""
        names = list(model.parameter_names)
        if isinstance(value, DCCResult):
            if (value.p, value.q, value.distribution) != (self.p, self.q, self.distribution):
                raise ValueError(f"The result is for {value!r}; this model is {self.signature}.")
            value = value.theta
        if isinstance(value, pd.Series):
            value = value.to_dict()
        if isinstance(value, Mapping):
            unknown = [str(k) for k in value if k not in names]
            missing = [n for n in names if n not in value]
            if unknown or missing:
                raise ValueError(f"Expected the parameters {', '.join(names)}"
                                 + (f"; missing {', '.join(missing)}" if missing else "")
                                 + (f"; unknown {', '.join(unknown)}" if unknown else ""))
            value = [value[n] for n in names]
        theta = np.asarray(value, dtype=np.float64).ravel()
        if theta.size != len(names):
            raise ValueError(f"Expected {len(names)} parameters ({', '.join(names)}), received {theta.size}.")
        return theta

    def fit_from_residuals(
        self,
        eps: NDArray[np.float64],
        *,
        Qbar: Optional[NDArray[np.float64]] = None,
        marginals: Optional[Sequence[api.InnovationDensity]] = None,
        initial_params: Any = None,
        starts: Any = "auto",
        maxiter: int = 1000,
        accuracy: float = 1e-10,
    ) -> DCCResult:
        """Fit a copula on residuals, targeting its scores; omitted marginals are Normal.
        `starts` and `initial_params` are as for univariate fits; `initial_params`
        is an array, a mapping by parameter name or a DCC result of this model."""
        eps = _residual_input(eps)
        p, q, t_count = self.p, self.q, eps.shape[0]
        model = correlation_model(p, q, self.distribution)
        options = api.FitOptions()
        options.maximum_iterations = int(maxiter)
        options.accuracy = float(accuracy)
        if initial_params is not None:
            options.start = [float(v) for v in self._point(model, initial_params)]
        from ._fit import optimizer_record, set_starts
        set_starts(options, starts, model, explicit=initial_params is not None,
                   point=lambda value: self._point(model, value))
        target = None if Qbar is None else np.ascontiguousarray(Qbar, dtype=np.float64)
        started = time.perf_counter()
        r = api.fit_correlation(model, eps, options, target, _densities(marginals))
        elapsed = time.perf_counter() - started
        if not r.estimate_available:
            from ._fit import FitError, failure_message
            raise FitError(failure_message(r.warnings))
        theta = np.array(r.theta)
        jet = api.CorrelationJet(model, eps, target, _densities(marginals))

        def matrix(values: Any) -> Optional[NDArray[np.float64]]:
            return np.array(values) if values.size else None

        return DCCResult(
            theta=theta,
            log_likelihood=float(r.log_likelihood),
            p=p,
            q=q,
            T=t_count,
            N=eps.shape[1],
            Qbar=np.asarray(jet.target(theta)),
            success=bool(r.success),
            n_iter=sum(phase.iterations for phase in r.phases),
            time_elapsed=elapsed,
            fit_info=FitMetadata(**optimizer_record(r, maxiter=int(maxiter), warm_started=initial_params is not None),
                                 warnings=tuple(r.warnings)),
            distribution=self.distribution,
            _hessian=matrix(r.hessian),
            _opg=matrix(r.opg),
            _cov_matrix=matrix(r.covariance),
            _cov_robust=matrix(r.robust_covariance),
            _eps=eps,
            _marginals=_densities(marginals),
        )

    def fit_rolling(
        self,
        returns: Any,
        *,
        window: int,
        step: int = 1,
        expanding: bool = False,
        univariate_spec: Optional["CompositeSpec"] = None,
        initial_result: Optional[DCCResult] = None,
        univariate_fit_kwargs: Optional[Dict[str, Any]] = None,
        n_jobs: Optional[int] = None,
        marginal_timeout: Optional[float] = None,
        maxiter: int = 1000,
    ) -> RollingDCCResult:
        """Fit rolling DCC windows; each window's marginal and correlation fits
        start from the previous window's estimates (`initial_result` for the first)."""
        returns_np, index, _ = _extract_multivariate_input(returns)
        if not isinstance(window, int) or window <= 0:
            raise ValueError("window must be a positive integer.")
        if not isinstance(step, int) or step <= 0:
            raise ValueError("step must be a positive integer.")
        if window > returns_np.shape[0]:
            raise ValueError("window cannot exceed the number of observations.")

        previous = initial_result
        windows = []
        for stop in range(window, returns_np.shape[0] + 1, step):
            start = 0 if expanding else stop - window
            try:
                window_returns = returns.iloc[start:stop]
            except AttributeError:
                window_returns = returns_np[start:stop]
            label = index[stop - 1] if index is not None else stop - 1
            kwargs = None if univariate_fit_kwargs is None else dict(univariate_fit_kwargs)
            if kwargs is not None and kwargs.get("x") is not None:
                kwargs["x"] = _window_rows(kwargs["x"], start, stop)
            fitted = self.fit(
                window_returns,
                univariate_spec=univariate_spec,
                univariate_initial_results=(
                    None if previous is None else previous.univariate_results
                ),
                univariate_fit_kwargs=kwargs,
                n_jobs=n_jobs,
                marginal_timeout=marginal_timeout,
                initial_params=previous,
                maxiter=maxiter,
            )
            windows.append(
                RollingDCCWindow(start=start, stop=stop, label=label, result=fitted)
            )
            previous = fitted
        return RollingDCCResult(tuple(windows))

    def __repr__(self) -> str:
        return self.signature

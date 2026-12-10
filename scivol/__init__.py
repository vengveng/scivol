# scivol/__init__.py
from ._version import __version__

try:
    from . import _scivolapi as _scivolapi
except ModuleNotFoundError:
    raise ImportError(
        "scivol was installed without its compiled library. "
        "Build wheels or run `pip install .` with a C++20 compiler."
    )

from .components import (
    ARMA,
    RegARMA,
    APARCH,
    Component,
    EGARCH,
    GED,
    GARCH,
    GJRGARCH,
    MF2GARCH,
    GeneralizedHyperbolic,
    HAR,
    Hyperbolic,
    Normal,
    NormalInverseGaussian,
    SkewT,
    StudentT,
    VarianceGamma,
)
from .spec import CompositeSpec
from .roles import Role
from ._settings import settings
from .dcc import (
    CCC,
    CCCResult,
    DCC,
    DCCResult,
    MultivariateForecastResult,
    MultivariateScenarioResult,
    MultivariateSimulationResult,
    RollingDCCResult,
    RollingDCCWindow,
)
from .result import EstimationResult, FitMetadata, FixedResult
from ._evaluation import FilteredState, ForecastResult, SimulationResult
from ._bootstrap import BootstrapResult
from .batch import BatchFitFailure, BatchFitResult, FitTimeoutError, RollingFitResult, RollingFitWindow
from ._fit import FitError
from ._distribution import Distribution
from . import stats

__all__: list[str] = [
    "ARMA",
    "RegARMA",
    "APARCH",
    "BatchFitFailure",
    "BatchFitResult",
    "BootstrapResult",
    "Component",
    "Distribution",
    "CompositeSpec",
    "CCC",
    "CCCResult",
    "DCC",
    "DCCResult",
    "EGARCH",
    "EstimationResult",
    "FilteredState",
    "FitError",
    "FitMetadata",
    "FixedResult",
    "ForecastResult",
    "GED",
    "GARCH",
    "GJRGARCH",
    "MF2GARCH",
    "GeneralizedHyperbolic",
    "HAR",
    "Hyperbolic",
    "FitTimeoutError",
    "MultivariateForecastResult",
    "MultivariateScenarioResult",
    "MultivariateSimulationResult",
    "Normal",
    "NormalInverseGaussian",
    "Role",
    "RollingFitResult",
    "RollingFitWindow",
    "RollingDCCResult",
    "RollingDCCWindow",
    "settings",
    "SimulationResult",
    "SkewT",
    "stats",
    "StudentT",
    "VarianceGamma",
    "__version__",
]

from .selection import Auto, Search, GeneralToSpecific, InformationCriterion, ConfidenceSet, SelectionResult

__all__ += ["Auto", "Search", "GeneralToSpecific", "InformationCriterion", "ConfidenceSet", "SelectionResult"]

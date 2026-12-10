# scivol/components/vol.py
"""Volatility components. Each names a native volatility family; the native
model defines its parameters, domain, starts, forecasts and restrictions."""
from __future__ import annotations

from typing import ClassVar, Sequence

from .. import _scivolapi as api
from ..roles import Role
from .base import Component, native_check

STATIONARITY = ("covariance", "integrated", "none")
WINDOWS = ("rolling", "block")


class VolatilityComponent(Component):
    """A variance recursion with p shock lags and q variance lags.

    `stationarity` declares the domain of the recursion: "covariance" (the
    textbook stationary domain, the default), "integrated" (persistence <= 1)
    or "none" (positivity only). The native family decides which it admits.

    Variance regressors come with the data, fit(y, x={"volatility": Z}): each
    column z adds delta * z_t to the intercept of the recursion's state (h_t,
    log h_t for EGARCH, sigma_t^delta for APARCH). Except in EGARCH, the
    regressors must be nonnegative and their coefficients are >= 0.
    """

    role = Role.VOLATILITY
    kind: ClassVar[str]   # the native VolatilityKind
    label: ClassVar[str]  # the name in signatures

    def __init__(self, p: int = 1, q: int = 1, stationarity: str = "covariance"):
        if any(type(order) is not int or order < 0 for order in (p, q)):
            raise ValueError(f"{self.label} orders must be non-negative integers.")
        if stationarity not in STATIONARITY:
            raise ValueError(f"{self.label} stationarity must be one of {', '.join(map(repr, STATIONARITY))}.")
        self.p, self.q, self.stationarity = p, q, stationarity
        native_check(self)

    @classmethod
    def up_to(cls, p: int, q: int, stationarity: str = "covariance"):
        """Declare a maximal generator; native restrictions supply descendants."""
        return cls(p, q, stationarity)

    @property
    def signature(self) -> str:
        suffix = "" if self.stationarity == "covariance" else f",{self.stationarity}"
        return f"{self.label}({self.p},{self.q}{suffix})"

    def declare(self, native: api.ModelSpec, regressors: Sequence[str]) -> None:
        native.volatility = getattr(api.VolatilityKind, self.kind)
        native.p, native.q = self.p, self.q
        native.stationarity = getattr(api.Stationarity, self.stationarity)
        native.variance_exog = list(regressors)


class GARCH(VolatilityComponent):
    """GARCH(p, q): h_t = omega + delta' z_t + sum alpha_i e_{t-i}^2 + sum beta_j h_{t-j}."""

    kind, label = "garch", "GARCH"


class GJRGARCH(VolatilityComponent):
    """GJR-GARCH(p, q): GARCH with leverage terms gamma_i e_{t-i}^2 1(e_{t-i} < 0)."""

    kind, label = "gjr", "GJR-GARCH"


class EGARCH(VolatilityComponent):
    """EGARCH(p, q) in the log variance:

        log h_t = omega + sum alpha_i (|z_{t-i}| - E|z|) + sum gamma_i z_{t-i} + sum beta_j log h_{t-j}.
    """

    kind, label = "egarch", "EGARCH"


class APARCH(VolatilityComponent):
    """APARCH(p, q) in sigma^delta:

        sigma_t^delta = omega + sum alpha_i (|e_{t-i}| - gamma_i e_{t-i})^delta + sum beta_j sigma_{t-j}^delta.
    """

    kind, label = "aparch", "APARCH"


class MF2GARCH(VolatilityComponent):
    """MF2-GARCH (Conrad and Engle 2025): a short-term and a long-term component,

        sigma2_t = g_t tau_t,
        g_t   = 1 - phi + (alpha + gamma 1(e_{t-1} < 0)) e_{t-1}^2 / tau_{t-1} + beta g_{t-1},
        tau_t = lambda0 + lambda1 V_{t-1} + lambda2 tau_{t-1},   V_{t-1} = mean of e_{t-j}^2 / g_{t-j}, j = 1..m,

    with phi = alpha + E[z^2 1(z < 0)] gamma + beta, so that E[g] = 1. The
    window is the last m rows ("rolling", the paper's MF2-GARCH-rw-m) or
    non-overlapping blocks of m rows over which tau is constant ("block").
    Variance regressors add to lambda0. `stationarity` "covariance" requires
    the returns to be covariance stationary (persistence Gamma < 1), "none"
    only the components' own conditions.
    """

    kind, label = "mf2", "MF2-GARCH"

    def __init__(self, m: int = 63, window: str = "rolling", stationarity: str = "covariance"):
        if type(m) is not int or m < 1:
            raise ValueError(f"{self.label} window length m must be a positive integer.")
        if window not in WINDOWS:
            raise ValueError(f"{self.label} window must be one of {', '.join(map(repr, WINDOWS))}.")
        self.m, self.window = m, window
        super().__init__(1, 1, stationarity)

    @classmethod
    def up_to(cls, *args, **kwargs):
        raise TypeError(f"{cls.label} has fixed orders; list MF2GARCH(m) itself in a search.")

    @property
    def signature(self) -> str:
        settings = [str(self.m)]
        if self.window != "rolling":
            settings.append(self.window)
        if self.stationarity != "covariance":
            settings.append(self.stationarity)
        return f"{self.label}({','.join(settings)})"

    def declare(self, native: api.ModelSpec, regressors: Sequence[str]) -> None:
        super().declare(native, regressors)
        native.window = self.m
        native.window_kind = getattr(api.Window, self.window)

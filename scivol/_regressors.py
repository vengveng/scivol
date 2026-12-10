"""Exogenous regressors: where they go and what they are called.

`x` is one block of regressors, or a mapping from layer ("mean", "volatility")
to a block. A bare block goes to the mean, or to the variance recursion of a
model without a mean. A block is a DataFrame (its columns name the
regressors), a named Series, or an array (columns named x[1], x[2], ... in the
mean and z[1], z[2], ... in the variance). The regressors' names are the names
of their coefficients. A specification fitted to data takes every column it is
given; a model whose regressors are already named (a fitted model, or a
candidate from a search) takes its columns by name, or an array of exactly its
width in order. Natively a model's x holds the mean's columns, then the
variance's.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from .roles import Role

LAYERS = ("mean", "volatility")


@dataclass(frozen=True, slots=True)
class Regressors:
    """Regressor rows (rows x columns, C-contiguous float64) and their names."""

    values: NDArray[np.float64]
    names: tuple[str, ...]
    named: bool  # names came with the data (a DataFrame or a named Series)

    def rows(self, start: int, stop: Optional[int] = None) -> "Regressors":
        return Regressors(np.ascontiguousarray(self.values[start:stop]), self.names, self.named)

    def select(self, names: Sequence[str]) -> Optional[NDArray[np.float64]]:
        """The columns `names`, in that order; an unnamed block of exactly that
        width is taken in order."""
        names = tuple(names)
        if not names:
            return None
        missing = [name for name in names if name not in self.names]
        if not missing:
            index = [self.names.index(name) for name in names]
            return np.ascontiguousarray(self.values[:, index])
        if not self.named and len(self.names) == len(names):
            return self.values
        raise ValueError(f"x has no column {', '.join(missing)}; the model's regressors are {', '.join(names)}, "
                         f"and x has {', '.join(self.names)}.")


def default_names(columns: int, prefix: str = "x") -> tuple[str, ...]:
    return tuple(f"{prefix}[{i}]" for i in range(1, columns + 1))


PREFIX = {"mean": "x", "volatility": "z"}


def block(x: Any, rows: Optional[int] = None, prefix: str = "x") -> Optional[Regressors]:
    """One block of regressors with its names, checked to be finite with `rows` rows."""
    if x is None or isinstance(x, Regressors):
        out = x
    else:
        columns = getattr(x, "columns", None)
        if columns is not None:  # a DataFrame
            names, named = tuple(str(c) for c in columns), True
            values = np.asarray(x.to_numpy(), dtype=np.float64)
        else:
            values = np.asarray(x, dtype=np.float64)
            if values.ndim == 1:
                values = values[:, None]
            if values.ndim != 2:
                raise ValueError("Regressors must be a 1-D or 2-D array, a Series or a DataFrame.")
            series_name = getattr(x, "name", None) if hasattr(x, "index") else None
            named = series_name is not None
            names = (str(series_name),) if named else default_names(values.shape[1], prefix)
        if len(set(names)) != len(names):
            raise ValueError(f"Regressor names must be distinct; x has columns {', '.join(names)}.")
        if not np.isfinite(values).all():
            raise ValueError("Regressors contain NaN or infinite values")
        out = Regressors(np.ascontiguousarray(values), names, named)
    if out is not None and rows is not None and out.values.shape[0] != rows:
        raise ValueError(f"Regressors must have the same number of rows as the data. Got {out.values.shape[0]} "
                         f"and {rows}.")
    return out


def check_aligned(data: Any, x: Any) -> None:
    """Rows are matched by position, so a pandas y and a pandas x block must
    share one index; reindex x to y's index first."""
    index = getattr(data, "index", None)
    if index is None:
        return
    for layer, part in layers(x).items():
        other = getattr(part, "index", None)
        if other is not None and not other.equals(index):
            where = "x" if layer is None else f"x['{layer}']"
            raise ValueError(f"{where} and the data have different indexes; rows are matched by position, "
                             f"so align them first (for example x.reindex(y.index)).")


def layers(x: Any) -> dict[str, Any]:
    """`x` by layer: a mapping's entries, checked, or {None: x} for a bare block."""
    if x is None:
        return {}
    if isinstance(x, Mapping):
        unknown = [str(k) for k in x if k not in LAYERS]
        if unknown:
            raise ValueError(f"x names unknown layers {', '.join(unknown)}; the layers are 'mean' and 'volatility'.")
        return {k: v for k, v in x.items() if v is not None}
    return {None: x}


@dataclass(frozen=True, slots=True)
class Routed:
    """A specification's regressors by layer, before a model has named them."""

    mean: Optional[Regressors] = None
    volatility: Optional[Regressors] = None

    def names(self) -> dict[str, tuple[str, ...]]:
        """Each layer's regressor names, the keys of native_spec's `regressors`."""
        return {layer: part.names for layer, part in self.parts()}

    def parts(self) -> list[tuple[str, Regressors]]:
        return [(layer, part) for layer, part in (("mean", self.mean), ("volatility", self.volatility))
                if part is not None]

    def combined(self) -> Optional[Regressors]:
        """Every column in the native order (the mean's, then the variance's)."""
        parts = [part for _, part in self.parts()]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        names = parts[0].names + parts[1].names
        return Regressors(np.ascontiguousarray(np.hstack([part.values for part in parts])), names,
                          all(part.named for part in parts))


def route(spec: Any, x: Any, rows: Optional[int] = None) -> Routed:
    """`x` by layer for a specification whose regressors are not yet named: a
    bare block goes to the mean, or to the variance recursion without a mean."""
    entries = layers(x)
    if not entries:
        return Routed()
    has = {"mean": spec.get_component(Role.MEAN) is not None,
           "volatility": spec.get_component(Role.VOLATILITY) is not None}
    if None in entries:
        layer = "mean" if has["mean"] else "volatility" if has["volatility"] else None
        if layer is None:
            raise ValueError(f"x was passed, but {spec} has no component that takes regressors; add a mean such as "
                             "ARMA(0, 0) or a variance recursion such as GARCH(1, 1).")
        entries = {layer: entries[None]}
    if "mean" in entries and not has["mean"]:
        raise ValueError(f"x has mean regressors, but {spec} has no mean; add one such as ARMA(0, 0).")
    if "volatility" in entries and not has["volatility"]:
        raise ValueError(f"x has variance regressors, but {spec} has constant variance; add a variance recursion "
                         "such as GARCH(1, 1).")
    out = Routed(*(block(entries.get(layer), rows, PREFIX[layer]) for layer in LAYERS))
    if out.mean is not None and out.volatility is not None:
        shared = [name for name in out.mean.names if name in out.volatility.names]
        if shared:
            raise ValueError(f"the regressor names {', '.join(shared)} appear in both the mean and the variance; "
                             "a name is one coefficient, so rename one layer's columns (for example "
                             "Z.add_prefix('h.')).")
    return out


def model_columns(definition: Any, x: Any, rows: int, *, purpose: str) -> Optional[NDArray[np.float64]]:
    """The columns a named model takes from `x` (native order: the mean's, then
    the variance's): from each layer's block by name, or from one bare block
    holding them all. None for a model without regressors."""
    layer_names = {"mean": tuple(definition.mean.exog), "volatility": tuple(definition.variance_exog)}
    every = layer_names["mean"] + layer_names["volatility"]
    if not every:
        return None
    entries = layers(x)
    need = f"{purpose} need the regressors {', '.join(every)}"
    if not entries:
        raise ValueError(f"{need}: x with shape ({rows}, {len(every)}).")
    if None in entries:
        return block(entries[None], rows).select(every)
    parts = []
    for layer, names in layer_names.items():
        if not names:
            continue
        given = block(entries.get(layer), rows, PREFIX[layer])
        if given is None:
            raise ValueError(f"{need}; x has no '{layer}' block for {', '.join(names)}.")
        parts.append(given.select(names))
    return np.ascontiguousarray(np.hstack(parts))


def rows(x: Any, start: int, stop: int) -> Any:
    """Rows start..stop of `x` in whatever form it was given."""
    if x is None:
        return None
    if isinstance(x, Mapping):
        return {k: rows(v, start, stop) for k, v in x.items()}
    if isinstance(x, Regressors):
        return x.rows(start, stop)
    if hasattr(x, "iloc"):
        return x.iloc[start:stop]
    return np.asarray(x)[start:stop]


def length(x: Any) -> Optional[int]:
    """The number of rows of `x` (of each layer, which must agree)."""
    if x is None:
        return None
    if isinstance(x, Mapping):
        counts = {length(v) for v in x.values() if v is not None}
        if len(counts) > 1:
            raise ValueError("Each layer's regressors must have the same number of rows.")
        return counts.pop() if counts else None
    if isinstance(x, Regressors):
        return x.values.shape[0]
    return len(x)


def by_layer(definition: Any, values: NDArray[np.float64]) -> dict[str, Regressors]:
    """A named model's columns (native order) as the mapping `x` that routes
    each layer's columns back to it."""
    mean = len(definition.mean.exog)
    out = {}
    for layer, names, part in (("mean", tuple(definition.mean.exog), values[:, :mean]),
                               ("volatility", tuple(definition.variance_exog), values[:, mean:])):
        if names:
            out[layer] = Regressors(np.ascontiguousarray(part), names, True)
    return out

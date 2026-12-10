"""Model search on the native restriction graph and one comparison sample."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import product
import time
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import _scivolapi as api
from ._summary import Summary
from ._fit import (_COORDINATES, PreparedSample, fit_record, native_spec, present_fit,
                   spec_from_native)
from ._regressors import LAYERS, PREFIX, Regressors, Routed, block, check_aligned, layers
from ._validation import validate_data, validate_hold_back, workers as resolve_workers
from .components import ARMA, APARCH, EGARCH, GJRGARCH, Normal, SkewT
from .result import EstimationResult
from .roles import Role
from .spec import CompositeSpec


def _level(value: float, name: str) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} must lie strictly between zero and one")


@dataclass(frozen=True)
class InformationCriterion:
    """Rank a declared search by AIC, BIC or HQIC; declare adequacy explicitly."""
    name: str = "bic"
    adequacy: bool | None = None
    max_fits: int = 1000  # a ranking needs the whole search fitted
    diagnostic_level: float = 0.01

    def __post_init__(self):
        if self.name not in ("aic", "bic", "hqic"):
            raise ValueError("information criterion must be 'aic', 'bic' or 'hqic'")
        if self.adequacy is not None and type(self.adequacy) is not bool:
            raise TypeError("adequacy must be True or False")
        _validate_budget(self.max_fits)
        _level(self.diagnostic_level, "diagnostic_level")


@dataclass(frozen=True)
class GeneralToSpecific:
    reduction_level: float = 0.01
    encompassing_level: float = 0.01
    diagnostic_level: float = 0.01
    prefer: str = "fewest_parameters"
    tie_break: InformationCriterion = field(default_factory=InformationCriterion)
    max_fits: int = 256
    max_mean_order: int = 5

    def __post_init__(self):
        for name in ("reduction_level", "encompassing_level", "diagnostic_level"):
            _level(getattr(self, name), name)
        if self.prefer not in ("fewest_parameters", "information_criterion"):
            raise ValueError("prefer must be 'fewest_parameters' or 'information_criterion'")
        if not isinstance(self.tie_break, InformationCriterion):
            raise TypeError("tie_break must be an InformationCriterion")
        _validate_budget(self.max_fits)
        _validate_mean_cap(self.max_mean_order)


@dataclass(frozen=True)
class ConfidenceSet:
    reduction: GeneralToSpecific | InformationCriterion = field(default_factory=GeneralToSpecific)
    holdout: float = 0.2
    confidence: float = 0.90
    loss: str = "log_score"
    refit_every: int = 20
    bootstrap_draws: int = 4999
    seed: int | None = None

    def __post_init__(self):
        _level(self.holdout, "holdout")
        _level(self.confidence, "confidence")
        if self.loss not in ("log_score", "qlike"):
            raise ValueError("loss must be 'log_score' or 'qlike'")
        for name in ("refit_every", "bootstrap_draws"):
            _validate_budget(getattr(self, name), name)
        if not isinstance(self.reduction, (GeneralToSpecific, InformationCriterion)):
            raise TypeError("reduction must be GeneralToSpecific or InformationCriterion")


def _validate_budget(value, name="max_fits"):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_mean_cap(value):
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError("max_mean_order must be an integer between 1 and 8")


@dataclass
class Candidate:
    key: tuple
    model: api.Model
    specification: CompositeSpec
    fit: api.FitResult | None = None
    diagnostics: dict = field(default_factory=dict)
    failure_reason: str | None = None
    encompassing: dict = field(default_factory=dict)
    elapsed: float = 0.0
    warm_started: bool = False
    free: bool = False

    def __getstate__(self):
        state = dict(self.__dict__)
        if state["fit"] is not None:
            state["fit"] = fit_record(state["fit"])
        return state

    @property
    def adequate(self):
        return self.certified and self.diagnostics.get("status") == "adequate"

    @property
    def certified(self):
        return self.fit is not None and self.fit.success

    @property
    def information_criteria(self):
        if self.fit is None or not self.fit.estimate_available:
            return dict.fromkeys(("aic", "bic", "hqic"), np.inf)
        return dict(zip(("aic", "bic", "hqic"), api.information_criteria(
            self.fit.log_likelihood, self.model.dimension, self.fit.scored)))


@dataclass
class SelectionResult:
    selected: EstimationResult | None = None
    selected_model: CompositeSpec | None = None
    terminals: tuple[Candidate, ...] = ()
    paths: tuple[tuple[tuple, ...], ...] = ()
    tests: list[dict] = field(default_factory=list)
    candidates: tuple[Candidate, ...] = ()
    confidence_set: tuple[Candidate, ...] = ()
    status: str = "no_adequate_model"
    search_complete: bool = True
    frontier: tuple[tuple, ...] = ()
    fit_counts: dict = field(default_factory=dict)
    predictive: dict = field(default_factory=dict)
    widenings: list[dict] = field(default_factory=list)

    def table(self):
        """Candidate rows as a pandas DataFrame, or records without pandas."""
        terminals = {c.key for c in self.terminals}
        confidence = {c.key for c in self.confidence_set}
        rows = [dict(model=str(c.specification), parameters=c.model.dimension,
                     log_likelihood=None if c.fit is None else c.fit.log_likelihood,
                     **c.information_criteria, success=c.certified,
                     adequacy=c.diagnostics.get("status", "not_evaluated"),
                     terminal=c.key in terminals, confidence_set=c.key in confidence,
                     failure_reason=c.failure_reason) for c in self.candidates]
        try:
            import pandas as pd
        except ImportError:
            return rows
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        choice = str(self.selected_model) if self.selected_model is not None else "none"
        return f"SelectionResult({self.status}, selected={choice}, {len(self.candidates)} candidates)"

    def summary(self) -> Summary:
        choice = str(self.selected_model) if self.selected_model is not None else "none"
        widening = ""
        for record in self.widenings:
            probability = (f"p={record['p_value']:.4g}" if np.isfinite(record['p_value'])
                           else f"log(p)={record['log_p_value']:.4g}")
            action = "Mean widened" if record['completed'] else "Mean widening pending"
            widening += f"\n{action} to AR({record['order']}): {record['triggering_test']} {probability}"
        return Summary(f"Selection: {self.status}; selected: {choice}\n"
                       f"Search complete: {self.search_complete}; terminals: {len(self.terminals)}; "
                       f"optimizer invocations: {self.fit_counts.get('optimizer_invocations', 0)}{widening}")


def admitted(definition: api.ModelSpec) -> bool:
    """Whether the native model accepts the definition."""
    try:
        api.Model(definition)
    except ValueError:
        return False
    return True


class Search:
    """Declare maximal component generators and their native downward closure.

    `constant_variance` adds the constant-variance candidates; by default (None)
    it adds those the model admits: not with variance regressors, nor with the
    variance in the mean."""
    def __init__(self, *, mean=None, volatility=None, density=None,
                 constant_variance=None, closure=True):
        self.mean = tuple([None] if mean is None else mean)
        self.volatility = tuple([] if volatility is None else volatility)
        self.density = tuple([Normal()] if density is None else density)
        if type(closure) is not bool or (constant_variance is not None and type(constant_variance) is not bool):
            raise TypeError("closure must be bool and constant_variance a bool or None")
        self.constant_variance, self.closure = constant_variance, closure
        for parts, role in ((self.mean, Role.MEAN), (self.volatility, Role.VOLATILITY),
                            (self.density, Role.DENSITY)):
            for part in parts:
                if part is None and role == Role.MEAN:
                    continue
                if getattr(part, "role", None) != role:
                    raise TypeError(f"search components must have role {role.name}")
        if not self.mean or not self.density or (not self.volatility and constant_variance is False):
            raise ValueError("search must declare at least one candidate")

    def fit(self, y, x=None, *, procedure=None, method="mle", n_jobs=None,
            hold_back=0, coordinates="automatic", maxiter=1000, accuracy=1e-10):
        procedure = GeneralToSpecific() if procedure is None else procedure
        if not isinstance(procedure, (GeneralToSpecific, InformationCriterion, ConfidenceSet)):
            raise TypeError("procedure must be GeneralToSpecific, InformationCriterion or ConfidenceSet")
        if method not in ("mle", "qmle"):
            raise ValueError("method must be 'mle' or 'qmle'")
        reduction = procedure.reduction if isinstance(procedure, ConfidenceSet) else procedure
        if isinstance(reduction, GeneralToSpecific) and method == "qmle":
            raise ValueError("GeneralToSpecific requires MLE; QMLE LR calibration is unavailable")
        if isinstance(reduction, InformationCriterion) and reduction.adequacy is None:
            raise ValueError("standalone InformationCriterion requires explicit adequacy=True or adequacy=False")
        if coordinates not in _COORDINATES:
            raise ValueError("coordinates must be 'automatic', 'z' or 'theta'")
        workers = resolve_workers(n_jobs)
        check_aligned(y, x)
        index, name = None, None
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError("Search.fit selects a model for one series; pass one column")
            y = y.iloc[:, 0]
        if isinstance(y, pd.Series):
            index, name = y.index, y.name
        y = np.ascontiguousarray(validate_data(np.asarray(y)))
        entries = layers(x)
        has_mean = any(mean is not None for mean in self.mean)
        if None in entries:  # a bare block goes to the mean, or to the variance without mean candidates
            entries = {"mean" if has_mean or not self.volatility else "volatility": entries[None]}
        if "mean" in entries and not has_mean:
            raise ValueError("x was passed, but the search has no mean candidates to take the regressors.")
        if "volatility" in entries and (self.constant_variance or not self.volatility):
            raise ValueError("constant variance takes no regressors; search without constant_variance to use "
                             "variance regressors.")
        x = Routed(*(block(entries.get(layer), len(y), PREFIX[layer]) for layer in LAYERS))
        if x.mean is not None and x.volatility is not None:
            shared = [name for name in x.mean.names if name in x.volatility.names]
            if shared:
                raise ValueError(f"the regressor names {', '.join(shared)} appear in both the mean and the "
                                 "variance; rename one layer's columns.")
        layers_ = x.names()
        x = x.combined()
        options = dict(method=method, coordinates=coordinates, maxiter=maxiter, accuracy=accuracy, hold_back=hold_back)
        if isinstance(procedure, ConfidenceSet):
            result = self._predict(y, x, procedure, workers, hold_back, options, layers_)
        else:
            engine = _Reduction(self, y, x, reduction, workers, hold_back, options, layers_)
            result = engine.run()
            engine.deploy(result)
        if result.selected is not None and index is not None:  # the selected fit keeps the series' index
            result.selected._index = index[result.selected.fit_info.effective_hold_back or 0:]
            result.selected._name = name
        return result

    def _definitions(self, regressors):
        # Constant variance takes no variance regressors; by default it is left
        # out with them, and wherever the model does not admit it.
        constant = self.constant_variance if self.constant_variance is not None else not regressors.get("volatility")
        volatilities = self.volatility + ((None,) if constant else ())
        definitions = []
        for mean, vol, density in product(self.mean, volatilities, self.density):
            definition = native_spec(CompositeSpec(*[part for part in (mean, vol, density) if part is not None]),
                                     regressors)
            if vol is None and self.constant_variance is None and not admitted(definition):
                continue
            definitions.append(definition)
        return definitions

    def _predict(self, y, x, procedure, workers, hold_back, options, layers_):
        first = int(len(y)*(1-procedure.holdout))
        if len(y)-first < 500:
            raise ValueError("ConfidenceSet requires at least 500 holdout observations")
        engine = _Reduction(self, y[:first], None if x is None else x.rows(0, first),
                            procedure.reduction, workers, hold_back, options, layers_)
        result = engine.run()
        frozen = result.terminals
        if not frozen:
            return result
        def predict(candidate):
            counts = dict(optimizer_invocations=0, warm_started_fits=0, predictive_refits=0)
            try:
                losses = self._predict_candidate(candidate, y, x, first, procedure, options, counts, engine.plan)
                return losses, counts, None
            except (ValueError, RuntimeError) as exc:
                return None, counts, str(exc)

        columns, failed = [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(predict, frozen))
        for candidate, (losses, counts, error) in zip(frozen, outputs):
            for name, count in counts.items():
                result.fit_counts[name] = result.fit_counts.get(name, 0) + count
            if error:
                failed.append((candidate.key, error))
            else:
                columns.append(losses)
        if failed:
            result.status = "predictive_fit_failed"
            result.predictive = dict(failures=failed)
            return result
        losses = np.ascontiguousarray(np.column_stack(columns))
        length = api.mcs_block_length(len(losses))
        uniforms = np.random.Generator(np.random.PCG64(procedure.seed)).random(
            (procedure.bootstrap_draws, (len(losses)+length-1)//length))
        mcs = api.model_confidence_set(losses, uniforms, length, 1-procedure.confidence, "R")
        result.confidence_set = tuple(frozen[i] for i in mcs["included"])
        result.predictive = dict(losses=losses, holdout_start=first, block_length=length,
                                 bootstrap="circular", statistic="R", seed=procedure.seed,
                                 confidence=procedure.confidence, **mcs)
        result.status = "predictive_confidence_set"
        if result.confidence_set:
            chosen = min(result.confidence_set, key=lambda c: (c.model.dimension, c.information_criteria["bic"], c.key))
            result.selected_model = chosen.specification
            result.selected = chosen.specification.fit(y, x=x, initial_params=np.array(chosen.fit.theta), **options)
            result.fit_counts["full_sample_refits"] += 1
            result.fit_counts["optimizer_invocations"] += 1
            result.fit_counts["warm_started_fits"] += 1
            if not result.selected.success:
                result.status = "full_sample_refit_uncertified"
        return result

    @staticmethod
    def _predict_candidate(candidate, y, x, first, procedure, options, counts, training_plan):
        losses = []
        theta = np.array(candidate.fit.theta)
        # Freeze the training initialization. Each block filters observed returns
        # through its own origin; future observations enter no earlier forecast.
        for start in range(first, len(y), procedure.refit_every):
            stop = min(start+procedure.refit_every, len(y))
            if start != first:
                train = api.ComparisonPlan(y[:start], training_plan.first_scored,
                                          None if x is None else x.values[:start], training_plan.names,
                                          variance_seed=training_plan.variance_seed)
                counts["predictive_refits"] = counts.get("predictive_refits", 0) + 1
                counts["optimizer_invocations"] += 1
                counts["warm_started_fits"] += 1
                fitted = api.fit(candidate.model, train, _options(options, theta))
                if not fitted.success:
                    raise RuntimeError("uncertified predictive refit")
                theta = np.array(fitted.theta)
            plan = api.ComparisonPlan(y[:stop], training_plan.first_scored,
                                      None if x is None else x.values[:stop], training_plan.names,
                                      variance_seed=training_plan.variance_seed)
            values = api.predictive_losses(api.Jet(candidate.model, plan), theta, procedure.loss)
            losses.extend(values[start-training_plan.first_scored:stop-training_plan.first_scored])
        return np.array(losses)


class Auto:
    """AR(1)+intercept x {GJR, EGARCH, APARCH}(1,1) x SkewT, plus constant variance.

    `procedure` is GeneralToSpecific(max_mean_order=max_mean_order) by
    default; an InformationCriterion ranks the same search instead (it does
    not widen the mean, so max_mean_order then has no effect)."""
    def __init__(self, *, max_mean_order: int = 5, procedure=None):
        _validate_mean_cap(max_mean_order)
        if procedure is not None and not isinstance(procedure, (GeneralToSpecific, InformationCriterion)):
            raise TypeError("Auto's procedure must be GeneralToSpecific or InformationCriterion")
        if isinstance(procedure, InformationCriterion) and procedure.adequacy is None:
            raise ValueError("InformationCriterion needs adequacy=True or adequacy=False")
        self.max_mean_order = max_mean_order
        self.procedure = procedure

    def fit(self, y, x=None, **options):
        procedure = self.procedure or GeneralToSpecific(max_mean_order=self.max_mean_order)
        return Search(mean=[ARMA.up_to(1)], volatility=[GJRGARCH.up_to(1, 1),
                      EGARCH.up_to(1, 1), APARCH.up_to(1, 1)], density=[SkewT()]).fit(
                          y, x, procedure=procedure, **options)


def _options(values, start=None):
    options = api.FitOptions()
    options.estimator = api.Estimator.mle if values["method"] == "mle" else api.Estimator.qmle
    options.coordinates = _COORDINATES[values["coordinates"]]
    options.maximum_iterations = values["maxiter"]
    options.accuracy = values["accuracy"]
    if start is not None:
        options.start = np.asarray(start).tolist()
    return options


class _Reduction:
    def __init__(self, search, y: NDArray[np.float64], x: "Regressors | None",
                 procedure, workers: int, hold_back: int, options: dict, layers_: dict):
        self.search, self.y, self.x, self.layers = search, y, x, layers_
        self.procedure, self.workers, self.options = procedure, workers, options
        self.nodes, self.edges = {}, {}
        self.hold_back = validate_hold_back(hold_back)
        self._declare(search)
        self.counts = dict(optimizer_invocations=0, unique_fits=0, free_children=0,
                           warm_started_fits=0, parent_refits=0, full_sample_refits=0,
                           mean_widening_fits=0)
        self.tests, self.frontier = [], set()
        self.widenings, self.widening_status = [], None
        self.deployment_reserve = 0
        self.visited, self.terminals, self.accepted = set(), set(), {}
        self.refitted = set()  # (parent, child) pairs whose embedded child has seeded a parent refit
        self.started = time.perf_counter()

    def _declare(self, search):
        declared = []
        for definition in search._definitions(self.layers):
            model = api.Model(definition)
            declared.append(model.key)
            self._compile(model)
        self.parents = {key: [] for key in self.nodes}
        for parent, edges in self.edges.items():
            for restriction, child in edges:
                self.parents[child].append((parent, restriction))
        self.allowed = set(self.nodes) if search.closure else set(declared)
        descendants = {child for key in declared for child in self._reachable(key)}
        self.roots = tuple(sorted(set(declared)-descendants))
        first = max(self.hold_back, *(self.nodes[k].model.spec.mean.conditioning for k in declared))
        self.plan = api.ComparisonPlan(self.y, first, None if self.x is None else self.x.values,
                                       None if self.x is None else list(self.x.names))
        self.first = first

    def _compile(self, model):
        key = model.key
        if key in self.nodes:
            return
        self.nodes[key] = Candidate(key, model, spec_from_native(model.spec))
        self.edges[key] = []
        for restriction in model.restrictions():
            child = api.Model(restriction.child)
            self.edges[key].append((restriction, child.key))
            self._compile(child)
        self.edges[key].sort(key=lambda item: (item[1], item[0].name))

    def _reachable(self, key):
        seen, queue = set(), list(self.edges[key])
        while queue:
            r, child = queue.pop()
            if child in seen:
                continue
            seen.add(child)
            yield child
            queue.extend(self.edges[child])

    def _permitted_edges(self, key, prefix=None):
        for edge, child in self.edges[key]:
            restriction = edge if prefix is None else prefix.then(edge)
            if child in self.allowed:
                yield restriction, child
            else:
                yield from self._permitted_edges(child, restriction)

    def run(self):
        needs_adequacy = isinstance(self.procedure, GeneralToSpecific) or self.procedure.adequacy
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            self.pool = pool
            if isinstance(self.procedure, InformationCriterion):
                self._fit_nodes([(k, None, None) for k in sorted(self.allowed)], needs_adequacy)
                eligible = [k for k in self.allowed if self.nodes[k].certified
                            and (not needs_adequacy or self.nodes[k].adequate)]
                self.terminals.update(eligible)
            else:
                self._fit_nodes([(k, None, None) for k in self.roots], True)
                self._widen_rejected_means()
                while True:
                    retries = self.counts["parent_refits"]
                    self.visited.clear()
                    self.terminals.clear()
                    self.accepted.clear()
                    for root in self.roots:
                        if self.nodes[root].adequate:
                            self._reduce(root, root, None)
                    if self.counts["parent_refits"] == retries:
                        break
                    for record in self.tests:
                        if record["decision"] == "accepted":
                            record["decision"] = "superseded_parent_refit"
                            record["failure_reason"] = "Rechecking the graph after a parent refit"

        available = [self.nodes[k] for k in self.allowed if self.nodes[k].fit is not None
                     or self.nodes[k].failure_reason]
        terminals = tuple(sorted((self.nodes[k] for k in self.terminals if self.nodes[k].certified
                                  and (not needs_adequacy or self.nodes[k].adequate)), key=self._rank))
        reached = set(self.roots)
        for children in self.accepted.values():
            reached.update(children)
        if isinstance(self.procedure, InformationCriterion):
            reached = self.allowed
        adequate = [c for c in available if c.key in reached and c.certified
                    and (not needs_adequacy or c.adequate)]
        choices = terminals or tuple(sorted(adequate, key=self._rank))
        result = SelectionResult(terminals=terminals, tests=self.tests,
                                 candidates=tuple(sorted(available, key=lambda c: c.key)),
                                 paths=self._paths(), search_complete=not self.frontier,
                                 frontier=tuple(sorted(self.frontier)), fit_counts=self.counts,
                                 widenings=self.widenings)
        if choices:
            result.selected_model = choices[0].specification
            result.status = "selected" if result.search_complete else "budget_exhausted"
        elif self.frontier:
            result.status = "budget_exhausted"
        elif self.widening_status:
            result.status = self.widening_status
        elif any(c.diagnostics.get("status") == "adequacy_unresolved" for c in available):
            result.status = "adequacy_unresolved"
        return result

    def _widen_rejected_means(self):
        while not self.frontier:
            roots = [self.nodes[k] for k in self.roots]
            diagnosed = [c for c in roots if c.certified]
            # Uncertified fits supply no diagnostic evidence. Every diagnosed
            # root must reject, each with a Holm rejection of the mean check.
            if not diagnosed or any(c.diagnostics.get("status") != "rejected" for c in diagnosed):
                return
            triggers = [dict(root=c.key, test=t['name'], p_value=t['p_value'],
                             log_p_value=t['log_p_value'], status=t['status'])
                        for c in diagnosed for t in c.diagnostics['checks']
                        if t['name'].startswith('residual_ljung_box[') and t['holm_reject']]
            # Widen only when every diagnosed root fails the mean check: a root
            # rejected for volatility or density alone is not cured by more lags.
            if {t['root'] for t in triggers} != {c.key for c in diagnosed}:
                return
            means = tuple(None if m is None else m.widen(self.procedure.max_mean_order)
                          for m in self.search.mean)
            if all(m is None for m in means):
                orders = [m.autoregressive_order for m in self.search.mean if m is not None]
                self.widening_status = ("mean_order_cap_reached" if any(
                    p is not None and p >= self.procedure.max_mean_order for p in orders)
                    else "mean_widening_unavailable")
                return
            means = tuple(new if new is not None else old for new, old in zip(means, self.search.mean))
            trigger = min(triggers, key=lambda t: t['log_p_value'])
            self.widenings.append(dict(order=max(m.autoregressive_order for m in means
                                                if m is not None and m.autoregressive_order is not None),
                                       triggering_test=trigger['test'], p_value=trigger['p_value'],
                                       log_p_value=trigger['log_p_value'],
                                       triggers=triggers))
            self.search = Search(mean=means, volatility=self.search.volatility, density=self.search.density,
                                 constant_variance=self.search.constant_variance, closure=self.search.closure)
            # Widening changes conditioning. All descendants must be fitted on
            # the new common plan; old likelihoods cannot be used for LR tests.
            self.nodes = {k: Candidate(k, c.model, c.specification) for k, c in self.nodes.items()}
            self._declare(self.search)
            self.deployment_reserve = 0
            before = self.counts['optimizer_invocations']
            self._fit_nodes([(k, None, None) for k in self.roots], True)
            fitted = self.counts['optimizer_invocations'] - before
            self.counts['mean_widening_fits'] += fitted
            self.widenings[-1].update(fit_count=fitted, completed=not self.frontier)

    def _rank(self, candidate):
        ic = self.procedure if isinstance(self.procedure, InformationCriterion) else self.procedure.tie_break
        criterion = candidate.information_criteria[ic.name]
        if isinstance(self.procedure, GeneralToSpecific) and self.procedure.prefer == "fewest_parameters":
            return candidate.model.dimension, criterion, candidate.key
        return criterion, candidate.key

    def _fit_nodes(self, requests, diagnostics):
        jobs, seen, dimension = [], set(), None
        for key, parent, restriction in sorted(requests, key=lambda r: (-self.nodes[r[0]].model.dimension, r[0])):
            next_dimension = self.nodes[key].model.dimension
            if dimension != next_dimension:
                self._complete_fits(jobs, diagnostics)
                jobs = []
                dimension = next_dimension
            node = self.nodes[key]
            if node.fit is not None or node.failure_reason or key in seen:
                continue
            seen.add(key)
            start = None
            if parent is not None:
                source = self.nodes[parent]
                reuse = self._reuse_child(key, parent, restriction)
                if reuse is not None:
                    reserve = max(self.deployment_reserve, int(node.model.spec.mean.conditioning != self.first))
                    if self.counts["optimizer_invocations"] + reserve > self.procedure.max_fits:
                        self.frontier.add(key)
                        continue
                    self.deployment_reserve = reserve
                    self.frontier.discard(key)
                    node.fit, node.free = reuse, True
                    self.counts["free_children"] += 1
                    self._diagnose(node, diagnostics)
                    continue
                start = restriction.warm_start(np.array(source.fit.theta))
            reserve = max(self.deployment_reserve, int(node.model.spec.mean.conditioning != self.first))
            if self.counts["optimizer_invocations"] + 1 + reserve > self.procedure.max_fits:
                self.frontier.add(key)
                continue
            self.deployment_reserve = reserve
            self.frontier.discard(key)
            self.counts["optimizer_invocations"] += 1
            self.counts["unique_fits"] += 1
            self.counts["warm_started_fits"] += start is not None
            node.warm_started = start is not None
            jobs.append((node, _options(self.options, start)))
        self._complete_fits(jobs, diagnostics)

    def _reuse_child(self, key, parent, restriction):
        # Different paths may have already fitted a parent exactly on this face.
        # Higher-dimensional siblings are completed before scheduling this node.
        sources = [(parent, restriction)] + self.parents[key]
        seen = set()
        for source_key, edge in sources:
            if source_key in seen:
                continue
            seen.add(source_key)
            source = self.nodes[source_key]
            if not source.certified:
                continue
            reuse = api.restrict_fit(source.model, source.fit, edge, self.plan)
            if reuse.status == api.RestrictFitStatus.reused:
                return reuse.result
        return None

    def _complete_fits(self, jobs, diagnostics):
        # Each worker fits and diagnoses its own node; native calls release the GIL.
        list(self.pool.map(lambda job: self._fit_one(job, diagnostics), jobs))

    def _fit_one(self, job, diagnostics):
        node, options = job
        started = time.perf_counter()
        try:
            node.fit, node.failure_reason = api.fit(node.model, self.plan, options), None
        except (ValueError, RuntimeError) as exc:
            node.fit, node.failure_reason = None, str(exc)
        node.elapsed = time.perf_counter()-started
        self._diagnose(node, diagnostics)

    def _diagnose(self, node, required):
        if not node.certified:
            node.diagnostics = dict(status="uncertified")
            return
        if required:
            try:
                node.diagnostics = api.selection_diagnostics(api.Jet(node.model, self.plan),
                    np.array(node.fit.theta), self.procedure.diagnostic_level, node.fit.estimator)
            except (ValueError, RuntimeError) as exc:
                node.diagnostics = dict(status="adequacy_unresolved", reason=str(exc))
        else:
            node.diagnostics = dict(status="disabled")
        node.encompassing = node.diagnostics.pop("encompassing", {})

    def _reduce(self, root, key, joint):
        state = root, key
        if state in self.visited:
            return
        self.visited.add(state)
        edges = list(self._permitted_edges(key))
        requests = [(child, key, r) for r, child in edges
                    if r.identification != api.Identification.unidentified_under_null]
        self._fit_nodes(requests, True)
        accepted = []
        pending = False
        for restriction, child in edges:
            if restriction.identification == api.Identification.unidentified_under_null:
                self.tests.append(self._record(key, child, restriction, "unsupported", restriction.condition))
                continue
            if child in self.frontier:
                pending = True
                self.tests.append(self._record(key, child, restriction, "budget_exhausted", "fit budget exhausted"))
                continue
            record = self._test(key, child, restriction, self.procedure.reduction_level)
            self.tests.append(record)
            if record["decision"] != "not_rejected":
                continue
            node = self.nodes[child]
            if not node.adequate:
                record["decision"] = "child_inadequate"
                record["failure_reason"] = node.diagnostics.get("status")
                continue
            combined = restriction if joint is None else joint.then(restriction)
            backtest = self._test(root, child, combined, self.procedure.encompassing_level)
            backtest["purpose"] = "gum_backtest"
            self.tests.append(backtest)
            node.encompassing[root] = backtest["decision"]
            if backtest["decision"] == "not_rejected":
                record["decision"] = "accepted"
                accepted.append((record["p_value"], child, combined))
            else:
                record["decision"] = "encompassing_failed"
                record["failure_reason"] = backtest["failure_reason"] or backtest["decision"]
        self.accepted[state] = tuple(child for _, child, _ in sorted(accepted, key=lambda a: (-a[0], a[1])))
        if not accepted and not pending:
            self.terminals.add(key)
        for _, child, combined in sorted(accepted, key=lambda a: (-a[0], a[1])):
            self._reduce(root, child, combined)

    def _record(self, parent, child, restriction, decision, reason=None):
        p, c = self.nodes[parent], self.nodes[child]
        return dict(parent=parent, child=child, restriction=restriction.name,
                    parent_log_likelihood=None if p.fit is None else p.fit.log_likelihood,
                    child_log_likelihood=None if c.fit is None else c.fit.log_likelihood,
                    statistic=None, law=None, weights=(), p_value=None,
                    level=self.procedure.reduction_level, decision=decision,
                    failure_reason=reason, diagnostics=c.diagnostics,
                    assumptions=restriction.condition, purpose="reduction")

    def _test(self, parent, child, restriction, level):
        p, c = self.nodes[parent], self.nodes[child]
        record = self._record(parent, child, restriction, "unresolved")
        record["level"] = level
        if not p.certified or not c.certified:
            record["failure_reason"] = "both fits must pass the first-order check"
            return record
        theta = restriction.embed(np.array(c.fit.theta))
        if theta is None:
            record["failure_reason"] = "Child cannot be embedded in parent domain"
            return record
        test = api.restriction_test(p.model, c.model, restriction, p.fit, c.fit,
                                    self.plan, level)
        # A child above its parent: refit the parent once from the embedded child,
        # keeping the refit only if it raises the parent's likelihood, so the
        # parent improves strictly and the recheck of the graph terminates.
        if (test.status == api.LRStatus.negative_statistic and (parent, child) not in self.refitted
                and self.counts["optimizer_invocations"] + self.deployment_reserve < self.procedure.max_fits):
            self.refitted.add((parent, child))
            self.counts["optimizer_invocations"] += 1
            self.counts["warm_started_fits"] += 1
            refit = api.fit(p.model, self.plan, _options(self.options, theta))
            if refit.success and refit.log_likelihood > p.fit.log_likelihood:
                self.counts["parent_refits"] += 1
                p.fit = refit
                self._diagnose(p, True)
                test = api.restriction_test(p.model, c.model, restriction, p.fit, c.fit,
                                            self.plan, level)
        if test.status == api.LRStatus.negative_statistic and self.counts["optimizer_invocations"] + self.deployment_reserve >= self.procedure.max_fits:
            self.frontier.add(parent)
        record.update(statistic=test.statistic, law=test.law.name,
                      weights=tuple(test.weights), p_value=test.p_value if np.isfinite(test.p_value) else None,
                      interior_df=test.interior_df, numerical_error=test.numerical_error,
                      parent_log_likelihood=p.fit.log_likelihood,
                      failure_reason=None if test.status == api.LRStatus.ok else test.message,
                      decision=("not_rejected" if test.p_value > level else "rejected")
                      if test.status == api.LRStatus.ok else test.status.name)
        return record

    def _paths(self):
        paths = []
        def walk(root, key, path):
            children = self.accepted.get((root, key), ())
            if not children:
                paths.append(path)
            for child in children:
                walk(root, child, path+(child,))
        for root in self.roots:
            if self.nodes[root].fit is not None:
                walk(root, root, (root,))
        return tuple(paths)

    def deploy(self, result):
        if result.selected_model is None:
            return
        node = next(c for c in result.candidates if c.specification is result.selected_model)
        # Identical full-sample plan fits use the ordinary result presenter.
        # Otherwise deployment is an explicit normal full-sample refit.
        if node.model.spec.mean.conditioning == self.first:
            x = None if self.x is None else self.x.select(node.model.spec.regressors)
            sample = PreparedSample(node.model.spec, self.y, x, 0, self.first, len(self.y), 1.0)
            result.selected = present_fit(node.specification, sample, node.fit,
                maxiter=self.options["maxiter"], warm_started=node.warm_started, elapsed=node.elapsed)
        else:
            result.selected = node.specification.fit(self.y, x=self.x,
                initial_params=np.array(node.fit.theta), **self.options)
            self.counts["full_sample_refits"] += 1
            self.counts["warm_started_fits"] += 1
            self.counts["optimizer_invocations"] += 1
        if not result.selected.success:
            result.status = "full_sample_refit_uncertified"

"""RRL: a relational rule learner (sequential covering over a bottom-up built feature bank).

Idea
----
RRL turns concept learning into *propositional rule learning* over class expressions that are evaluated without any
reasoner call:

1. The knowledge base is read once into a graph (:class:`KBGraph`): for every named individual its (inferred) classes,
   its object-property successors and its data-property values. Extensions of expressions are then plain boolean
   vectors over the individuals.
2. A **feature bank** (:func:`build_feature_bank`) is grown bottom-up to a bounded depth: atomic classes, boolean and
   numeric data restrictions (thresholds taken from the training examples), and ``∃ r.F`` / ``∃ r⁻.F`` for every
   feature ``F`` of the previous level (``⊤`` included). Features with an identical extension are merged, and the
   shortest expression is kept. A feature is a *vector over all individuals*, so a feature of a training example and
   of a test example is exactly what the reasoner will compute for the expression.
3. Rules, i.e. conjunctions of features and complements of features, are learnt by FOIL-style sequential covering
   (:func:`learn_rules`). The hypothesis is the union of the rules.
4. The rule-learning hyper-parameters (maximal rule length, minimal precision, minimal support) are selected by an
   inner cross-validation on the training examples. The preference for short, precise rules whose parameters
   generalise on held-out folds is what is meant to make the hypothesis generalise better than a search that only
   maximises the training score.

Nothing here queries the reasoner while learning (only while the graph is built, once per knowledge base), so ``fit``
stays within a few seconds also for knowledge bases with ten thousands of individuals.
"""
import itertools
import logging
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from owlapy.class_expression import (OWLClass, OWLClassExpression, OWLDataSomeValuesFrom, OWLObjectIntersectionOf,
                                     OWLObjectSomeValuesFrom, OWLObjectUnionOf)
from owlapy.owl_literal import OWLLiteral
from owlapy.utils import OWLDataOneOf
from owlapy.owl_datatype import OWLDatatype
from owlapy.vocab import OWLFacet
from owlapy.class_expression.restriction import OWLDatatypeRestriction, OWLFacetRestriction

from ontolearn.knowledge_base import KnowledgeBase
from ontolearn.learning_problem import PosNegLPStandard
from ontolearn.utils.static_funcs import concept_len

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------------------------------
# The knowledge base as a graph with vector semantics
# ---------------------------------------------------------------------------------------------------------------------
class KBGraph:
    """A knowledge base read into numpy arrays, so that class expressions can be evaluated as boolean vectors.

    Attributes:
        individuals: all named individuals, in a fixed (sorted by IRI) order; the position is the node id.
        index: individual -> node id.
        class_ext: atomic class (``Thing`` excluded) -> boolean vector over the nodes (includes sub-class members, as
            the reasoner of the knowledge base reports them).
        edges: object property (and its inverse) -> (sources, targets) integer arrays.
        data_values: data property -> (node ids, python values, datatype), one row per assertion.
    """

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.individuals = sorted(kb.individuals(), key=lambda i: i.str)
        self.index = {i: k for k, i in enumerate(self.individuals)}
        n = len(self.individuals)
        self.n = n
        self.class_ext: Dict[OWLClass, np.ndarray] = {}
        thing = kb.generator.thing
        for c in sorted(kb.get_concepts(), key=lambda c: c.str):
            if c == thing:
                continue
            ext = np.zeros(n, dtype=bool)
            for i in kb.individuals(c):
                k = self.index.get(i)
                if k is not None:
                    ext[k] = True
            if 0 < ext.sum() < n:
                self.class_ext[c] = ext
        self.edges: Dict = {}
        for p in sorted(kb.get_object_properties(), key=lambda p: p.str):
            src, dst = [], []
            for i, k in self.index.items():
                for j in kb.get_object_property_values(i, p):
                    t = self.index.get(j)
                    if t is not None:
                        src.append(k)
                        dst.append(t)
            if src:
                s, d = np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)
                self.edges[p] = (s, d)
                self.edges[p.get_inverse_property()] = (d, s)
        self.data_values: Dict = {}
        for dp in sorted(kb.get_data_properties(), key=lambda p: p.str):
            ids, vals = [], []
            for i, k in self.index.items():
                for lit in kb.get_data_property_values(i, dp):
                    ids.append(k)
                    vals.append(lit)
            if ids:
                self.data_values[dp] = (np.array(ids, dtype=np.int64), vals)

    def exists(self, prop, filler_ext: Optional[np.ndarray]) -> np.ndarray:
        """Extension of ``∃ prop.F`` where F has the extension `filler_ext` (``None`` stands for ⊤)."""
        out = np.zeros(self.n, dtype=bool)
        s, d = self.edges[prop]
        out[s if filler_ext is None else s[filler_ext[d]]] = True
        return out


class Feature:
    """A class expression together with its extension (boolean vector over all individuals) and its length."""
    __slots__ = ("expr", "ext", "length")

    def __init__(self, expr: OWLClassExpression, ext: np.ndarray, length: int):
        self.expr, self.ext, self.length = expr, ext, length


def _numeric_features(graph: KBGraph, example_ids: np.ndarray, max_cuts: int) -> List[Feature]:
    """Data-property features: ``∃ p.{true}``, ``∃ p.{false}`` and numeric ``∃ p.xsd:T[≥ v]`` / ``[≤ v]``.

    The thresholds ``v`` are quantiles of the values that the training examples themselves have (labels unused).
    """
    feats: List[Feature] = []
    is_example = np.zeros(graph.n, dtype=bool)
    is_example[example_ids] = True
    for dp, (ids, lits) in graph.data_values.items():
        first = lits[0]
        if first.is_boolean():
            for flag in (True, False):
                ext = np.zeros(graph.n, dtype=bool)
                for k, lit in zip(ids, lits):
                    if lit.parse_boolean() == flag:
                        ext[k] = True
                if 0 < ext.sum() < graph.n:
                    expr = OWLDataSomeValuesFrom(dp, OWLDataOneOf([OWLLiteral(flag)]))
                    feats.append(Feature(expr, ext, 3))
        elif first.is_integer() or first.is_double():
            try:
                values = np.array([lit.to_python() for lit in lits], dtype=float)
            except (TypeError, ValueError):
                continue
            dtype: OWLDatatype = first.get_datatype()
            mine = is_example[ids]
            if not mine.any():
                continue
            distinct = np.unique(values[mine])
            if len(distinct) < 2:
                continue
            if len(distinct) > max_cuts:
                distinct = np.unique(np.quantile(distinct, np.linspace(0, 1, max_cuts + 2)[1:-1], method="nearest"))
            for v in distinct:
                py = int(v) if first.is_integer() else float(v)
                lit = OWLLiteral(py)
                for facet, op in ((OWLFacet.MIN_INCLUSIVE, np.greater_equal), (OWLFacet.MAX_INCLUSIVE, np.less_equal)):
                    ext = np.zeros(graph.n, dtype=bool)
                    ext[ids[op(values, v)]] = True
                    if 0 < ext.sum() < graph.n:
                        expr = OWLDataSomeValuesFrom(dp, OWLDatatypeRestriction(dtype, [OWLFacetRestriction(facet, lit)]))
                        feats.append(Feature(expr, ext, 3))
    return feats


def build_feature_bank(graph: KBGraph, example_ids: np.ndarray, max_depth: int = 3, max_features: int = 6000,
                       max_cuts: int = 12, deadline: Optional[float] = None) -> List[Feature]:
    """Grow the bank of class-expression features bottom-up to nesting depth `max_depth`.

    Level 0: atomic classes and data-property restrictions. Level k: ``∃ r.F`` and ``∃ r⁻.F`` for every ``F`` created
    at level k-1 and ``⊤`` (at level 1). Features with an equal extension over *all* individuals are merged (the first,
    i.e. the shortest, is kept). Stops at `max_features` or at the `deadline` (``time.time()`` value).
    """
    seen = set()
    bank: List[Feature] = []

    def add(feat: Feature, level_list: List[Feature]) -> None:
        key = np.packbits(feat.ext).tobytes()
        if key in seen or len(bank) >= max_features:
            return
        seen.add(key)
        bank.append(feat)
        level_list.append(feat)

    level: List[Feature] = []
    for c, ext in graph.class_ext.items():
        add(Feature(c, ext, 1), level)
    for f in _numeric_features(graph, example_ids, max_cuts):
        add(f, level)
    thing = graph.kb.generator.thing
    for depth in range(1, max_depth + 1):
        nxt: List[Feature] = []
        sources = ([None] if depth == 1 else []) + level
        for prop in graph.edges:
            for f in sources:
                if deadline is not None and time.time() > deadline:
                    return bank
                filler = thing if f is None else f.expr
                ext = graph.exists(prop, None if f is None else f.ext)
                if 0 < ext.sum() < graph.n:
                    add(Feature(OWLObjectSomeValuesFrom(prop, filler), ext, 2 + (1 if f is None else f.length)), nxt)
        level = nxt
        if not level:
            break
    return bank


# ---------------------------------------------------------------------------------------------------------------------
# Propositional rule learning on the example rows
# ---------------------------------------------------------------------------------------------------------------------
Rule = Tuple[int, ...]  # literal ids: j < F means feature j holds, j >= F means feature j-F does not hold


def _foil_gain(tp: np.ndarray, fp: np.ndarray, p0: float, n0: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = tp * (np.log2(tp / (tp + fp)) - np.log2(p0 / (p0 + n0)))
    return np.where(tp > 0, gain, -np.inf)


def learn_rules(L: np.ndarray, y: np.ndarray, lengths: np.ndarray, max_lits: int, min_precision: float,
                min_support: int, max_rules: int = 12) -> List[Rule]:
    """Sequential covering with FOIL gain.

    :param L: boolean literal matrix, rows = examples, columns = literals (features then their complements)
    :param y: boolean labels
    :param lengths: expression length of every literal (tie-break: shorter wins)
    :return: rules (tuples of literal ids); the hypothesis is their union
    """
    Lf = L.astype(np.float32)
    pos_rem = y.copy()
    neg = ~y
    rules: List[Rule] = []
    tie = lengths * 1e-6 + np.arange(L.shape[1]) * 1e-12
    while pos_rem.any() and len(rules) < max_rules:
        cov = np.ones(len(y), dtype=bool)
        rule: List[int] = []
        while len(rule) < max_lits:
            cp = cov & pos_rem
            cn = cov & neg
            p0, n0 = float(cp.sum()), float(cn.sum())
            if p0 == 0:
                break
            tp = Lf[cp].sum(0)
            fp = Lf[cn].sum(0)
            gain = _foil_gain(tp, fp, p0, n0) - tie
            gain = np.where(tp >= min(min_support, p0), gain, -np.inf)
            for j in rule:
                gain[j] = -np.inf
            j = int(np.argmax(gain))
            if not np.isfinite(gain[j]) or gain[j] <= 0:
                break
            rule.append(j)
            cov &= L[:, j]
            if not (cov & neg).any():
                break
        if not rule:
            break
        tp_all = float((cov & pos_rem).sum())
        fp_all = float((cov & neg).sum())
        if tp_all < min_support or tp_all / (tp_all + fp_all) < min_precision:
            break
        rules.append(tuple(rule))
        pos_rem &= ~cov
    return rules


def rules_cover(L: np.ndarray, rules: Sequence[Rule]) -> np.ndarray:
    """Boolean vector: which rows of `L` are covered by the union of `rules`."""
    out = np.zeros(L.shape[0], dtype=bool)
    for r in rules:
        m = np.ones(L.shape[0], dtype=bool)
        for j in r:
            m &= L[:, j]
        out |= m
    return out


def f1(pred: np.ndarray, y: np.ndarray) -> float:
    """F1 of the boolean prediction `pred` for the boolean labels `y` (0 if nothing is correctly retrieved)."""
    tp = float((pred & y).sum())
    if tp == 0:
        return 0.0
    return 2 * tp / (float(pred.sum()) + float(y.sum()))


def prune_union(L: np.ndarray, y: np.ndarray, rules: List[Rule]) -> List[Rule]:
    """Drop every rule whose removal does not lower the training F1 (checked from the last learnt rule backwards)."""
    rules = list(rules)
    for k in reversed(range(len(rules))):
        if len(rules) > 1:
            rest = rules[:k] + rules[k + 1:]
            if f1(rules_cover(L, rest), y) >= f1(rules_cover(L, rules), y) - 1e-12:
                rules = rest
    return rules


# ---------------------------------------------------------------------------------------------------------------------
# The learner
# ---------------------------------------------------------------------------------------------------------------------
class RRL:
    """Relational Rule Learner: sequential covering over a bottom-up feature bank, tuned by inner cross-validation.

    Args:
        knowledge_base: a :class:`ontolearn.knowledge_base.KnowledgeBase`.
        max_depth: maximal nesting depth of the existential restrictions in a feature.
        max_features: cap on the size of the feature bank.
        max_cuts: maximal number of numeric thresholds per data property.
        inner_folds: number of folds of the inner cross-validation that selects the rule-learning parameters.
        select_tolerance: parameter settings within this F1 of the best cross-validated one are tied (see ``fit``).
        noise_free_f1: best cross-validated F1 from which the data are treated as noise free (see ``fit``).
        inner_repeats: how many times the inner cross-validation is repeated with different fold assignments.
        param_grid: iterable of ``(max_lits, min_precision, min_support)`` triples; ``None`` for the default grid.
        max_runtime: seconds per ``fit`` (the work is bounded by it; the best parameters found so far are used).
        random_state: seed of the inner fold assignment.
    """

    DEFAULT_GRID = tuple(itertools.product((1, 2, 3, 5), (1.0, 0.9, 0.75), (1, 2, 3)))

    def __init__(self, knowledge_base: KnowledgeBase, max_depth: int = 3, max_features: int = 6000, max_cuts: int = 12,
                 inner_folds: int = 5, inner_repeats: int = 3, select_tolerance: float = 0.01, noise_free_f1: float = 0.0, param_grid: Optional[Sequence[Tuple[int, float, int]]] = None,
                 max_runtime: Optional[float] = 10, random_state: int = 1, verbose: int = 0):
        assert isinstance(knowledge_base, KnowledgeBase), "knowledge_base must be a KnowledgeBase"
        self.knowledge_base = knowledge_base
        self.max_depth = max_depth
        self.max_features = max_features
        self.max_cuts = max_cuts
        self.inner_folds = inner_folds
        self.inner_repeats = inner_repeats
        self.select_tolerance = select_tolerance
        self.noise_free_f1 = noise_free_f1
        self.param_grid = tuple(param_grid) if param_grid is not None else self.DEFAULT_GRID
        self.max_runtime = max_runtime
        self.random_state = random_state
        self.verbose = verbose
        self._graph: Optional[KBGraph] = None
        self.rules: List[OWLClassExpression] = []
        self.hypothesis: Optional[OWLClassExpression] = None
        self.best_params: Optional[Tuple[int, float, int]] = None

    @property
    def graph(self) -> KBGraph:
        """The knowledge base as a graph (built once, label-free, reused by every ``fit``)."""
        if self._graph is None:
            self._graph = KBGraph(self.knowledge_base)
        return self._graph

    def _inner_folds(self, y: np.ndarray, repeat: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Stratified (train_idx, valid_idx) pairs; fewer folds if a class is too small."""
        rng = np.random.RandomState(self.random_state + repeat)
        k = max(2, min(self.inner_folds, int(y.sum()), int((~y).sum())))
        fold = np.empty(len(y), dtype=int)
        for cls in (True, False):
            idx = np.flatnonzero(y == cls)
            rng.shuffle(idx)
            fold[idx] = np.arange(len(idx)) % k
        return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(k)]

    def fit(self, learning_problem: PosNegLPStandard, max_runtime: Optional[float] = None):
        """Learn a hypothesis for the learning problem; returns ``self``."""
        assert isinstance(learning_problem, PosNegLPStandard), "learning_problem must be a PosNegLPStandard"
        start = time.time()
        budget = max_runtime if max_runtime is not None else self.max_runtime
        if max_runtime is not None:
            self.max_runtime = max_runtime
        deadline = None if budget is None else start + 0.9 * budget
        graph = self.graph
        thing, nothing = self.knowledge_base.generator.thing, self.knowledge_base.generator.nothing
        # sorted: the example order must not depend on the hash seed (set iteration order), the inner folds follow it
        pos = sorted((i for i in learning_problem.pos if i in graph.index), key=lambda i: i.str)
        neg = sorted((i for i in learning_problem.neg if i in graph.index), key=lambda i: i.str)
        if not pos or not neg:
            self.rules = [thing if pos else nothing]
            self.hypothesis = self.rules[0]
            return self
        ids = np.array([graph.index[i] for i in pos + neg])
        y = np.array([True] * len(pos) + [False] * len(neg))

        # (1) feature bank; keep one (the shortest) per distinct behaviour on the examples, drop constant ones
        fb_deadline = None if deadline is None else start + 0.45 * budget
        bank = build_feature_bank(graph, ids, self.max_depth, self.max_features, self.max_cuts, fb_deadline)
        M = np.stack([f.ext[ids] for f in bank], axis=1) if bank else np.zeros((len(ids), 0), dtype=bool)
        keep, seen = [], set()
        for j in range(M.shape[1]):
            col = M[:, j]
            if col.all() or not col.any():
                continue
            key = np.packbits(col).tobytes()
            key_c = np.packbits(~col).tobytes()
            if key in seen or key_c in seen:
                continue
            seen.add(key)
            keep.append(j)
        if not keep:
            self.rules = [thing]
            self.hypothesis = thing
            return self
        features = [bank[j] for j in keep]
        M = M[:, keep]
        F = M.shape[1]
        L = np.concatenate([M, ~M], axis=1)
        lengths = np.array([f.length for f in features] * 2, dtype=float)
        lengths[F:] += 1  # the complement costs one more symbol

        # (2) parameters by inner cross-validation
        folds = [fold for r in range(self.inner_repeats) for fold in self._inner_folds(y, r)]
        results = []
        for params in self.param_grid:
            if deadline is not None and time.time() > deadline and results:
                break
            max_lits, min_prec, min_sup = params
            scores = []
            for tr, va in folds:
                rules = learn_rules(L[tr], y[tr], lengths, max_lits, min_prec, min_sup)
                scores.append(f1(rules_cover(L[va], rules), y[va]) if rules else 0.0)
            results.append((float(np.mean(scores)), params))
        # Every parameter setting within `select_tolerance` of the best cross-validated F1 is equally good as far as
        # the data can tell. If the best cross-validated F1 is at least `noise_free_f1` the data look noise free and the
        # most exact setting wins (highest precision, smallest support threshold, then fewest literals); otherwise the
        # simplest one wins (fewest literals, then the largest support, then the highest precision).
        top = max(score for score, _ in results)
        near = [params for score, params in results if score >= top - self.select_tolerance]
        if top >= self.noise_free_f1:
            best = min(near, key=lambda q: (-q[1], q[2], q[0]))
        else:  # noisy data: the simplest rules that do as well, supported by many examples
            best = min(near, key=lambda q: (q[0], -q[2], -q[1]))
        self.best_params = best

        # (3) final rules on all examples
        rules = learn_rules(L, y, lengths, *best)
        rules = prune_union(L, y, rules) if rules else rules
        self.rules = [self._rule_expression(r, features, F) for r in rules] or [nothing]
        self.hypothesis = self.rules[0] if len(self.rules) == 1 else OWLObjectUnionOf(self.rules)
        if self.verbose:
            logger.info("RRL: params=%s, %d features, %d rules, %.2fs", best, F, len(rules), time.time() - start)
        return self

    @staticmethod
    def _rule_expression(rule: Rule, features: List[Feature], F: int) -> OWLClassExpression:
        lits = [features[j].expr if j < F else features[j - F].expr.get_object_complement_of() for j in rule]
        return lits[0] if len(lits) == 1 else OWLObjectIntersectionOf(lits)

    def best_hypotheses(self, n: int = 1):
        """The learnt class expression (union of the rules); with ``n > 1`` also the single rules."""
        if n == 1:
            return self.hypothesis
        return [self.hypothesis] + self.rules[:n - 1]

    def best_hypothesis(self) -> OWLClassExpression:
        """The learnt class expression."""
        return self.hypothesis

    def hypothesis_length(self) -> int:
        """Length (``concept_len``) of the learnt expression."""
        return concept_len(self.hypothesis)

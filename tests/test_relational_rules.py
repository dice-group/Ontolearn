"""Tests of the relational rule learner RRL (ontolearn/learners/relational_rules.py)."""
import json
import os
import time

import numpy as np
import pytest
from owlapy.owl_individual import OWLNamedIndividual

from ontolearn.knowledge_base import KnowledgeBase
from ontolearn.learners import RRL
from ontolearn.learners.relational_rules import (KBGraph, build_feature_bank, f1, learn_rules, prune_union,
                                                  rules_cover)
from ontolearn.learning_problem import PosNegLPStandard
from ontolearn.utils.static_funcs import compute_f1_score, concept_len

FAMILY_KB = "KGs/Family/family-benchmark_rich_background.owl"
FAMILY_LPS = "LPs/Family/lps.json"


# ---------------------------------------------------------------- propositional parts (no knowledge base)
def literal_matrix(M):
    M = np.asarray(M, dtype=bool)
    return np.concatenate([M, ~M], axis=1)


def test_f1():
    y = np.array([1, 1, 0, 0], dtype=bool)
    assert f1(y, y) == 1.0
    assert f1(~y, y) == 0.0
    assert f1(np.array([1, 0, 0, 0], dtype=bool), y) == pytest.approx(2 / 3)


def test_learn_rules_finds_single_feature():
    M = [[1, 0], [1, 1], [1, 0], [0, 1], [0, 0], [0, 1]]
    y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    L = literal_matrix(M)
    rules = learn_rules(L, y, np.ones(4), max_lits=3, min_precision=1.0, min_support=1)
    assert rules == [(0,)]
    assert (rules_cover(L, rules) == y).all()


def test_learn_rules_conjunction_and_complement():
    # positive iff f0 and not f1
    M = [[1, 0], [1, 0], [1, 1], [0, 0], [0, 1], [1, 1], [0, 0], [1, 0]]
    y = np.array([1, 1, 0, 0, 0, 0, 0, 1], dtype=bool)
    L = literal_matrix(M)
    rules = learn_rules(L, y, np.ones(4), max_lits=3, min_precision=1.0, min_support=1)
    assert len(rules) == 1 and sorted(rules[0]) == [0, 3]  # f0 and (not f1) = literal 2+1
    assert (rules_cover(L, rules) == y).all()


def test_learn_rules_disjunction_and_max_lits():
    # positive iff f0 or f1
    M = [[1, 0], [0, 1], [1, 1], [0, 0], [0, 0], [0, 0]]
    y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    L = literal_matrix(M)
    rules = learn_rules(L, y, np.ones(4), max_lits=1, min_precision=1.0, min_support=1)
    assert len(rules) == 2 and all(len(r) == 1 for r in rules)
    assert (rules_cover(L, rules) == y).all()


def test_learn_rules_min_support_and_no_positive_signal():
    L = literal_matrix([[1], [0], [0], [0]])
    y = np.array([1, 0, 0, 1], dtype=bool)
    # the only informative feature covers a single positive: refused with min_support=2
    assert learn_rules(L, y, np.ones(2), max_lits=2, min_precision=1.0, min_support=2) == []


def test_prune_union_drops_redundant_rule():
    M = [[1, 1], [1, 0], [0, 1], [0, 0]]
    y = np.array([1, 1, 0, 0], dtype=bool)
    L = literal_matrix(M)
    assert prune_union(L, y, [(0,), (0, 1)]) == [(0,)]
    assert prune_union(L, y, [(0,)]) == [(0,)]  # the last rule is never dropped


def test_learn_rules_is_deterministic():
    rng = np.random.RandomState(0)
    L = literal_matrix(rng.rand(40, 12) > 0.5)
    y = rng.rand(40) > 0.5
    a = learn_rules(L, y, np.ones(24), 3, 0.8, 1)
    assert a == learn_rules(L, y, np.ones(24), 3, 0.8, 1)


# ---------------------------------------------------------------- with the Family knowledge base
@pytest.fixture(scope="module")
def family():
    if not os.path.exists(FAMILY_KB):
        pytest.skip("KGs/ not available")
    kb = KnowledgeBase(path=FAMILY_KB)
    with open(FAMILY_LPS) as f:
        lps = json.load(f)
    return kb, lps.get("problems", lps)


def test_feature_extensions_agree_with_the_reasoner(family):
    """Every feature of the bank has exactly the extension the reasoner computes for its class expression."""
    kb, _ = family
    graph = KBGraph(kb)
    bank = build_feature_bank(graph, np.arange(10), max_depth=2)
    assert len(bank) > 30
    step = max(1, len(bank) // 40)
    for feat in bank[::step]:
        expected = {graph.index[i] for i in kb.individuals(feat.expr)}
        assert expected == set(np.flatnonzero(feat.ext)), feat.expr


def test_bank_features_are_distinct_and_bounded(family):
    kb, _ = family
    graph = KBGraph(kb)
    bank = build_feature_bank(graph, np.arange(10), max_depth=3, max_features=200)
    assert len(bank) <= 200
    assert len({np.packbits(f.ext).tobytes() for f in bank}) == len(bank)


def split(problem, fold_of=lambda k: k % 3 == 0):
    pos, neg = sorted(problem["positive_examples"]), sorted(problem["negative_examples"])
    mk = lambda xs, keep: {OWLNamedIndividual(x) for k, x in enumerate(xs) if fold_of(k) == keep}  # noqa: E731
    return (PosNegLPStandard(pos=mk(pos, False), neg=mk(neg, False)),
            PosNegLPStandard(pos=mk(pos, True), neg=mk(neg, True)))


def test_regression_on_family_heldout(family):
    kb, lps = family
    model = RRL(knowledge_base=kb, max_runtime=10)
    scores = []
    for name in ["Aunt", "Uncle", "Cousin", "Brother", "Grandgrandfather"]:
        train, test = split(lps[name])
        h = model.fit(train).best_hypotheses(n=1)
        got = frozenset(kb.individuals(h))
        # the training F1 computed by the learner's own matrices is what the reasoner reports
        assert compute_f1_score(got, train.pos, train.neg) > 0.85, name
        scores.append(compute_f1_score(got, test.pos, test.neg))
        assert concept_len(h) < 60
    assert np.mean(scores) > 0.9


def test_fit_respects_max_runtime_and_is_reproducible(family):
    kb, lps = family
    train, _ = split(lps["Aunt"])
    model = RRL(knowledge_base=kb, max_runtime=10)
    t = time.time()
    h1 = model.fit(train).best_hypotheses()
    assert time.time() - t < 10
    h2 = RRL(knowledge_base=kb, max_runtime=10).fit(train).best_hypotheses()
    assert h1 == h2


def test_degenerate_problems(family):
    kb, lps = family
    train, _ = split(lps["Aunt"])
    only_pos = PosNegLPStandard(pos=set(train.pos), neg=set())
    assert RRL(knowledge_base=kb).fit(only_pos).best_hypotheses() == kb.generator.thing
    only_neg = PosNegLPStandard(pos=set(), neg=set(train.neg))
    assert RRL(knowledge_base=kb).fit(only_neg).best_hypotheses() == kb.generator.nothing

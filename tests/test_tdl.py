"""
Unit tests for the Tree-based Description Logic (TDL) learner.

This test suite covers:
- Feature extraction methods
- Configuration flags (use_nominals, use_inverse, use_data_properties, use_card_restrictions)
- Filter logic for expressions
- Training and prediction functionality
- Integration with different knowledge bases
"""

import itertools
import unittest
from unittest import mock
from ontolearn.learners import TDL
from ontolearn.learners.tree_learner import _stratified_order
from ontolearn.knowledge_base import KnowledgeBase
from ontolearn.learning_problem import PosNegLPStandard
from owlapy.iri import IRI
from owlapy.owl_individual import OWLNamedIndividual
from owlapy.class_expression import (
    OWLClass,
    OWLObjectOneOf,
    OWLObjectHasValue,
    OWLObjectSomeValuesFrom,
    OWLObjectAllValuesFrom,
    OWLObjectMinCardinality,
    OWLObjectMaxCardinality,
    OWLDataSomeValuesFrom,
    OWLObjectIntersectionOf,
    OWLObjectUnionOf,
    OWLClassExpression,
    OWLThing,
)
from owlapy.owl_property import OWLObjectProperty, OWLDataProperty
from ontolearn.utils.static_funcs import compute_f1_score
import json
from owlapy import owl_expression_to_dl
import numpy as np
import pandas as pd


class TestTDLBasics(unittest.TestCase):
    """Test basic TDL functionality and initialization."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures that are reused across tests."""
        cls.path_family = "KGs/Family/family-benchmark_rich_background.owl"
        cls.kb_family = KnowledgeBase(path=cls.path_family)
        
        # Load test learning problems
        with open("LPs/Family/lps.json") as json_file:
            cls.family_lps = json.load(json_file)

    def test_kwargs_grid_search_not_shared_between_instances(self):
        """kwargs_grid_search must not be a shared mutable default (and caller dicts stay untouched)."""
        m1 = TDL(knowledge_base=self.kb_family, verbose=0)
        m1.kwargs_grid_search["n_jobs"] = 3
        m2 = TDL(knowledge_base=self.kb_family, verbose=0)
        self.assertEqual(m2.kwargs_grid_search, {"cv": 10})

        user_kwargs = {"n_jobs": 2}
        m3 = TDL(knowledge_base=self.kb_family, verbose=0, kwargs_grid_search=user_kwargs)
        self.assertEqual(user_kwargs, {"n_jobs": 2})
        self.assertEqual(m3.kwargs_grid_search, {"n_jobs": 2, "cv": 10})

    def test_initialization_custom(self):
        """Test TDL initialization with custom parameters."""
        model = TDL(
            knowledge_base=self.kb_family,
            use_inverse=True,
            use_data_properties_boolean=True,
            use_data_properties_string=True,
            use_data_properties_date=True,
            use_data_properties_numeric=True,
            use_nominals=True,
            use_card_restrictions=True,
            verbose=0,
            kwargs_classifier={"max_depth": 5, "random_state": 42}
        )
        
        self.assertEqual(model.use_inverse, True)
        self.assertEqual(model.use_data_properties_boolean, True)
        self.assertEqual(model.use_data_properties_string, True)
        self.assertEqual(model.use_data_properties_date, True)
        self.assertEqual(model.use_data_properties_numeric, True)
        self.assertEqual(model.use_nominals, True)
        self.assertEqual(model.use_card_restrictions, True)
        self.assertEqual(model.verbose, 0)
        self.assertEqual(model.kwargs_classifier["max_depth"], 5)
        self.assertEqual(model.kwargs_classifier["random_state"], 42)


class TestTDLFilterLogic(unittest.TestCase):
    """Test the filtering logic for OWL expressions."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.kb = KnowledgeBase(path="KGs/Family/family-benchmark_rich_background.owl")
        cls.NS = "http://www.benchmark.org/family#"

    def test_should_include_expression_nominals_enabled(self):
        """Test expression filtering when nominals are enabled."""
        model = TDL(knowledge_base=self.kb, use_nominals=True, verbose=0)
        
        # Create a nominal expression
        ind = OWLNamedIndividual(IRI.create(self.NS + "markus"))
        nominal_expr = OWLObjectOneOf([ind])
        
        # Should be included when use_nominals=True
        self.assertTrue(model._should_include_expression(nominal_expr))

    def test_should_include_expression_nominals_disabled(self):
        """Test expression filtering when nominals are disabled."""
        model = TDL(knowledge_base=self.kb, use_nominals=False, verbose=0)
        
        # Create a nominal expression
        ind = OWLNamedIndividual(IRI.create(self.NS + "markus"))
        nominal_expr = OWLObjectOneOf([ind])
        
        # Should be excluded when use_nominals=False
        self.assertFalse(model._should_include_expression(nominal_expr))

    def test_should_include_expression_cardinality_enabled(self):
        """Test expression filtering when cardinality restrictions are enabled."""
        model = TDL(knowledge_base=self.kb, use_card_restrictions=True, verbose=0)
        
        # Create a cardinality expression
        prop = OWLObjectProperty(IRI.create(self.NS + "hasChild"))
        filler = OWLClass(IRI.create(self.NS + "Person"))
        card_expr = OWLObjectMinCardinality(cardinality=2, property=prop, filler=filler)
        
        # Should be included when use_card_restrictions=True
        self.assertTrue(model._should_include_expression(card_expr))

    def test_should_include_expression_cardinality_disabled(self):
        """Test expression filtering when cardinality restrictions are disabled."""
        model = TDL(knowledge_base=self.kb, use_card_restrictions=False, verbose=0)
        
        # Create a cardinality expression
        prop = OWLObjectProperty(IRI.create(self.NS + "hasChild"))
        filler = OWLClass(IRI.create(self.NS + "Person"))
        card_expr = OWLObjectMinCardinality(cardinality=2, property=prop, filler=filler)
        
        # Should be excluded when use_card_restrictions=False
        self.assertFalse(model._should_include_expression(card_expr))

    def test_should_include_expression_data_properties_enabled(self):
        """Test expression filtering when data properties are enabled."""
        model = TDL(knowledge_base=self.kb,use_data_properties_boolean=True, use_data_properties_string=True, use_data_properties_date=True, use_data_properties_numeric=True, verbose=0)
        
        # Create a data property expression (if available in the KB)
        # For this test, we'll create a mock expression
        # In a real scenario, this would be extracted from the KB
        from owlapy.owl_datatype import OWLDatatype
        
        
        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "integer"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertTrue(model._should_include_expression(data_expr))
        
        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "boolean"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertTrue(model._should_include_expression(data_expr))

        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "string"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertTrue(model._should_include_expression(data_expr))

        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "dateTime"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertTrue(model._should_include_expression(data_expr))

    def test_should_include_expression_data_properties_disabled(self):
        """Test expression filtering when data properties are disabled."""
        model = TDL(knowledge_base=self.kb, use_data_properties_string=False, use_data_properties_date=False, use_data_properties_numeric=False, use_data_properties_boolean=False, verbose=0)
        
        # Create a data property expression
        from owlapy.owl_datatype import OWLDatatype
        from owlapy.iri import IRI as OWL_IRI
        
        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "integer"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertFalse(model._should_include_expression(data_expr))
        
        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "boolean"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertFalse(model._should_include_expression(data_expr))

        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "string"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertFalse(model._should_include_expression(data_expr))

        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "dateTime"))
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        self.assertFalse(model._should_include_expression(data_expr))

    def test_should_include_regular_class(self):
        """Test that regular OWL classes are always included."""
        model = TDL(knowledge_base=self.kb, use_nominals=False, verbose=0)
        
        # Regular OWL class should always be included
        regular_class = OWLClass(IRI.create(self.NS + "Person"))
        self.assertTrue(model._should_include_expression(regular_class))


class TestTDLRecursiveChecking(unittest.TestCase):
    """Test recursive checking of forbidden constructs in nested expressions."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.NS = "http://www.benchmark.org/family#"

    def test_contains_nominal_in_intersection(self):
        """Test that nominals are detected when nested in intersections."""
        from ontolearn.learners.tree_learner import contains_nominal
        
        ind = OWLNamedIndividual(IRI.create(self.NS + "markus"))
        nominal = OWLObjectOneOf([ind])
        cls = OWLClass(IRI.create(self.NS + "Person"))
        
        # Create intersection containing nominal
        intersection = OWLObjectIntersectionOf([cls, nominal])
        
        self.assertTrue(contains_nominal(intersection))

    def test_contains_nominal_in_union(self):
        """Test that nominals are detected when nested in unions."""
        from ontolearn.learners.tree_learner import contains_nominal
        
        ind = OWLNamedIndividual(IRI.create(self.NS + "markus"))
        nominal = OWLObjectOneOf([ind])
        cls = OWLClass(IRI.create(self.NS + "Person"))
        
        # Create union containing nominal
        union = OWLObjectUnionOf([cls, nominal])
        
        self.assertTrue(contains_nominal(union))

    def test_contains_nominal_in_existential_filler(self):
        """Test that nominals are detected in existential restriction fillers."""
        from ontolearn.learners.tree_learner import contains_nominal
        
        ind = OWLNamedIndividual(IRI.create(self.NS + "markus"))
        nominal = OWLObjectOneOf([ind])
        prop = OWLObjectProperty(IRI.create(self.NS + "hasParent"))
        
        # Create existential restriction with nominal as filler
        exists = OWLObjectSomeValuesFrom(prop, nominal)
        
        self.assertTrue(contains_nominal(exists))

    def test_contains_cardinality_in_intersection(self):
        """Test that cardinality restrictions are detected when nested in intersections."""
        from ontolearn.learners.tree_learner import contains_cardinality
        
        prop = OWLObjectProperty(IRI.create(self.NS + "hasChild"))
        cls = OWLClass(IRI.create(self.NS + "Person"))
        filler = OWLClass(IRI.create(self.NS + "Person"))
        
        # Create cardinality restriction
        card = OWLObjectMinCardinality(cardinality=2, property=prop, filler=filler)
        
        # Create intersection containing cardinality
        intersection = OWLObjectIntersectionOf([cls, card])
        
        self.assertTrue(contains_cardinality(intersection))

    def test_contains_cardinality_in_union(self):
        """Test that cardinality restrictions are detected when nested in unions."""
        from ontolearn.learners.tree_learner import contains_cardinality
        
        prop = OWLObjectProperty(IRI.create(self.NS + "hasChild"))
        cls = OWLClass(IRI.create(self.NS + "Person"))
        filler = OWLClass(IRI.create(self.NS + "Person"))
        
        # Create cardinality restriction
        card = OWLObjectMinCardinality(cardinality=2, property=prop, filler=filler)
        
        # Create union containing cardinality
        union = OWLObjectUnionOf([cls, card])
        
        self.assertTrue(contains_cardinality(union))

    def test_contains_data_property_in_intersection(self):
        """Test that data properties are detected when nested in intersections."""
        from ontolearn.learners.tree_learner import contains_data_property
        from owlapy.owl_datatype import OWLDatatype
        
        data_prop = OWLDataProperty(IRI.create(self.NS + "hasAge"))
        data_range = OWLDatatype(IRI("http://www.w3.org/2001/XMLSchema#", "integer"))
        cls = OWLClass(IRI.create(self.NS + "Person"))
        
        # Create data property expression
        data_expr = OWLDataSomeValuesFrom(property=data_prop, filler=data_range)
        
        # Create intersection containing data property
        intersection = OWLObjectIntersectionOf([cls, data_expr])
        
        self.assertTrue(contains_data_property(intersection))

    def test_no_false_positives_for_clean_alc(self):
        """Test that clean ALC expressions don't trigger false positives."""
        from ontolearn.learners.tree_learner import contains_nominal, contains_cardinality, contains_data_property
        
        cls = OWLClass(IRI.create(self.NS + "Person"))
        prop = OWLObjectProperty(IRI.create(self.NS + "hasParent"))
        
        # Create clean ALC expression: Person ⊓ ∃hasParent.Person
        exists = OWLObjectSomeValuesFrom(prop, cls)
        intersection = OWLObjectIntersectionOf([cls, exists])
        
        # Should not contain any forbidden constructs
        self.assertFalse(contains_nominal(intersection))
        self.assertFalse(contains_cardinality(intersection))
        self.assertFalse(contains_data_property(intersection))

    def test_deeply_nested_nominal(self):
        """Test detection of deeply nested nominals."""
        from ontolearn.learners.tree_learner import contains_nominal
        
        ind = OWLNamedIndividual(IRI.create(self.NS + "markus"))
        nominal = OWLObjectOneOf([ind])
        cls = OWLClass(IRI.create(self.NS + "Person"))
        prop = OWLObjectProperty(IRI.create(self.NS + "hasParent"))
        
        # Create deeply nested structure:
        # Person ⊓ (∃hasParent.Person ⊔ {markus})
        exists = OWLObjectSomeValuesFrom(prop, cls)
        union = OWLObjectUnionOf([exists, nominal])
        intersection = OWLObjectIntersectionOf([cls, union])
        
        self.assertTrue(contains_nominal(intersection))

    def test_should_include_with_nested_nominal(self):
        """Test that _should_include_expression rejects expressions with nested nominals."""
        # Create a minimal mock KB for this test
        try:
            kb = KnowledgeBase(path="KGs/Family/family-benchmark_rich_background.owl")
        except FileNotFoundError:
            # Skip test if KB file is not available
            self.skipTest("Knowledge base file not available")
        
        model = TDL(knowledge_base=kb, use_nominals=False, verbose=0)
        
        ind = OWLNamedIndividual(IRI.create(self.NS + "markus"))
        nominal = OWLObjectOneOf([ind])
        cls = OWLClass(IRI.create(self.NS + "Person"))
        
        # Create intersection with nested nominal
        intersection = OWLObjectIntersectionOf([cls, nominal])
        
        # Should be excluded when use_nominals=False
        self.assertFalse(model._should_include_expression(intersection))

    def test_should_include_with_nested_cardinality(self):
        """Test that _should_include_expression rejects expressions with nested cardinality."""
        # Create a minimal mock KB for this test
        try:
            kb = KnowledgeBase(path="KGs/Family/family-benchmark_rich_background.owl")
        except FileNotFoundError:
            # Skip test if KB file is not available
            self.skipTest("Knowledge base file not available")
            
        model = TDL(knowledge_base=kb, use_card_restrictions=False, verbose=0)
        
        prop = OWLObjectProperty(IRI.create(self.NS + "hasChild"))
        cls = OWLClass(IRI.create(self.NS + "Person"))
        filler = OWLClass(IRI.create(self.NS + "Person"))
        
        # Create cardinality restriction
        card = OWLObjectMinCardinality(cardinality=2, property=prop, filler=filler)
        
        # Create intersection with nested cardinality
        intersection = OWLObjectIntersectionOf([cls, card])
        
        # Should be excluded when use_card_restrictions=False
        self.assertFalse(model._should_include_expression(intersection))


class TestTDLFeatureExtraction(unittest.TestCase):
    """Test feature extraction methods."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.kb = KnowledgeBase(path="KGs/Family/family-benchmark_rich_background.owl")
        with open("LPs/Family/lps.json") as json_file:
            cls.family_lps = json.load(json_file)

    def test_extract_expressions_basic(self):
        """Test basic expression extraction from individuals."""
        model = TDL(knowledge_base=self.kb, verbose=0)
        
        # Get a small learning problem
        examples = self.family_lps['problems']['Brother']
        p = set(examples['positive_examples'][:3])  # Use only 3 examples for speed
        typed_pos = list(map(OWLNamedIndividual, map(IRI.create, p)))
        
        X, features = model.extract_expressions_from_owl_individuals(typed_pos)
        
        # Check that we extracted features
        self.assertIsInstance(X, np.ndarray)
        self.assertIsInstance(features, list)
        self.assertGreater(len(features), 0)
        self.assertEqual(X.shape[0], len(typed_pos))
        self.assertEqual(X.shape[1], len(features))
        
        # Check that X is binary
        self.assertTrue(np.all(np.isin(X, [0.0, 1.0])))

    def test_add_feature_method(self):
        """Test the _add_feature helper method."""
        model = TDL(knowledge_base=self.kb, verbose=0)
        
        features = {}
        individuals_to_feature_mapping = {}
        
        # Create a test expression
        NS = "http://www.benchmark.org/family#"
        test_class = OWLClass(IRI.create(NS + "Male"))
        test_individual = OWLNamedIndividual(IRI.create(NS + "markus"))
        
        # Add the feature
        model._add_feature(test_class, test_individual, features, individuals_to_feature_mapping)
        
        # Check that the feature was added
        self.assertGreater(len(features), 0)
        self.assertIn(test_individual.str, individuals_to_feature_mapping)
        self.assertGreater(len(individuals_to_feature_mapping[test_individual.str]), 0)

    def test_extract_expressions_with_inverse(self):
        """Test expression extraction with inverse properties enabled."""
        model = TDL(knowledge_base=self.kb, use_inverse=True, verbose=0)
        
        examples = self.family_lps['problems']['Brother']
        p = set(examples['positive_examples'][:2])  # Use only 2 examples for speed
        typed_pos = list(map(OWLNamedIndividual, map(IRI.create, p)))
        
        X, features = model.extract_expressions_from_owl_individuals(typed_pos)
        
        # With inverse properties, we should have more features
        self.assertGreater(len(features), 0)
        self.assertEqual(X.shape[0], len(typed_pos))


    def test_inverse_features_match_brute_force(self):
        """∃r⁻.⊤ is extracted exactly for the examples that another individual points to via r (#683: the predecessors
        are computed once per extraction instead of once per example)."""
        kb = self.kb
        examples = sorted(kb.individuals(), key=lambda i: i.str)[:40]
        model = TDL(knowledge_base=kb, use_inverse=True, verbose=0)
        X, features = model.extract_expressions_from_owl_individuals(examples, None)
        columns = {owl_expression_to_dl(f): j for j, f in enumerate(features)}
        individuals = list(kb.individuals())
        for prop in kb.get_object_properties():
            name = owl_expression_to_dl(OWLObjectSomeValuesFrom(prop.get_inverse_property(), OWLThing))
            # the definition, as the old per-example loop computed it
            expected = [any(e in set(kb.get_object_property_values(o, prop)) for o in individuals if o != e)
                        for e in examples]
            got = [bool(X[i, columns[name]]) if name in columns else False for i in range(len(examples))]
            self.assertEqual(got, expected, msg=name)
        self.assertTrue(any(owl_expression_to_dl(f).startswith("∃ ") and "⁻" in owl_expression_to_dl(f) for f in features))

    def test_inverse_cache_is_reset_per_extraction(self):
        model = TDL(knowledge_base=self.kb, use_inverse=True, verbose=0)
        examples = sorted(self.kb.individuals(), key=lambda i: i.str)[:5]
        model.extract_expressions_from_owl_individuals(examples, None)
        first = model._inverse_predecessors
        self.assertIsNotNone(first)
        model.extract_expressions_from_owl_individuals(examples, None)
        self.assertIsNot(model._inverse_predecessors, first)  # recomputed: the knowledge base may have changed

    def test_no_inverse_features_without_use_inverse(self):
        model = TDL(knowledge_base=self.kb, use_inverse=False, verbose=0)
        _, features = model.extract_expressions_from_owl_individuals(sorted(self.kb.individuals(), key=lambda i: i.str)[:20], None)
        self.assertFalse(any("⁻" in owl_expression_to_dl(f) for f in features))
        self.assertIsNone(model._inverse_predecessors)


class TestTDLTraining(unittest.TestCase):
    """Test TDL training and prediction."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.kb = KnowledgeBase(path="KGs/Family/family-benchmark_rich_background.owl")
        with open("LPs/Family/lps.json") as json_file:
            cls.family_lps = json.load(json_file)

    def test_create_training_data(self):
        """Test training data creation."""
        model = TDL(knowledge_base=self.kb, verbose=0, kwargs_classifier={"random_state": 42})
        
        # Create a learning problem
        examples = self.family_lps['problems']['Brother']
        p = set(examples['positive_examples'][:5])  # Reduced to 5 for speed
        n = set(examples['negative_examples'][:5])  # Reduced to 5 for speed
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, p)))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, n)))
        lp = PosNegLPStandard(pos=typed_pos, neg=typed_neg)
        
        X, y = model.create_training_data(lp)
        
        # Check the structure of training data
        self.assertIsInstance(X, pd.DataFrame)
        self.assertIsInstance(y, pd.DataFrame)
        self.assertEqual(len(X), len(p) + len(n))
        self.assertEqual(len(y), len(p) + len(n))
        self.assertEqual(y.columns[0], "label")
        
        # Check labels
        self.assertEqual(y['label'].sum(), len(p))  # Sum of 1s should equal positive examples

    def test_fit_basic(self):
        """Test basic fitting of TDL model."""
        model = TDL(knowledge_base=self.kb, verbose=0, kwargs_classifier={"random_state": 42})
        
        # Create a simple learning problem with reduced examples for speed
        examples = self.family_lps['problems']['Brother']
        p = set(examples['positive_examples'][:8])  # Reduced for speed
        n = set(examples['negative_examples'][:8])  # Reduced for speed
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, p)))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, n)))
        lp = PosNegLPStandard(pos=typed_pos, neg=typed_neg)
        
        # Fit the model
        model.fit(lp)
        
        # Check that model was trained
        self.assertIsNotNone(model.clf)
        self.assertIsNotNone(model.features)
        self.assertIsNotNone(model.conjunctive_concepts)
        self.assertIsNotNone(model.disjunction_of_conjunctive_concepts)
        self.assertIsNotNone(model.X)
        self.assertIsNotNone(model.y)

    def _brother_lp(self):
        examples = self.family_lps['problems']['Brother']
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, examples['positive_examples'])))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, examples['negative_examples'])))
        return PosNegLPStandard(pos=typed_pos, neg=typed_neg)

    def test_max_runtime_returns_partial_model(self):
        """max_runtime is a budget: when it runs out, fit returns a tree trained on the examples processed so far."""
        lp = self._brother_lp()
        clock = itertools.count()  # a fake clock: one second per call, so the cut-off is deterministic
        fake_time = mock.Mock(time=lambda: float(next(clock)))
        model = TDL(knowledge_base=self.kb, max_runtime=6, verbose=0, kwargs_classifier={"random_state": 42})
        with mock.patch("ontolearn.learners.tree_learner.time", fake_time):
            model.fit(lp)
        self.assertTrue(model.timed_out)
        self.assertEqual(len(model.X), 6)  # the checks at t=1..6 pass, the one at t=7 stops
        self.assertEqual(set(model.y["label"]), {0.0, 1.0})  # stratified order: both classes are represented
        self.assertIsNotNone(model.clf)
        self.assertIsInstance(model.best_hypotheses(), OWLClassExpression)

    def test_max_runtime_exhausted_before_any_example(self):
        """With no time at all, fit still returns, with the trivial hypothesis."""
        model = TDL(knowledge_base=self.kb, max_runtime=1e-9, verbose=0)
        model.fit(self._brother_lp())
        self.assertTrue(model.timed_out)
        self.assertIsNone(model.clf)
        self.assertEqual(model.best_hypotheses(), OWLThing)

    def test_max_runtime_not_reached_changes_nothing(self):
        """A budget that is not reached gives the same training data and hypothesis as no budget."""
        lp = self._brother_lp()
        unbounded = TDL(knowledge_base=self.kb, verbose=0, kwargs_classifier={"random_state": 42}).fit(lp)
        bounded = TDL(knowledge_base=self.kb, max_runtime=3600, verbose=0, kwargs_classifier={"random_state": 42}).fit(lp)
        self.assertFalse(bounded.timed_out)
        pd.testing.assert_frame_equal(unbounded.X, bounded.X)
        self.assertEqual(owl_expression_to_dl(unbounded.best_hypotheses()), owl_expression_to_dl(bounded.best_hypotheses()))
        # the rows are in the order positives, then negatives, as before
        self.assertEqual(list(bounded.y["label"]), sorted(bounded.y["label"], reverse=True))

    def test_stratified_order(self):
        order = _stratified_order(3, 9)
        self.assertEqual(sorted(order), list(range(12)))
        for k in range(1, 13):  # every prefix holds positives in proportion (25%), up to one example
            self.assertLessEqual(abs(sum(i < 3 for i in order[:k]) - k * 3 / 12), 1)
        self.assertEqual(_stratified_order(2, 0), [0, 1])
        self.assertEqual(_stratified_order(0, 0), [])

    def test_best_hypotheses(self):
        """Test retrieval of best hypotheses."""
        model = TDL(knowledge_base=self.kb, verbose=0, kwargs_classifier={"random_state": 42})
        
        examples = self.family_lps['problems']['Sister']
        p = set(examples['positive_examples'][:8])  # Reduced for speed
        n = set(examples['negative_examples'][:8])  # Reduced for speed
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, p)))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, n)))
        lp = PosNegLPStandard(pos=typed_pos, neg=typed_neg)
        
        model.fit(lp)
        
        # Get best hypothesis
        h = model.best_hypotheses(n=1)
        self.assertIsNotNone(h)
        self.assertIsInstance(h, (OWLObjectUnionOf, OWLObjectIntersectionOf, OWLClass, 
                                   OWLObjectSomeValuesFrom, OWLObjectAllValuesFrom))

    def test_fit_with_different_configurations(self):
        """Test fitting with different feature configurations."""
        examples = self.family_lps['problems']['Daughter']
        p = set(examples['positive_examples'][:6])  # Reduced for speed
        n = set(examples['negative_examples'][:6])  # Reduced for speed
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, p)))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, n)))
        lp = PosNegLPStandard(pos=typed_pos, neg=typed_neg)
        
        # Test with nominals disabled
        model1 = TDL(knowledge_base=self.kb, use_nominals=False, verbose=0, 
                     kwargs_classifier={"random_state": 42})
        model1.fit(lp)
        self.assertIsNotNone(model1.clf)
        
        # Test with cardinality restrictions enabled
        model2 = TDL(knowledge_base=self.kb, use_card_restrictions=True, verbose=0,
                     kwargs_classifier={"random_state": 42})
        model2.fit(lp)
        self.assertIsNotNone(model2.clf)

    def test_classification_report(self):
        """Test that classification report is generated."""
        model = TDL(knowledge_base=self.kb, report_classification=True, verbose=0,
                    kwargs_classifier={"random_state": 42})
        
        examples = self.family_lps['problems']['Brother']
        p = set(examples['positive_examples'][:5])  # Reduced for speed
        n = set(examples['negative_examples'][:5])  # Reduced for speed
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, p)))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, n)))
        lp = PosNegLPStandard(pos=typed_pos, neg=typed_neg)
        
        model.fit(lp)
        
        # Check that report was generated
        report = model.classification_report
        self.assertIsNotNone(report)
        self.assertIsInstance(report, str)
        self.assertIn("Classification Report", report)


class TestTDLPerformance(unittest.TestCase):
    """Test TDL performance on known problems."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.kb = KnowledgeBase(path="KGs/Family/family-benchmark_rich_background.owl")
        with open("LPs/Family/lps.json") as json_file:
            cls.family_lps = json.load(json_file)

    def test_performance_brother(self):
        """Test TDL performance on Brother concept."""
        model = TDL(knowledge_base=self.kb, verbose=0, kwargs_classifier={"random_state": 1})
        
        examples = self.family_lps['problems']['Brother']
        # Use subset for faster testing while maintaining concept learning ability
        p = set(examples['positive_examples'][:12])
        n = set(examples['negative_examples'][:12])
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, p)))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, n)))
        lp = PosNegLPStandard(pos=typed_pos, neg=typed_neg)
        
        model.fit(lp)
        h = model.best_hypotheses()
        
        # Compute F1 score
        f1 = compute_f1_score(
            individuals=frozenset({i for i in self.kb.individuals(h)}),
            pos=lp.pos,
            neg=lp.neg
        )
        
        # Brother should be learned well even with subset
        self.assertGreaterEqual(f1, 0.85)

    def test_performance_sister(self):
        """Test TDL performance on Sister concept."""
        model = TDL(knowledge_base=self.kb, verbose=0, kwargs_classifier={"random_state": 1})
        
        examples = self.family_lps['problems']['Sister']
        # Use subset for faster testing while maintaining concept learning ability
        p = set(examples['positive_examples'][:12])
        n = set(examples['negative_examples'][:12])
        typed_pos = set(map(OWLNamedIndividual, map(IRI.create, p)))
        typed_neg = set(map(OWLNamedIndividual, map(IRI.create, n)))
        lp = PosNegLPStandard(pos=typed_pos, neg=typed_neg)
        
        model.fit(lp)
        h = model.best_hypotheses()
        
        # Compute F1 score
        f1 = compute_f1_score(
            individuals=frozenset({i for i in self.kb.individuals(h)}),
            pos=lp.pos,
            neg=lp.neg
        )
        
        # Sister should be learned well even with subset
        self.assertGreaterEqual(f1, 0.85)


class TestTrainingMatrixSemantics(unittest.TestCase):
    """Every cell of the feature matrix TDL trains on must agree with the reasoner."""

    def test_inverse_features_agree_with_the_reasoner(self):
        # Regression test: with use_inverse the extractor used to add the column "∀ r⁻.⊤" next to "∃ r⁻.⊤" and set it
        # for exactly the individuals that have a predecessor. But "∀ r⁻.⊤" is a tautology, so the matrix said False
        # where the reasoner says True (e.g. for individuals without a predecessor), and a split on that column was
        # read back as the expression Thing (or Nothing).
        with open('examples/synthetic_problems.json') as f:
            settings = json.load(f)
        example = settings['problems']['Uncle']
        kb = KnowledgeBase(path=settings['data_path'][3:])
        lp = PosNegLPStandard(pos={OWLNamedIndividual(i) for i in example['positive_examples']},
                              neg={OWLNamedIndividual(i) for i in example['negative_examples']})
        model = TDL(knowledge_base=kb, use_inverse=True, verbose=0, report_classification=False)
        X, _ = model.create_training_data(lp)
        disagreeing = [owl_expression_to_dl(c) for c in X.columns
                       if any((i in set(kb.individuals(c))) != bool(X.loc[i, c]) for i in X.index)]
        self.assertEqual(disagreeing, [])
        self.assertTrue(any('⁻' in owl_expression_to_dl(c) for c in X.columns), "no inverse feature was extracted")


if __name__ == '__main__':
    unittest.main()


class TestTDLNoInformativeFeatures(unittest.TestCase):
    """Regression test for #666: TDL must not crash when every feature is constant over the examples."""

    def test_falls_back_to_thing(self):
        import pandas as pd
        kb = KnowledgeBase(path="KGs/Family/father.owl")
        individuals = sorted(kb.individuals(), key=lambda i: i.str)
        pos, neg = set(individuals[:2]), set(individuals[2:4])
        model = TDL(knowledge_base=kb, kwargs_classifier={"random_state": 1}, verbose=0)
        # Simulate a feature space in which all columns were dropped as constant.
        examples = list(pos) + list(neg)
        empty_X = pd.DataFrame(index=examples, columns=[])
        y = pd.DataFrame(data=[1.0] * len(pos) + [0.0] * len(neg), index=examples, columns=["label"])
        model.create_training_data = lambda learning_problem, start_time=None: (empty_X, y)
        model.fit(PosNegLPStandard(pos=pos, neg=neg))
        self.assertEqual(model.best_hypotheses(), kb.generator.thing)
        self.assertIsNone(model.clf)


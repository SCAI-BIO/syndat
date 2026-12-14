"""Regression tests for issue #166: scores must return plain float."""

import json
import unittest

import numpy as np
import pandas as pd

import syndat.scores


class TestScoreReturnTypes(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.real = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
        self.synthetic = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})

    def test_distribution_returns_float(self):
        result = syndat.scores.distribution(self.real, self.synthetic)
        self.assertIs(type(result), float)

    def test_distribution_identical_returns_float_100(self):
        result = syndat.scores.distribution(self.real, self.real.copy())
        self.assertIs(type(result), float)
        self.assertEqual(result, 100.0)

    def test_discrimination_returns_float(self):
        result = syndat.scores.discrimination(self.real, self.synthetic)
        self.assertIs(type(result), float)

    def test_correlation_returns_float(self):
        result = syndat.scores.correlation(self.real, self.synthetic)
        self.assertIs(type(result), float)

    def test_correlation_worst_case_returns_float_zero(self):
        # Perfectly anti-correlated synthetic data drives the norm quotient
        # above 1, hitting the worst-case branch that used to return int 0.
        real = pd.DataFrame({"a": np.arange(20, dtype=float)})
        real["b"] = real["a"] * 2
        synthetic = pd.DataFrame({"a": np.arange(20, dtype=float)})
        synthetic["b"] = -synthetic["a"] * 2
        result = syndat.scores.correlation(real, synthetic)
        self.assertIs(type(result), float)
        self.assertEqual(result, 0.0)

    def test_scores_are_json_serializable_as_floats(self):
        scores = {
            "distribution": syndat.scores.distribution(self.real, self.synthetic),
            "correlation": syndat.scores.correlation(self.real, self.synthetic),
        }
        encoded = json.dumps(scores)
        decoded = json.loads(encoded)
        for value in decoded.values():
            self.assertIs(type(value), float)


class TestMetricReturnTypes(unittest.TestCase):
    """The same contract as issue #166, for the scalar metrics the scores wrap."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.real = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
        self.synthetic = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})

    def test_discriminator_auc_returns_float(self):
        result = syndat.metrics.discriminator_auc(self.real, self.synthetic)
        self.assertIs(type(result), float)

    def test_normalized_correlation_difference_returns_float(self):
        result = syndat.metrics.normalized_correlation_difference(self.real, self.synthetic)
        self.assertIs(type(result), float)


if __name__ == "__main__":
    unittest.main()

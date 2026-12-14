from unittest import TestCase

import numpy as np
import pandas as pd
import scipy.spatial.distance

import syndat


class Test(TestCase):

    def test_jsd_zero_int64(self):
        synthetic = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [10, 11, 12, 13, 14]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': [6, 7, 8, 9, 10],
            'feature2': [15, 16, 17, 18, 19]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertEqual(0, distribution)

    def test_jsd_zero_int64_float64(self):
        synthetic = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [0.1, 0.2, 0.3, 0.4, 0.5]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': [6, 7, 8, 9, 10],
            'feature2': [0.6, 0.7, 0.8, 0.9, 1.0]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertEqual(0, distribution)

    def test_jsd_perfect_int64(self):
        synthetic = pd.DataFrame({
            'feature1': [1, 2, 1, 2, 3],
            'feature2': [11, 12, 13, 14, 15]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': [1, 2, 1, 2, 3],
            'feature2': [11, 12, 13, 14, 15]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertEqual(distribution, 100)

    def test_jsd_perfect_int64_and_float64(self):
        synthetic = pd.DataFrame({
            'feature1': [1, 2, 1, 2, 3],
            'feature2': [0.1, 0.2, 0.3, 0.4, 0.5]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': [1, 2, 1, 2, 3],
            'feature2': [0.1, 0.2, 0.3, 0.4, 0.5]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertEqual(distribution, 100)

    def test_jsd_different_col_types(self):
        synthetic = pd.DataFrame({
            'feature1': [1, 2, 1, 2, 3],
            'feature2': [1.1, 2.1, 3.1, 4.1, 5.1]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': [1.2, 2.1, 1.1, 2.1, 3.1],
            'feature2': [1, 2, 3, 4, 5]
        })
        distribution = syndat.scores.distribution(real, synthetic)

    def test_jsd_negative_int64(self):
        synthetic = pd.DataFrame({
            'feature1': [1, 2, 1, 2, 3],
            'feature2': [1.1, 2.1, 3.1, 4.1, 5.1]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': [-1, 2, 3, 4, 5],
            'feature2': [1, 2, 3, 4, 5]
        })
        distribution = syndat.scores.distribution(real, synthetic)

    def test_jsd_single_outlier(self):
        synthetic = pd.DataFrame({
            'feature1': [1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100],
            'feature2': [1, 1, 1, 1, 1, 1,  2, 3, 4, 5, 6, 7, 8, 9, 9],
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': [1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9],
            'feature2': [1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100],
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertTrue(distribution < 100)

    def test_jsd_bins_from_real_data_only(self):
        # The histogram bins of a numerical column must come from the real
        # data only. One extreme synthetic value must not stretch the bins,
        # and synthetic values outside the real range count into the
        # nearest edge bin.
        rng = np.random.default_rng(42)
        real = pd.DataFrame({'feature1': rng.normal(60, 10, 200)})
        synthetic_values = rng.normal(60, 10, 200)
        synthetic_values[0] = 500.0
        synthetic = pd.DataFrame({'feature1': synthetic_values})
        result = syndat.metrics.jensen_shannon_distance(real, synthetic)
        real_col = real['feature1']
        bins = np.histogram_bin_edges(real_col, bins='auto')
        real_binned, _ = np.histogram(real_col, bins=bins)
        synthetic_binned, _ = np.histogram(
            synthetic['feature1'].clip(lower=bins[0], upper=bins[-1]), bins=bins)
        expected = scipy.spatial.distance.jensenshannon(real_binned, synthetic_binned, base=2)
        self.assertAlmostEqual(result['feature1'], float(expected))

    def test_jsd_outlier_does_not_improve_score(self):
        # One extreme synthetic value makes the data worse, so the distance
        # must grow. With bins built from both sides combined, the outlier
        # stretched the bins and the distance wrongly went down.
        rng = np.random.default_rng(42)
        real = pd.DataFrame({'feature1': rng.normal(60, 10, 200)})
        synthetic_values = rng.normal(60, 10, 200)
        synthetic = pd.DataFrame({'feature1': synthetic_values})
        outlier_values = synthetic_values.copy()
        outlier_values[0] = 500.0
        synthetic_outlier = pd.DataFrame({'feature1': outlier_values})
        jsd = syndat.metrics.jensen_shannon_distance(real, synthetic)['feature1']
        jsd_outlier = syndat.metrics.jensen_shannon_distance(real, synthetic_outlier)['feature1']
        self.assertGreater(jsd_outlier, jsd)

    def test_jsd_constant_real_column(self):
        # If the real column is exactly constant, 'auto' bins collapse to a
        # single bin and every value lands in it, so the distance wrongly
        # came out as 0 no matter how different the synthetic data was.
        # The real column is a point mass: synthetic values equal to the
        # constant count as a match, values that differ count as different.
        real = pd.DataFrame({'feature1': np.full(200, 60.0)})
        synthetic_values = np.concatenate([np.full(100, 60.0), np.full(100, 70.0)])
        rng = np.random.default_rng(42)
        rng.shuffle(synthetic_values)
        synthetic = pd.DataFrame({'feature1': synthetic_values})
        result = syndat.metrics.jensen_shannon_distance(real, synthetic)
        expected = scipy.spatial.distance.jensenshannon([200, 0], [100, 100], base=2)
        self.assertAlmostEqual(result['feature1'], float(expected))
        self.assertGreater(result['feature1'], 0)

    def test_jsd_constant_real_column_identical(self):
        # A synthetic column that matches a constant real column exactly
        # must still score a distance of 0.
        real = pd.DataFrame({'feature1': np.full(200, 60.0)})
        synthetic = pd.DataFrame({'feature1': np.full(200, 60.0)})
        result = syndat.metrics.jensen_shannon_distance(real, synthetic)
        self.assertAlmostEqual(result['feature1'], 0.0)

    def test_jsd_categorical_equal(self):
        synthetic = pd.DataFrame({
            'feature1': ['A', 'B', 'A', 'B', 'C'],
            'feature2': ['X', 'Y', 'Y', 'X', 'Z']
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': ['A', 'B', 'A', 'B', 'C'],
            'feature2': ['X', 'Y', 'Y', 'X', 'Z']
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertEqual(distribution, 100)

    def test_jsd_categorical_different(self):
        synthetic = pd.DataFrame({
            'feature1': ['A', 'B', 'A', 'B', 'C'],
            'feature2': ['X', 'Y', 'Y', 'X', 'Z']
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': ['A', 'B', 'A', 'B', 'D'],
            'feature2': ['X', 'Y', 'Z', 'X', 'W']
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertTrue(distribution < 100)

    def test_jsd_categorical_mixed(self):
        synthetic = pd.DataFrame({
            'feature1': ['A', 'B', 'C', 'D', 'E'],
            'feature2': [1.0, 2.0, 3.0, 4.0, 5.0]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': ['A', 'B', 'C', 'F', 'G'],
            'feature2': [1.0, 2.0, 3.0, 6.0, 7.0]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertTrue(distribution < 100)

    def test_jsd_categorical_with_numerical(self):
        synthetic = pd.DataFrame({
            'feature1': ['A', 'B', 'C', 'A', 'B'],
            'feature2': [1.0, 2.0, 3.0, 4.0, 5.0]
        })
        # Create real data
        real = pd.DataFrame({
            'feature1': ['A', 'B', 'C', 'A', 'D'],
            'feature2': [1.0, 2.0, 3.0, 4.0, 6.0]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertTrue(distribution < 100)

    def test_jsd_categorical_with_nan(self):
        synthetic = pd.DataFrame({
            'feature1': ['A', 'B', 'C', 'D', 'E'],
            'feature2': [1.0, 2.0, 3.0, 4.0, 5.0]
        })
        # Create real data with NaNs
        real = pd.DataFrame({
            'feature1': ['A', 'B', 'C', 'D', None],
            'feature2': [1.0, 2.0, None, 4.0, 5.0]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertTrue(distribution < 100)

    def test_jsd_categorical_all_nan(self):
        synthetic = pd.DataFrame({
            'feature1': [None, None, None, None, None],
            'feature2': [None, None, None, None, None]
        })
        # Create real data with NaNs
        real = pd.DataFrame({
            'feature1': [None, None, None, None, None],
            'feature2': [None, None, None, None, None]
        })
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertEqual(distribution, 100)

    def test_distribution_rounds_instead_of_truncating(self):
        # The raw score here is 84.66. The score is a percentage, so the
        # fractional part rounds to 85 instead of being dropped to 84.
        real = pd.DataFrame({'feature1': list('AAAAABBBBCC')})
        synthetic = pd.DataFrame({'feature1': ['A', 'B', 'C']})
        distribution = syndat.scores.distribution(real, synthetic)
        self.assertEqual(distribution, 85)

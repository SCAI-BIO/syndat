import pandas as pd
import numpy as np
import syndat

import unittest
from unittest.mock import patch

from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold


class Test(unittest.TestCase):

    def setUp(self):
        # Create synthetic data with numerical features
        self.synthetic_data = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100)
        })

        # Create real data with numerical features
        self.real_data = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100)
        })

        # Create real and synthetic data with categorical features
        self.real_data_cat = pd.DataFrame({
            'feature1': np.random.choice(['A', 'B', 'C'], size=100),
            'feature2': np.random.choice(['X', 'Y'], size=100)
        })

        self.synthetic_data_cat = pd.DataFrame({
            'feature1': np.random.choice(['A', 'B', 'C'], size=100),
            'feature2': np.random.choice(['X', 'Y'], size=100)
        })

    def test_auc_score(self):
        auc_score = syndat.scores.discrimination(self.real_data, self.synthetic_data)
        self.assertTrue(isinstance(auc_score, float))
        self.assertGreaterEqual(auc_score, 0.0)
        self.assertLessEqual(auc_score, 100.0)

    def test_auc_score_normalized(self):
        auc_score = syndat.scores.discrimination(self.real_data, self.synthetic_data)
        self.assertTrue(isinstance(auc_score, float))
        self.assertGreaterEqual(auc_score, 0.0)
        self.assertLessEqual(auc_score, 100.0)

    def test_auc_score_with_missing_values(self):
        # Introduce missing values in real data
        self.real_data.iloc[::10, 0] = np.nan  # 10% missing data
        auc_score = syndat.scores.discrimination(self.real_data, self.synthetic_data)
        self.assertTrue(isinstance(auc_score, float))
        self.assertGreaterEqual(auc_score, 0.0)
        self.assertLessEqual(auc_score, 100.0)

    def test_auc_category_missing_from_real_after_dropna(self):
        # real rows with category C have missing values and are dropped, synthetic still has C
        rng = np.random.default_rng(0)
        p = [0.475, 0.475, 0.05]
        real = pd.DataFrame({'cat': rng.choice(['A', 'B', 'C'], size=300, p=p), 'num': rng.normal(size=300)})
        real.loc[real['cat'] == 'C', 'num'] = np.nan
        synthetic = pd.DataFrame({'cat': rng.choice(['A', 'B', 'C'], size=300, p=p), 'num': rng.normal(size=300)})
        auc_score = syndat.metrics.discriminator_auc(real, synthetic)
        self.assertLess(auc_score, 0.8)

    def test_auc_score_with_missing_values_drop_col(self):
        # Introduce missing values in real data
        self.real_data.iloc[::2, 0] = np.nan  # 50% missing data -> col drop
        auc_score = syndat.scores.discrimination(self.real_data, self.synthetic_data)
        self.assertTrue(isinstance(auc_score, float))
        self.assertGreaterEqual(auc_score, 0.0)
        self.assertLessEqual(auc_score, 100.0)

    def test_auc_score_with_custom_folds(self):
        auc_score = syndat.scores.discrimination(self.real_data, self.synthetic_data, n_folds=5)
        self.assertTrue(isinstance(auc_score, float))
        self.assertGreaterEqual(auc_score, 0.0)
        self.assertLessEqual(auc_score, 100.0)

    def test_auc_score_with_categorical_data(self):
        auc_score = syndat.scores.discrimination(self.real_data_cat, self.synthetic_data_cat)
        self.assertTrue(isinstance(auc_score, float))
        self.assertGreaterEqual(auc_score, 0.0)
        self.assertLessEqual(auc_score, 100.0)

    def test_missing_in_all_cols_raises_error(self):
        with self.assertRaises(ValueError):
            real = pd.DataFrame({
                'feature1': [1, 2, np.nan, np.nan],
                'feature2': ['A', 'B', np.nan, np.nan]
            })
            synthetic = pd.DataFrame({
                'feature1': [1, 2, np.nan, np.nan],
                'feature2': ['X', 'Y', np.nan, np.nan]
            })
            auc_score = syndat.scores.discrimination(real, synthetic)

    def test_auc_score_uses_shuffled_folds(self):
        captured = {}

        def fake_cross_val_score(estimator, X, y, cv=None, groups=None, scoring=None):
            captured['cv'] = cv
            return np.array([0.75])

        with patch('syndat.metrics.cross_val_score', side_effect=fake_cross_val_score):
            auc_score = syndat.metrics.discriminator_auc(self.real_data, self.synthetic_data)
        self.assertEqual(auc_score, 0.75)
        self.assertIsInstance(captured['cv'], StratifiedKFold)
        self.assertTrue(captured['cv'].shuffle)
        self.assertEqual(captured['cv'].random_state, 42)

    def test_auc_score_is_deterministic(self):
        auc_score_1 = syndat.metrics.discriminator_auc(self.real_data, self.synthetic_data)
        auc_score_2 = syndat.metrics.discriminator_auc(self.real_data, self.synthetic_data)
        self.assertEqual(auc_score_1, auc_score_2)

    def test_auc_score_with_group_column(self):
        # Group ids differ between real and synthetic data: they must not be treated as categorical features.
        real = pd.DataFrame({
            'feature1': np.arange(20, dtype=float),
            'SUBJID': [f'S{i // 2}' for i in range(20)],
        })
        synthetic = pd.DataFrame({
            'feature1': np.arange(20, 40, dtype=float),
            'SUBJID': [f'T{i // 2}' for i in range(20)],
        })
        captured = {}

        def fake_cross_val_score(estimator, X, y, cv=None, groups=None, scoring=None):
            captured.update(cv=cv, X=X, y=y, groups=groups)
            return np.array([0.5])

        with patch('syndat.metrics.cross_val_score', side_effect=fake_cross_val_score):
            auc_score = syndat.metrics.discriminator_auc(real, synthetic, n_folds=2, group_col='SUBJID')

        self.assertEqual(auc_score, 0.5)
        self.assertIsInstance(captured['cv'], StratifiedGroupKFold)
        self.assertNotIn('SUBJID', captured['X'].columns)
        self.assertEqual(len(captured['groups']), len(captured['X']))
        folds = np.full(len(captured['groups']), -1)
        for fold, (_, test_index) in enumerate(captured['cv'].split(captured['X'], captured['y'], captured['groups'])):
            folds[test_index] = fold
        for group in np.unique(captured['groups']):
            self.assertEqual(len(np.unique(folds[captured['groups'] == group])), 1)

    def test_auc_score_group_column_missing_raises_error(self):
        with self.assertRaises(ValueError):
            syndat.metrics.discriminator_auc(self.real_data, self.synthetic_data, group_col='SUBJID')
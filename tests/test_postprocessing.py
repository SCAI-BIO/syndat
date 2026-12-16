import unittest
import pandas as pd
import numpy as np

from syndat import normalize_scale, assert_minmax, normalize_float_precision


class TestPostprocessing(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.real = pd.DataFrame({
            "float1": np.linspace(10.0, 20.0, 100),
            "float2": np.arange(0.0, 50.0, 0.5)
        })

        self.synthetic = pd.DataFrame({
            "float1": np.linspace(0.0, 1.0, 100),
            "float2": np.random.normal(25.0, 5.0, 100)
        })

    def test_normalize_scale_matches_range(self):
        scaled = normalize_scale(self.real, self.synthetic)
        for col in self.synthetic.columns:
            real_min, real_max = self.real[col].min(), self.real[col].max()
            scaled_min, scaled_max = scaled[col].min(), scaled[col].max()

            self.assertAlmostEqual(scaled_min, real_min, places=5)
            self.assertAlmostEqual(scaled_max, real_max, places=5)

    def test_normalize_scale_leaves_text_columns_untouched(self):
        real = pd.DataFrame({
            "age": [30.0, 40.0],
            "weight": [60.5, 80.0],
            "sex": ["F", "M"],
        })
        synthetic = pd.DataFrame({
            "age": [31.0, 41.0],
            "weight": [50.0, 90.0],
            "sex": ["F", "F"],
        })

        scaled = normalize_scale(real, synthetic)

        pd.testing.assert_series_equal(scaled["sex"], synthetic["sex"])
        self.assertAlmostEqual(scaled["age"].min(), 30.0)
        self.assertAlmostEqual(scaled["age"].max(), 40.0)
        self.assertAlmostEqual(scaled["weight"].min(), 60.5)
        self.assertAlmostEqual(scaled["weight"].max(), 80.0)

    def test_normalize_scale_leaves_non_float_columns_untouched(self):
        real = pd.DataFrame({"count": [0, 100]})
        synthetic = pd.DataFrame({"count": [1, 2]})

        scaled = normalize_scale(real, synthetic)

        pd.testing.assert_series_equal(scaled["count"], synthetic["count"])

    def test_normalize_scale_ignores_synthetic_only_columns(self):
        real = pd.DataFrame({"float1": [0.0, 10.0]})
        synthetic = pd.DataFrame({"float1": [0.0, 1.0], "extra": [5.0, 5.0]})

        scaled = normalize_scale(real, synthetic)

        pd.testing.assert_series_equal(scaled["extra"], synthetic["extra"])
        self.assertAlmostEqual(scaled["float1"].min(), 0.0)
        self.assertAlmostEqual(scaled["float1"].max(), 10.0)

    def test_normalize_scale_keeps_constant_columns(self):
        real = pd.DataFrame({"float1": [10.0, 20.0]})

        within = normalize_scale(real, pd.DataFrame({"float1": [15.0, 15.0]}))
        self.assertTrue((within["float1"] == 15.0).all())

        above = normalize_scale(real, pd.DataFrame({"float1": [25.0, 25.0]}))
        self.assertTrue((above["float1"] == 20.0).all())

    def test_assert_minmax_clip_within_range(self):
        clipped = assert_minmax(self.real, self.synthetic, method="clip")
        for col in clipped.columns:
            self.assertGreaterEqual(clipped[col].min(), self.real[col].min())
            self.assertLessEqual(clipped[col].max(), self.real[col].max())

    def test_normalize_float_precision_rounding(self):
        # Make float2 rounded to 0.5 steps in real
        real = pd.DataFrame({
            "float2": np.arange(0, 10, 0.5)
        })
        synthetic = pd.DataFrame({
            "float2": [0.1, 0.9, 1.4, 2.6, 3.7]
        })

        adjusted = normalize_float_precision(real, synthetic)
        expected = pd.Series([0.0, 1.0, 1.5, 2.5, 3.5], name="float2")

        pd.testing.assert_series_equal(adjusted["float2"], expected)


if __name__ == "__main__":
    unittest.main()

import unittest
import tempfile
import pandas as pd
import numpy as np
import os

from syndat import plot_shap_discrimination


class TestPlotShapDiscrimination(unittest.TestCase):

    def setUp(self):
        # Create sample data for testing
        self.real = pd.DataFrame(np.random.normal(size=(100, 5)), columns=[f"feature_{i}" for i in range(5)])
        self.synthetic = pd.DataFrame(np.random.normal(size=(100, 5)), columns=[f"feature_{i}" for i in range(5)])

        # Define the path where the plot will be temporarily saved
        self.save_path = "test_shap_plot.png"

    def test_plot_shap_discrimination(self):
        # Call the function with test data and save_path
        plot_shap_discrimination(self.real, self.synthetic, save_path=self.save_path)

        # Check if the plot file was created
        self.assertTrue(os.path.exists(self.save_path), "SHAP plot file was not created.")

    def test_plot_shap_discrimination_handles_categorical_columns(self):
        real = self.real.copy()
        synthetic = self.synthetic.copy()
        real["condition"] = np.random.choice(["A", "B", "C"], len(real))
        synthetic["condition"] = np.random.choice(["A", "B"], len(synthetic))
        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "shap_plot.png")
            plot_shap_discrimination(real, synthetic, save_path=save_path)
            self.assertTrue(os.path.exists(save_path))

    def test_plot_shap_discrimination_does_not_mutate_inputs(self):
        real_before = self.real.copy(deep=True)
        synthetic_before = self.synthetic.copy(deep=True)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "shap_plot.png")
            # Call twice: the second call is the #162 regression scenario.
            plot_shap_discrimination(self.real, self.synthetic, save_path=save_path)
            plot_shap_discrimination(self.real, self.synthetic, save_path=save_path)
            self.assertTrue(os.path.exists(save_path))
        self.assertNotIn("label", self.real.columns)
        self.assertNotIn("label", self.synthetic.columns)
        pd.testing.assert_frame_equal(self.real, real_before)
        pd.testing.assert_frame_equal(self.synthetic, synthetic_before)

    def test_plot_shap_discrimination_preserves_existing_label_column(self):
        self.real["label"] = 7
        self.synthetic["label"] = 9
        real_before = self.real.copy(deep=True)
        synthetic_before = self.synthetic.copy(deep=True)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "shap_plot.png")
            plot_shap_discrimination(self.real, self.synthetic, save_path=save_path)
        pd.testing.assert_frame_equal(self.real, real_before)
        pd.testing.assert_frame_equal(self.synthetic, synthetic_before)

    def tearDown(self):
        # Remove the file if it exists after the test
        if os.path.exists(self.save_path):
            os.remove(self.save_path)

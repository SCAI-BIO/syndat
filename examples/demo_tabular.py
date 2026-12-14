"""End-to-end demo of syndat on one real dataset and its synthetic twin.

Real data: Cleveland heart disease data from the UCI repository (CC BY 4.0),
303 patients with 14 mixed features. Synthetic data: a Gaussian copula fitted
on the same data, shipped alongside it. Both live in ``examples/data``.

Run from the repository root:

    python examples/demo_tabular.py

Plots are written to ``examples/output``.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pandas as pd

import syndat
from demo_data import make_synthetic, load_real, load_synthetic, train_holdout_split

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# syndat logs a line per feature it has to skip; that is noise in a demo.
logging.getLogger("syndat").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def main() -> None:
    real = load_real()
    synthetic = load_synthetic()

    section("Data")
    print(f"real      {real.shape[0]:>4} rows x {real.shape[1]} columns")
    print(f"synthetic {synthetic.shape[0]:>4} rows x {synthetic.shape[1]} columns")
    print(f"missing values in real data: {int(real.isna().sum().sum())}")
    print()
    print(real.head(3).to_string())

    section("Feature distributions (Jensen-Shannon distance)")
    jsd = syndat.metrics.jensen_shannon_distance(real, synthetic)
    jsd_frame = pd.DataFrame.from_dict(jsd, orient="index", columns=["jsd"])
    jsd_frame = jsd_frame.sort_values("jsd", ascending=False)
    print(jsd_frame.round(3).to_string())

    section("Correlation structure")
    correlation_difference = syndat.metrics.normalized_correlation_difference(real, synthetic)
    print(f"normalized correlation difference: {correlation_difference:.3f}")
    print("0 would mean identical correlation matrices, 1 maximally different.")

    section("Discrimination")
    auc = syndat.metrics.discriminator_auc(real, synthetic)
    print(f"discriminator AUC: {auc:.3f}")
    print("0.5 means a classifier cannot tell the two apart, 1.0 means it always can.")

    section("Aggregated scores (0-100, higher is better)")
    print(f"distribution  {syndat.scores.distribution(real, synthetic):6.1f}")
    print(f"correlation   {syndat.scores.correlation(real, synthetic):6.1f}")
    print(f"discrimination {syndat.scores.discrimination(real, synthetic):5.1f}")

    section("Fitting on a train split and scoring against a holdout")
    fit_split, holdout = train_holdout_split(real, test_size=0.2, random_state=42)
    refit = make_synthetic(fit_split, n_samples=len(holdout) * 2, random_state=42)
    print(f"fit on {len(fit_split)} rows, evaluate on {len(holdout)} held-out rows")
    print()
    against_training = (
        syndat.scores.distribution(fit_split, refit),
        syndat.scores.correlation(fit_split, refit),
        syndat.scores.discrimination(fit_split, refit),
    )
    against_holdout = (
        syndat.scores.distribution(holdout, refit),
        syndat.scores.correlation(holdout, refit),
        syndat.scores.discrimination(holdout, refit),
    )
    print(f"{'':14}{'vs training split':>19}{'vs holdout':>13}")
    for name, training, held_out in zip(
        ["distribution", "correlation", "discrimination"], against_training, against_holdout
    ):
        print(f"{name:14}{training:19.1f}{held_out:13.1f}")
    print()
    print("The training numbers flatter the generator, because the rows it was")
    print("fitted on are the rows it is scored against. Report the holdout column.")

    section("Plots")
    OUTPUT_DIR.mkdir(exist_ok=True)
    distribution_dir = OUTPUT_DIR / "distributions"
    distribution_dir.mkdir(exist_ok=True)
    syndat.visualization.plot_distributions(real, synthetic, str(distribution_dir))
    # plot_shap_discrimination trains a classifier on the raw frame, so it needs
    # numbers. Feed it the labelled columns as integer codes.
    coded_real, coded_synthetic = real.copy(), synthetic.copy()
    for frame in (coded_real, coded_synthetic):
        for column in real.columns:
            if not pd.api.types.is_numeric_dtype(frame[column]):
                frame[column] = frame[column].astype("category").cat.codes
    syndat.visualization.plot_shap_discrimination(
        coded_real, coded_synthetic, save_path=str(OUTPUT_DIR / "shap_discrimination.png")
    )
    print(f"wrote plots to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

"""Demo data for syndat: one real clinical dataset and a synthetic twin.

The real data is the Cleveland subset of the UCI Heart Disease dataset (303
patients, 14 features, CC BY 4.0). See ``examples/data/README.md`` for the
citation and the terms.

The synthetic data is generated with a Gaussian copula fitted on the real data.
It is deliberately a *baseline* generator: it reproduces the marginal
distributions and the rank correlation structure, but it has no notion of
privacy, so treat it as evaluation material and not as a de-identified release.

Run this file to regenerate the synthetic CSV:

    python examples/demo_data.py --n-samples 500 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

DATA_DIR = Path(__file__).resolve().parent / "data"
REAL_CSV = DATA_DIR / "heart_disease_cleveland.csv"
SYNTHETIC_CSV = DATA_DIR / "heart_disease_synthetic.csv"

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Coded columns from the UCI documentation, in the order given there.
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "num"]

LABELS: Dict[str, Dict[int, str]] = {
    "sex": {0: "female", 1: "male"},
    "cp": {
        1: "typical angina",
        2: "atypical angina",
        3: "non-anginal pain",
        4: "asymptomatic",
    },
    "fbs": {0: "<=120 mg/dl", 1: ">120 mg/dl"},
    "restecg": {0: "normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exang": {0: "no", 1: "yes"},
    "slope": {1: "upsloping", 2: "flat", 3: "downsloping"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "normal", 6: "fixed defect", 7: "reversible defect"},
    "num": {0: "none", 1: "mild", 2: "moderate", 3: "severe", 4: "very severe"},
}


def _apply_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace the integer codes with the labels from the UCI description.

    Idempotent: a column that already holds labels passes through unchanged, so
    the same function works for the real CSV and for the generated CSV. Missing
    codes stay missing instead of turning into a ``"nan"`` string, because the
    real data does contain a few of them.
    """
    out = frame.copy()
    for column, mapping in LABELS.items():
        if column not in out.columns:
            continue
        codes = pd.to_numeric(out[column], errors="coerce")
        present = codes.dropna()
        if present.empty or not (present % 1 == 0).all():
            continue
        out[column] = codes.map(
            lambda value: mapping.get(int(value), str(int(value)))
            if pd.notna(value)
            else pd.NA
        )
    return out


def load_real(path: Path | str = REAL_CSV) -> pd.DataFrame:
    """Load the real Cleveland heart disease data, labelled and typed."""
    return _apply_labels(pd.read_csv(path))


def load_synthetic(path: Path | str = SYNTHETIC_CSV) -> pd.DataFrame:
    """Load the shipped synthetic twin of the real data."""
    return _apply_labels(pd.read_csv(path))


def train_holdout_split(
    real: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the real data into a fitting set and a held-out evaluation set.

    Fit any generator on the first frame only. Scoring the synthetic data
    against the second frame keeps the metrics honest: a generator that
    memorised the fitting rows can no longer look good.
    """
    shuffled = real.sample(frac=1.0, random_state=random_state)
    n_holdout = max(1, int(round(len(shuffled) * test_size)))
    return shuffled.iloc[n_holdout:].reset_index(drop=True), shuffled.iloc[
        :n_holdout
    ].reset_index(drop=True)


def fit_gaussian_copula(
    data: pd.DataFrame, columns: List[str], random_state: int = 42
):
    """Fit a Gaussian copula on ``columns`` and return a sampling function.

    Each column is mapped to normal scores: numeric columns through the
    empirical CDF, categorical columns through the midpoint of their cumulative
    frequency. The correlation matrix of those scores is then used to draw new
    correlated normal samples, which are pushed back through the empirical
    marginals. Marginals are therefore reproduced closely and sampled values
    stay inside the observed range of the real data.

    :param data: The data to fit on.
    :param columns: Columns to include.
    :param random_state: Seed for the sampling.
    :return: ``sample(n_samples) -> DataFrame``.
    """
    n_rows = len(data)
    scores = np.empty((n_rows, len(columns)), dtype=float)
    marginals: List[dict] = []

    for position, column in enumerate(columns):
        series = data[column]
        if column in CATEGORICAL:
            text = series.astype("object").where(series.notna(), "missing").astype(str)
            levels, counts = np.unique(text, return_counts=True)
            upper = np.cumsum(counts) / n_rows
            lower = upper - counts / n_rows
            lookup = dict(zip(levels, norm.ppf((lower + upper) / 2)))
            scores[:, position] = text.map(lookup).to_numpy()
            marginals.append({"kind": "categorical", "levels": levels, "upper": upper})
        else:
            values = series.to_numpy(dtype=float)
            ranks = pd.Series(values).rank(method="average").to_numpy()
            scores[:, position] = norm.ppf(ranks / (n_rows + 1))
            decimals = 0
            if series.dtype.kind == "f":
                fractions = series.astype(str).str.split(".").str[-1]
                decimals = int(fractions.str.len().max()) if len(fractions) else 0
            marginals.append(
                {"kind": "numeric", "sorted": np.sort(values), "decimals": decimals}
            )

    constant = scores.std(axis=0) == 0
    scores[:, constant] = 0.0
    correlation = np.corrcoef(scores, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0)
    correlation[constant, :] = 0.0
    correlation[:, constant] = 0.0
    np.fill_diagonal(correlation, 1.0)

    # A small ridge keeps the matrix positive definite even when a column is
    # constant or the sample is small enough for the correlation matrix to go
    # singular.
    n_features = len(columns)
    correlation = (1 - 1e-6) * correlation + 1e-6 * np.eye(n_features)
    cholesky = np.linalg.cholesky(correlation)
    rng = np.random.default_rng(random_state)

    def sample(n_samples: int) -> pd.DataFrame:
        uniforms = norm.cdf(rng.standard_normal((n_samples, n_features)) @ cholesky.T)
        out = {}
        for position, (column, marginal) in enumerate(zip(columns, marginals)):
            column_uniforms = uniforms[:, position]
            if marginal["kind"] == "categorical":
                index = np.searchsorted(marginal["upper"], column_uniforms, side="left")
                index = np.clip(index, 0, len(marginal["levels"]) - 1)
                out[column] = marginal["levels"][index]
            else:
                values = np.quantile(marginal["sorted"], column_uniforms)
                out[column] = np.round(values, marginal["decimals"])
        return pd.DataFrame(out)

    return sample


def make_synthetic(
    real: pd.DataFrame, n_samples: int = 500, random_state: int = 42
) -> pd.DataFrame:
    """Generate synthetic rows that mimic ``real``.

    The copula is fitted on complete cases only. The real Cleveland data has a
    handful of missing ``ca`` and ``thal`` values; leaving them in the synthetic
    output would be a modelling choice of its own, so this baseline just avoids
    them and the demo keeps the missingness in the real frame.
    """
    columns = [column for column in real.columns if column in NUMERIC or column in CATEGORICAL]
    complete = real[columns].dropna()
    sample = fit_gaussian_copula(complete, columns, random_state=random_state)
    synthetic = sample(n_samples)
    for column in NUMERIC:
        if real[column].dtype.kind == "i":
            synthetic[column] = synthetic[column].round().astype(int)
    return synthetic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=SYNTHETIC_CSV)
    args = parser.parse_args()

    real = load_real()
    synthetic = make_synthetic(real, n_samples=args.n_samples, random_state=args.seed)
    synthetic.to_csv(args.out, index=False)
    print(f"wrote {len(synthetic)} rows to {args.out}")


if __name__ == "__main__":
    main()

"""
Generate a high-dimensional synthetic classification dataset with realistic missing values.
Mimics real-world tabular data from predictive modeling internships.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from pathlib import Path

RANDOM_STATE = 42
N_SAMPLES = 5000
N_FEATURES = 80
N_INFORMATIVE = 25
N_REDUNDANT = 20
N_REPEATED = 5
N_CLASSES = 2
MISSING_RATE = 0.22  # ~22% missing values overall


def generate_synthetic_dataset(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    n_informative: int = N_INFORMATIVE,
    n_redundant: int = N_REDUNDANT,
    n_repeated: int = N_REPEATED,
    n_classes: int = N_CLASSES,
    missing_rate: float = MISSING_RATE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Create a binary classification dataset with many features and missing values.
    Features include informative, redundant, and noise features.
    Missingness is introduced primarily as MCAR with some MAR patterns.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=n_repeated,
        n_classes=n_classes,
        n_clusters_per_class=2,
        weights=[0.55, 0.45],  # slight imbalance
        flip_y=0.18,           # more label noise → harder problem (~78% accuracy)
        class_sep=0.65,        # lower separation
        random_state=random_state,
    )

    feature_names = [f"feat_{i:03d}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    # Introduce missing values (MCAR mostly)
    rng = np.random.default_rng(random_state)
    mask = rng.random(df[feature_names].shape) < missing_rate
    df[feature_names] = df[feature_names].mask(mask)

    # Add a few MAR-style missing patterns (missingness depends on another feature)
    # e.g., higher values of feat_000 more likely to have missing in nearby features
    if n_features > 10:
        high_vals = df["feat_000"] > df["feat_000"].quantile(0.7)
        for col in ["feat_001", "feat_002", "feat_005"]:
            extra_miss = high_vals & (rng.random(len(df)) < 0.15)
            df.loc[extra_miss, col] = np.nan

    return df


def save_raw_data(df: pd.DataFrame, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "synthetic_predictive_data.csv"
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"

    print("Generating high-dimensional synthetic dataset with missing values...")
    df = generate_synthetic_dataset()
    path = save_raw_data(df, raw_dir)

    n_missing = df.isna().sum().sum()
    total_cells = df.shape[0] * (df.shape[1] - 1)
    print(f"Saved to: {path}")
    print(f"Shape: {df.shape}")
    print(f"Missing values: {n_missing} ({100 * n_missing / total_cells:.1f}% of feature cells)")
    print(f"Target distribution:\n{df['target'].value_counts(normalize=True)}")

"""
Comprehensive data preprocessing pipeline.
Implements multiple missing-value imputation strategies and cleaning steps
used during the Elevvo Pathways ML Engineering Internship.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


class DataPreprocessor:
    """
    End-to-end preprocessing for high-dimensional tabular data with missing values.
    Supports multiple imputation strategies and tracks missing-value reduction.
    """

    def __init__(
        self,
        strategy: str = "iterative",
        n_neighbors: int = 5,
        random_state: int = 42,
        scale: bool = True,
    ):
        """
        Parameters
        ----------
        strategy : {'mean', 'median', 'most_frequent', 'knn', 'iterative'}
            Imputation strategy.
        n_neighbors : int
            Used only for KNN imputation.
        random_state : int
            For reproducibility of iterative imputer.
        scale : bool
            Whether to apply StandardScaler after imputation.
        """
        self.strategy = strategy
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        self.scale = scale
        self.feature_columns_: Optional[List[str]] = None
        self.pipeline_: Optional[Pipeline] = None
        self.missing_stats_: Dict = {}

    def _build_imputer(self):
        if self.strategy == "knn":
            return KNNImputer(n_neighbors=self.n_neighbors)
        elif self.strategy == "iterative":
            return IterativeImputer(
                random_state=self.random_state,
                max_iter=10,
                tol=1e-3,
                n_nearest_features=20,
            )
        else:
            return SimpleImputer(strategy=self.strategy)

    def fit(self, df: pd.DataFrame, target_col: str = "target") -> "DataPreprocessor":
        """Fit the preprocessor on training data."""
        self.feature_columns_ = [c for c in df.columns if c != target_col]
        X = df[self.feature_columns_]

        # Record original missingness
        total_cells = X.size
        missing_before = int(X.isna().sum().sum())
        self.missing_stats_["before"] = {
            "total_missing": missing_before,
            "pct_missing": 100.0 * missing_before / total_cells if total_cells else 0.0,
            "columns_with_missing": int((X.isna().sum() > 0).sum()),
        }

        steps = [("imputer", self._build_imputer())]
        if self.scale:
            steps.append(("scaler", StandardScaler()))

        self.pipeline_ = Pipeline(steps)
        self.pipeline_.fit(X)
        return self

    def transform(self, df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
        """Apply fitted preprocessing and return cleaned DataFrame."""
        if self.pipeline_ is None or self.feature_columns_ is None:
            raise RuntimeError("Preprocessor must be fitted before transform.")

        X = df[self.feature_columns_].copy()
        X_trans = self.pipeline_.transform(X)

        # Rebuild DataFrame
        clean_df = pd.DataFrame(
            X_trans, columns=self.feature_columns_, index=df.index
        )
        if target_col in df.columns:
            clean_df[target_col] = df[target_col].values

        # Missingness after (should be ~0)
        missing_after = int(clean_df[self.feature_columns_].isna().sum().sum())
        total_cells = clean_df[self.feature_columns_].size
        self.missing_stats_["after"] = {
            "total_missing": missing_after,
            "pct_missing": 100.0 * missing_after / total_cells if total_cells else 0.0,
        }
        reduction = (
            100.0
            * (self.missing_stats_["before"]["total_missing"] - missing_after)
            / max(self.missing_stats_["before"]["total_missing"], 1)
        )
        self.missing_stats_["reduction_pct"] = reduction

        return clean_df

    def fit_transform(
        self, df: pd.DataFrame, target_col: str = "target"
    ) -> pd.DataFrame:
        return self.fit(df, target_col).transform(df, target_col)

    def get_missing_report(self) -> str:
        """Human-readable summary of missing-value handling."""
        if not self.missing_stats_:
            return "No missing-value statistics available. Fit the preprocessor first."
        before = self.missing_stats_["before"]
        after = self.missing_stats_.get("after", {})
        reduction = self.missing_stats_.get("reduction_pct", 0.0)
        return (
            f"Missing Value Report\n"
            f"--------------------\n"
            f"Before imputation : {before['total_missing']} cells "
            f"({before['pct_missing']:.2f}%) across "
            f"{before['columns_with_missing']} columns\n"
            f"After imputation  : {after.get('total_missing', 'N/A')} cells "
            f"({after.get('pct_missing', 0):.2f}%)\n"
            f"Reduction         : {reduction:.1f}% of original missing values eliminated\n"
            f"Strategy used     : {self.strategy}"
        )


def load_raw_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_processed_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    from generate_data import generate_synthetic_dataset, save_raw_data

    project_root = Path(__file__).resolve().parents[1]
    raw_path = project_root / "data" / "raw" / "synthetic_predictive_data.csv"
    processed_path = project_root / "data" / "processed" / "cleaned_data.csv"

    if not raw_path.exists():
        print("Raw data not found – generating...")
        df_raw = generate_synthetic_dataset()
        save_raw_data(df_raw, raw_path.parent)
    else:
        df_raw = load_raw_data(raw_path)

    print(f"Raw shape: {df_raw.shape}")
    print(f"Missing cells: {df_raw.isna().sum().sum()}")

    preprocessor = DataPreprocessor(strategy="iterative", scale=True)
    df_clean = preprocessor.fit_transform(df_raw)
    save_processed_data(df_clean, processed_path)

    print(preprocessor.get_missing_report())
    print(f"Cleaned data saved to {processed_path}")

"""
Feature correlation analysis and dimensionality reduction.
Removes highly correlated features and applies PCA / SelectKBest
to streamline training (target ~20% reduction in training time).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split


class FeatureSelector:
    """
    Correlation-based filtering + optional supervised selection / PCA.
    """

    def __init__(
        self,
        corr_threshold: float = 0.92,
        method: str = "correlation_and_kbest",
        k_best: int = 40,
        n_components: Optional[int] = None,
        random_state: int = 42,
    ):
        """
        Parameters
        ----------
        corr_threshold : float
            Absolute correlation above which one of a pair is dropped.
        method : str
            'correlation', 'correlation_and_kbest', 'correlation_and_pca'
        k_best : int
            Number of features to keep with SelectKBest.
        n_components : int or None
            PCA components (if method includes PCA).
        """
        self.corr_threshold = corr_threshold
        self.method = method
        self.k_best = k_best
        self.n_components = n_components
        self.random_state = random_state

        self.selected_features_: Optional[List[str]] = None
        self.dropped_correlated_: List[str] = []
        self.pca_: Optional[PCA] = None
        self.selector_: Optional[SelectKBest] = None
        self.corr_matrix_: Optional[pd.DataFrame] = None

    def _drop_highly_correlated(
        self, X: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Drop one feature from each highly correlated pair (upper triangle)."""
        corr = X.corr().abs()
        self.corr_matrix_ = corr
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [
            column
            for column in upper.columns
            if any(upper[column] > self.corr_threshold)
        ]
        self.dropped_correlated_ = to_drop
        return X.drop(columns=to_drop), to_drop

    def fit(
        self, df: pd.DataFrame, target_col: str = "target"
    ) -> "FeatureSelector":
        feature_cols = [c for c in df.columns if c != target_col]
        X = df[feature_cols]
        y = df[target_col]

        # Step 1: correlation filtering
        X_filtered, dropped = self._drop_highly_correlated(X)
        remaining = list(X_filtered.columns)

        if self.method == "correlation":
            self.selected_features_ = remaining
            return self

        if "kbest" in self.method:
            k = min(self.k_best, len(remaining))
            self.selector_ = SelectKBest(score_func=f_classif, k=k)
            self.selector_.fit(X_filtered, y)
            mask = self.selector_.get_support()
            self.selected_features_ = [
                f for f, m in zip(remaining, mask) if m
            ]
            return self

        if "pca" in self.method:
            n_comp = self.n_components or min(40, len(remaining))
            self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
            self.pca_.fit(X_filtered)
            # For PCA we keep the transformed space; feature names become PC_*
            self.selected_features_ = [f"PC_{i}" for i in range(n_comp)]
            return self

        self.selected_features_ = remaining
        return self

    def transform(
        self, df: pd.DataFrame, target_col: str = "target"
    ) -> pd.DataFrame:
        if self.selected_features_ is None:
            raise RuntimeError("FeatureSelector must be fitted first.")

        feature_cols = [c for c in df.columns if c != target_col]
        X = df[feature_cols]

        # Always apply correlation drop first
        X = X.drop(columns=[c for c in self.dropped_correlated_ if c in X.columns])

        if self.selector_ is not None:
            X_sel = self.selector_.transform(X)
            out = pd.DataFrame(
                X_sel, columns=self.selected_features_, index=df.index
            )
        elif self.pca_ is not None:
            X_pca = self.pca_.transform(X)
            out = pd.DataFrame(
                X_pca, columns=self.selected_features_, index=df.index
            )
        else:
            out = X[self.selected_features_].copy()

        if target_col in df.columns:
            out[target_col] = df[target_col].values
        return out

    def fit_transform(
        self, df: pd.DataFrame, target_col: str = "target"
    ) -> pd.DataFrame:
        return self.fit(df, target_col).transform(df, target_col)

    def get_report(self) -> str:
        n_selected = len(self.selected_features_ or [])
        n_dropped_corr = len(self.dropped_correlated_)
        return (
            f"Feature Selection Report\n"
            f"------------------------\n"
            f"Highly correlated features dropped (threshold={self.corr_threshold}): "
            f"{n_dropped_corr}\n"
            f"Dropped features: {self.dropped_correlated_[:10]}"
            f"{'...' if n_dropped_corr > 10 else ''}\n"
            f"Final selected features / components: {n_selected}\n"
            f"Method: {self.method}"
        )


def analyze_correlation_impact(
    df: pd.DataFrame, target_col: str = "target", threshold: float = 0.92
) -> pd.DataFrame:
    """Return a summary of feature pairs exceeding the correlation threshold."""
    feature_cols = [c for c in df.columns if c != target_col]
    corr = df[feature_cols].corr().abs()
    pairs = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            if corr.iloc[i, j] > threshold:
                pairs.append(
                    {
                        "feature_a": feature_cols[i],
                        "feature_b": feature_cols[j],
                        "abs_corr": corr.iloc[i, j],
                    }
                )
    return pd.DataFrame(pairs).sort_values("abs_corr", ascending=False)


if __name__ == "__main__":
    from data_preprocessing import load_raw_data, DataPreprocessor

    project_root = Path(__file__).resolve().parents[1]
    processed_path = project_root / "data" / "processed" / "cleaned_data.csv"

    if not processed_path.exists():
        print("Run data_preprocessing.py first.")
    else:
        df = pd.read_csv(processed_path)
        selector = FeatureSelector(
            corr_threshold=0.90, method="correlation_and_kbest", k_best=35
        )
        df_reduced = selector.fit_transform(df)
        print(selector.get_report())
        print(f"Reduced shape: {df_reduced.shape}")
        out_path = project_root / "data" / "processed" / "reduced_features.csv"
        df_reduced.to_csv(out_path, index=False)
        print(f"Saved to {out_path}")

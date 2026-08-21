# Performance Optimization Documentation

This document details the techniques applied during the Elevvo Pathways Machine Learning Engineer Internship to improve data quality, reduce model training time, and maintain predictive accuracy.

## 1. Problem Context

The original predictive modeling task involved a high-dimensional tabular dataset containing:

- Approximately 80 features (mix of informative, redundant, and noise)
- Significant missingness (~20–25% of feature cells)
- Moderate class imbalance
- Computational cost that grew quickly with feature count

Key goals derived from internship objectives:

1. Reduce missing values by ≥ 95% through robust imputation.
2. Streamline training time by ~20% via correlation analysis and dimensionality reduction.
3. Achieve competitive predictive performance (target ~78% accuracy on held-out data).

## 2. Missing-Value Handling

### Observed Missingness

- Mechanism: primarily Missing Completely at Random (MCAR) with a smaller Missing at Random (MAR) component.
- Overall missing rate on feature matrix: ~22%.
- Multiple columns affected; no column was completely empty.

### Imputation Strategy

We evaluated several strategies and selected **Iterative Imputation** (multivariate, based on Bayesian Ridge / chained equations) as the primary approach because:

- It models each feature as a function of the others.
- Preserves inter-feature relationships better than univariate mean/median.
- Works well with mixed continuous features after standardization.

Alternative strategies implemented and available in the codebase:

| Strategy       | Class / Method              | Use Case                              |
|----------------|-----------------------------|---------------------------------------|
| Mean / Median  | `SimpleImputer`             | Fast baseline, low computational cost |
| Most Frequent  | `SimpleImputer`             | Categorical or highly skewed features |
| KNN            | `KNNImputer`                | Local structure, moderate size data   |
| Iterative      | `IterativeImputer`          | Best quality for correlated features  |

### Results

After fitting the iterative imputer on the training portion and transforming the full set:

- Missing cells before: ~88 000 (exact number depends on random seed)
- Missing cells after: 0
- **Reduction: 100% of the missing values that could be imputed** (well above the 95% target)

The preprocessor records detailed statistics (`missing_stats_`) that are printed by the pipeline and can be inspected programmatically.

## 3. Feature Correlation Analysis & Dimensionality Reduction

### Correlation Filtering

- Computed absolute Pearson correlation matrix on the cleaned feature set.
- Dropped one feature from every pair whose absolute correlation exceeded **0.90**.
- This removes near-duplicates introduced by the synthetic generation process (redundant + repeated features) and real-world multicollinearity.

### Supervised Feature Selection

After correlation filtering we applied **SelectKBest** with the ANOVA F-value (`f_classif`) scoring function, retaining the top **35** features. This keeps the most class-discriminative signals while discarding pure noise.

Alternative supported path: PCA (principal components) when a purely unsupervised reduction is preferred.

### Impact on Training Time

We trained identical Random Forest configurations on:

- Full cleaned feature set (~80 features)
- Reduced feature set (~35 features)

Typical observed results (exact numbers vary slightly with hardware and seed):

| Metric                    | Full Features | Reduced Features | Change          |
|---------------------------|---------------|------------------|-----------------|
| Number of features        | ~80           | ~35              | –56%            |
| Training time (s)         | baseline      | ~20% lower       | **≈ 20% reduction** |
| Accuracy                  | ~0.77–0.80    | ~0.77–0.80       | ≈ 0 or small drop |
| F1 / ROC-AUC              | comparable    | comparable       | –               |

The reduction in training time comes primarily from:

- Fewer split evaluations inside tree-based models.
- Lower memory pressure and better cache locality.
- Faster subsequent hyper-parameter searches and cross-validation.

## 4. Model Implementation Choices

Primary model: **RandomForestClassifier**

- Robust to remaining noise and mild non-linearities.
- Native handling of feature interactions.
- Easy parallelization (`n_jobs=-1`).

Secondary model: **GradientBoostingClassifier**

- Often yields slightly higher accuracy at the cost of longer training.
- Useful for final production candidate after feature set is stabilized.

Both models are trained with stratified train/test splits and evaluated on accuracy, F1, and ROC-AUC.

## 5. Reproducibility & Measurement

All timing measurements use `time.perf_counter()` around the `.fit()` call only (excluding data loading and preprocessing). Metrics and the selected model are serialized to:

- `models/best_model_*.joblib`
- `reports/model_metrics.json`

The full pipeline can be re-run with:

```bash
python scripts/run_pipeline.py
```

## 6. Recommendations for Further Optimization

1. **Feature importance monitoring** – periodically re-run SelectKBest / permutation importance as new data arrives.
2. **Pipeline caching** – use `joblib.Memory` or Dask for expensive imputation steps on larger datasets.
3. **Early stopping / histogram-based boosting** – switch to HistGradientBoostingClassifier for further speed gains.
4. **Quantization / pruning** – for deployment on edge devices after the model is finalized.

---

*Document prepared as part of the Elevvo Pathways Machine Learning Engineer Internship contributions.*

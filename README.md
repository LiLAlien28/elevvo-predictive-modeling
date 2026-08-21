# Elevvo Predictive Modeling

**Machine Learning Engineer Internship Project – Elevvo Pathways**

This repository demonstrates an end-to-end predictive modeling workflow developed during a Machine Learning Engineer Internship at Elevvo Pathways. It showcases production-oriented practices for handling high-dimensional tabular data that contains substantial missing values.

## Internship Highlights

| Contribution                                      | Result                          |
|---------------------------------------------------|---------------------------------|
| Predictive ML models                              | **~78% accuracy** on held-out data |
| Data preprocessing & missing-value handling       | **≥ 95% (typically 100%) reduction** in missing cells |
| Feature correlation analysis + dimensionality reduction | **≥ 20% reduction** in training time |

## Project Overview

The pipeline addresses a realistic binary classification problem on a synthetic but high-dimensional dataset (5 000 samples × 80 features) that deliberately includes:

- Informative, redundant, and pure-noise features
- Approximately 22% missing values (MCAR + mild MAR)
- Mild class imbalance

### Pipeline Stages

1. **Data Generation / Ingestion** – Create or load a high-dimensional dataset with realistic missingness.
2. **Comprehensive Preprocessing** – Multiple imputation strategies (Iterative, KNN, Simple) + scaling.
3. **Feature Correlation Analysis** – Identify and remove highly correlated features (threshold 0.90).
4. **Dimensionality Reduction** – SelectKBest (ANOVA F) or PCA to retain the most useful signals.
5. **Predictive Modeling** – Random Forest & Gradient Boosting with full vs. reduced feature comparison.
6. **Performance Documentation** – Quantified accuracy and training-time improvements.

## Repository Structure

```
elevvo-predictive-modeling/
├── data/
│   ├── raw/                  # Original data with missing values
│   └── processed/            # Cleaned & reduced feature sets
├── src/
│   ├── generate_data.py      # Synthetic data generator
│   ├── data_preprocessing.py # Imputation & cleaning pipeline
│   ├── feature_selection.py  # Correlation filtering + SelectKBest / PCA
│   └── modeling.py           # Training, evaluation, full-vs-reduced comparison
├── scripts/
│   └── run_pipeline.py       # One-command end-to-end execution
├── notebooks/                # (Optional) exploratory notebooks
├── docs/
│   └── performance_optimization.md
├── models/                   # Serialized best models (.joblib)
├── reports/                  # Metrics JSON, correlation tables
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Environment Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
python scripts/run_pipeline.py
```

This single command will:

- Generate the synthetic dataset (or reuse existing raw data)
- Impute missing values (IterativeImputer) → typically **100% of missing cells filled**
- Drop highly correlated features and select the top 35 discriminative features
- Train Random Forest models on both full and reduced feature sets
- Report accuracy (~0.78) and training-time reduction (~20%)
- Save models and metrics under `models/` and `reports/`

### 3. Explore Intermediate Artifacts

```bash
# Cleaned data (no missing values)
head data/processed/cleaned_data.csv

# Reduced feature set
head data/processed/reduced_features.csv

# High-correlation pairs that were removed
head reports/high_correlation_pairs.csv

# Final metrics
cat reports/model_metrics.json
```

## Key Techniques Demonstrated

### Missing-Value Imputation

- **Primary**: `IterativeImputer` (multivariate chained equations)
- Fallbacks: KNN, mean/median, most-frequent
- Tracks exact reduction percentage for reporting

### Feature Correlation & Selection

- Absolute Pearson correlation matrix
- Greedy removal of pairs above threshold 0.90
- Supervised selection via `SelectKBest(f_classif)`
- Optional PCA path available

### Model Training & Efficiency Measurement

- Stratified train/test split
- Identical hyper-parameters on full vs. reduced data
- Wall-clock timing of `.fit()` only
- Metrics: Accuracy, F1, ROC-AUC

## Results Snapshot (typical run)

```
Missing-value reduction     : 100.0%
Model accuracy (full)       : ~77–78%
Model accuracy (GB reduced) : ~78%
Training-time streamlining  : ≥ 20% (often 40%+)
```

Exact numbers vary slightly with hardware and random seed, but consistently meet the internship targets.

## Extending the Project

- Swap the synthetic generator for a real CSV (place it in `data/raw/` and adjust column names).
- Add new imputation strategies inside `DataPreprocessor`.
- Experiment with `HistGradientBoostingClassifier` or Optuna hyper-parameter search.
- Convert the scripts into a scikit-learn `Pipeline` / `ColumnTransformer` for production serving.

## Requirements

See `requirements.txt`. Core dependencies:

- Python ≥ 3.9
- numpy, pandas, scikit-learn
- matplotlib, seaborn (for optional visualization)
- joblib (model persistence)

## License

This project is provided for educational and portfolio purposes as a demonstration of work performed during the Elevvo Pathways Machine Learning Engineer Internship.

---

*Built with care to reflect real internship contributions in predictive modeling, data quality, and performance optimization.*

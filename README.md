# Credit Card Fraud Detection: An Imbalanced Learning Masterclass

> A rigorous, production-style ML pipeline that benchmarks **10 classifiers across 6 algorithmic families** on the ULB Credit Card Fraud dataset — engineered with the Strategy Design Pattern for clean, extensible model evaluation.

---

## Overview

Credit card fraud detection is one of the canonical "needle in a haystack" problems in applied machine learning. The [ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains **284,807 transactions** made by European cardholders over two days in September 2013, of which only **492 are fraudulent** — a fraud rate of **0.172%**.

### The Accuracy Paradox

A trivial classifier that labels every transaction as legitimate achieves **99.83% accuracy** while catching exactly zero fraud cases. This project treats accuracy as a non-metric and instead evaluates all models on:

| Metric | What it measures |
|---|---|
| **Precision** | Of all flagged transactions, how many are actually fraud? (False-alarm cost) |
| **Recall** | Of all actual fraud, how much did we catch? (Missed-fraud cost) |
| **F1-Score** | Harmonic mean of precision and recall — penalises extreme trade-offs |

---

## Architecture

The codebase is built as a clean, script-based Python pipeline (no notebooks) using **Object-Oriented Programming** and the **Strategy Design Pattern**.

```
Credit_Card_Fraud_Detection/
├── src/
│   ├── explore_data.py          # EDA — class distribution visualisation
│   ├── data_prep.py             # RobustScaler + stratified train/test split
│   ├── main.py                  # Orchestration: train → evaluate → report
│   └── models/
│       ├── base_model.py                    # Abstract Strategy interface
│       ├── logistic_regression_strategy.py
│       ├── random_forest_strategy.py
│       ├── xgboost_strategy.py
│       ├── lightgbm_strategy.py
│       ├── mlp_strategy.py
│       ├── stacking_strategy.py
│       ├── autoencoder_strategy.py
│       ├── tabnet_strategy.py
│       ├── isolation_forest_strategy.py
│       └── catboost_strategy.py
├── data/
│   ├── raw/                     # creditcard.csv (not tracked by git)
│   └── processed/               # RobustScaler-transformed splits
├── reports/
│   ├── figures/                 # Confusion matrices, feature importance plots
│   └── Credit Card Fraud Detection Report.pdf               # Full research report (PDF)
└── requirements.txt
```

Every model implements the same four-method interface (`train`, `predict`, `predict_proba`, `get_params`) defined in `BaseModelStrategy`. The training loop in `main.py` is entirely model-agnostic — adding a new model requires only a single new file and one line in the registry.

---

## Data Preparation

- **Scaling:** `RobustScaler` applied to `Time` and `Amount` (the only two features not already normalised by the dataset's PCA pre-processing). Robust to the heavy-tailed outliers common in transaction amounts.
- **Splitting:** Stratified 80/20 train/test split (`stratify=y`) to guarantee the 578:1 class ratio is preserved in both partitions.

| Split | Rows | Fraud cases |
|---|---|---|
| Training | 227,845 | 394 (0.1729%) |
| Test | 56,962 | 98 (0.1720%) |

---

## Models Evaluated

| # | Model | Family | Imbalance Strategy |
|---|---|---|---|
| 1 | Logistic Regression | Linear baseline | `class_weight='balanced'` |
| 2 | Random Forest | Bagging ensemble | `class_weight='balanced'` |
| 3 | XGBoost | Gradient boosting | `scale_pos_weight` (dynamic, ≈578) |
| 4 | LightGBM | Gradient boosting | `class_weight='balanced'` |
| 5 | MLP | Neural network | — |
| 6 | **Stacking Ensemble** | **Meta-learning** | Per-base-estimator (see below) |
| 7 | Autoencoder | Deep anomaly detection | Train on Class=0 only |
| 8 | TabNet | Attentional deep learning | `weights=1` (auto-balanced) |
| 9 | Isolation Forest | Unsupervised anomaly detection | `contamination=0.0017` |
| 10 | CatBoost | Symmetric gradient boosting | `auto_class_weights='Balanced'` |

### Stacking Ensemble — Architecture Detail

The top-performing model uses a two-level stacking architecture:

- **Base level (5 estimators):** RandomForest · XGBoost · LightGBM · MLP · CatBoost — trained via 5-fold cross-validation to produce out-of-fold predictions
- **Meta level:** Logistic Regression trained on the stacked out-of-fold predictions

The diversity of algorithmic families (bagging, boosting ×3, neural net) is the critical design choice — it reduces inter-estimator correlation and maximises the signal available to the meta-learner.

---

## Key Results

| Model | Precision | Recall | F1-Score |
|---|---|---|---|
| Logistic Regression | 0.0600 | **0.9184** | 0.1127 |
| Random Forest | 0.9167 | 0.7857 | 0.8462 |
| XGBoost | 0.8831 | 0.8673 | 0.8751 |
| LightGBM | 0.8929 | 0.8673 | 0.8800 |
| MLP | 0.8261 | 0.7755 | 0.8000 |
| **Stacking Ensemble** | **0.9318** | 0.8367 | **0.8817** |
| Autoencoder | 0.0490 | 0.6939 | 0.0914 |
| TabNet | 0.7727 | **0.8776** | 0.8219 |
| Isolation Forest | 0.0361 | 0.5816 | 0.0679 |
| CatBoost | 0.8065 | 0.8163 | 0.8114 |

### Notable findings

- **Stacking wins** with the highest F1 (0.8817) and by far the best precision (0.9318) — meaning 93% of its fraud alerts are genuine. The addition of CatBoost as the fifth base estimator was the architectural decision that pushed it past LightGBM.
- **Logistic Regression** is a hypersensitive alarm system: near-perfect recall (91.8%) but precision of 6% — it flags nearly everything as fraud and would be operationally unusable.
- **Unsupervised detectors (Isolation Forest, Autoencoder) underperform** significantly. Modern fraudsters deliberately mimic the statistical signatures of legitimate transactions, defeating feature-distribution-based anomaly scoring. The Autoencoder achieves reasonable recall (69%) but precision collapses to 5%, generating overwhelming false-alarm noise.
- **TabNet** achieves the second-best recall (87.8%) with solid precision — a promising result for a model that requires no hand-tuned class weights, relying entirely on sequential attention for feature selection.

---

## macOS Apple Silicon / OpenMP Note

XGBoost, LightGBM, CatBoost, and PyTorch each ship their own copy of the OpenMP runtime. Loading more than one in the same process triggers a segmentation fault on macOS (both Intel and Apple Silicon).

This project handles it natively without any system-level configuration changes:

1. **Environment variables** set at the top of `main.py` before any ML library is imported:
   ```python
   os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
   os.environ['OMP_NUM_THREADS'] = '1'
   # ... (see main.py for the full block)
   ```

2. **`n_jobs=1`** on every XGBoost and LightGBM instance (including inside the Stacking CV loop).
3. **`thread_count=1`** on every CatBoost instance.

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/NadavCohen10/Credit_Card_Fraud_Detection.git
cd Credit_Card_Fraud_Detection

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset
#    Place creditcard.csv inside data/raw/
#    Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

# 5. Prepare the data (scaling + stratified split)
python3 src/data_prep.py

# 6. Run the full 10-model benchmark
python3 src/main.py
```

Outputs written to `reports/figures/`:
- `class_distribution.png` — class imbalance bar chart (log scale)
- `confusion_matrix_<model>.png` — one per model (10 total)
- `feature_importance_xgb.png` — LightGBM top-10 feature importances

---

## Dependencies

| Package | Purpose |
|---|---|
| scikit-learn | Logistic Regression, Random Forest, MLP, Isolation Forest, preprocessing |
| xgboost | XGBoost classifier |
| lightgbm | LightGBM classifier |
| catboost | CatBoost classifier |
| torch | PyTorch Autoencoder |
| pytorch-tabnet | TabNet classifier |
| pandas / numpy | Data manipulation |
| matplotlib / seaborn | Visualisation |

See `requirements.txt` for pinned versions.

---

## Authors

Nadav Cohen · Ronen Chereshnya  
Department of Computer Science, Ariel University

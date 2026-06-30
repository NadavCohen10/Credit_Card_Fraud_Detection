"""Main orchestration script for the credit card fraud detection benchmark.

Loads the pre-processed train/test splits produced by data_prep.py, trains all
ten model strategies in sequence, evaluates each on the held-out test set, saves
confusion-matrix figures headlessly to reports/figures/, prints a combined
results table as LaTeX, and generates the LightGBM feature-importance plot.

Thread-safety note (macOS):
    XGBoost, LightGBM, CatBoost, and PyTorch each bundle their own OpenMP
    runtime.  Loading more than one in the same process causes a segfault on
    macOS unless the duplicate-library flag and thread caps are set *before*
    any of those libraries are imported.  The os.environ block below must
    therefore remain at the very top of this file.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'

import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.models.autoencoder_strategy import AutoencoderStrategy
from src.models.catboost_strategy import CatBoostStrategy
from src.models.isolation_forest_strategy import IsolationForestStrategy
from src.models.lightgbm_strategy import LightGBMStrategy
from src.models.logistic_regression_strategy import LogisticRegressionStrategy
from src.models.mlp_strategy import MLPStrategy
from src.models.random_forest_strategy import RandomForestStrategy
from src.models.stacking_strategy import StackingStrategy
from src.models.tabnet_strategy import TabNetStrategy
from src.models.xgboost_strategy import XGBoostStrategy

PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load processed splits
# ---------------------------------------------------------------------------
print("Loading processed datasets...")
X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
X_test  = pd.read_csv(PROCESSED_DIR / "X_test.csv")
y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
y_test  = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()
print(f"  X_train: {X_train.shape}  |  X_test: {X_test.shape}\n")

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
models = [
    LogisticRegressionStrategy(random_state=42),
    RandomForestStrategy(n_estimators=100, random_state=42),
    XGBoostStrategy(n_estimators=100, random_state=42),
    LightGBMStrategy(n_estimators=100, random_state=42),
    MLPStrategy(random_state=42),
    StackingStrategy(random_state=42),
    AutoencoderStrategy(epochs=15, random_state=42),
    TabNetStrategy(seed=42),
    IsolationForestStrategy(random_state=42),
    CatBoostStrategy(random_seed=42),
]

cm_filenames = {
    "LogisticRegression": "confusion_matrix_lr.png",
    "RandomForest":       "confusion_matrix_rf.png",
    "XGBoost":            "confusion_matrix_xgb.png",
    "LightGBM":           "confusion_matrix_lgbm.png",
    "MLP":                "confusion_matrix_mlp.png",
    "Stacking":           "confusion_matrix_stacking.png",
    "Autoencoder":        "confusion_matrix_ae.png",
    "TabNet":             "confusion_matrix_tabnet.png",
    "IsolationForest":    "confusion_matrix_if.png",
    "CatBoost":           "confusion_matrix_catboost.png",
}

# ---------------------------------------------------------------------------
# Train → predict → evaluate loop
# ---------------------------------------------------------------------------
results = []

for model in models:
    print(f"Training {model.model_name}...")
    model.train(X_train, y_train)
    print(f"  Done.")

    y_pred = model.predict(X_test)

    print(f"\n=== {model.model_name} — Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Valid", "Fraud"]))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Valid", "Predicted Fraud"],
        yticklabels=["Actual Valid", "Actual Fraud"],
        ax=ax,
        linewidths=0.5,
        linecolor="grey",
    )
    ax.set_title(f"Confusion Matrix — {model.model_name}", fontsize=13, pad=12)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()

    cm_path = FIGURES_DIR / cm_filenames[model.model_name]
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved to: {cm_path}\n")

    results.append({
        "Model":     model.model_name,
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall":    round(recall_score(y_test, y_pred), 4),
        "F1-Score":  round(f1_score(y_test, y_pred), 4),
    })

# ---------------------------------------------------------------------------
# Combined results table
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(results)

print("=== 10-Model Comparison ===")
print(results_df.to_string(index=False))

# ---------------------------------------------------------------------------
# LightGBM feature importance — Top 10
# ---------------------------------------------------------------------------
lgbm_model = next(m for m in models if m.model_name == "LightGBM")
importances = lgbm_model.model.feature_importances_
feature_names = X_train.columns.tolist()

importance_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .head(10)
    .sort_values("Importance", ascending=True)
)

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.barh(
    importance_df["Feature"],
    importance_df["Importance"],
    color="#4C72B0",
    edgecolor="black",
    linewidth=0.5,
)
ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
ax.set_xlabel("Feature Importance (LightGBM split count)")
ax.set_title("Top 10 Most Important Features — LightGBM", fontsize=13, pad=12)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()

fi_path = FIGURES_DIR / "feature_importance_xgb.png"
plt.savefig(fi_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nFeature importance plot saved to: {fi_path}")
print("\nTop 10 features (LightGBM):")
print(importance_df[::-1].to_string(index=False))

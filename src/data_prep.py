"""Data preparation pipeline for the credit card fraud detection project.

Steps performed:
1. Load the raw CSV dataset.
2. Apply RobustScaler to the 'Time' and 'Amount' columns (the only two features
   not already normalised by the dataset's PCA pre-processing).
3. Separate features (X) and target label (y).
4. Split into 80 / 20 train / test sets using stratified sampling to preserve
   the ~0.17% fraud ratio in both partitions.
5. Save the four resulting splits as CSV files under data/processed/.
"""

import pathlib
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).parent.parent
RAW_PATH = ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_PATH)

# RobustScaler uses the median and IQR instead of mean/std, making it resistant
# to the heavy-tailed outliers present in the 'Amount' column (e.g. large purchases).
# 'Time' is also rescaled so all 30 features occupy a comparable numerical range.
scaler = RobustScaler()
df[["Time", "Amount"]] = scaler.fit_transform(df[["Time", "Amount"]])

X = df.drop(columns=["Class"])
y = df["Class"]

# stratify=y is critical: with only 0.17% fraud cases, a naive random split could
# by chance place very few fraud examples in one partition, invalidating evaluation.
# Stratification guarantees that both splits mirror the original 578:1 class ratio.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

print("=== Data Preparation Summary ===")
print(f"  Full dataset      : {df.shape[0]:>7,} rows × {df.shape[1]} cols")
print(f"  X_train shape     : {str(X_train.shape):>15}  |  X_test shape : {X_test.shape}")
print(f"  y_train shape     : {str(y_train.shape):>15}  |  y_test shape : {y_test.shape}")
print()
print(f"  Fraud in train    : {y_train.sum():>4}  ({y_train.mean()*100:.4f}%)")
print(f"  Fraud in test     : {y_test.sum():>4}  ({y_test.mean()*100:.4f}%)")
print()
print(f"  Saved to: {PROCESSED_DIR}")

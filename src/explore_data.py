"""Exploratory analysis of the raw credit card transaction dataset.

Computes class-distribution statistics and saves a bar chart (log-scale y-axis)
to reports/figures/class_distribution.png.  No plt.show() is called; the script
runs fully headlessly.
"""

import pathlib
import pandas as pd
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
FIGURES_DIR = ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# Count valid (0) and fraud (1) transactions
counts = df["Class"].value_counts().sort_index()
labels = ["Valid (0)", "Fraud (1)"]
colors = ["#4C72B0", "#DD8452"]

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(labels, counts.values, color=colors, edgecolor="black", linewidth=0.7)

# Log scale is essential: fraud cases (~492) are invisible next to valid (~284k) on a linear axis
ax.set_yscale("log")
ax.set_ylabel("Number of Transactions (log scale)")
ax.set_title("Class Distribution: Valid vs. Fraud Transactions")

# Annotate each bar with the raw count
for bar, count in zip(bars, counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() * 1.15,
        f"{count:,}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

total = counts.sum()
fraud_pct = counts[1] / total * 100
ax.text(
    0.98, 0.02,
    f"Fraud rate: {fraud_pct:.3f}%",
    transform=ax.transAxes,
    ha="right", va="bottom",
    fontsize=9, color="grey",
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()

out_path = FIGURES_DIR / "class_distribution.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"Valid transactions : {counts[0]:,}")
print(f"Fraud transactions : {counts[1]:,}")
print(f"Fraud rate         : {fraud_pct:.4f}%")
print(f"Figure saved to    : {out_path}")

"""Generate a pie chart visualising the Valid vs. Fraud class distribution.

Saves the figure headlessly to reports/figures/ — no plt.show() is used.
This script is an alternative to explore_data.py and produces a pie-chart
view of the same class-imbalance information.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


def create_pie_chart() -> None:
    """Save a pie chart of the Valid / Fraud class distribution to reports/figures/."""
    os.makedirs("reports/figures", exist_ok=True)

    print("Loading raw dataset...")
    df = pd.read_csv("data/raw/creditcard.csv")

    counts = df["Class"].value_counts()
    labels = ["Valid", "Fraud"]
    colors = ["#2ecc71", "#e74c3c"]  # green for valid, red for fraud

    # Explode the fraud slice outward so it remains visible despite its tiny share (~0.17%)
    explode = (0, 0.4)

    plt.figure(figsize=(8, 8))
    plt.pie(
        counts,
        explode=explode,
        labels=labels,
        colors=colors,
        autopct="%1.3f%%",
        shadow=True,
        startangle=140,
        textprops={"fontsize": 14, "weight": "bold"},
    )
    plt.title("Valid vs. Fraudulent Transactions", fontsize=18, pad=20)

    save_path = "reports/figures/class_distribution_pie.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Pie chart saved to {save_path}")


if __name__ == "__main__":
    create_pie_chart()

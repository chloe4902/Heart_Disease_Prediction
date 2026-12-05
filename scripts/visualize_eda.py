import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/raw/heart_disease.csv")

target = "Heart Disease Status"
out = Path("results/eda/figures")
out.mkdir(parents=True, exist_ok=True)

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = [
    c for c in df.select_dtypes(include=["object", "str"]).columns
    if c != target
]

# 1. Numerical histograms
for col in numeric_cols:
    plt.figure(figsize=(7, 4))
    for cls in ["No", "Yes"]:
        values = df.loc[df[target] == cls, col].dropna()
        plt.hist(values, bins=30, alpha=0.5, label=cls)

    plt.title(f"Distribution of {col} by Heart Disease Status")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / f"hist_{col.replace(' ', '_')}.png", dpi=150)
    plt.close()

# 2. Numerical boxplots
for col in numeric_cols:
    groups = [
        df.loc[df[target] == cls, col].dropna()
        for cls in ["No", "Yes"]
    ]

    plt.figure(figsize=(6, 4))
    plt.boxplot(groups, tick_labels=["No", "Yes"])
    plt.title(f"{col} by Heart Disease Status")
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(out / f"box_{col.replace(' ', '_')}.png", dpi=150)
    plt.close()

# 3. Categorical stacked bar charts
for col in categorical_cols:
    table = pd.crosstab(
        df[col].fillna("Missing"),
        df[target],
        normalize="index"
    )

    table.plot(kind="bar", stacked=True, figsize=(7, 4))
    plt.title(f"{col} vs Heart Disease Status")
    plt.xlabel(col)
    plt.ylabel("Proportion")
    plt.xticks(rotation=0)
    plt.legend(title=target)
    plt.tight_layout()
    plt.savefig(out / f"bar_{col.replace(' ', '_')}.png", dpi=150)
    plt.close()

# 4. Numerical correlation heatmap
corr = df[numeric_cols].corr(method="pearson")

fig, ax = plt.subplots(figsize=(11, 8))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

ax.set_xticks(range(len(numeric_cols)))
ax.set_yticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=45, ha="right")
ax.set_yticklabels(numeric_cols)

for i in range(len(numeric_cols)):
    for j in range(len(numeric_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                ha="center", va="center", fontsize=8)

fig.colorbar(im, ax=ax, label="Pearson Correlation")
ax.set_title("Numerical Feature Correlation Matrix")
fig.tight_layout()
fig.savefig(out / "correlation_heatmap.png", dpi=150)
plt.close(fig)

print("EDA visualizations saved to:", out.resolve())
print("Total figures:", len(list(out.glob("*.png"))))

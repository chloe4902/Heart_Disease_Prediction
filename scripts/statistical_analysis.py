import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, ttest_ind
from pathlib import Path

df = pd.read_csv("data/raw/heart_disease.csv")
target = "Heart Disease Status"

output_dir = Path("results/eda")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Categorical association
cat_cols = [
    c for c in df.select_dtypes(include=["object", "str"]).columns
    if c != target
]

cat_results = []

for col in cat_cols:
    table = pd.crosstab(df[col], df[target])

    chi2, p, dof, expected = chi2_contingency(table)

    n = table.to_numpy().sum()
    r, k = table.shape
    cramers_v = np.sqrt(chi2 / (n * min(r - 1, k - 1)))

    cat_results.append({
        "Feature": col,
        "Chi-square": chi2,
        "p-value": p,
        "Cramers V": cramers_v
    })

cat_result = pd.DataFrame(cat_results).sort_values("p-value")
cat_result.to_csv(output_dir / "categorical_association.csv", index=False)

print("=" * 65)
print("CATEGORICAL FEATURES - CHI-SQUARE AND CRAMER'S V")
print("=" * 65)
print(cat_result.to_string(index=False))

# 2. Numerical comparison
num_cols = df.select_dtypes(include=np.number).columns
num_results = []

for col in num_cols:
    no = df.loc[df[target] == "No", col].dropna()
    yes = df.loc[df[target] == "Yes", col].dropna()

    statistic, p = ttest_ind(yes, no, equal_var=False)

    pooled_std = np.sqrt(
        ((len(yes) - 1) * yes.var() + (len(no) - 1) * no.var())
        / (len(yes) + len(no) - 2)
    )

    cohens_d = (yes.mean() - no.mean()) / pooled_std

    num_results.append({
        "Feature": col,
        "Mean_No": no.mean(),
        "Mean_Yes": yes.mean(),
        "Mean_Difference": yes.mean() - no.mean(),
        "p-value": p,
        "Cohens_d": cohens_d
    })

num_result = pd.DataFrame(num_results).sort_values("p-value")
num_result.to_csv(output_dir / "numerical_association.csv", index=False)

print("\n" + "=" * 65)
print("NUMERICAL FEATURES - WELCH T-TEST AND COHEN'S D")
print("=" * 65)
print(num_result.to_string(index=False))

# 3. Alcohol missingness analysis
df["Alcohol_Missing"] = df["Alcohol Consumption"].isna()

missing_table = pd.crosstab(
    df["Alcohol_Missing"],
    df[target]
)

chi2, p, dof, expected = chi2_contingency(missing_table)

print("\n" + "=" * 65)
print("ALCOHOL CONSUMPTION - MISSINGNESS ANALYSIS")
print("=" * 65)
print(missing_table)
print("\nMissing percentage:", round(df["Alcohol_Missing"].mean() * 100, 2), "%")
print("Chi-square p-value:", p)

print("\nTarget rate by Alcohol missingness:")
print(
    pd.crosstab(
        df["Alcohol_Missing"],
        df[target],
        normalize="index"
    ).round(4)
)

print("\nSaved statistical results to:", output_dir)

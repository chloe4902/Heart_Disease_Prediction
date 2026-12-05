
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import chi2_contingency, ttest_ind

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/raw/heart_disease.csv")
OUTPUT_DIR = Path("results/target_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Heart Disease Status"

# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 80)
print("TARGET AUDIT - HEART DISEASE DATASET")
print("=" * 80)

print("\nDataset shape:", df.shape)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

# ============================================================
# 2. CHECK RAW TARGET VALUES
# ============================================================

print("\n" + "=" * 80)
print("1. RAW TARGET VALUE INSPECTION")
print("=" * 80)

print("\nRaw target values:")
print(df[TARGET].value_counts(dropna=False))

print("\nTarget data type:", df[TARGET].dtype)
print("Missing target values:", df[TARGET].isna().sum())

# Normalize labels for inspection.
target_normalized = (
    df[TARGET]
    .astype("string")
    .str.strip()
    .str.lower()
)

print("\nNormalized target values:")
print(target_normalized.value_counts(dropna=False))

valid_labels = {"yes", "no"}

invalid_mask = (
    target_normalized.notna()
    & ~target_normalized.isin(valid_labels)
)

print("\nInvalid target values:")
print(target_normalized[invalid_mask].value_counts())

# Stop if labels cannot be interpreted safely.
if target_normalized.isna().any() or invalid_mask.any():
    raise ValueError(
        "Target contains missing or unexpected labels. "
        "Inspect the raw values before continuing."
    )

y = target_normalized.map({"no": 0, "yes": 1})

# ============================================================
# 3. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 80)
print("2. CLASS DISTRIBUTION")
print("=" * 80)

class_counts = y.value_counts().sort_index()

class_distribution = pd.DataFrame({
    "Class": ["No", "Yes"],
    "Count": [
        int(class_counts.get(0, 0)),
        int(class_counts.get(1, 0))
    ],
    "Percentage": [
        float((y == 0).mean() * 100),
        float((y == 1).mean() * 100)
    ]
})

print(class_distribution.to_string(index=False))

class_distribution.to_csv(
    OUTPUT_DIR / "class_distribution.csv",
    index=False
)

# ============================================================
# 4. CHECK DUPLICATE FEATURES WITH CONFLICTING TARGETS
# ============================================================

print("\n" + "=" * 80)
print("3. DUPLICATE FEATURE CONFLICT CHECK")
print("=" * 80)

X = df.drop(columns=[TARGET]).copy()

# Rows with identical features but different labels.
duplicate_mask = X.duplicated(keep=False)

duplicate_data = X.loc[duplicate_mask].copy()
duplicate_data["_target"] = y.loc[duplicate_mask].values

if duplicate_data.empty:
    conflicting_groups = 0
    conflicting_rows = 0
else:
    grouped = duplicate_data.groupby(
        list(X.columns),
        dropna=False
    )["_target"].nunique()

    conflicting_keys = grouped[grouped > 1]
    conflicting_groups = len(conflicting_keys)

    if conflicting_groups > 0:
        conflicting_rows = int(
            duplicate_data.groupby(
                list(X.columns),
                dropna=False
            )["_target"]
            .transform("nunique")
            .gt(1)
            .sum()
        )
    else:
        conflicting_rows = 0

print("Rows with duplicated feature combinations:", int(duplicate_mask.sum()))
print("Feature groups with conflicting targets:", conflicting_groups)
print("Rows belonging to conflicting groups:", conflicting_rows)

# ============================================================
# 5. TARGET DISTRIBUTION BY ROW ORDER
# ============================================================

print("\n" + "=" * 80)
print("4. TARGET DISTRIBUTION BY ROW ORDER")
print("=" * 80)

row_order = pd.DataFrame({
    "Row_Index": np.arange(len(df)),
    "Target": y.values
})

row_order["Row_Group"] = pd.qcut(
    row_order["Row_Index"],
    q=10,
    labels=False,
    duplicates="drop"
)

row_distribution = (
    row_order.groupby("Row_Group", observed=True)
    .agg(
        Rows=("Target", "size"),
        Yes_Count=("Target", "sum"),
        Yes_Rate=("Target", "mean")
    )
    .reset_index()
)

row_distribution["Yes_Rate"] *= 100

print(row_distribution.to_string(index=False))

row_distribution.to_csv(
    OUTPUT_DIR / "target_by_row_order.csv",
    index=False
)

# ============================================================
# 6. NUMERICAL FEATURES BY TARGET
# ============================================================

print("\n" + "=" * 80)
print("5. NUMERICAL FEATURE COMPARISON")
print("=" * 80)

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

numeric_results = []

for feature in numeric_features:
    no_values = X.loc[y == 0, feature].dropna()
    yes_values = X.loc[y == 1, feature].dropna()

    if len(no_values) == 0 or len(yes_values) == 0:
        continue

    mean_no = no_values.mean()
    mean_yes = yes_values.mean()

    std_no = no_values.std()
    std_yes = yes_values.std()

    pooled_std = np.sqrt(
        (std_no ** 2 + std_yes ** 2) / 2
    )

    effect_size = (
        (mean_yes - mean_no) / pooled_std
        if pooled_std > 0 else np.nan
    )

    test = ttest_ind(
        no_values,
        yes_values,
        equal_var=False
    )

    numeric_results.append({
        "Feature": feature,
        "Mean_No": mean_no,
        "Mean_Yes": mean_yes,
        "Difference_Yes_minus_No": mean_yes - mean_no,
        "Cohens_d": effect_size,
        "P_Value": test.pvalue
    })

numeric_results_df = pd.DataFrame(numeric_results)

if not numeric_results_df.empty:
    numeric_results_df["Abs_Cohens_d"] = (
        numeric_results_df["Cohens_d"].abs()
    )

    numeric_results_df = numeric_results_df.sort_values(
        "Abs_Cohens_d",
        ascending=False
    )

    print(numeric_results_df.round(5).to_string(index=False))

    numeric_results_df.to_csv(
        OUTPUT_DIR / "numeric_target_association.csv",
        index=False
    )

# ============================================================
# 7. CATEGORICAL FEATURES BY TARGET
# ============================================================

print("\n" + "=" * 80)
print("6. CATEGORICAL FEATURE ASSOCIATION")
print("=" * 80)

categorical_features = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

categorical_results = []

for feature in categorical_features:
    temp = pd.DataFrame({
        "Feature": X[feature].fillna("<MISSING>").astype(str),
        "Target": y
    })

    contingency = pd.crosstab(
        temp["Feature"],
        temp["Target"]
    )

    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        continue

    chi2_stat, p_value, dof, expected = chi2_contingency(
        contingency
    )

    n = contingency.to_numpy().sum()
    min_dimension = min(contingency.shape[0] - 1,
                        contingency.shape[1] - 1)

    cramers_v = np.sqrt(
        chi2_stat / (n * min_dimension)
    ) if min_dimension > 0 else np.nan

    categorical_results.append({
        "Feature": feature,
        "Categories": contingency.shape[0],
        "Chi2": chi2_stat,
        "P_Value": p_value,
        "Cramers_V": cramers_v
    })

categorical_results_df = pd.DataFrame(categorical_results)

if not categorical_results_df.empty:
    categorical_results_df = categorical_results_df.sort_values(
        "Cramers_V",
        ascending=False
    )

    print(categorical_results_df.round(5).to_string(index=False))

    categorical_results_df.to_csv(
        OUTPUT_DIR / "categorical_target_association.csv",
        index=False
    )

# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("7. TARGET AUDIT SUMMARY")
print("=" * 80)

print("Total records:", len(df))
print("Total features:", len(X.columns))
print("Missing target values:", int(y.isna().sum()))
print("Unique normalized target labels:", target_normalized.nunique())
print("Duplicate feature rows:", int(duplicate_mask.sum()))
print("Conflicting feature groups:", conflicting_groups)

print("\nOutput directory:")
print(OUTPUT_DIR.resolve())

print("\nTarget audit completed.")

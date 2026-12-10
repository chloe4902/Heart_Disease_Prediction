import sys
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    Path(sys.argv[1]).expanduser().resolve()
    if len(sys.argv) > 1
    else (ROOT / "data" / "raw" / "heart_disease.csv")
)
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Input CSV file not found: {DATA_PATH}")

OUTPUT_DIR = (
    Path(sys.argv[2]).expanduser().resolve()
    if len(sys.argv) > 2
    else (ROOT / "results" / "audit")
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Heart Disease Status"
RANDOM_STATE = 42
N_PERMUTATIONS = 30

# Preserve literal "None" in Alcohol Consumption as a valid non-drinker category
df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])

X = df.drop(columns=[TARGET])
y = (df[TARGET] == "Yes").astype(int).to_numpy()

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=RANDOM_STATE
)


def calculate_auc(labels):
    probabilities = cross_val_predict(
        model,
        X,
        labels,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    return roc_auc_score(labels, probabilities)


# 1. Actual observed AUC
print("Calculating observed ROC-AUC...")
observed_auc = calculate_auc(y)

print(f"Observed ROC-AUC: {observed_auc:.6f}")


# 2. Permutation distribution
rng = np.random.default_rng(RANDOM_STATE)
permutation_scores = []

for i in range(N_PERMUTATIONS):
    shuffled_y = rng.permutation(y)

    score = calculate_auc(shuffled_y)
    permutation_scores.append(score)

    print(
        f"Permutation {i + 1:02d}/{N_PERMUTATIONS}: "
        f"ROC-AUC = {score:.6f}"
    )


# 3. Empirical significance test
permutation_scores = np.array(permutation_scores)

p_value = (
    1 + np.sum(permutation_scores >= observed_auc)
) / (N_PERMUTATIONS + 1)

print("\n" + "=" * 65)
print("PERMUTATION TEST RESULTS")
print("=" * 65)

print(f"Observed ROC-AUC : {observed_auc:.6f}")
print(f"Null mean AUC    : {permutation_scores.mean():.6f}")
print(f"Null std AUC     : {permutation_scores.std():.6f}")
print(f"Null min AUC     : {permutation_scores.min():.6f}")
print(f"Null max AUC     : {permutation_scores.max():.6f}")
print(f"Empirical p-value: {p_value:.6f}")

if p_value < 0.05:
    print("Conclusion: Observed AUC is above the permutation null")
else:
    print("Conclusion: No significant evidence of predictive signal")


# 4. Save results
result_df = pd.DataFrame({
    "Permutation": np.arange(1, N_PERMUTATIONS + 1),
    "ROC_AUC": permutation_scores
})

result_df.to_csv(
    OUTPUT_DIR / "permutation_test_scores.csv",
    index=False
)

summary = pd.DataFrame([{
    "Observed_AUC": observed_auc,
    "Null_Mean_AUC": permutation_scores.mean(),
    "Null_Std_AUC": permutation_scores.std(),
    "Empirical_P_Value": p_value,
    "Number_of_Permutations": N_PERMUTATIONS
}])

summary.to_csv(
    OUTPUT_DIR / "permutation_test_summary.csv",
    index=False
)

print("\nResults saved to:", OUTPUT_DIR.resolve())

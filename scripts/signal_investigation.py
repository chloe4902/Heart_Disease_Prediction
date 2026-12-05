import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/raw/heart_disease.csv")
TARGET = "Heart Disease Status"
RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=[TARGET])
y = (df[TARGET] == "Yes").astype(int)

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# ------------------------------------------------------------
# 1. MUTUAL INFORMATION
# ------------------------------------------------------------

numeric_data = X[numeric_features].copy()
numeric_data = numeric_data.fillna(numeric_data.median())

categorical_data = X[categorical_features].copy()

for col in categorical_features:
    categorical_data[col] = categorical_data[col].fillna(
        categorical_data[col].mode()[0]
    )

categorical_encoded = pd.get_dummies(
    categorical_data,
    dummy_na=False,
    dtype=int
)

X_mi = pd.concat(
    [numeric_data, categorical_encoded],
    axis=1
)

discrete_features = [
    col in categorical_encoded.columns
    for col in X_mi.columns
]

mi_scores = mutual_info_classif(
    X_mi,
    y,
    discrete_features=discrete_features,
    random_state=RANDOM_STATE
)

mi_result = pd.DataFrame({
    "Feature": X_mi.columns,
    "Mutual_Information": mi_scores
}).sort_values("Mutual_Information", ascending=False)

print("\n" + "=" * 70)
print("1. MUTUAL INFORMATION")
print("=" * 70)
print(mi_result.to_string(index=False))

mi_result.to_csv(
    "results/baseline/mutual_information.csv",
    index=False
)

# ------------------------------------------------------------
# 2. LOGISTIC REGRESSION OOF PROBABILITIES
# ------------------------------------------------------------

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

probabilities = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

probability_df = pd.DataFrame({
    "Actual": y.map({0: "No", 1: "Yes"}),
    "Probability_Yes": probabilities
})

print("\n" + "=" * 70)
print("2. LOGISTIC REGRESSION OOF PROBABILITY DISTRIBUTION")
print("=" * 70)

print(
    probability_df.groupby("Actual")["Probability_Yes"]
    .agg(["count", "mean", "std", "min", "median", "max"])
    .round(5)
)

print("\nPrediction counts at threshold 0.5:")
print((probabilities >= 0.5).sum(), "predicted Yes")
print((probabilities < 0.5).sum(), "predicted No")

probability_df.to_csv(
    "results/baseline/logistic_oof_probabilities.csv",
    index=False
)

# ------------------------------------------------------------
# 3. TARGET DISTRIBUTION BY FEATURE
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("3. TARGET RATE BY NUMERICAL FEATURE")
print("=" * 70)

for col in numeric_features:
    temp = pd.DataFrame({
        "feature": X[col],
        "target": y
    }).dropna()

    temp["bin"] = pd.qcut(
        temp["feature"],
        q=5,
        duplicates="drop"
    )

    print(f"\n--- {col} ---")
    print(
        temp.groupby("bin", observed=True)["target"]
        .agg(["count", "mean"])
        .round(4)
    )

print("\nInvestigation results saved in results/baseline/")

import time
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path("data/raw/heart_disease.csv")
OUTPUT_DIR = Path("results/baseline/random_forest")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Heart Disease Status"
RANDOM_STATE = 42
N_SPLITS = 10


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=[TARGET])
y = (df[TARGET] == "Yes").astype(int)

numeric_features = X.select_dtypes(include=np.number).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("Dataset:", df.shape)
print("Numerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Target distribution:")
print(y.value_counts())


# ============================================================
# 3. PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ============================================================
# 4. RANDOM FOREST MODEL
# ============================================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=1
    ))
])


# ============================================================
# 5. STRATIFIED 10-FOLD CV
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

print("\nRunning Random Forest 10-fold CV...")

start_time = time.perf_counter()

cv_results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
    n_jobs=-1
)

elapsed = time.perf_counter() - start_time


# ============================================================
# 6. OUT-OF-FOLD PREDICTIONS
# ============================================================

print("Generating out-of-fold predictions...")

y_pred = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict",
    n_jobs=-1
)

y_proba = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]


# ============================================================
# 7. METRICS
# ============================================================

print("\n" + "=" * 70)
print("RANDOM FOREST - STRATIFIED 10-FOLD CV")
print("=" * 70)

summary = {}

for metric in scoring:
    scores = cv_results[f"test_{metric}"]

    summary[f"{metric.upper()}_Mean"] = scores.mean()
    summary[f"{metric.upper()}_Std"] = scores.std()

    print(
        f"{metric.upper():<12}: "
        f"{scores.mean():.4f} +/- {scores.std():.4f}"
    )

summary["OOF_Accuracy"] = accuracy_score(y, y_pred)
summary["OOF_Precision"] = precision_score(y, y_pred, zero_division=0)
summary["OOF_Recall"] = recall_score(y, y_pred, zero_division=0)
summary["OOF_F1"] = f1_score(y, y_pred, zero_division=0)
summary["OOF_ROC_AUC"] = roc_auc_score(y, y_proba)
summary["Runtime_Seconds"] = elapsed

print("\nOut-of-fold metrics:")
for metric in [
    "OOF_Accuracy",
    "OOF_Precision",
    "OOF_Recall",
    "OOF_F1",
    "OOF_ROC_AUC"
]:
    print(f"{metric:<16}: {summary[metric]:.4f}")

print(f"\nRuntime: {elapsed:.2f} seconds")


# ============================================================
# 8. CLASSIFICATION REPORT AND CONFUSION MATRIX
# ============================================================

print("\nClassification report:")
print(classification_report(
    y,
    y_pred,
    labels=[0, 1],
    target_names=["No", "Yes"],
    zero_division=0
))

cm = confusion_matrix(y, y_pred, labels=[0, 1])

cm_df = pd.DataFrame(
    cm,
    index=["Actual_No", "Actual_Yes"],
    columns=["Predicted_No", "Predicted_Yes"]
)

print("\nConfusion matrix:")
print(cm_df)

cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")


# ============================================================
# 9. SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame([{
    "Model": "Random Forest",
    **summary
}])

summary_df.to_csv(
    OUTPUT_DIR / "random_forest_summary.csv",
    index=False
)

fold_df = pd.DataFrame({
    "Fold": np.arange(1, N_SPLITS + 1),
    **{
        metric.upper(): cv_results[f"test_{metric}"]
        for metric in scoring
    }
})

fold_df.to_csv(
    OUTPUT_DIR / "random_forest_fold_results.csv",
    index=False
)

pd.DataFrame({
    "Actual": y.map({0: "No", 1: "Yes"}),
    "Predicted": pd.Series(y_pred).map({0: "No", 1: "Yes"}),
    "Probability_Yes": y_proba
}).to_csv(
    OUTPUT_DIR / "random_forest_oof_predictions.csv",
    index=False
)

print("\nResults saved to:", OUTPUT_DIR.resolve())


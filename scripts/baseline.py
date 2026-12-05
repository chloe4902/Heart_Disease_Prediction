import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path("data/raw/heart_disease.csv")
TARGET = "Heart Disease Status"
RANDOM_STATE = 42
N_SPLITS = 10

OUTPUT_DIR = Path("results/baseline")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

if TARGET not in df.columns:
    raise ValueError(f"Target column not found: {TARGET}")

if df[TARGET].isna().any():
    raise ValueError("Target contains missing values. Check before training.")

X = df.drop(columns=[TARGET])
y = (df[TARGET] == "Yes").astype(int)

if set(df[TARGET].unique()) != {"No", "Yes"}:
    raise ValueError(
        f"Unexpected target labels: {df[TARGET].unique()}"
    )

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("=" * 70)
print("DATASET INFORMATION")
print("=" * 70)
print("Dataset shape:", df.shape)
print("Number of numerical features:", len(numeric_features))
print("Number of categorical features:", len(categorical_features))
print("Target distribution:")
print(df[TARGET].value_counts())
print("\nPositive class: Yes (1)")
print("Negative class: No (0)")


# ============================================================
# 3. CROSS-VALIDATION CONFIGURATION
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


# ============================================================
# 4. PREPROCESSING PIPELINES
# ============================================================

numeric_lr = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_lr = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor_lr = ColumnTransformer(transformers=[
    ("numeric", numeric_lr, numeric_features),
    ("categorical", categorical_lr, categorical_features)
])


numeric_tree = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_tree = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor_tree = ColumnTransformer(transformers=[
    ("numeric", numeric_tree, numeric_features),
    ("categorical", categorical_tree, categorical_features)
])


# ============================================================
# 5. DEFINE BASELINE MODELS
# ============================================================

models = {
    "Dummy Classifier": Pipeline(steps=[
        ("model", DummyClassifier(strategy="most_frequent"))
    ]),

    "Logistic Regression": Pipeline(steps=[
        ("preprocessor", preprocessor_lr),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ]),

    "Decision Tree": Pipeline(steps=[
        ("preprocessor", preprocessor_tree),
        ("model", DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ))
    ])
}


# ============================================================
# 6. RUN STRATIFIED 10-FOLD CROSS-VALIDATION
# ============================================================

summary_rows = []
fold_rows = []
prediction_results = {}

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    cv_result = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )

    # Out-of-fold predictions: each record is predicted
    # by a model that did not train on that record.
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

    prediction_results[model_name] = {
        "y_pred": y_pred,
        "y_proba": y_proba
    }

    # Fold-level metrics
    for fold in range(N_SPLITS):
        fold_rows.append({
            "Model": model_name,
            "Fold": fold + 1,
            "Accuracy": cv_result["test_accuracy"][fold],
            "Precision": cv_result["test_precision"][fold],
            "Recall": cv_result["test_recall"][fold],
            "F1": cv_result["test_f1"][fold],
            "ROC_AUC": cv_result["test_roc_auc"][fold]
        })

    # Mean and standard deviation across folds
    row = {"Model": model_name}

    for metric in scoring:
        scores = cv_result[f"test_{metric}"]
        row[f"{metric.upper()}_Mean"] = scores.mean()
        row[f"{metric.upper()}_Std"] = scores.std()

    # Overall out-of-fold metrics
    row["OOF_Accuracy"] = accuracy_score(y, y_pred)
    row["OOF_Precision"] = precision_score(
        y, y_pred, zero_division=0
    )
    row["OOF_Recall"] = recall_score(
        y, y_pred, zero_division=0
    )
    row["OOF_F1"] = f1_score(
        y, y_pred, zero_division=0
    )
    row["OOF_ROC_AUC"] = roc_auc_score(y, y_proba)

    summary_rows.append(row)

    print("\n10-fold CV results:")
    for metric in scoring:
        scores = cv_result[f"test_{metric}"]
        print(
            f"{metric.upper():<12}: "
            f"{scores.mean():.4f} +/- {scores.std():.4f}"
        )

    print("\nOut-of-fold classification report:")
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

    safe_name = model_name.lower().replace(" ", "_")
    cm_df.to_csv(OUTPUT_DIR / f"confusion_matrix_{safe_name}.csv")


# ============================================================
# 7. SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame(summary_rows)
fold_df = pd.DataFrame(fold_rows)

summary_df.to_csv(
    OUTPUT_DIR / "baseline_summary.csv",
    index=False
)

fold_df.to_csv(
    OUTPUT_DIR / "baseline_fold_results.csv",
    index=False
)


# ============================================================
# 8. FINAL COMPARISON
# ============================================================

display_columns = [
    "Model",
    "ACCURACY_Mean",
    "PRECISION_Mean",
    "RECALL_Mean",
    "F1_Mean",
    "ROC_AUC_Mean"
]

print("\n" + "=" * 100)
print("BASELINE MODEL COMPARISON - STRATIFIED 10-FOLD CV")
print("=" * 100)

print(
    summary_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nSaved results to:", OUTPUT_DIR.resolve())
print(" - baseline_summary.csv")
print(" - baseline_fold_results.csv")
print(" - confusion_matrix_*.csv")


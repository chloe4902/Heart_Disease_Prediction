"""
Compare Random Forest baseline vs. SMOTENC + Random Forest
using leakage-safe Stratified 10-fold cross-validation.

Run from the project root:
    python scripts/rf_smotenc_comparison.py

Input:
    data/raw/heart_disease.csv

Notes:
- The original CSV is never modified.
- Imputation, encoding, and SMOTENC are fitted/applied inside each training fold.
- SMOTENC is used because the dataset contains numerical and categorical features.
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline


RANDOM_STATE = 42
N_SPLITS = 10
TARGET = "Heart Disease Status"
DATA_PATH = Path("data/raw/heart_disease.csv")


def build_baseline_pipeline(numeric_features, categorical_features):
    """Original-style preprocessing: median/mode imputation + One-Hot."""
    numeric_transformer = SklearnPipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return SklearnPipeline(
        steps=[("preprocess", preprocessor), ("model", model)]
    )


def build_smotenc_pipeline(numeric_features, categorical_features):
    """
    Impute and ordinal-encode categories -> SMOTENC -> One-Hot encode.
    All steps are inside an imbalanced-learn pipeline, so resampling only
    happens on each training fold.
    """
    n_num = len(numeric_features)
    n_cat = len(categorical_features)

    before_sampling = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ordinal",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    categorical_indices = list(range(n_num, n_num + n_cat))

    sampler = SMOTENC(
        categorical_features=categorical_indices,
        sampling_strategy="auto",
        random_state=RANDOM_STATE,
        k_neighbors=5,
    )

    after_sampling = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(range(n_num))),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_indices,
            ),
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return ImbPipeline(
        steps=[
            ("pre_smote", before_sampling),
            ("smotenc", sampler),
            ("post_smote", after_sampling),
            ("model", model),
        ]
    )


def evaluate_model(name, estimator, X, y, cv):
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    start = time.perf_counter()
    cv_results = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )
    # Out-of-fold predictions: every row is predicted by a model that did
    # not train on that row.
    y_pred = cross_val_predict(estimator, X, y, cv=cv, method="predict", n_jobs=1)

    # OOF probabilities for the positive class ("Yes").
    y_proba = cross_val_predict(
        estimator, X, y, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    elapsed = time.perf_counter() - start

    print(f"\n{'=' * 72}")
    print(name)
    print(f"{'=' * 72}")
    for metric in scoring:
        values = cv_results[f"test_{metric}"]
        print(f"{metric:10s}: {values.mean():.4f} +/- {values.std():.4f}")

    print(f"Total CV runtime: {elapsed:.2f} seconds")
    print("\nOut-of-fold confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y, y_pred, labels=[0, 1]))
    print("\nOut-of-fold classification report:")
    print(
        classification_report(
            y,
            y_pred,
            labels=[0, 1],
            target_names=["No", "Yes"],
            zero_division=0,
        )
    )
    print(f"OOF ROC-AUC: {roc_auc_score(y, y_proba):.4f}")

    return {
        "Model": name,
        "Accuracy_mean": cv_results["test_accuracy"].mean(),
        "Precision_mean": cv_results["test_precision"].mean(),
        "Recall_mean": cv_results["test_recall"].mean(),
        "F1_mean": cv_results["test_f1"].mean(),
        "ROC_AUC_mean": cv_results["test_roc_auc"].mean(),
        "Runtime_seconds": elapsed,
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}\n"
            "Run this script from the project root directory."
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found. Columns: {list(df.columns)}"
        )

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values. Inspect the raw dataset first.")

    observed_targets = set(df[TARGET].astype(str).str.strip().unique())
    if observed_targets != {"No", "Yes"}:
        raise ValueError(
            f"Expected target labels {{'No', 'Yes'}}, got: {observed_targets}"
        )

    y = df[TARGET].astype(str).str.strip().map({"No": 0, "Yes": 1})
    X = df.drop(columns=[TARGET]).copy()

    # Infer feature types from the raw CSV. In this dataset, numeric columns
    # are numeric dtypes and text/category columns are object/string dtypes.
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [
        col for col in X.columns if col not in numeric_features
    ]

    if not numeric_features or not categorical_features:
        raise ValueError(
            "Expected both numeric and categorical predictors. "
            f"Numeric={numeric_features}, categorical={categorical_features}"
        )

    print("=" * 72)
    print("RANDOM FOREST: BASELINE vs. SMOTENC")
    print("=" * 72)
    print(f"Dataset: {DATA_PATH.resolve()}")
    print(f"Shape: {df.shape}")
    print(f"Target distribution:\n{df[TARGET].value_counts()}")
    print(f"\nNumeric features ({len(numeric_features)}): {numeric_features}")
    print(
        f"\nCategorical features ({len(categorical_features)}): "
        f"{categorical_features}"
    )
    print(f"\nCV: Stratified {N_SPLITS}-fold, shuffle=True, random_state={RANDOM_STATE}")
    print("Positive class: Yes")
    print("\nSMOTENC will run only inside each training fold.")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    baseline = build_baseline_pipeline(numeric_features, categorical_features)
    smotenc_model = build_smotenc_pipeline(numeric_features, categorical_features)

    results = []
    results.append(evaluate_model("Baseline Random Forest", baseline, X, y, cv))
    results.append(evaluate_model("SMOTENC + Random Forest", smotenc_model, X, y, cv))

    summary = pd.DataFrame(results)
    output_dir = Path("results/experiments")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "rf_baseline_vs_smotenc.csv"
    summary.to_csv(output_file, index=False)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved summary to: {output_file.resolve()}")
    print("\nReminder: compare Recall, F1, and ROC-AUC as well as Accuracy.")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        main()

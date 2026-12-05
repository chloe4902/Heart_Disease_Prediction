
"""
E2 / E3: SMOTENC + Feature Selection + Random Forest

E2: SMOTENC + ANOVA + Random Forest
E3: SMOTENC + Chi-square + Random Forest

Run from project root:
    python scripts/rf_smotenc_feature_selection.py

Leakage prevention:
- Imputation and ordinal encoding are fitted inside each training fold.
- SMOTENC is applied only to the training fold.
- One-Hot Encoding and feature selection are fitted inside each fold.
- Validation folds are never resampled.
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline as SklearnPipeline

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 10
N_ESTIMATORS = 300
K_VALUES = [5, 10, 15, 20]

TARGET = "Heart Disease Status"

DATA_PATH = Path("data/raw/heart_disease.csv")
OUTPUT_DIR = Path("results/experiments")


# ============================================================
# BUILD PIPELINE
# ============================================================

def build_pipeline(
    numeric_features,
    categorical_features,
    selector_name,
    k,
):
    """
    Pipeline order:

    1. Imputation + Ordinal Encoding
    2. SMOTENC
    3. One-Hot Encoding
    4. Feature Selection
    5. Random Forest

    All steps are fitted independently inside each CV training fold.
    """

    n_num = len(numeric_features)
    n_cat = len(categorical_features)

    categorical_indices = list(
        range(n_num, n_num + n_cat)
    )

    # Step 1: Preprocessing before SMOTENC
    pre_smote = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                numeric_features,
            ),
            (
                "cat",
                SklearnPipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="most_frequent"
                            ),
                        ),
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

    # Step 2: SMOTENC
    sampler = SMOTENC(
        categorical_features=categorical_indices,
        sampling_strategy="auto",
        random_state=RANDOM_STATE,
        k_neighbors=5,
    )

    # Step 3: One-Hot Encoding after SMOTENC
    post_smote = ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                list(range(n_num)),
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_indices,
            ),
        ],
        remainder="drop",
    )

    # Step 4: Feature Selection
    if selector_name == "ANOVA":
        score_func = f_classif

    elif selector_name == "Chi-square":
        score_func = chi2

    else:
        raise ValueError(
            f"Unsupported selector: {selector_name}"
        )

    selector = SelectKBest(
        score_func=score_func,
        k=k,
    )

    # Step 5: Random Forest
    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return ImbPipeline(
        steps=[
            ("pre_smote", pre_smote),
            ("smotenc", sampler),
            ("post_smote", post_smote),
            ("feature_selection", selector),
            ("model", classifier),
        ]
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_configuration(
    experiment_name,
    estimator,
    X,
    y,
    cv,
):
    """
    Evaluate using Stratified 10-fold CV.

    Return fold metrics and out-of-fold predictions.
    The fitted fold estimators are reused to build OOF predictions.
    """

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    start_time = time.perf_counter()

    cv_result = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_estimator=True,
        return_train_score=False,
        n_jobs=1,
        error_score="raise",
    )

    # Build out-of-fold predictions
    oof_pred = np.empty(len(y), dtype=int)
    oof_proba = np.empty(len(y), dtype=float)

    for (train_idx, valid_idx), fitted_model in zip(
        cv.split(X, y),
        cv_result["estimator"],
    ):
        X_valid = X.iloc[valid_idx]

        oof_pred[valid_idx] = fitted_model.predict(
            X_valid
        )

        oof_proba[valid_idx] = (
            fitted_model.predict_proba(X_valid)[:, 1]
        )

    runtime = time.perf_counter() - start_time

    # Display results
    print("\n" + "=" * 75)
    print(experiment_name)
    print("=" * 75)

    for metric in scoring:
        values = cv_result[f"test_{metric}"]

        print(
            f"{metric:10s}: "
            f"{values.mean():.4f} +/- {values.std():.4f}"
        )

    print(f"Total CV runtime: {runtime:.2f} seconds")

    print("\nOOF Confusion Matrix:")
    print(
        confusion_matrix(
            y,
            oof_pred,
            labels=[0, 1],
        )
    )

    print("\nOOF Classification Report:")
    print(
        classification_report(
            y,
            oof_pred,
            labels=[0, 1],
            target_names=["No", "Yes"],
            zero_division=0,
        )
    )

    oof_auc = roc_auc_score(y, oof_proba)

    print(f"OOF ROC-AUC: {oof_auc:.4f}")

    return {
        "Experiment": experiment_name,

        "Accuracy_mean": cv_result["test_accuracy"].mean(),
        "Accuracy_std": cv_result["test_accuracy"].std(),

        "Precision_mean": cv_result["test_precision"].mean(),
        "Precision_std": cv_result["test_precision"].std(),

        "Recall_mean": cv_result["test_recall"].mean(),
        "Recall_std": cv_result["test_recall"].std(),

        "F1_mean": cv_result["test_f1"].mean(),
        "F1_std": cv_result["test_f1"].std(),

        "ROC_AUC_mean": cv_result["test_roc_auc"].mean(),
        "ROC_AUC_std": cv_result["test_roc_auc"].std(),

        "OOF_ROC_AUC": oof_auc,
        "Runtime_seconds": runtime,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}"
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found."
        )

    if df[TARGET].isna().any():
        raise ValueError(
            "Target contains missing values."
        )

    target_values = set(
        df[TARGET].astype(str).str.strip().unique()
    )

    if target_values != {"No", "Yes"}:
        raise ValueError(
            f"Expected No/Yes labels, got {target_values}"
        )

    # Separate X and y
    X = df.drop(columns=[TARGET]).copy()

    y = (
        df[TARGET]
        .astype(str)
        .str.strip()
        .map({"No": 0, "Yes": 1})
    )

    # Detect feature types
    numeric_features = (
        X.select_dtypes(include=[np.number])
        .columns.tolist()
    )

    categorical_features = [
        col
        for col in X.columns
        if col not in numeric_features
    ]

    if not numeric_features or not categorical_features:
        raise ValueError(
            "Expected both numeric and categorical features."
        )

    # Dataset information
    print("=" * 75)
    print("SMOTENC + FEATURE SELECTION + RANDOM FOREST")
    print("=" * 75)

    print(f"Dataset: {DATA_PATH.resolve()}")
    print(f"Dataset shape: {df.shape}")

    print("\nTarget distribution:")
    print(df[TARGET].value_counts())

    print(
        f"\nNumeric features ({len(numeric_features)}):"
    )
    print(numeric_features)

    print(
        f"\nCategorical features ({len(categorical_features)}):"
    )
    print(categorical_features)

    print(
        f"\nCV: Stratified {N_SPLITS}-fold, "
        f"shuffle=True, random_state={RANDOM_STATE}"
    )

    print(f"Random Forest trees: {N_ESTIMATORS}")
    print(f"Feature selection k: {K_VALUES}")

    print("\nSMOTENC runs only inside training folds.")

    # Same CV configuration as previous experiments
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # E2: ANOVA
    # E3: Chi-square
    configurations = (
        [("ANOVA", k) for k in K_VALUES]
        +
        [("Chi-square", k) for k in K_VALUES]
    )

    results = []

    for index, (selector_name, k) in enumerate(
        configurations,
        start=1,
    ):

        experiment_name = (
            f"SMOTENC + {selector_name} (k={k})"
        )

        print(
            f"\n\nStarting experiment "
            f"{index}/{len(configurations)}: "
            f"{experiment_name}"
        )

        estimator = build_pipeline(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            selector_name=selector_name,
            k=k,
        )

        result = evaluate_configuration(
            experiment_name=experiment_name,
            estimator=estimator,
            X=X,
            y=y,
            cv=cv,
        )

        result["Feature_Selection"] = selector_name
        result["k"] = k

        results.append(result)

        # Save progress after each completed experiment
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        partial_path = (
            OUTPUT_DIR
            / "rf_smotenc_feature_selection_partial.csv"
        )

        pd.DataFrame(results).to_csv(
            partial_path,
            index=False,
        )

    # Final summary
    summary = pd.DataFrame(results)

    columns = [
        "Experiment",
        "Feature_Selection",
        "k",
        "Accuracy_mean",
        "Accuracy_std",
        "Precision_mean",
        "Precision_std",
        "Recall_mean",
        "Recall_std",
        "F1_mean",
        "F1_std",
        "ROC_AUC_mean",
        "ROC_AUC_std",
        "OOF_ROC_AUC",
        "Runtime_seconds",
    ]

    summary = summary[columns]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "rf_smotenc_feature_selection.csv"
    )

    summary.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        f"\nSaved results to: {output_path.resolve()}"
    )

    print(
        "\nCompare Recall, F1, and ROC-AUC "
        "alongside Accuracy."
    )


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
        )
        main()

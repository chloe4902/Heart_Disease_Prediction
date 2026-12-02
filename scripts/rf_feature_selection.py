import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("data/raw/heart_disease.csv")
OUTPUT_DIR = Path("results/baseline/feature_selection")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Heart Disease Status"
RANDOM_STATE = 42
N_SPLITS = 10

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=[TARGET])
y = (df[TARGET] == "Yes").astype(int)

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Imputation and encoding are fitted separately in every fold.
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

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    ),
    "roc_auc": "roc_auc"
}

experiments = [
    ("No Selection", "none", "all"),
    ("ANOVA k=5", "anova", 5),
    ("ANOVA k=10", "anova", 10),
    ("ANOVA k=15", "anova", 15),
    ("ANOVA k=20", "anova", 20),
    ("Chi2 k=5", "chi2", 5),
    ("Chi2 k=10", "chi2", 10),
    ("Chi2 k=15", "chi2", 15),
    ("Chi2 k=20", "chi2", 20),
]

results = []

for name, method, k in experiments:
    steps = [("preprocessor", preprocessor)]

    if method == "anova":
        steps.append((
            "feature_selection",
            SelectKBest(score_func=f_classif, k=k)
        ))
    elif method == "chi2":
        steps.append((
            "feature_selection",
            SelectKBest(score_func=chi2, k=k)
        ))

    steps.append((
        "model",
        RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    ))

    model = Pipeline(steps)

    print(f"\nRunning {name}...")

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    row = {"Experiment": name}

    for metric in scoring:
        values = scores[f"test_{metric}"]
        row[f"{metric.upper()}_Mean"] = values.mean()
        row[f"{metric.upper()}_Std"] = values.std()

    results.append(row)

    print(
        f"Accuracy={row['ACCURACY_Mean']:.4f}, "
        f"Precision={row['PRECISION_Mean']:.4f}, "
        f"Recall={row['RECALL_Mean']:.4f}, "
        f"F1={row['F1_Mean']:.4f}, "
        f"ROC-AUC={row['ROC_AUC_Mean']:.4f}"
    )


results_df = pd.DataFrame(results)

print("\n" + "=" * 90)
print("RANDOM FOREST - FEATURE SELECTION COMPARISON")
print("=" * 90)

for _, row in results_df.iterrows():
    print(
        f"Experiment={row['Experiment']}, "
        f"Accuracy={row['ACCURACY_Mean']:.4f} "
        f"(+/- {row['ACCURACY_Std']:.4f}), "
        f"Precision={row['PRECISION_Mean']:.4f}, "
        f"Recall={row['RECALL_Mean']:.4f}, "
        f"F1={row['F1_Mean']:.4f}, "
        f"ROC-AUC={row['ROC_AUC_Mean']:.4f}"
    )

results_df.to_csv(
    OUTPUT_DIR / "rf_feature_selection_results.csv",
    index=False
)

print("\nSaved to:", (OUTPUT_DIR / "rf_feature_selection_results.csv").resolve())


print("\n" + "=" * 90)
print("RANDOM FOREST - FEATURE SELECTION COMPARISON")
print("=" * 90)

print(
    results_df.round(4).to_string(index=False)
)

print("\nSaved to:", OUTPUT_DIR.resolve())

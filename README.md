# Heart Disease Prediction (Data Mining)

Cross-platform **JDK 17** Java Data Mining pipeline built with **Weka 3.8.6**, **XGBoost4J 2.1.4**, and **LightGBM4j 4.6** (both with automatic pure-Java GBDT fallback) on the Kaggle *Heart Disease* dataset (10,000 rows, 20 predictors, target `Heart Disease Status`).

## Curated Model Lineup (20 Rows Total)
- **Trivial References (2):** `ZeroR = always No (reference)`, `Always Yes (reference)`
- **Step 2 Core Baselines (6):** `Decision Tree (J48)`, `Random Forest`, `Logistic Regression`, `Naive Bayes`, `XGBoost`, `LightGBM`
- **Step 3 Leakage-Free Improvements (12):**
  - *Pillar A — Direct Imbalance & Tuning Upgrade (6):* `J48 (Cost-Sens 4:1 + Nested CV Tuned)`, `Random Forest (Cost-Sens 4:1 + Tuned)`, `Logistic Regression (Cost-Sens 4:1)`, `Naive Bayes (Cost-Sens 4:1)`, `XGBoost (scale_pos_weight=4.0)`, `LightGBM (is_unbalance=true)`
  - *Pillar B — In-Fold Resampling (2):* `ClassBalancer + Random Forest`, `SpreadSubsample (1:1) + Logistic`
  - *Pillar C — Clustering, Feature Selection & PCA (3):* `K-Means (k=4) + Cost-Sens RF`, `InfoGain Top-10 FS + Cost-Sens RF`, `PCA (95% var) + Cost-Sens Logistic`
  - *Pillar D — Ensemble (1):* `Voting Ensemble (Cost-Sens RF+LR+NB)`

## Quick Run (Windows / macOS / Linux — JDK 17)
```bash
# Windows (auto-detects JDK 17 and runs 3 seeds 42,7,123):
run.bat

# macOS / Linux (auto-detects JDK 17 and runs 3 seeds 42,7,123):
bash run.sh

# Run with custom CSV path (relative or absolute), custom seeds, or model filter:
mvn compile exec:java -Dexec.args="data/raw/heart_disease.csv 42,7,123"
mvn compile exec:java -Dexec.args="data/raw/heart_disease.csv 42,7,123 xgboost,lightgbm,k-means,pca"

# Optional Python cross-checks and report SVG chart generation:
python3 scripts/verify_preprocessing.py
python3 docs/report/generate_charts.py
```
Windows PowerShell note: wrap `-Dexec.args` in quotes: `mvn compile exec:java "-Dexec.args=data/raw/heart_disease.csv 42,7,123"`.

## Repository Structure
```text
Heart_Disease_Prediction/
├── pom.xml, run.sh, run.bat          # JDK 17 Maven config & cross-OS launchers
├── src/main/java/edu/iu/heartdisease/
│   ├── App.java                      # Main pipeline orchestrator (Steps 1–4, multi-seed)
│   ├── preprocessing/                # DataPreparation.java, DataAnalysis.java
│   ├── models/                       # ModelFactory, XGBoost/LightGBM Weka wrappers, fallbacks
│   ├── evaluation/                   # CrossValidationRunner.java (CV, Holdout, binary export)
│   └── util/                         # Csv.java
├── data/
│   ├── raw/heart_disease.csv         # Raw Kaggle dataset (10,000 × 21)
│   └── processed/seed_{42,7,123}/    # Generated ARFF files (raw & train-imputed clean)
├── results/
│   ├── java/                         # Per-seed audit/result CSVs + summary_across_seeds.csv
│   └── audit/                        # Label permutation test outputs (p = 0.290)
├── scripts/                          # Independent Python verification & permutation test
└── docs/
    ├── report/                       # generate_charts.py + figures/*.svg (vector charts)
    └── slides/                       # Presentation slides
```

## Pipeline Architecture (Zero Data Leakage)
| Step | Class | What happens |
|---|---|---|
| 1a Analysis & Cleaning | `DataPreparation`, `DataAnalysis` | Duplicate removal (`RemoveDuplicates`), row-order audit, missing report (`"None"` in `Alcohol Consumption` preserved as a valid non-drinker level; only 32 true blanks = 0.32%), numeric summary + IQR outliers, Cohen's *d* / Cramér's *V* |
| 1b Split | `DataPreparation.stratifiedSplit` | **Shuffle first, then exact stratified 80/20 split** (eliminates raw 8,000 No / 2,000 Yes sorting) |
| 1c Imputation & Checks | `DataPreparation.imputeFitOnTrain`, `DataAnalysis.verify*` | Mean/mode fitted on Train only, fail-fast checks (stratification, 0 missing after, distribution preservation, 2-sample KS test) |
| 1d ARFF Export | `DataPreparation.saveArff` | `data/processed/seed_N/heart_{train,test}_{raw,clean}.arff` |
| 2–3 Modeling | `ModelFactory`, `XGBoostWekaClassifier`, `LightGBMWekaClassifier` | All models read unimputed `heart_train_raw.arff`; `FilteredClassifier(ReplaceMissingValues)` + K-Means + Resampling + InfoGain + PCA + Nested CV (`CVParameterSelection`) run **strictly inside each training fold** |
| 4 Evaluation & Binaries | `CrossValidationRunner`, `App` | Stratified 10-fold CV on Train (`mean ± std` of Acc/Prec/Rec/F1/AUC/MCC + fold runtime), untouched Holdout Test evaluation, multi-seed aggregation (`results/java/summary_across_seeds.csv`), and named binary model export in `saved_models/` |

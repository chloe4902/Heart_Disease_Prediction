# Heart_Disease_Prediction - Data Mining Framework

A cross-platform **JDK 17** Java Data Mining framework built with **Weka 3.8.7**, **XGBoost4J**, and **LightGBM4j** to preprocess, analyze, model, improve, and evaluate heart disease prediction on the Kaggle Heart Disease dataset (`10,000` instances, `21` attributes) using **6 core algorithms**:

- **4 Weka models:** `J48` (Decision Tree), `RandomForest`, `LogisticRegression`, `NaiveBayes`
- **2 External boosting models:** `XGBoost`, `LightGBM` *(both include automatic pure-Java GBDT fallback if native libraries are missing on any OS)*

---

## Project Structure

```text
HeartDisease_Demo/
├── pom.xml                                       # Maven configuration locked to JDK 17 (Weka, XGBoost4J, LightGBM4j)
├── run.bat                                       # Windows JDK 17 runner script
├── run.sh                                        # macOS / Linux JDK 17 runner script
├── data/
│   ├── raw/heart_disease.csv                     # Raw Kaggle dataset (10000 rows, 21 columns)
│   └── processed/
│       ├── heart_disease_clean.arff              # Unimputed cleaned ARFF (10000 rows; leak-free for 10-fold CV)
│       ├── heart_disease_train.arff              # Stratified 80% train split (8000 rows: 6400 No / 1600 Yes)
│       └── heart_disease_test.arff               # Stratified 20% test split (2000 rows: 1600 No / 400 Yes)
├── src/main/java/edu/iu/heartdisease/
│   ├── App.java                                  # Unified CLI entry point (step1/step2/step3/step4/all)
│   ├── preprocessing/
│   │   └── Step1_PreProcessing.java              # Step 1: Duplicate removal, stratified 80/20 split, verification
│   ├── models/
│   │   ├── weka/                                 # 4 Weka models (standalone runnable)
│   │   │   ├── DecisionTreeModel.java            #   J48 (C4.5)
│   │   │   ├── RandomForestModel.java            #   RandomForest
│   │   │   ├── LogisticRegressionModel.java      #   Logistic
│   │   │   └── NaiveBayesModel.java              #   NaiveBayes
│   │   └── external/                             # 2 external boosting models (standalone runnable)
│   │       ├── XGBoostModel.java                 #   XGBoost4J (+ pure-Java fallback)
│   │       ├── LightGBMModel.java                #   Metarank lightgbm4j (+ pure-Java fallback)
│   │       └── PureJavaXGBoostClassifier.java    #   Cross-platform pure-Java GBDT fallback
│   ├── improvement/
│   │   └── Step3_ModelImprovement.java           # Step 3: Imbalance, K-Means, InfoGain FS, PCA, Ensembles
│   ├── evaluation/
│   │   ├── Step2_BaselineModels.java             # Step 2 runner (6 baseline models)
│   │   └── Step4_ModelEvaluation.java            # Step 4 runner (10-fold CV + holdout + confusion matrices + CSV)
│   └── utils/
│       ├── ModelUtils.java                       # ARFF loader, in-fold imputation wrapper, CV, timing, UTF-8 CSV
│       └── DataEncodingUtils.java                # Leak-free train-only / in-fold imputer & one-hot encoder
├── saved_models/                                 # Serialized binary models (DECISIONTREE, RANDOMFOREST, ...)
├── results/
│   ├── eda/                                      # Step 1 EDA tables and figures
│   ├── target_audit/                             # Class balance & row-order audit
│   └── java_eval/                                # Step 2–4 CSV metrics, confusion matrices, before/after table
└── scripts/                                      # Python EDA and audit scripts
```

---

## Setup & Cross-Platform Run Instructions (JDK 17)

### Prerequisites
- **Java JDK 17 LTS** (e.g., Eclipse Temurin 17, OpenJDK 17, or Oracle JDK 17)
- **Apache Maven 3.9+**
- Optional for native LightGBM acceleration: `brew install libomp` on macOS Apple Silicon (otherwise automatically falls back to pure-Java GBDT).

### Setting `JAVA_HOME` to JDK 17

- **Windows (PowerShell):**
  ```powershell
  $env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-17.0.x-hotspot"
  $env:PATH = "$env:JAVA_HOME\bin;$env:PATH"
  $env:MAVEN_OPTS = "-Xmx4g -Dfile.encoding=UTF-8 --add-opens java.base/java.lang=ALL-UNNAMED"
  ```
- **macOS (zsh):**
  ```bash
  export JAVA_HOME=$(/usr/libexec/java_home -v 17)
  export PATH="$JAVA_HOME/bin:$PATH"
  export MAVEN_OPTS="-Xmx4g -Dfile.encoding=UTF-8 --add-opens java.base/java.lang=ALL-UNNAMED"
  ```

### Quick Run (Recommended — Auto-configures JDK 17)

- **Windows:**
  ```bat
  run.bat all
  ```
- **macOS / Linux:**
  ```bash
  bash run.sh all
  ```

### Manual Maven Commands (Identical on Windows, macOS, Linux)

```bash
# Run full pipeline
mvn compile exec:java -Dexec.args="all"

# Run individual steps
mvn compile exec:java -Dexec.args="step1"
mvn compile exec:java -Dexec.args="step2"
mvn compile exec:java -Dexec.args="step3"
mvn compile exec:java -Dexec.args="step4"

# Run single model with custom relative or absolute paths
mvn compile exec:java -Dexec.mainClass="edu.iu.heartdisease.models.weka.DecisionTreeModel" \
  -Dexec.args="/abs/path/heart_disease_clean.arff /abs/path/heart_disease_train.arff /abs/path/heart_disease_test.arff /abs/path/saved_models"
```

All trained models are automatically saved as named binary files in `saved_models/` (`DECISIONTREE`, `RANDOMFOREST`, `LOGISTICREGRESSION`, `NAIVEBAYES`, `XGBOOST`, `LIGHTGBM`, and their `_IMPROVED` / `_BALANCED` counterparts).

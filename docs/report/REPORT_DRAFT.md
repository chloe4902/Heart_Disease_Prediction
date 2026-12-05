# Heart Disease Prediction with Weka – Report draft (Group J)

## 1. Introduction
Goal, dataset (Kaggle Heart Disease, 10 000 × 21), target `Heart Disease Status` (80% No / 20% Yes), tools (Java, Weka 3.8.6).

## 2. Step 1 – Pre-processing (results already verified with `scripts/verify_preprocessing.py`)
* **Row-order audit**: raw file sorted by label – Yes-rate per 1000-row block = 0,0,0,0,0,0,0,0,1,1. Any unshuffled split/CV would be invalid. After shuffle the Yes-rate per block is ≈ 0.16–0.22.
* **Missing values**: 468 other-column cells missing (~0.2–0.3% per column) + `Alcohol Consumption` 2 586 (25.9%) → recoded `Unreported`.
* **Order**: shuffle → stratified 80/20 split (Yes = 20.00% in full, train, test) → imputation fitted on train only (train 376 missing → 0, test 92 → 0).
* **Verification**: max mean shift after imputation 0.0 sd; min std ratio 0.9985; max category-proportion change 0.21 pp; train-vs-test KS test – no numeric attribute flagged at 5% (max D = 0.033 < 0.034).
* **Analysis**: effect sizes with the target are tiny (Cohen's d ≤ 0.05, Cramér's V ≤ 0.03) – see `results/java/04_target_association.csv`.

## 3. Step 2 / 3 – Models  (fill in from `results/java/09_model_results.csv`)
Describe each algorithm and parameter. Step 3: AdaBoost, cost-sensitive RF, feature selection.

## 4. Step 4 – Evaluation  (fill in)
Table: CV mean ± std of Accuracy, Precision, Recall, F1, AUC, MCC; train/predict ms; hold-out test. Remarks: accuracy 0.80 equals the ZeroR baseline → look at AUC/MCC/Recall(Yes); AUC ≈ 0.5 for all models; permutation test p = 0.29.

## 5. Conclusions
The dataset has no usable signal; methodology (leak-free split/CV, stratification, verification) is the contribution.

## References
Witten et al., *Data Mining: Practical ML Tools and Techniques*; Weka docs; Kaggle dataset page; Chawla et al. 2002 (SMOTE).

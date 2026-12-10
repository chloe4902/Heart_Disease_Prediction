"""
Python mirror of the Java preprocessing checks (DataPreparation + DataAnalysis).
Purpose: independent cross-check of the Java pipeline's logic and expected numbers.
Run: python3 scripts/verify_preprocessing.py [optional_relative_or_absolute_csv_path]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED, TARGET = 42, "Heart Disease Status"
DATA_PATH = (
    Path(sys.argv[1]).expanduser().resolve()
    if len(sys.argv) > 1
    else (ROOT / "data" / "raw" / "heart_disease.csv")
)
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Input CSV file not found: {DATA_PATH}")

# Preserve literal "None" in Alcohol Consumption as a valid non-drinker category
# (only truly blank CSV cells "" are missing, matching Java DataPreparation).
df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])

print("== Duplicate rows:", int(df.duplicated().sum()))
print("== Alcohol Consumption missing:", int(df["Alcohol Consumption"].isna().sum()),
      "| categories:", df["Alcohol Consumption"].value_counts(dropna=False).to_dict())

print("\n== Row-order audit (raw file): Yes-rate per block of 1000 rows")
print((df[TARGET].eq("Yes").groupby(np.arange(len(df)) // 1000).mean()).round(3).tolist())

# 1. shuffle + stratified split BEFORE imputation
train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], shuffle=True, random_state=SEED)
print("\n== Split stratification (pct Yes): full=%.2f train=%.2f test=%.2f" % tuple(
    100 * d[TARGET].eq("Yes").mean() for d in (df, train, test)))
print("   Yes-rate per block of 800 rows in train after shuffle:",
      train[TARGET].eq("Yes").groupby(np.arange(len(train)) // 800).mean().round(2).tolist())

# 2. imputation fitted on TRAIN only (mean for numeric, mode for nominal)
num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != TARGET]
cat = [c for c in df.columns if c not in num + [TARGET]]
means = train[num].mean()
modes = train[cat].mode().iloc[0]
tr_imp = train.copy()
te_imp = test.copy()
tr_imp[num] = tr_imp[num].fillna(means)
te_imp[num] = te_imp[num].fillna(means)
tr_imp[cat] = tr_imp[cat].fillna(modes)
te_imp[cat] = te_imp[cat].fillna(modes)

print("\n== Missing before -> after (train/test):",
      int(train.isna().sum().sum()), "->", int(tr_imp.isna().sum().sum()), "/",
      int(test.isna().sum().sum()), "->", int(te_imp.isna().sum().sum()))

# 3. distribution preservation
worst_shift = max(abs(tr_imp[c].mean() - train[c].mean()) / train[c].std() for c in num)
worst_ratio = min(tr_imp[c].std() / train[c].std() for c in num)
worst_prop = max((tr_imp[c].value_counts(normalize=True).sub(
    train[c].value_counts(normalize=True), fill_value=0)).abs().max() for c in cat)
print("== Imputation distortion: max mean shift=%.4f sd, min std ratio=%.4f, max category change=%.4f pp"
      % (worst_shift, worst_ratio, 100 * worst_prop))

# 4. train vs test distribution
ks = {c: ks_2samp(tr_imp[c], te_imp[c]) for c in num}
crit = lambda n, m: 1.36 * np.sqrt((n + m) / (n * m))
flag = [c for c, r in ks.items() if r.statistic > crit(len(tr_imp), len(te_imp))]
print("== Train/test KS flags at 5%%: %s (max D=%.4f, critical=%.4f)" % (
    flag, max(r.statistic for r in ks.values()), crit(len(tr_imp), len(te_imp))))
gap = max((tr_imp[c].value_counts(normalize=True).sub(te_imp[c].value_counts(normalize=True), fill_value=0)).abs().max() for c in cat)
print("== Train/test max category-proportion gap: %.4f" % gap)

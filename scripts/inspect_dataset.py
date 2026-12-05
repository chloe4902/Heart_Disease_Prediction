import pandas as pd

df = pd.read_csv("data/raw/heart_disease.csv")

print("=" * 60)
print("1. NUMERICAL FEATURES - DESCRIPTIVE STATISTICS")
print("=" * 60)

print(df.describe().T.to_string())

print("\n" + "=" * 60)
print("2. CATEGORICAL FEATURES - UNIQUE VALUES")
print("=" * 60)

categorical_cols = df.select_dtypes(
    include=["object", "str", "category"]
).columns

for col in categorical_cols:
    print(f"\n--- {col} ---")
    print("Unique values:", df[col].nunique(dropna=True))
    print(df[col].value_counts(dropna=False).to_string())

print("\n" + "=" * 60)
print("3. TARGET DISTRIBUTION BY CATEGORICAL FEATURES")
print("=" * 60)

for col in categorical_cols:
    if col != "Heart Disease Status":
        print(f"\n--- {col} ---")
        print(pd.crosstab(
            df[col],
            df["Heart Disease Status"],
            normalize="index"
        ).round(3).to_string())

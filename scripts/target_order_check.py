import pandas as pd
from pathlib import Path

# Run this script from the project root:
# python scripts/target_order_check.py

DATA_PATH = Path("data/raw/heart_disease.csv")
TARGET = "Heart Disease Status"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}\n"
            "Run this script from the Heart_Disease_Prediction project root."
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise KeyError(f"Target column '{TARGET}' was not found.")

    y = df[TARGET].astype("string").str.strip()

    print("=" * 75)
    print("TARGET ORDER AND TRANSITION CHECK")
    print("=" * 75)

    # 1. Target values and counts
    print("\n1. Target values:")
    print(y.value_counts(dropna=False).to_string())    

# 2. Find positions where the target changes
    transitions = y.ne(y.shift())
    if len(transitions):
        transitions.iloc[0] = True

    transition_indices = df.index[transitions].tolist()

    print("\n2. Target transition positions (zero-based row indices):")
    print(transition_indices)

    # 3. Show target values around each transition
    print("\n3. Target sequence around transitions:")
    for idx in transition_indices:
        start = max(0, idx - 5)
        end = min(len(df), idx + 6)
        print(f"\nAround row {idx}:")
        print(df.iloc[start:end][[TARGET]].to_string())

    # 4. Count consecutive runs of the same target
    group_id = transitions.cumsum()
    runs = (
        pd.DataFrame({"Target": y, "Group": group_id})
        .groupby(["Group", "Target"], dropna=False)
        .size()
        .reset_index(name="Rows")
    )

    print("\n4. Consecutive target groups:")
    print(runs.to_string(index=False))

    # 5. Check whether all No rows precede all Yes rows
    valid_labels = {"No", "Yes"}
    observed_labels = set(y.dropna().unique())

    is_sorted_no_then_yes = (
        observed_labels.issubset(valid_labels)
        and y.notna().all()
        and y.tolist()
        == sorted(y.tolist(), key=lambda value: 0 if value == "No" else 1)
    )

    print("\n5. Is target perfectly sorted No -> Yes?")
    print(is_sorted_no_then_yes)

    # 6. First and last rows
    print("\n6. First 10 target values:")
    print(y.head(10).tolist())

    print("\n7. Last 10 target values:")
    print(y.tail(10).tolist())

    print("\nTarget order check completed.")


if __name__ == "__main__":
    main()

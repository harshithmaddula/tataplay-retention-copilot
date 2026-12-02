
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def audit_dataframe(df, name):
    """Report the structure and missing values of a dataset."""

    print("\n" + "=" * 70)
    print(f"DATA AUDIT: {name}")
    print("=" * 70)

    print(f"\nRows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    summary = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().mean() * 100
        ).round(2)
    })

    print("\nColumn-level audit:")
    print(summary.to_string())

    print(f"\nExact duplicate rows: {df.duplicated().sum()}")


def audit_subscribers(df):
    """Identify subscriber-specific data quality issues."""

    age = pd.to_numeric(df["age"], errors="coerce")

    invalid_age = age.notna() & ~age.between(10, 100)

    results = {
        "Total rows": len(df),
        "Exact duplicate rows": int(df.duplicated().sum()),
        "Distinct subscriber IDs": df["subscriber_id"].nunique(),
        "Missing age": int(df["age"].isna().sum()),
        "Invalid age": int(invalid_age.sum()),
        "Missing payment mode": int(df["payment_mode"].isna().sum()),
        "Distinct city spellings": df["city"].nunique(),
        "Distinct auto-renew spellings": df["auto_renew"].nunique(),
        "Missing next-cycle recharge": int(
            df["next_cycle_recharge_inr"].isna().sum()
        )
    }

    print("\nSubscriber data quality issues:")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nRaw city spellings:")
    print(df["city"].value_counts(dropna=False).to_string())

    print("\nRaw auto-renew spellings:")
    print(df["auto_renew"].value_counts(dropna=False).to_string())

    return results


def audit_recharges(df, subscribers):
    """Identify recharge-specific data quality issues."""

    numeric_amount = pd.to_numeric(
        df["amount_inr"], errors="coerce"
    )

    invalid_amount = (
        df["amount_inr"].notna() & numeric_amount.isna()
    )

    orphan_rows = ~df["subscriber_id"].isin(
        subscribers["subscriber_id"]
    )

    results = {
        "Total rows": len(df),
        "Exact duplicate rows": int(df.duplicated().sum()),
        "Distinct recharge IDs": df["recharge_id"].nunique(),
        "Non-numeric amounts": int(invalid_amount.sum()),
        "Distinct status spellings": df["status"].nunique(),
        "Orphan recharge rows": int(orphan_rows.sum())
    }

    print("\nRecharge data quality issues:")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nRaw status spellings:")
    print(df["status"].value_counts(dropna=False).to_string())

    return results


def validate_results(actual, expected):
    """Compare calculated results against assignment checkpoints."""

    failures = []

    for key, expected_value in expected.items():
        actual_value = actual[key]

        if actual_value == expected_value:
            print(f"[PASS] {key}: {actual_value}")
        else:
            print(
                f"[FAIL] {key}: "
                f"Expected {expected_value}, "
                f"Got {actual_value}"
            )
            failures.append(key)

    return failures


def main():
    subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
    recharges = pd.read_csv(RAW_DIR / "recharges.csv")

    audit_dataframe(subscribers, "subscribers.csv")
    subscriber_results = audit_subscribers(subscribers)

    audit_dataframe(recharges, "recharges.csv")
    recharge_results = audit_recharges(recharges, subscribers)

    expected_subscribers = {
        "Total rows": 2415,
        "Exact duplicate rows": 15,
        "Distinct subscriber IDs": 2400,
        "Missing age": 99,
        "Invalid age": 6,
        "Missing payment mode": 116,
        "Distinct city spellings": 22,
        "Distinct auto-renew spellings": 6,
        "Missing next-cycle recharge": 516
    }

    expected_recharges = {
        "Total rows": 13055,
        "Exact duplicate rows": 60,
        "Distinct recharge IDs": 12995,
        "Non-numeric amounts": 366,
        "Distinct status spellings": 6,
        "Orphan recharge rows": 10
    }

    print("\n" + "=" * 70)
    print("REFERENCE CHECKPOINT VALIDATION")
    print("=" * 70)

    print("\nSubscribers:")
    failures = validate_results(
        subscriber_results, expected_subscribers
    )

    print("\nRecharges:")
    failures += validate_results(
        recharge_results, expected_recharges
    )

    if failures:
        raise AssertionError(
            f"Audit failed for: {', '.join(failures)}"
        )

    print("\nSUCCESS: All 15 audit checkpoints passed.")


if __name__ == "__main__":
    main()

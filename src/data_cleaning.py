
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"


CITY_MAPPING = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}


AUTO_RENEW_MAPPING = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}


def clean_subscribers(df):
    """Clean subscriber records without imputing missing values."""

    print("\n" + "=" * 70)
    print("CLEANING SUBSCRIBERS")
    print("=" * 70)

    df = df.copy()

    # 1. Remove exact duplicates
    original_rows = len(df)
    df = df.drop_duplicates().copy()

    print(f"Original rows: {original_rows}")
    print(f"Duplicates removed: {original_rows - len(df)}")

    # 2. Standardize city names
    original_city = df["city"].copy()

    df["city"] = (
        df["city"]
        .str.strip()
        .str.lower()
        .map(CITY_MAPPING)
    )

    assert df["city"].notna().all(), "Unmapped city found"

    city_changes = int(
        (original_city != df["city"]).sum()
    )

    print(f"City values standardized: {city_changes}")

    # 3. Standardize auto-renew values
    original_auto_renew = df["auto_renew"].copy()

    df["auto_renew"] = (
        df["auto_renew"]
        .str.strip()
        .str.lower()
        .map(AUTO_RENEW_MAPPING)
    )

    assert df["auto_renew"].notna().all(), (
        "Unmapped auto-renew value found"
    )

    auto_renew_changes = int(
        (original_auto_renew != df["auto_renew"]).sum()
    )

    print(f"Auto-renew values standardized: {auto_renew_changes}")

    # 4. Replace invalid ages with missing values
    df["age"] = pd.to_numeric(
        df["age"], errors="coerce"
    )

    invalid_age = (
        df["age"].notna()
        & ~df["age"].between(10, 100)
    )

    invalid_age_count = int(invalid_age.sum())

    df.loc[invalid_age, "age"] = np.nan

    print(f"Invalid ages replaced with NaN: {invalid_age_count}")

    # 5. Report cleaned results
    print(f"\nClean subscriber rows: {len(df)}")
    print(f"Missing age: {df['age'].isna().sum()}")
    print(f"Missing payment mode: {df['payment_mode'].isna().sum()}")
    print(
        "Missing next-cycle recharge:",
        df["next_cycle_recharge_inr"].isna().sum()
    )

    print("\nCity distribution:")
    print(df["city"].value_counts().to_string())

    print("\nAuto-renew distribution:")
    print(df["auto_renew"].value_counts().to_string())

    churn_count = int(df["churned"].sum())
    churn_rate = df["churned"].mean() * 100

    print(f"\nChurned subscribers: {churn_count}")
    print(f"Churn rate: {churn_rate:.2f}%")

    return df.reset_index(drop=True)


def clean_recharges(df, subscribers):
    """Clean recharge records and reconstruct invalid amounts."""

    print("\n" + "=" * 70)
    print("CLEANING RECHARGES")
    print("=" * 70)

    df = df.copy()

    # 1. Remove exact duplicates
    original_rows = len(df)
    df = df.drop_duplicates().copy()

    print(f"Original rows: {original_rows}")
    print(f"Duplicates removed: {original_rows - len(df)}")

    # 2. Remove orphan recharge records
    valid_subscribers = subscribers["subscriber_id"]

    orphan_mask = ~df["subscriber_id"].isin(
        valid_subscribers
    )

    orphan_count = int(orphan_mask.sum())

    df = df.loc[~orphan_mask].copy()

    print(f"Orphan records removed: {orphan_count}")

    # 3. Standardize recharge status
    original_status = df["status"].copy()

    df["status"] = (
        df["status"]
        .str.strip()
        .str.lower()
    )

    status_changes = int(
        (original_status != df["status"]).sum()
    )

    print(f"Status values standardized: {status_changes}")

    # 4. Convert recharge amounts to numeric values
    original_amount = df["amount_inr"].copy()

    df["amount_inr"] = pd.to_numeric(
        df["amount_inr"],
        errors="coerce"
    )

    invalid_amount_mask = (
        original_amount.notna()
        & df["amount_inr"].isna()
    )

    invalid_amount_count = int(
        invalid_amount_mask.sum()
    )

    # Lookup monthly recharge using subscriber ID
    monthly_recharge_lookup = subscribers.set_index(
        "subscriber_id"
    )["monthly_recharge_inr"]

    reconstructed_amounts = df.loc[
        invalid_amount_mask, "subscriber_id"
    ].map(monthly_recharge_lookup)

    assert reconstructed_amounts.notna().all(), (
        "Unable to reconstruct recharge amount"
    )

    df.loc[
        invalid_amount_mask, "amount_inr"
    ] = reconstructed_amounts

    print(f"Invalid amounts reconstructed: {invalid_amount_count}")

    # 5. Parse recharge dates
    df["recharge_date"] = pd.to_datetime(
        df["recharge_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    print(f"Recharge dates parsed: {len(df)}")

    # 6. Report cleaned results
    print(f"\nClean recharge rows: {len(df)}")

    print("\nRecharge status distribution:")
    print(df["status"].value_counts().to_string())

    successful_revenue = df.loc[
        df["status"] == "success",
        "amount_inr"
    ].sum()

    print(
        f"\nTotal successful recharge amount: "
        f"INR {successful_revenue:,.0f}"
    )

    assert invalid_amount_count == 364

    return df.reset_index(drop=True)


def validate_clean_data(subscribers, recharges):
    """Validate cleaned datasets against reference checkpoints."""

    print("\n" + "=" * 70)
    print("CLEAN DATA VALIDATION")
    print("=" * 70)

    expected_cities = {
        "Mumbai": 524,
        "Delhi": 436,
        "Chennai": 391,
        "Bengaluru": 386,
        "Hyderabad": 262,
        "Pune": 245,
        "Kolkata": 156
    }

    expected_auto_renew = {
        "No": 1355,
        "Yes": 1045
    }

    expected_status = {
        "success": 11442,
        "failed": 1422,
        "pending": 121
    }

    successful_revenue = recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()

    checks = [
        ("Subscriber rows", len(subscribers), 2400),

        ("Unique subscriber IDs",
         subscribers["subscriber_id"].nunique(), 2400),

        ("Subscriber duplicates",
         subscribers.duplicated().sum(), 0),

        ("Missing age",
         subscribers["age"].isna().sum(), 104),

        ("Missing payment mode",
         subscribers["payment_mode"].isna().sum(), 114),

        ("Invalid ages",
         (subscribers["age"].notna()
          & ~subscribers["age"].between(10, 100)).sum(), 0),

        ("City distribution",
         subscribers["city"].value_counts().to_dict(),
         expected_cities),

        ("Auto-renew distribution",
         subscribers["auto_renew"].value_counts().to_dict(),
         expected_auto_renew),

        ("Churned subscribers",
         subscribers["churned"].sum(), 514),

        ("Recharge rows", len(recharges), 12985),

        ("Unique recharge IDs",
         recharges["recharge_id"].nunique(), 12985),

        ("Recharge duplicates",
         recharges.duplicated().sum(), 0),

        ("Orphan recharge records",
         (~recharges["subscriber_id"].isin(
             subscribers["subscriber_id"]
         )).sum(), 0),

        ("Missing recharge amounts",
         recharges["amount_inr"].isna().sum(), 0),

        ("Recharge status distribution",
         recharges["status"].value_counts().to_dict(),
         expected_status),

        ("Successful recharge revenue",
         successful_revenue, 6457573)
    ]

    failures = []

    for name, actual, expected in checks:
        if actual == expected:
            print(f"[PASS] {name}: {actual}")
        else:
            print(
                f"[FAIL] {name}: "
                f"Expected {expected}, Got {actual}"
            )
            failures.append(name)

    if failures:
        raise AssertionError(
            f"Cleaning validation failed: {failures}"
        )

    print(f"\nSUCCESS: All {len(checks)} validation checks passed.")


def main():
    """Execute the complete data cleaning pipeline."""

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    subscribers_raw = pd.read_csv(
        RAW_DIR / "subscribers.csv"
    )

    recharges_raw = pd.read_csv(
        RAW_DIR / "recharges.csv"
    )

    subscribers_clean = clean_subscribers(
        subscribers_raw
    )

    recharges_clean = clean_recharges(
        recharges_raw,
        subscribers_clean
    )

    # Validate before saving
    validate_clean_data(
        subscribers_clean,
        recharges_clean
    )

    # Save clean datasets
    subscribers_clean.to_csv(
        CLEAN_DIR / "subscribers.csv",
        index=False
    )

    recharges_clean.to_csv(
        CLEAN_DIR / "recharges.csv",
        index=False,
        date_format="%Y-%m-%d"
    )

    # Copy plans without modification
    shutil.copyfile(
        RAW_DIR / "plans.csv",
        CLEAN_DIR / "plans.csv"
    )

    print("\n" + "=" * 70)
    print("CLEAN DATASETS SAVED")
    print("=" * 70)

    print("data/clean/subscribers.csv")
    print("data/clean/recharges.csv")
    print("data/clean/plans.csv")

    print("\nNo missing-value imputation was performed.")
    print("DATA CLEANING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

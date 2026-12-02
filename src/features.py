
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"

OBSERVATION_START = pd.Timestamp("2025-10-01")
OBSERVATION_END = pd.Timestamp("2026-03-31")

TARGET = "churned"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]


def build_features(subscribers, recharges):
    """Build subscriber features using only the observation window."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="raise"
    )

    # Restrict recharge records to the observation window.
    recharges = recharges.loc[
        recharges["recharge_date"].between(
            OBSERVATION_START,
            OBSERVATION_END
        )
    ].copy()

    # Count successful recharges.
    success_counts = (
        recharges.loc[recharges["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # Count failed recharges.
    failed_counts = (
        recharges.loc[recharges["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Find the most recent successful recharge.
    last_success = (
        recharges.loc[recharges["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (
        OBSERVATION_END - last_success
    ).dt.days.rename("recency_days")

    # Preserve all subscribers through left joins.
    features = (
        subscribers
        .merge(
            success_counts,
            on="subscriber_id",
            how="left",
            validate="one_to_one"
        )
        .merge(
            failed_counts,
            on="subscriber_id",
            how="left",
            validate="one_to_one"
        )
        .merge(
            recency,
            on="subscriber_id",
            how="left",
            validate="one_to_one"
        )
    )

    # No matching recharge means zero recharge attempts.
    count_columns = [
        "n_success_6m",
        "n_failed_6m"
    ]

    features[count_columns] = (
        features[count_columns]
        .fillna(0)
        .astype(int)
    )

    # Ensure missing values from SQLite are handled consistently.
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(
            features[column],
            errors="raise"
        ).astype(float)

    for column in CATEGORICAL_FEATURES:
        features[column] = (
            features[column]
            .astype(object)
            .where(features[column].notna(), np.nan)
        )

    # Missing recency is intentionally preserved.
    return features


def load_modelling_data():
    """Load clean datasets and construct the modelling table."""

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    recharges = pd.read_csv(
        CLEAN_DIR / "recharges.csv"
    )

    return build_features(subscribers, recharges)


def main():
    """Validate feature engineering against reference checkpoints."""

    df = load_modelling_data()

    print("\n" + "=" * 70)
    print("PART B: FEATURE ENGINEERING")
    print("=" * 70)

    print(f"Total subscribers: {len(df)}")
    print(f"Modelling table shape: {df.shape}")

    print(f"\nNumeric features: {len(NUMERIC_FEATURES)}")
    print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")
    print(f"Total model features: {len(FEATURE_COLUMNS)}")

    print("\nEngineered feature statistics:")

    engineered = [
        "n_success_6m",
        "n_failed_6m",
        "recency_days"
    ]

    print(df[engineered].describe().round(2).to_string())

    print("\nMissing values in model features:")
    print(df[FEATURE_COLUMNS].isna().sum().to_string())

    print("\nFirst five subscriber feature records:")

    print(
        df[["subscriber_id"] + engineered]
        .head()
        .to_string(index=False)
    )

    print("\nExcluded leakage columns:")

    for column in LEAKAGE_COLUMNS:
        print(f" - {column}")

    assert len(df) == 2400
    assert df["subscriber_id"].is_unique
    assert len(NUMERIC_FEATURES) == 12
    assert len(CATEGORICAL_FEATURES) == 4
    assert df["recency_days"].isna().sum() == 76
    assert df["n_success_6m"].sum() == 11442
    assert df["n_failed_6m"].sum() == 1422
    assert df[TARGET].sum() == 514

    assert not set(LEAKAGE_COLUMNS).intersection(
        FEATURE_COLUMNS
    )

    assert TARGET not in FEATURE_COLUMNS
    assert "subscriber_id" not in FEATURE_COLUMNS

    print("\nSUCCESS: All feature engineering checks passed.")


if __name__ == "__main__":
    main()

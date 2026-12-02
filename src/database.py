
from pathlib import Path
import sqlite3

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"
SQL_PATH = ROOT / "sql" / "queries.sql"


def create_database():
    """Load cleaned CSV files into SQLite."""

    print("\n" + "=" * 70)
    print("CREATING SQLITE DATABASE")
    print("=" * 70)

    tables = {}

    for table_name in ["plans", "subscribers", "recharges"]:
        tables[table_name] = pd.read_csv(
            CLEAN_DIR / f"{table_name}.csv"
        )

    plans = tables["plans"]
    subscribers = tables["subscribers"]
    recharges = tables["recharges"]

    # Validate logical relationships
    assert plans["plan_id"].is_unique
    assert subscribers["subscriber_id"].is_unique
    assert recharges["recharge_id"].is_unique

    assert subscribers["plan_id"].isin(
        plans["plan_id"]
    ).all()

    assert recharges["subscriber_id"].isin(
        subscribers["subscriber_id"]
    ).all()

    with sqlite3.connect(DB_PATH) as conn:

        for table_name, df in tables.items():

            df.to_sql(
                table_name,
                conn,
                if_exists="replace",
                index=False
            )

            print(f"{table_name}: {len(df):,} rows loaded")

        # Unique indexes for identifiers
        conn.executescript("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_plan_id
            ON plans(plan_id);

            CREATE UNIQUE INDEX IF NOT EXISTS idx_subscriber_id
            ON subscribers(subscriber_id);

            CREATE UNIQUE INDEX IF NOT EXISTS idx_recharge_id
            ON recharges(recharge_id);

            CREATE INDEX IF NOT EXISTS idx_subscriber_plan
            ON subscribers(plan_id);

            CREATE INDEX IF NOT EXISTS idx_recharge_subscriber
            ON recharges(subscriber_id);

            CREATE INDEX IF NOT EXISTS idx_recharge_status
            ON recharges(status);
        """)

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        assert integrity == "ok"

    print(f"\nSQLite version: {sqlite3.sqlite_version}")
    print(f"Database integrity: {integrity}")
    print(f"Database saved: {DB_PATH}")

    return tables


def load_queries():
    """Read the four SQL statements from queries.sql."""

    sql_text = SQL_PATH.read_text(encoding="utf-8")

    queries = [
        query.strip()
        for query in sql_text.split(";")
        if query.strip()
    ]

    assert len(queries) == 4, (
        f"Expected 4 queries, found {len(queries)}"
    )

    return queries


def validate_q1(result, tables):
    """Validate plan revenue and cross-check with pandas."""

    print("\n" + "=" * 70)
    print("Q1: REVENUE BY PLAN")
    print("=" * 70)

    print(result.to_string(index=False))

    expected = {
        "Premium": (1471199, 860.35, 339),
        "Standard": (1323622, 492.60, 559),
        "Standard HD": (1283471, 645.61, 407),
        "Premium Plus": (1262398, 1075.30, 228),
        "Basic": (782554, 326.61, 493),
        "Basic Lite": (334329, 224.83, 298)
    }

    assert len(result) == 6

    for row in result.itertuples(index=False):

        actual = (
            row.total_revenue,
            row.average_recharge,
            row.subscriber_count
        )

        assert actual == expected[row.plan_name], (
            f"Revenue mismatch for {row.plan_name}"
        )

    assert result["total_revenue"].sum() == 6457573

    # Independent pandas cross-check
    successful = tables["recharges"].loc[
        tables["recharges"]["status"] == "success"
    ]

    merged = (
        successful
        .merge(
            tables["subscribers"][
                ["subscriber_id", "plan_id"]
            ],
            on="subscriber_id"
        )
        .merge(
            tables["plans"][
                ["plan_id", "plan_name"]
            ],
            on="plan_id"
        )
    )

    pandas_result = (
        merged.groupby("plan_name")
        .agg(
            total_revenue=("amount_inr", "sum"),
            average_recharge=("amount_inr", "mean"),
            subscriber_count=("subscriber_id", "nunique")
        )
    )

    pandas_result["average_recharge"] = (
        pandas_result["average_recharge"].round(2)
    )

    print("\nPandas cross-check for Premium:")
    print(pandas_result.loc["Premium"].to_string())

    assert tuple(
        pandas_result.loc["Premium"]
    ) == expected["Premium"]

    print("\n[PASS] Q1: All plan revenue values verified.")
    print("[PASS] Pandas cross-check successful.")


def validate_q2(result):
    """Validate subscribers without successful recharges."""

    print("\n" + "=" * 70)
    print("Q2: NO SUCCESSFUL RECHARGES")
    print("=" * 70)

    total = len(result)

    zero_tenure = int(
        (result["tenure_months"] == 0).sum()
    )

    print(f"Subscribers without successful recharge: {total}")
    print(f"Subscribers with zero tenure: {zero_tenure}")

    print("\nFirst five records:")
    print(result.head().to_string(index=False))

    assert total == 76
    assert zero_tenure == 68

    print("\n[PASS] Q2: All checkpoints verified.")


def validate_q3(result):
    """Validate city-wise ranking and tied spending totals."""

    print("\n" + "=" * 70)
    print("Q3: CITY-WISE SUBSCRIBER RANKING")
    print("=" * 70)

    rank_one = (
        result.loc[result["spending_rank"] == 1]
        .groupby("city")
        .size()
    )

    row_number_one = (
        result.loc[result["row_number"] == 1]
        .groupby("city")
        .size()
    )

    expected = {
        "Bengaluru": 10,
        "Chennai": 10,
        "Delhi": 5,
        "Hyderabad": 5,
        "Kolkata": 2,
        "Mumbai": 6,
        "Pune": 4
    }

    print("\nSubscribers with RANK() = 1:")
    print(rank_one.to_string())

    print("\nSubscribers with ROW_NUMBER() = 1:")
    print(row_number_one.to_string())

    assert rank_one.to_dict() == expected
    assert len(row_number_one) == 7
    assert (row_number_one == 1).all()

    kolkata = (
        result.loc[result["city"] == "Kolkata"]
        .head(4)
    )

    print("\nFirst four Kolkata records:")
    print(kolkata.to_string(index=False))

    expected_kolkata = [
        ("TP00074", 6876, 1, 1, 1),
        ("TP00917", 6876, 1, 1, 2),
        ("TP00143", 6582, 3, 2, 3),
        ("TP01355", 6582, 3, 2, 4)
    ]

    actual_kolkata = list(
        kolkata[
            [
                "subscriber_id",
                "total",
                "spending_rank",
                "dense_rank",
                "row_number"
            ]
        ].itertuples(index=False, name=None)
    )

    assert actual_kolkata == expected_kolkata

    print("\n[PASS] Q3: All ranking checkpoints verified.")


def validate_q4(result):
    """Validate the running recharge total."""

    print("\n" + "=" * 70)
    print("Q4: RUNNING RECHARGE TOTAL")
    print("=" * 70)

    print(result.to_string(index=False))

    assert len(result) == 5

    final_total = result["running_total"].iloc[-1]

    assert final_total == 2490

    assert (
        result["amount_inr"].cumsum()
        == result["running_total"]
    ).all()

    print(f"\nTotal successful recharges: {len(result)}")
    print(f"Final running total: INR {final_total:,.0f}")

    print("\n[PASS] Q4: Running total verified.")


def main():
    """Build the database and execute all required queries."""

    tables = create_database()
    queries = load_queries()

    with sqlite3.connect(DB_PATH) as conn:

        results = [
            pd.read_sql_query(query, conn)
            for query in queries
        ]

    validate_q1(results[0], tables)
    validate_q2(results[1])
    validate_q3(results[2])
    validate_q4(results[3])

    print("\n" + "=" * 70)
    print("SUCCESS: ALL FOUR SQL QUERIES PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()

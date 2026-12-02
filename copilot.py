
"""Integrated subscriber retention copilot."""

import json
import os
import sqlite3

from pathlib import Path
from functools import lru_cache
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from pydantic import BaseModel, ValidationError

from langchain_core.output_parsers import (
    PydanticOutputParser
)
from langchain_core.exceptions import (
    OutputParserException
)

from src.features import (
    build_features,
    FEATURE_COLUMNS,
    OBSERVATION_START,
    OBSERVATION_END
)

from llm_client import (
    call_llm,
    reset_run,
    get_stats
)

from policy_rag import (
    retrieve,
    format_context
)


ROOT = Path(__file__).resolve().parent

DB_PATH = ROOT / "data" / "tataplay.db"
OUTPUT_DIR = ROOT / "outputs"
POLICY_DIR = ROOT / "data" / "policies"

RETENTION_POLICY = "retention_offers_policy.txt"

MAX_RETRIES = 2


class RetentionBrief(BaseModel):
    """Validated retention recommendation."""

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low"
    ]

    recommended_action: str
    policy_source: str


PARSER = PydanticOutputParser(
    pydantic_object=RetentionBrief
)

SYSTEM_PROMPT = (
    "RETENTION BRIEF. "
    "You are a subscriber retention assistant. "
    "Reply with one JSON object only. "
    "Use only the supplied policy context. "
    "Do not invent subscriber facts or policy rules.\n\n"
    + PARSER.get_format_instructions()
)


def print_section(title):
    """Print a formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


@lru_cache(maxsize=1)
def load_artifacts():
    """Load and validate the existing project artifacts."""

    model = joblib.load(
        OUTPUT_DIR / "churn_model.joblib"
    )

    priority = pd.read_csv(
        OUTPUT_DIR / "retention_priority.csv"
    )

    segments = pd.read_csv(
        OUTPUT_DIR / "segments.csv"
    )

    test_scores = pd.read_csv(
        OUTPUT_DIR / "test_scores.csv"
    )

    policy_files = {
        path.name
        for path in POLICY_DIR.glob("*.txt")
    }

    assert len(priority) == 15
    assert priority["subscriber_id"].is_unique

    assert len(segments) == 2400
    assert segments["subscriber_id"].is_unique

    assert len(test_scores) == 480
    assert test_scores["subscriber_id"].is_unique

    assert len(policy_files) == 5

    assert priority[
        "churn_probability"
    ].between(0, 1).all()

    assert priority[
        "revenue_at_risk_inr"
    ].is_monotonic_decreasing

    return {
        "model": model,
        "priority": priority.set_index(
            "subscriber_id"
        ),
        "segments": segments.set_index(
            "subscriber_id"
        ),
        "test_scores": test_scores.set_index(
            "subscriber_id"
        ),
        "policy_files": policy_files
    }


def get_subscriber_data(subscriber_id):
    """Read subscriber facts and recharge history from SQLite."""

    start_date = OBSERVATION_START.strftime(
        "%Y-%m-%d"
    )

    end_date = OBSERVATION_END.strftime(
        "%Y-%m-%d"
    )

    facts_query = """
        SELECT
            s.subscriber_id,
            s.tenure_months,

            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'failed'
                        THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS n_failed_6m,

            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'success'
                        THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS n_success_6m,

            MAX(
                CASE
                    WHEN r.status = 'success'
                    THEN DATE(r.recharge_date)
                END
            ) AS last_success_date

        FROM subscribers AS s

        LEFT JOIN recharges AS r
            ON s.subscriber_id = r.subscriber_id
            AND DATE(r.recharge_date)
                BETWEEN ? AND ?

        WHERE s.subscriber_id = ?

        GROUP BY
            s.subscriber_id,
            s.tenure_months
    """

    with sqlite3.connect(DB_PATH) as connection:

        subscriber = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,)
        )

        recharges = pd.read_sql_query(
            """
            SELECT *
            FROM recharges
            WHERE subscriber_id = ?
              AND DATE(recharge_date)
                  BETWEEN ? AND ?
            """,
            connection,
            params=(
                subscriber_id,
                start_date,
                end_date
            )
        )

        sql_facts = pd.read_sql_query(
            facts_query,
            connection,
            params=(
                start_date,
                end_date,
                subscriber_id
            )
        )

    if len(subscriber) != 1:

        raise ValueError(
            f"Subscriber not found or duplicated: "
            f"{subscriber_id}"
        )

    assert len(sql_facts) == 1

    # SQLite NULL values must be represented consistently
    # with the original Part B preprocessing pipeline.
    subscriber = subscriber.replace({
        None: np.nan
    })

    recharges = recharges.replace({
        None: np.nan
    })

    # Reuse the exact Part B feature-building function.
    feature_row = build_features(
        subscriber,
        recharges
    )

    sql_row = sql_facts.iloc[0]
    feature_values = feature_row.iloc[0]

    tenure_months = int(
        sql_row["tenure_months"]
    )

    n_failed = int(
        sql_row["n_failed_6m"]
    )

    n_success = int(
        sql_row["n_success_6m"]
    )

    # Cross-check SQL facts against engineered features.
    assert tenure_months == int(
        feature_values["tenure_months"]
    )

    assert n_failed == int(
        feature_values["n_failed_6m"]
    )

    assert n_success == int(
        feature_values["n_success_6m"]
    )

    last_success = sql_row["last_success_date"]

    if pd.isna(last_success):

        assert pd.isna(
            feature_values["recency_days"]
        )

    else:

        sql_recency = (
            OBSERVATION_END
            - pd.Timestamp(last_success)
        ).days

        assert sql_recency == int(
            feature_values["recency_days"]
        )

    return (
        feature_row[FEATURE_COLUMNS],
        tenure_months,
        n_failed
    )


def get_risk_band(probability):
    """Convert churn probability to a business risk band."""

    if not 0 <= probability <= 1:

        raise ValueError(
            "Probability must be between 0 and 1."
        )

    if probability >= 0.40:

        return "High"

    if probability >= 0.20:

        return "Medium"

    return "Low"


def expected_policy_action(facts):
    """Return the expected action for independent validation."""

    risk_band = facts["risk_band"]

    tenure = facts["tenure_months"]

    n_failed = facts["failed_recharges_6m"]

    if risk_band == "High" and n_failed >= 3:

        return (
            "Offer an auto-renew setup call "
            "and a 7 day grace extension."
        )

    if risk_band == "High" and tenure >= 12:

        return (
            "Offer a loyalty discount of 15 percent "
            "on the next three recharges."
        )

    if risk_band == "High":

        return (
            "Offer a free add-on pack for 2 months."
        )

    return (
        "No retention offer applies; "
        "keep monitoring the account."
    )


def build_user_message(facts, retrieved):
    """Construct the exact required retention prompt."""

    context = format_context(retrieved)

    return (
        "FACTS:\n"
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {facts['tenure_months']}\n"
        f"failed_recharges_6m: "
        f"{facts['failed_recharges_6m']}\n"
        f"segment: {facts['segment']}\n"
        "\n"
        "POLICY CONTEXT:\n"
        + context
    )


def validate_brief(brief, facts, retrieved):
    """Validate factual consistency and policy compliance."""

    artifacts = load_artifacts()

    if brief.subscriber_id != facts["subscriber_id"]:

        raise ValueError(
            "Subscriber ID does not match supplied facts."
        )

    if brief.risk_band != facts["risk_band"]:

        raise ValueError(
            "Risk band does not match supplied facts."
        )

    if brief.policy_source not in artifacts["policy_files"]:

        raise ValueError(
            "Policy source is not a real policy file."
        )

    retrieved_sources = {
        chunk["source"]
        for chunk in retrieved
    }

    if brief.policy_source not in retrieved_sources:

        raise ValueError(
            "Policy source was not retrieved."
        )

    if brief.policy_source != RETENTION_POLICY:

        raise ValueError(
            "Incorrect retention policy source."
        )

    expected_action = expected_policy_action(
        facts
    )

    actual_normalized = " ".join(
        brief.recommended_action.lower().split()
    )

    expected_normalized = " ".join(
        expected_action.lower().split()
    )

    if actual_normalized != expected_normalized:

        raise ValueError(
            "Recommendation does not follow "
            "the verified retention policy rule."
        )

    return brief


def generate_validated_brief(facts, retrieved):
    """Generate and validate a brief with bounded retries."""

    user_message = build_user_message(
        facts,
        retrieved
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 2
    ):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:

            brief = PARSER.parse(response)

            brief = validate_brief(
                brief,
                facts,
                retrieved
            )

            return brief, attempt, None

        except (
            OutputParserException,
            ValidationError,
            ValueError
        ) as error:

            last_error = str(error)

            if attempt <= MAX_RETRIES:

                print(
                    f"[RETRY] "
                    f"{facts['subscriber_id']}: "
                    f"attempt {attempt} failed."
                )

                messages.extend([
                    {
                        "role": "assistant",
                        "content": response
                    },
                    {
                        "role": "user",
                        "content": (
                            "VALIDATION ERROR: "
                            + last_error
                            + "\nCorrect the response using "
                              "the original facts and context.\n\n"
                            + user_message
                        )
                    }
                ])

    return (
        None,
        MAX_RETRIES + 1,
        last_error
    )


def build_brief(subscriber_id):
    """Build one complete policy-grounded retention brief."""

    artifacts = load_artifacts()

    priority = artifacts["priority"]

    if subscriber_id not in priority.index:

        raise ValueError(
            f"{subscriber_id} is not in "
            "the retention priority list."
        )

    priority_row = priority.loc[
        subscriber_id
    ]

    feature_row, tenure, n_failed = (
        get_subscriber_data(subscriber_id)
    )

    model = artifacts["model"]

    probability = float(
        priority_row["churn_probability"]
    )

    test_probability = float(
        artifacts["test_scores"].loc[
            subscriber_id,
            "churn_probability"
        ]
    )

    positive_class_index = list(
        model.classes_
    ).index(1)

    rescored_probability = float(
        model.predict_proba(feature_row)[
            0,
            positive_class_index
        ]
    )

    # Verify that the priority probability came from Part B.
    assert round(probability, 4) == round(
        test_probability,
        4
    ), (
        f"Priority/test probability mismatch: "
        f"{subscriber_id}"
    )

    # Independently re-score the SQLite feature row.
    assert round(probability, 4) == round(
        rescored_probability,
        4
    ), (
        f"Model probability mismatch: {subscriber_id}; "
        f"stored={probability:.8f}; "
        f"rescored={rescored_probability:.8f}"
    )

    risk_band = get_risk_band(probability)

    segment = str(
        artifacts["segments"].loc[
            subscriber_id,
            "segment_name"
        ]
    )

    assert segment == str(
        priority_row["segment_name"]
    )

    facts = {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": int(tenure),
        "failed_recharges_6m": int(n_failed),
        "segment": segment
    }

    retrieval_query = (
        f"retention offer for a {risk_band} risk "
        f"subscriber with {tenure} months tenure "
        f"and {n_failed} failed recharges"
    )

    retrieved = retrieve(
        retrieval_query,
        k=3
    )

    assert len(retrieved) == 3

    brief, attempts, error = (
        generate_validated_brief(
            facts,
            retrieved
        )
    )

    record = {
        "subscriber_id": subscriber_id,

        "status": (
            "valid"
            if brief is not None
            else "manual_review"
        ),

        "attempts": attempts,

        "facts": facts,

        "churn_probability": probability,

        "rescored_probability": (
            rescored_probability
        ),

        "predicted_next_recharge_inr": float(
            priority_row[
                "predicted_next_recharge_inr"
            ]
        ),

        "revenue_at_risk_inr": float(
            priority_row[
                "revenue_at_risk_inr"
            ]
        ),

        "retrieval_query": retrieval_query,

        "retrieved_sources": [
            {
                "source": chunk["source"],
                "chunk": int(chunk["chunk"]),
                "similarity": float(
                    chunk["similarity"]
                )
            }
            for chunk in retrieved
        ],

        "brief": (
            json.loads(
                brief.model_dump_json()
            )
            if brief is not None
            else None
        )
    }

    if error is not None:

        record["validation_error"] = error

    return record


def report_briefs(records):
    """Report recommendation outcomes and distributions."""

    print_section("RETENTION BRIEF RESULTS")

    valid = [
        record
        for record in records
        if record["status"] == "valid"
    ]

    manual_review = [
        record
        for record in records
        if record["status"] == "manual_review"
    ]

    print(f"Total subscribers: {len(records)}")
    print(f"Valid briefs: {len(valid)}")
    print(f"Manual review: {len(manual_review)}")

    print(
        f"Validation success rate: "
        f"{len(valid) / len(records):.2%}"
    )

    print("\nRisk band distribution:")

    risk_counts = Counter(
        record["facts"]["risk_band"]
        for record in records
    )

    for band in ["High", "Medium", "Low"]:

        print(
            f"{band}: {risk_counts[band]}"
        )

    print("\nRecommended action distribution:")

    action_counts = Counter(
        record["brief"]["recommended_action"]
        for record in valid
    )

    for action, count in action_counts.items():

        print(f"{count}: {action}")

    print("\nPolicy source distribution:")

    source_counts = Counter(
        record["brief"]["policy_source"]
        for record in valid
    )

    for source, count in source_counts.items():

        print(f"{source}: {count}")

    print("\nValidation attempt distribution:")

    attempt_counts = Counter(
        record["attempts"]
        for record in records
    )

    for attempts, count in sorted(
        attempt_counts.items()
    ):

        print(
            f"Attempts {attempts}: {count}"
        )

    total_risk = sum(
        record["revenue_at_risk_inr"]
        for record in records
    )

    print(
        f"\nTotal revenue at risk: "
        f"INR {total_risk:,.2f}"
    )

    print_section("SUBSCRIBER RECOMMENDATION TABLE")

    rows = []

    for record in records:

        facts = record["facts"]

        brief = record["brief"]

        rows.append({
            "subscriber_id": record["subscriber_id"],

            "probability": record[
                "churn_probability"
            ],

            "risk_band": facts["risk_band"],

            "tenure": facts["tenure_months"],

            "failed_recharges": facts[
                "failed_recharges_6m"
            ],

            "segment": facts["segment"],

            "revenue_at_risk": record[
                "revenue_at_risk_inr"
            ],

            "action": (
                brief["recommended_action"]
                if brief is not None
                else "MANUAL REVIEW"
            )
        })

    summary = pd.DataFrame(rows)

    print(
        summary.round(4).to_string(
            index=False
        )
    )


def save_briefs(records):
    """Save one JSONL record for every priority subscriber."""

    print_section("RETENTION BRIEF OUTPUT")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = (
        OUTPUT_DIR
        / "retention_briefs.jsonl"
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                )
                + "\n"
            )

    with path.open(
        encoding="utf-8"
    ) as file:

        reloaded = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(reloaded) == 15

    assert len({
        record["subscriber_id"]
        for record in reloaded
    }) == 15

    for record in reloaded:

        if record["status"] == "valid":

            RetentionBrief.model_validate(
                record["brief"]
            )

    print(f"Saved: {path}")
    print(f"Rows: {len(reloaded)}")

    print(
        "[PASS] JSONL output schema verified."
    )

    print(
        "[PASS] Saved valid briefs revalidated."
    )


def validate_final_results(records):
    """Verify every acceptance criterion for the final copilot."""

    print_section("FINAL ACCEPTANCE CHECKS")

    artifacts = load_artifacts()

    checks = {
        "Exactly 15 subscriber records": (
            len(records) == 15
        ),

        "All subscribers match priority list": (
            {
                record["subscriber_id"]
                for record in records
            }
            == set(
                artifacts["priority"].index
            )
        ),

        "All probabilities reproduced": all(
            round(
                record["churn_probability"],
                4
            )
            == round(
                record["rescored_probability"],
                4
            )
            for record in records
        ),

        "All risk bands correct": all(
            record["facts"]["risk_band"]
            == get_risk_band(
                record["churn_probability"]
            )
            for record in records
        ),

        "All 15 briefs valid": all(
            record["status"] == "valid"
            for record in records
        ),

        "All subscriber IDs consistent": all(
            record["brief"] is not None
            and record["brief"]["subscriber_id"]
            == record["subscriber_id"]
            for record in records
        ),

        "All brief risk bands consistent": all(
            record["brief"] is not None
            and record["brief"]["risk_band"]
            == record["facts"]["risk_band"]
            for record in records
        ),

        "All recommendations follow policy": all(
            record["brief"] is not None
            and " ".join(
                record["brief"][
                    "recommended_action"
                ].lower().split()
            )
            == " ".join(
                expected_policy_action(
                    record["facts"]
                ).lower().split()
            )
            for record in records
        ),

        "All sources are retention policy": all(
            record["brief"] is not None
            and record["brief"]["policy_source"]
            == RETENTION_POLICY
            for record in records
        ),

        "All subscribers have three retrieved chunks": all(
            len(record["retrieved_sources"]) == 3
            for record in records
        ),

        "All segments match Part C": all(
            record["facts"]["segment"]
            == artifacts["segments"].loc[
                record["subscriber_id"],
                "segment_name"
            ]
            for record in records
        )
    }

    for name, passed in checks.items():

        status = (
            "PASS" if passed else "FAIL"
        )

        print(f"[{status}] {name}")

    print(
        f"\nChecks passed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    assert all(checks.values()), (
        "One or more final acceptance checks failed."
    )


def main():
    """Execute the complete retention copilot."""

    os.environ["LLM_MODE"] = "mock"

    print_section("RETENTION COPILOT INITIALIZATION")

    artifacts = load_artifacts()

    print(
        "Saved churn model:",
        type(
            artifacts["model"].named_steps["model"]
        ).__name__
    )

    print(
        "Priority subscribers:",
        len(artifacts["priority"])
    )

    print(
        "Segment records:",
        len(artifacts["segments"])
    )

    print(
        "Available policy files:",
        len(artifacts["policy_files"])
    )

    print(
        "Observation cutoff:",
        OBSERVATION_END.date()
    )

    print_section("GENERATING RETENTION BRIEFS")

    reset_run()

    records = []

    subscriber_ids = (
        artifacts["priority"].index.tolist()
    )

    for index, subscriber_id in enumerate(
        subscriber_ids,
        start=1
    ):

        record = build_brief(
            subscriber_id
        )

        records.append(record)

        print(
            f"\n[{index}/15] {subscriber_id}"
        )

        print(
            "Stored probability:",
            f"{record['churn_probability']:.6f}"
        )

        print(
            "Rescored probability:",
            f"{record['rescored_probability']:.6f}"
        )

        print(
            "Risk band:",
            record["facts"]["risk_band"]
        )

        print(
            "Tenure:",
            record["facts"]["tenure_months"]
        )

        print(
            "Failed recharges:",
            record["facts"]["failed_recharges_6m"]
        )

        print(
            "Segment:",
            record["facts"]["segment"]
        )

        print(
            "Status:",
            record["status"]
        )

        if record["brief"] is not None:

            print(
                "Recommendation:",
                record["brief"][
                    "recommended_action"
                ]
            )

            print(
                "Policy source:",
                record["brief"]["policy_source"]
            )

    report_briefs(records)

    print_section("LLM CLIENT STATISTICS")

    for key, value in get_stats().items():

        print(f"{key}: {value}")

    save_briefs(records)

    validate_final_results(records)

    print_section("SUCCESS: PART D5 COMPLETED")

    print("SQLite integration: Verified")
    print("Shared feature engineering: Verified")
    print("Saved model re-scoring: Verified")
    print("Risk band assignment: Verified")
    print("Customer segmentation: Verified")
    print("Revenue-at-risk integration: Verified")
    print("Policy retrieval: Verified")
    print("Pydantic validation: Verified")
    print("Policy compliance: Verified")
    print("Retention JSONL output: Verified")

    print_section(
        "ALL PROJECT IMPLEMENTATION STAGES COMPLETED"
    )

    print(
        "Required artifact: "
        "outputs/retention_briefs.jsonl"
    )


if __name__ == "__main__":
    main()


"""Validated ticket extraction with automatic correction and retry."""

import os
import json

from pathlib import Path
from collections import Counter
from typing import Optional, Literal

import pandas as pd

from pydantic import (
    BaseModel,
    Field,
    ValidationError
)

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.messages import (
    AIMessage,
    HumanMessage
)

from langchain_core.output_parsers import (
    PydanticOutputParser
)

from langchain_core.exceptions import (
    OutputParserException
)

from llm_client import (
    reset_run,
    get_stats
)

from ticket_classification import invoke_llm


ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"

MAX_EXTRACTION_RETRIES = 2


class TicketRecord(BaseModel):
    """Validated customer support ticket record."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(
        ge=1,
        le=5
    )

    wants_refund: bool


def print_section(title):
    """Print a formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def demonstrate_pydantic():
    """Demonstrate coercion and schema validation."""

    print_section("PYDANTIC VALIDATION DEMONSTRATIONS")

    base_record = {
        "subscriber_id": "TP00001",
        "category": "billing",
        "urgency": 3,
        "wants_refund": True
    }

    # Demonstration 1: Type coercion.
    coercion_input = {
        **base_record,
        "urgency": "3"
    }

    record = TicketRecord.model_validate(
        coercion_input
    )

    print("\nDemonstration 1: Type coercion")
    print("Input urgency:", repr(coercion_input["urgency"]))
    print("Input type:", type(coercion_input["urgency"]).__name__)
    print("Validated urgency:", record.urgency)
    print("Validated type:", type(record.urgency).__name__)

    assert record.urgency == 3
    assert isinstance(record.urgency, int)

    print("[PASS] String urgency converted to integer.")

    # Demonstrations 2 and 3: Invalid field values.
    invalid_inputs = [
        (
            "Urgency outside allowed range",
            {**base_record, "urgency": 9},
            "urgency",
            "less_than_equal"
        ),
        (
            "Invalid category",
            {**base_record, "category": "refund"},
            "category",
            "literal_error"
        )
    ]

    for name, data, expected_field, expected_type in invalid_inputs:

        print(f"\nDemonstration: {name}")

        try:

            TicketRecord.model_validate(data)

        except ValidationError as exc:

            errors = exc.errors()

            for error in errors:

                print(
                    "Field:",
                    ".".join(
                        str(part)
                        for part in error["loc"]
                    )
                )

                print("Error type:", error["type"])
                print("Message:", error["msg"])

            assert errors[0]["loc"][0] == expected_field
            assert errors[0]["type"] == expected_type

            print("[PASS] Invalid input rejected.")

        else:

            raise AssertionError(
                "Expected a Pydantic ValidationError."
            )


def build_extraction_chain():
    """Create the extraction chain and capture raw replies."""

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    system_prompt = """TICKET EXTRACTOR.
You are a customer support information extraction specialist.

Extract the requested fields from the customer ticket.

Use only information available in the ticket.
Use null when the subscriber ID is not mentioned.
Select the most appropriate permitted category.
Urgency must be an integer between 1 and 5.
Set wants_refund according to the customer's request.

Return only the JSON record without additional explanation.

{format_instructions}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),

        # Preserve the exact original ticket text.
        ("human", "{ticket}"),

        MessagesPlaceholder(
            variable_name="retry_history",
            optional=True
        )

    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    # Capture the raw reply so it can be included
    # in the conversation when validation fails.
    response_buffer = {
        "raw_reply": None
    }

    def invoke_and_capture(prompt_value):
        """Call the shared LLM function and retain its reply."""

        reply = invoke_llm(prompt_value)

        response_buffer["raw_reply"] = reply

        return reply

    chain = (
        prompt
        | invoke_and_capture
        | parser
    )

    return chain, response_buffer


def identify_failure(raw_reply):
    """Distinguish invalid JSON from schema validation errors."""

    try:

        data = json.loads(raw_reply)

    except (json.JSONDecodeError, TypeError):

        return "invalid_json"

    try:

        TicketRecord.model_validate(data)

    except ValidationError as exc:

        fields = {
            error["loc"][0]
            for error in exc.errors()
            if error["loc"]
        }

        if fields == {"urgency"}:

            return "invalid_urgency"

        if fields == {"category"}:

            return "invalid_category"

        return "other_schema_error"

    return "other_parser_error"


def extract_ticket(
    ticket_id,
    ticket_text,
    chain,
    response_buffer
):
    """Extract a ticket, retrying invalid model responses."""

    retry_history = []

    first_failure = None

    for attempt in range(
        1,
        MAX_EXTRACTION_RETRIES + 2
    ):

        response_buffer["raw_reply"] = None

        try:

            record = chain.invoke({
                "ticket": ticket_text,
                "retry_history": retry_history
            })

            return {
                "ticket_id": ticket_id,
                "status": "valid",
                "attempts": attempt,

                # Store the validated record as a JSON object.
                "record": json.loads(
                    record.model_dump_json()
                )

            }, first_failure

        except OutputParserException as exc:

            raw_reply = response_buffer["raw_reply"]

            if attempt == 1:

                first_failure = identify_failure(
                    raw_reply
                )

            if attempt > MAX_EXTRACTION_RETRIES:

                return {
                    "ticket_id": ticket_id,
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None

                }, first_failure

            # Preserve the invalid response and supply
            # validation feedback to the next attempt.
            retry_history.extend([
                AIMessage(
                    content=raw_reply or ""
                ),
                HumanMessage(
                    content=(
                        "VALIDATION ERROR: "
                        + str(exc)
                        + "\nReturn a corrected JSON record."
                    )
                )
            ])

    raise RuntimeError(
        "Extraction loop ended unexpectedly."
    )


def run_extraction():
    """Process all 150 tickets in their original file order."""

    print_section("TICKET EXTRACTION RUN")

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv",
        keep_default_na=False
    )

    assert len(tickets) == 150
    assert tickets["ticket_id"].is_unique

    print(f"Total tickets: {len(tickets)}")

    unreadable_count = (
        tickets["text"]
        .str.strip()
        .eq("...")
        .sum()
    )

    print(f"Unreadable tickets: {unreadable_count}")

    assert unreadable_count == 4

    # Reset once before the complete independent run.
    reset_run()

    chain, response_buffer = build_extraction_chain()

    results = []
    failures = Counter()
    outcomes = Counter()

    for index, row in enumerate(
        tickets.itertuples(index=False),
        start=1
    ):

        result, first_failure = extract_ticket(
            row.ticket_id,
            row.text,
            chain,
            response_buffer
        )

        results.append(result)

        if first_failure is not None:

            failures[first_failure] += 1

        if result["status"] == "manual_review":

            outcomes["manual_review"] += 1

            print(
                f"[MANUAL REVIEW] {row.ticket_id}: "
                f"failed after {result['attempts']} attempts"
            )

        else:

            attempts = result["attempts"]

            if attempts == 1:

                outcomes["first_attempt_valid"] += 1

            elif attempts == 2:

                outcomes["one_retry_valid"] += 1

            else:

                outcomes["two_retries_valid"] += 1

        if index % 25 == 0 or index == len(tickets):

            print(
                f"Processed {index}/{len(tickets)} tickets"
            )

    return tickets, results, failures, outcomes


def report_results(
    tickets,
    results,
    failures,
    outcomes
):
    """Report extraction outcomes and reference checkpoints."""

    print_section("EXTRACTION OUTCOME SUMMARY")

    first_valid = outcomes["first_attempt_valid"]
    one_retry = outcomes["one_retry_valid"]
    two_retries = outcomes["two_retries_valid"]
    manual_review = outcomes["manual_review"]

    valid_records = [
        item["record"]
        for item in results
        if item["status"] == "valid"
    ]

    print(f"Valid on first attempt: {first_valid}")
    print(f"Valid after one retry: {one_retry}")
    print(f"Valid after two retries: {two_retries}")
    print(f"Manual review: {manual_review}")
    print(f"Total valid records: {len(valid_records)}")

    print(
        f"Initial success rate: "
        f"{first_valid / len(results):.2%}"
    )

    print(
        f"Final success rate: "
        f"{len(valid_records) / len(results):.2%}"
    )

    print_section("FIRST-ATTEMPT FAILURE ANALYSIS")

    invalid_json = failures["invalid_json"]
    invalid_urgency = failures["invalid_urgency"]
    invalid_category = failures["invalid_category"]

    schema_errors = (
        invalid_urgency
        + invalid_category
        + failures["other_schema_error"]
    )

    print(f"Invalid JSON: {invalid_json}")
    print(f"Invalid urgency: {invalid_urgency}")
    print(f"Invalid category: {invalid_category}")
    print(f"Total schema violations: {schema_errors}")
    print(f"Total first-attempt failures: {sum(failures.values())}")

    print_section("VALIDATED RECORD ANALYSIS")

    refund_requests = sum(
        record["wants_refund"]
        for record in valid_records
    )

    missing_subscriber_ids = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    print(f"Valid records: {len(valid_records)}")
    print(f"Refund requests: {refund_requests}")
    print(f"Null subscriber IDs: {missing_subscriber_ids}")

    print("\nExtracted category distribution:")

    category_counts = Counter(
        record["category"]
        for record in valid_records
    )

    for category, count in sorted(category_counts.items()):

        print(f"{category}: {count}")

    print("\nExtracted urgency distribution:")

    urgency_counts = Counter(
        record["urgency"]
        for record in valid_records
    )

    for urgency, count in sorted(urgency_counts.items()):

        print(f"Urgency {urgency}: {count}")

    print_section("MANUAL REVIEW QUEUE")

    manual_records = [
        item
        for item in results
        if item["status"] == "manual_review"
    ]

    for item in manual_records:

        print(json.dumps(item))

    expected_manual_ids = set(
        tickets.loc[
            tickets["text"].str.strip().eq("..."),
            "ticket_id"
        ]
    )

    actual_manual_ids = {
        item["ticket_id"]
        for item in manual_records
    }

    assert actual_manual_ids == expected_manual_ids

    print(
        "\n[PASS] Only unreadable tickets "
        "require manual review."
    )

    print_section("LLM CLIENT STATISTICS")

    stats = get_stats()

    for key, value in stats.items():

        print(f"{key}: {value}")

    print_section("REFERENCE CHECKPOINT VALIDATION")

    checkpoints = {
        "First-attempt valid": (first_valid, 118),
        "Valid after one retry": (one_retry, 28),
        "Valid after two retries": (two_retries, 0),
        "Manual review": (manual_review, 4),
        "Total valid": (len(valid_records), 146),
        "Invalid JSON": (invalid_json, 16),
        "Invalid urgency": (invalid_urgency, 6),
        "Invalid category": (invalid_category, 10),
        "Schema violations": (schema_errors, 16),
        "First-attempt failures": (sum(failures.values()), 32),
        "Refund requests": (refund_requests, 31),
        "Null subscriber IDs": (missing_subscriber_ids, 75),
        "Recovered rate limits": (
            stats["recovered_rate_limits"], 23
        ),
        "Successful logical calls": (
            stats["successful_calls"], 186
        ),
        "POST requests": (
            stats["post_calls"], 209
        )
    }

    for name, (actual, expected) in checkpoints.items():

        assert actual == expected, (
            f"{name}: expected {expected}, got {actual}"
        )

        print(f"[PASS] {name}: {actual}")

    print(
        "\n[PASS] All extraction reference "
        "checkpoints matched."
    )


def save_extractions(results):
    """Write one validated extraction result per JSONL line."""

    print_section("EXTRACTION OUTPUT")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "ticket_extractions.jsonl"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                )
                + "\n"
            )

    # Reload and validate the saved artifact.
    with output_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        saved_records = [
            json.loads(line)
            for line in file
        ]

    assert len(saved_records) == 150

    assert len({
        item["ticket_id"]
        for item in saved_records
    }) == 150

    for item in saved_records:

        assert set(item.keys()) == {
            "ticket_id",
            "status",
            "attempts",
            "record"
        }

        assert 1 <= item["attempts"] <= 3

        if item["status"] == "valid":

            TicketRecord.model_validate(
                item["record"]
            )

        elif item["status"] == "manual_review":

            assert item["record"] is None
            assert item["attempts"] == 3

        else:

            raise AssertionError(
                "Unexpected extraction status."
            )

    print(f"Saved: {output_path}")
    print(f"Rows: {len(saved_records)}")

    print("\nFirst three saved records:")

    for item in saved_records[:3]:

        print(
            json.dumps(
                item,
                indent=2
            )
        )

    print("\n[PASS] JSONL output schema verified.")
    print("[PASS] Saved records revalidated.")


def main():
    """Execute the complete structured extraction pipeline."""

    os.environ["LLM_MODE"] = "mock"

    demonstrate_pydantic()

    tickets, results, failures, outcomes = (
        run_extraction()
    )

    report_results(
        tickets,
        results,
        failures,
        outcomes
    )

    save_extractions(results)

    print_section("SUCCESS: PART D3 COMPLETED")

    print("Pydantic type coercion: Verified")
    print("Schema validation: Verified")
    print("LangChain extraction chain: Completed")
    print("Automatic correction: Verified")
    print("Manual review handling: Verified")
    print("Rate-limit recovery: Verified")
    print("JSONL output: Verified")

    print(
        "\nRequired artifact: "
        "outputs/ticket_extractions.jsonl"
    )


if __name__ == "__main__":
    main()

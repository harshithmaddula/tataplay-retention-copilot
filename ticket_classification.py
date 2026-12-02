
"""Compare weak, zero-shot and few-shot ticket classification."""

import os
from pathlib import Path

import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import (
    call_llm,
    reset_run,
    get_stats
)


ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"

VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}

WEAK_PROMPT = (
    "TICKET CLASSIFIER. Classify the ticket."
)

ZERO_SHOT_PROMPT = """TICKET CLASSIFIER.
You are a customer support ticket classification specialist.

Classify the customer's ticket into exactly one of these labels:

billing
signal
plan_change
cancellation

Identify the primary customer intent.

Respond with only the label.
Do not provide explanations.
Do not create new labels."""


def print_section(title):
    """Print a formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def prompt_to_messages(prompt_value):
    """Convert LangChain messages into chat API dictionaries."""

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []

    for message in prompt_value.to_messages():

        if message.type not in role_mapping:

            raise ValueError(
                f"Unsupported message type: {message.type}"
            )

        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return messages


def invoke_llm(prompt_value):
    """Send a LangChain prompt value to the shared LLM client."""

    messages = prompt_to_messages(
        prompt_value
    )

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )


def build_classification_chain(system_prompt):
    """Construct a LangChain classification pipeline."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{ticket}")
    ]).partial(
        system_prompt=system_prompt
    )

    chain = (
        prompt
        | invoke_llm
        | StrOutputParser()
    )

    return chain


def load_ticket_data():
    """Load readable tickets and supplied few-shot examples."""

    print_section("TICKET DATA PREPARATION")

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv",
        keep_default_na=False
    )

    examples = pd.read_csv(
        RAW_DIR / "few_shot_examples.csv",
        keep_default_na=False
    )

    unreadable = tickets["text"].str.strip().isin(
        ["", "..."]
    )

    readable = tickets.loc[
        ~unreadable
    ].copy().reset_index(drop=True)

    print(f"Total tickets: {len(tickets)}")
    print(f"Unreadable tickets: {unreadable.sum()}")
    print(f"Readable tickets: {len(readable)}")
    print(f"Few-shot examples: {len(examples)}")

    print("\nUnreadable ticket IDs:")

    print(
        tickets.loc[
            unreadable,
            "ticket_id"
        ].to_string(index=False)
    )

    print("\nReadable ticket distribution:")

    print(
        readable["true_category"]
        .value_counts()
        .to_string()
    )

    assert len(tickets) == 150
    assert unreadable.sum() == 4
    assert len(readable) == 146
    assert len(examples) == 13

    assert readable["ticket_id"].is_unique

    assert set(
        readable["true_category"]
    ).issubset(VALID_LABELS)

    assert set(
        examples["label"]
    ).issubset(VALID_LABELS)

    print("\n[PASS] Ticket data verified.")

    return readable, examples


def build_few_shot_prompt(examples):
    """Append the supplied examples using the required format."""

    formatted_examples = []

    for row in examples.itertuples(index=False):

        formatted_examples.append(
            f"Ticket: {row.text}\n"
            f"Label: {row.label}"
        )

    examples_text = "\n\n".join(
        formatted_examples
    )

    return (
        ZERO_SHOT_PROMPT
        + "\n\nClassification examples:\n\n"
        + examples_text
    )


def evaluate_prompt(name, system_prompt, tickets):
    """Evaluate one prompt independently using all readable tickets."""

    print_section(
        f"PROMPT EXPERIMENT: {name.upper()}"
    )

    # Reset both the mock and client counters.
    reset_run()

    chain = build_classification_chain(
        system_prompt
    )

    predictions = []

    for index, ticket in enumerate(
        tickets["text"],
        start=1
    ):

        response = chain.invoke({
            "ticket": ticket
        })

        predictions.append(
            response.strip()
        )

        if index % 25 == 0 or index == len(tickets):

            print(
                f"Processed {index}/{len(tickets)} tickets"
            )

    predictions = pd.Series(
        predictions,
        index=tickets.index,
        dtype="str"
    )

    valid_count = int(
        predictions.isin(VALID_LABELS).sum()
    )

    correct_count = int(
        (
            predictions
            == tickets["true_category"]
        ).sum()
    )

    accuracy = correct_count / len(tickets)

    stats = get_stats()

    result = {
        "prompt": name,
        "total_tickets": len(tickets),
        "valid_labels": valid_count,
        "invalid_labels": len(tickets) - valid_count,
        "correct": correct_count,
        "incorrect": len(tickets) - correct_count,
        "accuracy_pct": accuracy * 100,
        "recovered_rate_limits": stats[
            "recovered_rate_limits"
        ],
        "post_calls": stats["post_calls"]
    }

    print("\nExperiment results:")

    for key, value in result.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\nFirst five predictions:")

    for i in range(5):

        print(
            f"{tickets.iloc[i]['ticket_id']} | "
            f"True: {tickets.iloc[i]['true_category']} | "
            f"Predicted: {predictions.iloc[i]}"
        )

    assert stats["successful_calls"] == 146
    assert stats["recovered_rate_limits"] == 18
    assert stats["post_calls"] == 164

    print("\n[PASS] Rate-limit recovery verified.")

    return predictions, result


def validate_reference_results(results):
    """Compare classification metrics against exact reference counts."""

    print_section("REFERENCE CHECKPOINT VALIDATION")

    expected = {
        "Weak": {
            "valid_labels": 0,
            "correct": 0
        },
        "Zero-shot": {
            "valid_labels": 146,
            "correct": 123
        },
        "Few-shot": {
            "valid_labels": 146,
            "correct": 142
        }
    }

    for result in results:

        name = result["prompt"]

        for metric, expected_value in expected[name].items():

            actual = result[metric]

            assert actual == expected_value, (
                f"{name}: {metric}, "
                f"expected {expected_value}, got {actual}"
            )

            print(
                f"[PASS] {name}: "
                f"{metric} = {actual}"
            )

    print(
        "\n[PASS] All classification references matched."
    )


def analyse_errors(tickets, predictions):
    """Display tickets incorrectly classified by the few-shot prompt."""

    print_section("FEW-SHOT ERROR ANALYSIS")

    analysis = tickets[
        [
            "ticket_id",
            "text",
            "true_category"
        ]
    ].copy()

    analysis["predicted_category"] = predictions

    errors = analysis.loc[
        analysis["true_category"]
        != analysis["predicted_category"]
    ]

    print(f"Misclassified tickets: {len(errors)}")

    for row in errors.itertuples(index=False):

        print("\n" + "-" * 70)

        print(f"Ticket ID: {row.ticket_id}")
        print(f"Ticket text: {row.text}")
        print(f"True category: {row.true_category}")
        print(
            f"Predicted category: {row.predicted_category}"
        )

    assert len(errors) == 4

    return errors


def save_classification_results(
    tickets,
    zero_shot,
    few_shot
):
    """Save predictions using the required output schema."""

    print_section("CLASSIFICATION OUTPUT")

    output = tickets[
        ["ticket_id", "true_category"]
    ].copy()

    output["zero_shot"] = zero_shot
    output["few_shot"] = few_shot

    expected_columns = [
        "ticket_id",
        "true_category",
        "zero_shot",
        "few_shot"
    ]

    assert len(output) == 146

    assert output.columns.tolist() == expected_columns

    assert output["ticket_id"].is_unique

    assert output["zero_shot"].isin(
        VALID_LABELS
    ).all()

    assert output["few_shot"].isin(
        VALID_LABELS
    ).all()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "ticket_classification.csv"
    )

    output.to_csv(
        output_path,
        index=False
    )

    print(f"Saved: {output_path}")
    print(f"Rows: {len(output)}")

    print("\nFirst five records:")

    print(
        output.head().to_string(index=False)
    )

    print("\n[PASS] Output schema verified.")

    return output


def main():
    """Run and validate all three prompt experiments."""

    # Keep the assignment evaluation completely offline.
    os.environ["LLM_MODE"] = "mock"

    tickets, examples = load_ticket_data()

    few_shot_prompt = build_few_shot_prompt(
        examples
    )

    print_section("PROMPT CONFIGURATION")

    print("\nWeak prompt:\n")
    print(WEAK_PROMPT)

    print("\nZero-shot prompt:\n")
    print(ZERO_SHOT_PROMPT)

    print("\nFew-shot prompt:\n")
    print(few_shot_prompt)

    weak_predictions, weak_result = evaluate_prompt(
        "Weak",
        WEAK_PROMPT,
        tickets
    )

    zero_predictions, zero_result = evaluate_prompt(
        "Zero-shot",
        ZERO_SHOT_PROMPT,
        tickets
    )

    few_predictions, few_result = evaluate_prompt(
        "Few-shot",
        few_shot_prompt,
        tickets
    )

    results = [
        weak_result,
        zero_result,
        few_result
    ]

    print_section("PROMPT PERFORMANCE COMPARISON")

    results_df = pd.DataFrame(results)

    print(
        results_df.round(4)
        .to_string(index=False)
    )

    accuracy_improvement = (
        few_result["accuracy_pct"]
        - zero_result["accuracy_pct"]
    )

    error_reduction = (
        1
        - few_result["incorrect"]
        / zero_result["incorrect"]
    ) * 100

    print(
        f"\nFew-shot accuracy improvement: "
        f"{accuracy_improvement:.2f} percentage points"
    )

    print(
        f"Classification error reduction: "
        f"{error_reduction:.2f}%"
    )

    validate_reference_results(results)

    analyse_errors(
        tickets,
        few_predictions
    )

    save_classification_results(
        tickets,
        zero_predictions,
        few_predictions
    )

    print_section("SUCCESS: PART D2 COMPLETED")

    print("LangChain prompt templates: Completed")
    print("Weak prompt experiment: Completed")
    print("Zero-shot classification: Completed")
    print("Few-shot classification: Completed")
    print("Rate-limit recovery: Verified")
    print("Classification error analysis: Completed")
    print("Reference checkpoints: Verified")

    print(
        "\nRequired artifact: "
        "outputs/ticket_classification.csv"
    )


if __name__ == "__main__":
    main()

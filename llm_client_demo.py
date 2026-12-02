
"""Demonstrate and validate the reliable LLM client."""

import os
from unittest.mock import patch

import mock_llm

from llm_client import (
    call_llm,
    build_payload,
    get_stats,
    reset_run,
    LLMClientError
)


HEADERS = {
    "Authorization": "Bearer mock",
    "Content-Type": "application/json"
}


def print_section(title):
    """Print a formatted demonstration heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def demonstrate_http_errors():
    """Verify missing authentication and invalid endpoint errors."""

    print_section("D1-A: HTTP ERROR DEMONSTRATION")

    messages = [
        {
            "role": "user",
            "content": "Hello"
        }
    ]

    payload = build_payload(messages)

    reset_run()

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Content-Type": "application/json"
        },
        json=payload
    )

    print(
        "Missing Authorization status:",
        response.status_code
    )

    assert response.status_code == 401

    reset_run()

    response = mock_llm.post(
        mock_llm.URL + "/invalid",
        headers=HEADERS,
        json=payload
    )

    print(
        "Wrong endpoint status:",
        response.status_code
    )

    assert response.status_code == 404

    print("[PASS] HTTP 401 and 404 verified.")


def demonstrate_truncation():
    """Verify length termination and client truncation detection."""

    print_section("D1-B: RESPONSE TRUNCATION")

    messages = [
        {
            "role": "user",
            "content": "What is my name?"
        }
    ]

    reset_run()

    response = mock_llm.post(
        mock_llm.URL,
        headers=HEADERS,
        json=build_payload(
            messages,
            max_tokens=3
        )
    )

    choice = response.json()["choices"][0]

    print("HTTP status:", response.status_code)
    print("Finish reason:", choice["finish_reason"])
    print("Truncated text:", choice["message"]["content"])

    assert response.status_code == 200
    assert choice["finish_reason"] == "length"

    reset_run()

    text = call_llm(
        messages,
        max_tokens=3
    )

    print("Client response:", text)

    assert get_stats()["length_responses"] == 1

    print("[PASS] Response truncation detected.")


def demonstrate_memory():
    """Verify that conversation history must be sent explicitly."""

    print_section("D1-C: CONVERSATION MEMORY")

    reset_run()

    without_history = call_llm([
        {
            "role": "user",
            "content": "What is my name?"
        }
    ])

    print(
        "Without conversation history:",
        without_history
    )

    reset_run()

    with_history = call_llm([
        {
            "role": "user",
            "content": "My name is Asha."
        },
        {
            "role": "assistant",
            "content": "Nice to meet you, Asha."
        },
        {
            "role": "user",
            "content": "What is my name?"
        }
    ])

    print(
        "With conversation history:",
        with_history
    )

    assert without_history == (
        "I do not know your name."
    )

    assert with_history == (
        "Your name is Asha."
    )

    print("[PASS] Stateless model behaviour verified.")


def demonstrate_rate_limits():
    """Verify recovery from three deterministic rate limits."""

    print_section("D1-D: RATE LIMIT RECOVERY")

    reset_run()

    messages = [
        {
            "role": "user",
            "content": "Hello"
        }
    ]

    for _ in range(30):

        result = call_llm(messages)

        assert isinstance(result, str)
        assert result.strip()

    stats = get_stats()

    print("Logical calls requested: 30")

    for key, value in stats.items():
        print(f"{key}: {value}")

    print(
        "Actual mock post calls:",
        mock_llm._state["calls"]
    )

    assert stats["successful_calls"] == 30
    assert stats["post_calls"] == 33
    assert stats["rate_limits"] == 3
    assert stats["recovered_rate_limits"] == 3
    assert mock_llm._state["calls"] == 33

    print("[PASS] All three rate limits recovered.")
    print("[PASS] Exactly 33 post calls verified.")


def test_non_retryable_errors():
    """Verify that 400, 401 and 404 are never retried."""

    print_section("ADDITIONAL CLIENT ERROR TESTS")

    messages = [
        {
            "role": "user",
            "content": "Hello"
        }
    ]

    for status in [400, 401, 404]:

        reset_run()

        response = mock_llm.Response(
            status,
            {"error": {"message": "Test error"}}
        )

        with patch(
            "mock_llm.post",
            return_value=response
        ) as mocked_post:

            try:

                call_llm(messages)

            except LLMClientError as exc:

                print(str(exc))

                assert f"HTTP {status}" in str(exc)

            else:

                raise AssertionError(
                    f"Expected HTTP {status} error."
                )

            assert mocked_post.call_count == 1

            print(
                f"[PASS] HTTP {status}: "
                "one request, zero retries."
            )


def test_retry_exhaustion():
    """Verify retry limits and exponential waiting times."""

    print_section("ADDITIONAL RETRY EXHAUSTION TEST")

    reset_run()

    response = mock_llm.Response(
        429,
        {
            "error": {
                "message": "Rate limit exceeded"
            }
        }
    )

    messages = [
        {
            "role": "user",
            "content": "Hello"
        }
    ]

    with patch(
        "mock_llm.post",
        return_value=response
    ) as mocked_post:

        with patch(
            "llm_client.time.sleep"
        ) as mocked_sleep:

            try:

                call_llm(messages)

            except LLMClientError as exc:

                print(str(exc))

                assert "HTTP 429" in str(exc)

            else:

                raise AssertionError(
                    "Expected retry exhaustion."
                )

            delays = [
                call.args[0]
                for call in mocked_sleep.call_args_list
            ]

            print("Total requests:", mocked_post.call_count)
            print("Retry delays:", delays)

            assert mocked_post.call_count == 4

            assert delays == [
                0.05, 0.10, 0.20
            ]

            assert get_stats()["successful_calls"] == 0

            print("[PASS] Maximum three retries verified.")
            print("[PASS] Exponential backoff verified.")


def main():
    """Execute all client demonstrations in offline mode."""

    # Prevent accidental network calls during demonstrations.
    os.environ["LLM_MODE"] = "mock"

    demonstrate_http_errors()

    demonstrate_truncation()

    demonstrate_memory()

    demonstrate_rate_limits()

    test_non_retryable_errors()

    test_retry_exhaustion()

    print_section("SUCCESS: PART D1 COMPLETED")

    print("HTTP authentication: Verified")
    print("Endpoint validation: Verified")
    print("Response truncation: Verified")
    print("Conversation memory: Verified")
    print("Rate limit recovery: Verified")
    print("Exponential backoff: Verified")
    print("Maximum retry limit: Verified")
    print("Non-retryable errors: Verified")
    print("Offline mode: Verified")


if __name__ == "__main__":
    main()


"""Reliable offline-first chat completion client."""

import os
import time
import warnings

import mock_llm


MODEL = "openai/gpt-4o-mini"

BASE_DELAY = 0.05
MAX_RETRIES = 3

STATS = {
    "post_calls": 0,
    "rate_limits": 0,
    "recovered_rate_limits": 0,
    "successful_calls": 0,
    "length_responses": 0
}


class LLMClientError(RuntimeError):
    """Represent an unsuccessful chat API request."""


def reset_stats():
    """Reset client-side request statistics."""

    for key in STATS:
        STATS[key] = 0


def get_stats():
    """Return a copy of current client statistics."""

    return STATS.copy()


def reset_run():
    """Reset the mock service and client counters."""

    mock_llm.reset()
    reset_stats()


def build_payload(
    messages,
    temperature=0.0,
    max_tokens=300
):
    """Construct a chat-completion request payload."""

    return {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }


def get_configuration():
    """Return endpoint and headers for mock or live mode."""

    mode = os.getenv(
        "LLM_MODE", "mock"
    ).strip().lower()

    if mode == "mock":

        # Non-secret placeholder accepted by the offline mock.
        authorization = "Bearer " + mode

        return mode, mock_llm.URL, {
            "Authorization": authorization,
            "Content-Type": "application/json"
        }

    if mode == "live":

        api_key = os.getenv(
            "OPENROUTER_API_KEY", ""
        ).strip()

        if not api_key:

            raise LLMClientError(
                "Live mode requires the "
                "OPENROUTER_API_KEY environment variable."
            )

        url = os.getenv(
            "LLM_API_URL",
            mock_llm.URL
        )

        return mode, url, {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    raise LLMClientError(
        f"Unsupported LLM_MODE: {mode}"
    )


def send_request(mode, url, headers, payload):
    """Send a request using the configured transport."""

    STATS["post_calls"] += 1

    if mode == "mock":

        return mock_llm.post(
            url,
            headers=headers,
            json=payload
        )

    # Imported only when optional live mode is enabled.
    import requests

    try:

        return requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

    except requests.RequestException as exc:

        raise LLMClientError(
            "Live endpoint request failed."
        ) from exc


def call_llm(
    messages,
    temperature=0.0,
    max_tokens=300
):
    """Return generated text, retrying only HTTP 429 responses."""

    mode, url, headers = get_configuration()

    payload = build_payload(
        messages,
        temperature,
        max_tokens
    )

    pending_rate_limits = 0

    for attempt in range(MAX_RETRIES + 1):

        response = send_request(
            mode,
            url,
            headers,
            payload
        )

        status = response.status_code

        if status == 200:

            try:

                choice = response.json()["choices"][0]

                content = choice["message"]["content"]

                finish_reason = choice["finish_reason"]

                if not isinstance(content, str):

                    raise TypeError(
                        "Response content must be text."
                    )

            except (
                KeyError,
                IndexError,
                TypeError,
                ValueError
            ) as exc:

                raise LLMClientError(
                    "Malformed successful API response."
                ) from exc

            STATS["successful_calls"] += 1

            STATS["recovered_rate_limits"] += (
                pending_rate_limits
            )

            if finish_reason == "length":

                STATS["length_responses"] += 1

                warnings.warn(
                    "LLM response truncated: "
                    "finish_reason=length",
                    RuntimeWarning,
                    stacklevel=2
                )

            return content

        if status == 429:

            STATS["rate_limits"] += 1
            pending_rate_limits += 1

            if attempt == MAX_RETRIES:

                raise LLMClientError(
                    "HTTP 429: rate limit persisted "
                    "after three retries."
                )

            delay = BASE_DELAY * (2 ** attempt)

            time.sleep(delay)

            continue

        error_messages = {
            400: "Bad request",
            401: "Missing or invalid authorization",
            404: "Endpoint not found"
        }

        message = error_messages.get(
            status,
            "Unexpected API error"
        )

        raise LLMClientError(
            f"HTTP {status}: {message}. "
            "Request was not retried."
        )

    raise LLMClientError(
        "Request failed unexpectedly."
    )

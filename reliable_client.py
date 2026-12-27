"""Hardened client: same prompt + raw HTTP call, wrapped with timeouts,
error handling and retries with exponential backoff."""

import time
from dataclasses import dataclass

import requests

from ollama_client import MODEL, OLLAMA_URL, ROLE_MAP, prompt

# --- Harness settings ---------------------------------------------------
CONNECT_TIMEOUT = 3    # seconds to establish a connection to Ollama
READ_TIMEOUT = 30      # seconds to wait for the model's answer
MAX_RETRIES = 1        # extra attempts after the first one fails
BACKOFF_BASE = 1       # wait 1s, 2s, 4s ... between attempts
MAX_OUTPUT_TOKENS = 512  # cap answer length (stops runaway generation)


class MovieBotError(Exception):
    """Raised with a user-friendly message when the bot can't answer."""


@dataclass
class BotReply:
    text: str
    done_reason: str  # "stop" = finished normally, "length" = hit the token cap


def _is_retryable(error: Exception) -> bool:
    """Retry only temporary failures; fail fast on permanent ones."""
    if isinstance(error, (requests.ConnectionError, requests.Timeout)):
        return True
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return error.response.status_code >= 500
    return False


def _friendly_message(error: Exception) -> str:
    if isinstance(error, requests.ConnectionError):
        return (
            "Sorry, the movie assistant is unavailable right now. "
            "Please try again in a few minutes."
        )
    if isinstance(error, requests.Timeout):
        return (
            f"Sorry, the movie assistant didn't respond within {READ_TIMEOUT} seconds. "
            "Please try again, or ask a shorter question."
        )
    if isinstance(error, requests.HTTPError) and error.response is not None:
        if error.response.status_code == 404:
            return "Sorry, the movie assistant isn't set up correctly. Please contact support."
        return "Sorry, the movie assistant ran into a problem. Please try again shortly."
    return "Sorry, something went wrong. Please try again."


def chat(messages: list[dict], options: dict | None = None, model: str = MODEL) -> dict:
    """Send chat messages to Ollama with timeout + retries; return the raw JSON reply."""
    payload = {"model": model, "messages": messages, "stream": False}
    if options:
        payload["options"] = options  # e.g. temperature, num_predict

    total_attempts = 1 + MAX_RETRIES
    for attempt in range(1, total_attempts + 1):
        try:
            response = requests.post(
                OLLAMA_URL, json=payload, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
            )
            response.raise_for_status()  # turn 4xx/5xx into exceptions
            return response.json()

        except requests.RequestException as error:
            if _is_retryable(error) and attempt < total_attempts:
                wait = BACKOFF_BASE * 2 ** (attempt - 1)
                print(f"[retry] attempt {attempt} failed ({type(error).__name__}), retrying in {wait}s")
                time.sleep(wait)
                continue
            raise MovieBotError(_friendly_message(error)) from error

        except ValueError as error:  # response body wasn't valid JSON
            raise MovieBotError("The movie bot sent an unreadable response.") from error

    raise MovieBotError("Sorry, something went wrong. Please try again.")  # unreachable safety net


def call_ollama(messages: list[dict], options: dict | None = None, model: str = MODEL) -> str:
    """Convenience wrapper: return just the answer text (used by classifiers)."""
    answer = chat(messages, options, model).get("message", {}).get("content", "").strip()
    if not answer:
        raise MovieBotError("The movie bot returned an empty answer. Please try again.")
    return answer


def ask_movie_bot(question: str) -> BotReply:
    messages = prompt.format_messages(question=question)
    data = chat(
        [{"role": ROLE_MAP[m.type], "content": m.content} for m in messages],
        options={"num_predict": MAX_OUTPUT_TOKENS},
    )
    return BotReply(
        text=data.get("message", {}).get("content", "").strip(),
        done_reason=data.get("done_reason", ""),
    )


if __name__ == "__main__":
    try:
        print(ask_movie_bot("Recommend one classic sci-fi movie in two sentences.").text)
    except MovieBotError as e:
        print(f"Error: {e}")

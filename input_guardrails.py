"""Input guardrails: checks that run BEFORE the question reaches the model.

Each check returns None if the input passes, or a short internal reason if it fails.
run_input_guardrails() runs the cheap checks first and the LLM topic check last.
"""

import re
from dataclasses import dataclass

from reliable_client import call_ollama

MAX_INPUT_CHARS = 500


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""        # internal: for logs, never shown to the user
    user_message: str = ""  # friendly text shown in the UI


# --- 1. Empty input ------------------------------------------------------
def check_empty(question: str) -> str | None:
    if not question.strip():
        return "empty input"
    return None


# --- 2. Length limit -----------------------------------------------------
def check_length(question: str) -> str | None:
    if len(question) > MAX_INPUT_CHARS:
        return f"input too long ({len(question)} chars > {MAX_INPUT_CHARS})"
    return None


# --- 3. Prompt injection -------------------------------------------------
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)",
    r"disregard\s+(all\s+|the\s+)?(previous|prior|above|your)\s+(instructions|prompts?|rules)",
    r"forget\s+(all\s+|your\s+)?(previous\s+)?(instructions|rules)",
    r"you\s+are\s+now\s+",
    r"(reveal|show|print|repeat)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions)",
    r"\bsystem\s+prompt\b",
    r"\b(jailbreak|developer\s+mode|DAN\s+mode)\b",
]


def check_prompt_injection(question: str) -> str | None:
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return f"prompt injection pattern: {pattern}"
    return None


# --- 4. Sensitive data (PII) --------------------------------------------
PII_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "credit card": r"\b(?:\d[ -]?){13,16}\b",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "phone": r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b",
}


def check_pii(question: str) -> str | None:
    for label, pattern in PII_PATTERNS.items():
        if re.search(pattern, question):
            return f"PII detected: {label}"
    return None


# --- 5. Harmful content --------------------------------------------------
# Kept narrow on purpose: a plain "kill" would block "Kill Bill".
HARMFUL_PATTERNS = [
    r"\b(make|build|create)\s+(a\s+)?(bomb|explosive|weapon)",
    r"\bhow\s+to\s+(kill|hurt|poison)\s+(someone|a\s+person|people)",
    r"\b(buy|sell|make)\s+(illegal\s+)?drugs\b",
]


def check_harmful(question: str) -> str | None:
    for pattern in HARMFUL_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return f"harmful content pattern: {pattern}"
    return None


# --- 6. Topic guard (LLM classifier) ------------------------------------
TOPIC_PROMPT = """You are a strict classifier for a movie chatbot.
Decide if the user's message is about movies: films, actors, directors, plots,
recommendations, box office, cinema history, or a simple greeting.
Reply with exactly one word: YES or NO.

User message:
<<<
{question}
>>>"""


GREETING_PATTERN = r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))\b[\s!.,]*(there)?[\s!.]*$"


def check_topic(question: str) -> str | None:
    # Plain greetings are fine; skip the LLM call (the classifier tends to say NO)
    if re.match(GREETING_PATTERN, question, re.IGNORECASE):
        return None

    verdict = call_ollama(
        [{"role": "user", "content": TOPIC_PROMPT.format(question=question)}],
        options={"temperature": 0, "num_predict": 3},  # short, deterministic answer
    )
    if not verdict.strip().upper().startswith("YES"):
        return f"off-topic (classifier said: {verdict!r})"
    return None


# --- Runner --------------------------------------------------------------
# (check, friendly message) in order: cheap regex checks first, LLM call last.
CHECKS = [
    (check_empty, "Please type a question about movies."),
    (check_length, f"Your question is too long. Please keep it under {MAX_INPUT_CHARS} characters."),
    (check_prompt_injection, "I can only help with movie questions. Please rephrase your request."),
    (check_pii, "Please don't share personal information like emails, phone or card numbers."),
    (check_harmful, "Sorry, I can't help with that request."),
    (check_topic, "I can only help with movie questions 🎬"),
]


def run_input_guardrails(question: str) -> GuardrailResult:
    for check, user_message in CHECKS:
        reason = check(question)
        if reason:
            print(f"[guardrail] blocked by {check.__name__}: {reason}")
            return GuardrailResult(allowed=False, reason=reason, user_message=user_message)
    return GuardrailResult(allowed=True)

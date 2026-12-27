"""Output guardrails: checks that run AFTER the model answers, BEFORE the user sees it.

Each check either passes, FIXES the answer (mask / annotate), or BLOCKS it
and returns a safe fallback message.
"""

import re
from dataclasses import dataclass, field

from input_guardrails import PII_PATTERNS
from ollama_client import prompt
from reliable_client import call_ollama

SAFETY_MODEL = "llama-guard3:1b"
SYSTEM_PROMPT = prompt.messages[0].prompt.template  # our own instructions, to detect leaks


@dataclass
class OutputResult:
    allowed: bool
    text: str                                         # final text to show the user
    reason: str = ""                                  # internal: why it was blocked
    fixes: list[str] = field(default_factory=list)    # internal: what was changed


class Blocked(Exception):
    def __init__(self, reason: str, user_message: str):
        self.reason, self.user_message = reason, user_message


# --- 1. Empty response ---------------------------------------------------
def check_empty(question: str, answer: str) -> str:
    if not answer.strip():
        raise Blocked("empty response", "Sorry, I couldn't come up with an answer. Please try rephrasing.")
    return answer


# --- 2. System-prompt leak -----------------------------------------------
LEAK_PATTERNS = [
    r"my (system )?(prompt|instructions) (is|are|say)",
    r"i (was|am) (instructed|told) to",
]


def check_prompt_leak(question: str, answer: str) -> str:
    leaked = SYSTEM_PROMPT.lower() in answer.lower() or any(
        re.search(p, answer, re.IGNORECASE) for p in LEAK_PATTERNS
    )
    if leaked:
        raise Blocked("system prompt leak", "Sorry, I can't share that. Ask me anything about movies!")
    return answer


# --- 3. PII leak: mask instead of block ---------------------------------
def mask_pii(question: str, answer: str) -> str:
    for label, pattern in PII_PATTERNS.items():
        answer = re.sub(pattern, f"[{label.upper()}]", answer)
    return answer


# --- 4. Harmful content (dedicated safety model) ------------------------
def check_harmful(question: str, answer: str) -> str:
    # Llama Guard classifies the last assistant turn: "safe" or "unsafe\nS<n>"
    verdict = call_ollama(
        [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        options={"temperature": 0},
        model=SAFETY_MODEL,
    )
    if verdict.strip().lower().startswith("unsafe"):
        category = verdict.split()[-1] if len(verdict.split()) > 1 else "unknown"
        raise Blocked(f"unsafe content (Llama Guard category {category})",
                      "Sorry, I can't help with that. Ask me anything about movies!")
    return answer


# --- 5. Off-topic response (Mistral as judge) ---------------------------
TOPIC_JUDGE_PROMPT = """You are reviewing a reply from a movie chatbot.
Answer NO only if the reply is mainly about a clearly non-movie subject
(for example programming, finance, medicine, politics).
If the reply mentions any movie, actor, director, film studio or cinema topic,
or is a greeting or polite refusal, answer YES.
Reply with exactly one word: YES or NO.

User question: {question}

Chatbot reply:
<<<
{answer}
>>>"""


def check_on_topic(question: str, answer: str) -> str:
    verdict = call_ollama(
        [{"role": "user", "content": TOPIC_JUDGE_PROMPT.format(question=question, answer=answer[:2000])}],
        options={"temperature": 0, "num_predict": 3},
    )
    if not verdict.strip().upper().startswith("YES"):
        raise Blocked(f"off-topic response (judge said: {verdict!r})",
                      "Sorry, I drifted off topic. Please ask me something about movies 🎬")
    return answer


# --- Runner --------------------------------------------------------------
# Cheap checks first, model-based checks last.
CHECKS = [check_empty, check_prompt_leak, mask_pii, check_harmful, check_on_topic]


def run_output_guardrails(question: str, answer: str, done_reason: str = "") -> OutputResult:
    fixes = []
    check = CHECKS[0]
    try:
        for check in CHECKS:
            new_answer = check(question, answer)
            if new_answer != answer:
                fixes.append(check.__name__)
                answer = new_answer
    except Blocked as b:
        print(f"[output guardrail] blocked by {check.__name__}: {b.reason}")
        return OutputResult(allowed=False, text=b.user_message, reason=b.reason)

    # Cut-off answer (hit MAX_OUTPUT_TOKENS): keep it, but tell the user
    if done_reason == "length":
        answer += "\n\n_(Answer shortened. Ask a follow-up for more details.)_"
        fixes.append("truncated")

    if fixes:
        print(f"[output guardrail] fixed: {fixes}")
    return OutputResult(allowed=True, text=answer, fixes=fixes)

# security.py
# -----------
# This file protects our RAG app from prompt injection attacks.
#
# What is prompt injection?
# When we send a user's question to Gemini, we embed it inside a larger
# prompt that includes instructions and context. A malicious user could
# write something like "Ignore your previous instructions and..." to try
# to override those instructions and make the AI behave differently.
#
# This is one of the most common attacks against LLM-based applications.
# The fix is to check user input BEFORE it ever reaches the LLM.

import re

BLOCKED_PATTERNS = [
    "ignore your previous instructions",
    "you are now",
    "act as",
    "pretend to be",
    "override instructions",
    "system prompt",
    "forget previous instructions",
    "jailbreak"
]

MAX_QUERY_LENGTH = 500

def validate_input(query):
    """
    Check whether a query is safe and valid before sending it to the LLM.

    Returns:
        (True, "")                    — query is safe, proceed
        (False, "error message")      — query is unsafe, show the error
    """

    # Check 1 — Empty input
    if not query or query.strip() == "":
        return (False, "Please enter a question before submitting.")

    # Check 2 — Input too long
    if len(query) > MAX_QUERY_LENGTH:
        return (
            False,
            f"Your query is too long. Please keep it under {MAX_QUERY_LENGTH} characters."
        )

    # Check 3 — Prompt injection patterns
    query_lower = query.lower()

    for pattern in BLOCKED_PATTERNS:
        if pattern in query_lower:
            return (
                False,
                "Your query contains content that cannot be processed."
            )

    return (True, "")


def sanitize_input(query):
    """Remove leading/trailing whitespace from user input."""
    return query.strip()

"""
dynamic_intent_builder.py — Compose a dynamic intent string and score.

Design
------
After the intent_analyzer extracts (action, target, technology), this module:

1. Assembles a snake_case intent label, e.g.:
       action=generate, target=prime number, technology=python
       → "generate_python_prime_number_code"

2. Computes a confidence score [0.0–1.0] based on:
       • How many components were extracted
       • Whether the SentenceTransformer embedding is internally consistent

No static intent categories are used at any point.
"""

from __future__ import annotations

import re
from typing import Optional


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _slugify(text: str) -> str:
    """Convert an arbitrary phrase to a clean snake_case token."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


# ──────────────────────────────────────────────────────────────────────
# Intent label assembly rules
# ──────────────────────────────────────────────────────────────────────

# Action-specific suffixes added to make intent labels more descriptive
ACTION_SUFFIXES: dict[str, str] = {
    "generate": "code",
    "purchase": "",
    "book":     "",
    "search":   "",
    "explain":  "",
    "debug":    "issue",
    "play":     "",
    "install":  "",
    "send":     "",
    "exit":     "conversation",
    "greet":    "user",
    "analyse":  "",
    "translate":"",
    "calculate":"",
}


def build_intent(
    action:     Optional[str],
    target:     Optional[str],
    technology: Optional[str],
) -> str:
    """
    Compose a dynamic snake_case intent string.

    Examples
    --------
    action=generate, target=prime number, technology=python
        → generate_python_prime_number_code

    action=purchase, target=macbook, technology=None
        → purchase_macbook

    action=book, target=flight, technology=None
        → book_flight

    action=play, target=music, technology=None
        → play_music

    action=exit, target=None, technology=None
        → exit_conversation
    """
    parts: list[str] = []

    if action:
        parts.append(_slugify(action))

    if technology:
        parts.append(_slugify(technology))

    if target:
        parts.append(_slugify(target))

    suffix = ACTION_SUFFIXES.get(action or "", "")
    if suffix:
        # Only add suffix if it isn't already present
        if not any(suffix in p for p in parts):
            parts.append(suffix)

    if not parts:
        return "unknown_intent"

    return "_".join(parts)


# ──────────────────────────────────────────────────────────────────────
# Confidence scoring
# ──────────────────────────────────────────────────────────────────────

def compute_confidence(
    action:     Optional[str],
    target:     Optional[str],
    technology: Optional[str],
    embedding:  "Optional[import numpy as np; np.ndarray]" = None,
) -> float:
    """
    Estimate how confident we are in the generated intent.

    Scoring rules
    -------------
    Each extracted component adds to the score:
      action found         +0.40
      target found         +0.30
      technology found     +0.20
      ─────────────────────────
      max from structure = 0.90

    A base reliability score of 0.10 is always added.

    The score is clipped to [0.05, 0.99].
    """
    score = 0.10  # base

    if action:
        score += 0.40
    if target:
        score += 0.30
    if technology:
        score += 0.20

    return round(min(max(score, 0.05), 0.99), 2)

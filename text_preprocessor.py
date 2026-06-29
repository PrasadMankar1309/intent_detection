"""
text_preprocessor.py — Input cleaning module.

Responsibilities:
  - Lowercase the text
  - Remove unwanted symbols (keeps letters, numbers, spaces)
  - Normalize multiple spaces into one
  - Strip leading/trailing whitespace

This module is ALWAYS the first step in the pipeline.
"""

import re


def clean_text(text: str) -> str:
    """
    Normalize raw user input for downstream NLP processing.

    Example
    -------
    "  BUY   a Laptop!!!  " -> "buy a laptop"
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

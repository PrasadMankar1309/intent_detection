"""
spell_corrector.py — Local, offline spell correction.

Strategy
--------
1. Words in CUSTOM_WORDS (technical terms) are NEVER corrected.
2. Words in ABBREVIATION_MAP are expanded before spell-checking
   (e.g. "no" -> "number", "ur" -> "your").
3. All remaining words are checked via pyspellchecker's local
   word-frequency dictionary — no network access.
"""

from __future__ import annotations
from spellchecker import SpellChecker

# ──────────────────────────────────────────────────────────────────────
# Protected technical vocabulary — never spell-corrected
# ──────────────────────────────────────────────────────────────────────
CUSTOM_WORDS: set[str] = {
    # Hardware / Devices
    "macbook", "iphone", "ipad", "airpods", "imac", "arduino", "raspberry",
    # Cloud / DevOps
    "aws", "ec2", "s3", "gcp", "azure", "docker", "kubernetes", "k8s",
    "nginx", "ansible", "terraform", "jenkins", "heroku", "vercel",
    # Databases
    "mongodb", "postgresql", "mysql", "redis", "firebase", "dynamodb",
    "cassandra", "elasticsearch", "neo4j",
    # Frameworks / Languages
    "nodejs", "nextjs", "nestjs", "fastapi", "django", "flask", "laravel",
    "vuejs", "svelte", "pytorch", "tensorflow", "sklearn", "pandas",
    "numpy", "opencv", "langchain", "faiss",
    # Misc tech
    "chatgpt", "llm", "api", "cli", "gui", "iot", "oauth", "jwt", "graphql",
    "grpc", "websocket", "cpu", "gpu", "ram",
}

# ──────────────────────────────────────────────────────────────────────
# Abbreviation / shorthand expansion (applied BEFORE spell-checking)
# ──────────────────────────────────────────────────────────────────────
ABBREVIATION_MAP: dict[str, str] = {
    "no":   "number",
    "nos":  "numbers",
    "plz":  "please",
    "pls":  "please",
    "ur":   "your",
    "u":    "you",
    "r":    "are",
    "prgm": "program",
    "prg":  "program",
    "fn":   "function",
    "db":   "database",
    "msg":  "message",
    "pwd":  "password",
    "btn":  "button",
    "img":  "image",
    "calc": "calculate",
    "diff": "difference",
    "info": "information",
    "mgmt": "management",
    "env":  "environment",
    "pkg":  "package",
    "srv":  "server",
    "req":  "request",
    "res":  "response",
    "lang": "language",
    "libs": "libraries",
    "lib":  "library",
    "tbl":  "table",
    "col":  "column",
    "num":  "number",
    "nums": "numbers",
    "str":  "string",
    "arr":  "array",
    "obj":  "object",
    "attr": "attribute",
    "func": "function",
    "var":  "variable",
    "vars": "variables",
    "algo": "algorithm",
}

_spell = SpellChecker()


def _is_protected(word: str) -> bool:
    return word in CUSTOM_WORDS


def correct_text(text: str) -> str:
    """
    Correct spelling in *text* while protecting technical vocabulary.

    Parameters
    ----------
    text : already cleaned (lowercase, no punctuation) string

    Returns
    -------
    Spell-corrected string.
    """
    tokens = text.split()
    corrected: list[str] = []

    for token in tokens:
        # 1. Protect custom tech words
        if _is_protected(token):
            corrected.append(token)
            continue

        # 2. Expand known abbreviations
        if token in ABBREVIATION_MAP:
            corrected.append(ABBREVIATION_MAP[token])
            continue

        # 3. If the word is already known, keep it
        if _spell.known([token]):
            corrected.append(token)
            continue

        # 4. Try a correction
        suggestion = _spell.correction(token)
        corrected.append(suggestion if suggestion else token)

    return " ".join(corrected)

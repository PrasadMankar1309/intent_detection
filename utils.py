"""
utils.py — Shared utility functions.

Responsibilities
----------------
* Centralised logging factory (one call, consistent format everywhere).
* Result pretty-printing for the CLI.
* Colour helpers (graceful degradation on Windows / no-colour terminals).
"""

import logging
import sys
from typing import Any

from config import LOG_LEVEL, LOG_FORMAT


# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    """
    Return a module-level logger attached to the root handler.

    Calling this multiple times for the same *name* is safe — Python's
    logging module returns the same instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:                       # avoid duplicate handlers
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    logger.propagate = False
    return logger


# ──────────────────────────────────────────────────────────────────────
# Terminal colours (ANSI — safe on Linux / macOS / modern Windows)
# ──────────────────────────────────────────────────────────────────────

_COLORS = {
    "reset":  "\033[0m",
    "bold":   "\033[1m",
    "green":  "\033[92m",
    "cyan":   "\033[96m",
    "yellow": "\033[93m",
    "red":    "\033[91m",
    "grey":   "\033[90m",
}


def _c(text: str, *styles: str) -> str:
    """Wrap *text* in ANSI codes for the given style names."""
    if not sys.stdout.isatty():
        return text                               # plain text for pipes / files
    prefix = "".join(_COLORS.get(s, "") for s in styles)
    return f"{prefix}{text}{_COLORS['reset']}"


# ──────────────────────────────────────────────────────────────────────
# Result printer
# ──────────────────────────────────────────────────────────────────────

def print_result(result: dict[str, Any]) -> None:
    """
    Pretty-print a detection result dict to stdout.

    Expected keys
    -------------
    intent        : str
    confidence    : float   (0–1)
    similarity    : float   (0–1)
    top_matches   : list[dict]  (optional)
    """
    intent     = result.get("intent", "unknown")
    confidence = result.get("confidence", 0.0)
    similarity = result.get("similarity", 0.0)
    top        = result.get("top_matches", [])

    is_unknown = intent == "unknown_intent"
    intent_color = "red" if is_unknown else "green"

    print()
    print(_c("─" * 46, "grey"))
    print(f"  {_c('Detected Intent', 'bold')} : {_c(intent, intent_color, 'bold')}")
    print(f"  {_c('Confidence', 'bold')}      : {_c(f'{confidence * 100:.1f}%', 'cyan')}")
    print(f"  {_c('Similarity', 'bold')}      : {_c(str(round(similarity, 4)), 'cyan')}")

    if top and len(top) > 1:
        print(f"  {_c('Top Matches', 'bold')}     :")
        for i, m in enumerate(top[:3], 1):
            label = m.get("intent", "?")
            score = m.get("similarity", 0.0)
            print(f"    {_c(str(i), 'grey')}. {label:<20} {_c(str(round(score, 4)), 'grey')}")

    print(_c("─" * 46, "grey"))
    print()


def print_banner() -> None:
    """Print the ASCII welcome banner."""
    banner = r"""
  ___       _             _     ____       _            _
 |_ _|_ __ | |_ ___ _ __ | |_  |  _ \  ___| |_ ___  ___| |_ ___  _ __
  | || '_ \| __/ _ \ '_ \| __| | | | |/ _ \ __/ _ \/ __| __/ _ \| '__|
  | || | | | ||  __/ | | | |_  | |_| |  __/ ||  __/ (__| || (_) | |
 |___|_| |_|\__\___|_| |_|\__| |____/ \___|\__\___|\___|\__\___/|_|

  Semantic Intent Detection  •  Vector Embeddings  •  No Keywords
"""
    print(_c(banner, "cyan"))


def confirm_rebuild(force: bool = False) -> bool:
    """Ask the user whether to rebuild the index (skip in --force mode)."""
    if force:
        return True
    ans = input("Index already exists. Rebuild? [y/N] ").strip().lower()
    return ans in ("y", "yes")

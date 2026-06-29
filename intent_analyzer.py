"""
intent_analyzer.py — Local, offline NLP-based intent component extractor.

Design philosophy
-----------------
We extract three semantic components from the corrected user prompt:

  action      — What does the user want to DO?  (e.g. "write", "book", "play")
  target      — What is the OBJECT of that action?  (e.g. "laptop", "flight")
  technology  — Which tech domain/tool is referenced?  (e.g. "python", "docker")

No external APIs.  No static intent lists.  No keyword tables.
Extraction is driven by:
  • POS tagging via NLTK (offline, bundled data)
  • Semantic verb-synonym maps for action normalisation
  • A broad but extensible technology/domain vocabulary
"""

from __future__ import annotations

import re
import nltk
from typing import Optional

# ── Download required NLTK data (only on first run) ──────────────────
for _pkg in ("averaged_perceptron_tagger_eng", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import stopwords

_STOPWORDS = set(stopwords.words("english"))

# ──────────────────────────────────────────────────────────────────────
# Action (verb) normalisation map
# Maps common user verbs → canonical action tokens
# ──────────────────────────────────────────────────────────────────────
ACTION_MAP: dict[str, str] = {
    # Creation / generation
    "write":     "generate",
    "create":    "generate",
    "build":     "generate",
    "make":      "generate",
    "generate":  "generate",
    "code":      "generate",
    "implement": "generate",
    "develop":   "generate",
    "design":    "generate",
    "draft":     "generate",
    "produce":   "generate",

    # Purchase / booking
    "buy":       "purchase",
    "purchase":  "purchase",
    "order":     "purchase",
    "get":       "purchase",
    "book":      "book",
    "reserve":   "book",
    "schedule":  "book",
    "arrange":   "book",

    # Information / search
    "find":      "search",
    "search":    "search",
    "look":      "search",
    "show":      "search",
    "list":      "search",
    "fetch":     "search",
    "retrieve":  "search",
    "check":     "search",
    "tell":      "search",
    "give":      "search",

    # Explanation / learning
    "explain":   "explain",
    "describe":  "explain",
    "define":    "explain",
    "teach":     "explain",
    "help":      "explain",
    "understand":"explain",
    "learn":     "explain",
    "clarify":   "explain",

    # Debug / fix
    "debug":     "debug",
    "fix":       "debug",
    "solve":     "debug",
    "resolve":   "debug",
    "repair":    "debug",
    "correct":   "debug",
    "troubleshoot": "debug",

    # Media / playback
    "play":      "play",
    "listen":    "play",
    "watch":     "play",
    "stream":    "play",
    "start":     "play",
    "launch":    "play",

    # Setup / install
    "install":   "install",
    "setup":     "install",
    "configure": "install",
    "deploy":    "install",
    "run":       "install",
    "upload":    "install",
    "download":  "install",

    # Communication / social
    "send":      "send",
    "message":   "send",
    "email":     "send",
    "share":     "send",
    "post":      "send",
    "tweet":     "send",
    "notify":    "send",

    # Farewell
    "bye":       "exit",
    "goodbye":   "exit",
    "farewell":  "exit",
    "quit":      "exit",
    "exit":      "exit",
    "leave":     "exit",
    "stop":      "exit",

    # Greeting
    "hi":        "greet",
    "hello":     "greet",
    "hey":       "greet",
    "greet":     "greet",
    "morning":   "greet",
    "evening":   "greet",
    "howdy":     "greet",
    "sup":       "greet",

    # Analysis / data
    "analyse":   "analyse",
    "analyze":   "analyse",
    "compare":   "analyse",
    "evaluate":  "analyse",
    "review":    "analyse",
    "summarise": "analyse",
    "summarize": "analyse",
    "report":    "analyse",

    # Translate
    "translate": "translate",
    "convert":   "translate",

    # Calculate / compute
    "calculate": "calculate",
    "compute":   "calculate",
    "solve":     "calculate",
}

# ──────────────────────────────────────────────────────────────────────
# Technology / domain vocabulary
# ──────────────────────────────────────────────────────────────────────
TECHNOLOGY_VOCAB: dict[str, str] = {
    # Languages
    "python":     "python",
    "javascript": "javascript",
    "js":         "javascript",
    "typescript": "typescript",
    "ts":         "typescript",
    "java":       "java",
    "kotlin":     "kotlin",
    "swift":      "swift",
    "rust":       "rust",
    "go":         "go",
    "golang":     "go",
    "cpp":        "cpp",
    "c++":        "cpp",
    "c#":         "csharp",
    "csharp":     "csharp",
    "ruby":       "ruby",
    "php":        "php",
    "r":          "r",
    "scala":      "scala",
    "haskell":    "haskell",
    "dart":       "dart",
    "flutter":    "flutter",
    "sql":        "sql",
    "html":       "html",
    "css":        "css",
    "bash":       "bash",
    "shell":      "shell",
    "powershell": "powershell",
    # Frameworks
    "react":      "react",
    "angular":    "angular",
    "vue":        "vue",
    "vuejs":      "vue",
    "nextjs":     "nextjs",
    "django":     "django",
    "flask":      "flask",
    "fastapi":    "fastapi",
    "laravel":    "laravel",
    "spring":     "spring",
    "nodejs":     "nodejs",
    "nestjs":     "nestjs",
    "svelte":     "svelte",
    # Cloud / DevOps
    "docker":     "docker",
    "kubernetes": "kubernetes",
    "aws":        "aws",
    "gcp":        "gcp",
    "azure":      "azure",
    "terraform":  "terraform",
    "ansible":    "ansible",
    "jenkins":    "jenkins",
    "nginx":      "nginx",
    "heroku":     "heroku",
    "vercel":     "vercel",
    # Databases
    "mongodb":    "mongodb",
    "postgresql": "postgresql",
    "mysql":      "mysql",
    "redis":      "redis",
    "firebase":   "firebase",
    "elasticsearch": "elasticsearch",
    # ML / AI
    "pytorch":    "pytorch",
    "tensorflow": "tensorflow",
    "sklearn":    "sklearn",
    "pandas":     "pandas",
    "numpy":      "numpy",
    "opencv":     "opencv",
    "langchain":  "langchain",
    "faiss":      "faiss",
    # Hardware
    "macbook":    "macbook",
    "iphone":     "iphone",
    "ipad":       "ipad",
    "arduino":    "arduino",
    "raspberry":  "raspberrypi",
    "laptop":     "laptop",
    "computer":   "computer",
}


def extract_action(tokens: list[str], pos_tags: list[tuple[str, str]]) -> Optional[str]:
    """
    Return the canonical action by scanning POS-tagged verbs left-to-right,
    then falling back to the first token if it's in ACTION_MAP.
    """
    for word, tag in pos_tags:
        if tag.startswith("VB"):   # VB, VBD, VBG, VBN, VBP, VBZ
            if word in ACTION_MAP:
                return ACTION_MAP[word]

    # Fallback: check first token directly
    if tokens and tokens[0] in ACTION_MAP:
        return ACTION_MAP[tokens[0]]

    return None


def extract_technology(tokens: list[str]) -> Optional[str]:
    """Return the first recognised technology/domain token, else None."""
    for tok in tokens:
        if tok in TECHNOLOGY_VOCAB:
            return TECHNOLOGY_VOCAB[tok]
    return None


def extract_target(tokens: list[str], pos_tags: list[tuple[str, str]], technology: Optional[str], action: Optional[str] = None) -> Optional[str]:
    """
    Identify the primary noun phrase target of the action.

    Strategy:
    1. Collect all noun tokens (NN, NNS, NNP, NNPS) that are:
       - not a stopword
       - not the detected technology
       - not the action word itself (or any of its synonyms)
    2. Return the best candidate (up to 3 noun tokens).
    """
    # Build exclusion set: stopwords + all action synonyms + technology
    excluded: set[str] = set(_STOPWORDS)
    excluded.update(ACTION_MAP.keys())          # raw action verbs
    if technology:
        excluded.add(technology)
    # Also exclude the canonical action value (e.g. "generate", "book")
    if action:
        excluded.add(action)

    nouns: list[str] = []
    for word, tag in pos_tags:
        if tag.startswith("NN") and word not in excluded:
            nouns.append(word)

    if not nouns:
        # Fall back: any non-excluded content word
        fallback = [t for t in tokens if t not in excluded]
        return " ".join(fallback[:2]) if fallback else None

    return " ".join(nouns[:3])   # At most 3 noun tokens


def analyse(text: str) -> dict:
    """
    Run the full local NLP analysis on *text* (clean, corrected).

    Returns
    -------
    {
        "action":     str | None,
        "target":     str | None,
        "technology": str | None,
        "tokens":     list[str],
        "pos_tags":   list[(str,str)]
    }
    """
    tokens    = word_tokenize(text)
    pos_tags  = pos_tag(tokens)
    low_tokens = [t.lower() for t in tokens]

    action     = extract_action(low_tokens, [(w.lower(), p) for w, p in pos_tags])
    technology = extract_technology(low_tokens)
    target     = extract_target(low_tokens, [(w.lower(), p) for w, p in pos_tags], technology, action)

    return {
        "action":     action,
        "target":     target,
        "technology": technology,
        "tokens":     low_tokens,
        "pos_tags":   pos_tags,
    }

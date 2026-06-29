"""
detector.py — Dynamic Intent Detection Pipeline (100% Local, No Static Intents)

Full pipeline:
  1. Text Preprocessing     (text_preprocessor.py)
  2. Spell Correction        (spell_corrector.py)
  3. Sentence Embedding      (embedder.py via sentence-transformers)
  4. NLP Analysis            (intent_analyzer.py — action/target/technology)
  5. Intent Assembly         (dynamic_intent_builder.py)
  6. JSON Output             (structured result dict)
"""

from __future__ import annotations

from typing import Any, Optional
import numpy as np

import config
from embedder import EmbeddingManager
from text_preprocessor import clean_text
from spell_corrector import correct_text
from intent_analyzer import analyse
from dynamic_intent_builder import build_intent, compute_confidence
from utils import get_logger

logger = get_logger(__name__)


class IntentDetector:
    """
    Fully dynamic intent detector.

    No static intent database, no FAISS index, no keyword lookups.
    Every prompt is understood independently via local NLP.
    """

    def __init__(self, embedder: Optional[EmbeddingManager] = None) -> None:
        self.embedder = embedder or EmbeddingManager()

    def build_or_load(self, force_rebuild: bool = False) -> None:
        """Load the embedding model (offline, from local disk)."""
        logger.info("Loading local embedding model …")
        self.embedder.load()
        logger.info("Pipeline ready.")

    # ── Core detection ────────────────────────────────────────────────

    def detect(self, text: str) -> dict[str, Any]:
        """
        Analyse *text* and return a structured intent result.

        Returns
        -------
        {
            "original_text":   str,
            "corrected_text":  str,
            "action":          str | None,
            "target":          str | None,
            "technology":      str | None,
            "intent":          str,
            "confidence":      float,
            "embedding_shape": tuple
        }
        """
        if not text.strip():
            return self._empty_result(text)

        # ── Stage 1: Preprocessing ─────────────────────────────────
        cleaned = clean_text(text)

        # ── Stage 2: Spell correction ──────────────────────────────
        corrected = correct_text(cleaned)

        # ── Stage 3: Sentence embedding ────────────────────────────
        embedding = self.embedder.encode(corrected)   # shape (1, 384)

        # ── Stage 4: NLP analysis ──────────────────────────────────
        analysis = analyse(corrected)
        action     = analysis["action"]
        target     = analysis["target"]
        technology = analysis["technology"]

        # ── Stage 5: Dynamic intent generation ────────────────────
        intent     = build_intent(action, target, technology)
        confidence = compute_confidence(action, target, technology, embedding)

        result: dict[str, Any] = {
            "original_text":  text,
            "corrected_text": corrected,
            "action":         action,
            "target":         target,
            "technology":     technology,
            "intent":         intent,
            "confidence":     confidence,
            "embedding_shape": embedding.shape,
        }

        logger.debug("Detected: %s", result)
        return result

    def batch_detect(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run detect() over a list of texts."""
        return [self.detect(t) for t in texts]

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _empty_result(text: str) -> dict[str, Any]:
        return {
            "original_text":   text,
            "corrected_text":  "",
            "action":          None,
            "target":          None,
            "technology":      None,
            "intent":          "unknown_intent",
            "confidence":      0.0,
            "embedding_shape": (0,),
        }

"""
embedder.py — EmbeddingManager

Wraps SentenceTransformer to provide a clean, typed API for encoding
sentences either individually or in batches.

Key design choices
------------------
* Model is loaded ONCE at construction — no repeated disk I/O.
* Normalisation is controlled via config so cosine similarity reduces
  to a simple dot-product (and FAISS IndexFlatIP becomes exact cosine).
* encode() always returns a 2-D array shape (N, dim) even for a single
  sentence, keeping downstream code uniform.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

import config
from utils import get_logger

logger = get_logger(__name__)


class EmbeddingManager:
    """
    Thin, stateful wrapper around a locally-loaded SentenceTransformer.

    Parameters
    ----------
    model_path  : str — absolute or relative path to the model directory.
    device      : str — "cpu" or "cuda".
    normalize   : bool — whether to L2-normalise output vectors.
    batch_size  : int — sentences per encode batch.
    """

    def __init__(
        self,
        model_path: str  = config.MODEL_PATH,
        device: str      = config.EMBEDDING_DEVICE,
        normalize: bool  = config.EMBEDDING_NORMALIZE,
        batch_size: int  = config.BATCH_SIZE,
    ) -> None:
        self.model_path = model_path
        self.device     = device
        self.normalize  = normalize
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    # ── Lazy loading ──────────────────────────────────────────────────

    def load(self) -> "EmbeddingManager":
        """
        Load the model from *model_path*.

        Raises
        ------
        FileNotFoundError if the directory does not exist.
        RuntimeError     on any SentenceTransformer loading failure.
        """
        import os
        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(
                f"Model directory not found: '{self.model_path}'\n"
                f"Download the model and place it there, then retry."
            )

        logger.info("Loading embedding model from '%s' on %s …", self.model_path, self.device)
        try:
            self._model = SentenceTransformer(
                self.model_path,
                device=self.device,
            )
            self._dim = self._model.get_embedding_dimension()
            logger.info("Model loaded  — embedding dimension: %d", self._dim)
        except Exception as exc:
            raise RuntimeError(f"Failed to load model: {exc}") from exc

        return self   # allow chaining: manager = EmbeddingManager().load()

    # ── Public API ────────────────────────────────────────────────────

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the embedding vectors."""
        self._ensure_loaded()
        return self._dim  # type: ignore[return-value]

    def encode(
        self,
        texts: str | list[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode one or many *texts* into embedding vectors.

        Returns
        -------
        np.ndarray of shape (N, dim), dtype float32.
        """
        self._ensure_loaded()

        if isinstance(texts, str):
            texts = [texts]

        logger.debug("Encoding %d sentence(s) …", len(texts))

        embeddings: np.ndarray = self._model.encode(  # type: ignore[union-attr]
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        ).astype(np.float32)

        # Guarantee 2-D even for a single sentence
        if embeddings.ndim == 1:
            embeddings = embeddings[np.newaxis, :]

        return embeddings

    # ── Helpers ───────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        if self._model is None:
            raise RuntimeError(
                "Model not loaded yet. Call EmbeddingManager.load() first."
            )

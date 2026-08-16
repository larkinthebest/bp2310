"""Embedding provider factory.

Default provider is local SentenceTransformers to avoid paid OpenAI embedding calls.
The local E5 wrapper prefixes documents/queries as recommended by E5 models and
normalizes vectors for cosine search.
"""

from __future__ import annotations

import logging
import threading
from typing import List

from langchain_core.embeddings import Embeddings

from src.config import cfg

logger = logging.getLogger(__name__)


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Lazy local embeddings compatible with LangChain vector stores."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading local embedding model '%s'", self.model_name)
                self._model = SentenceTransformer(self.model_name)
        return self._model

    @staticmethod
    def _is_e5(model_name: str) -> bool:
        return "e5" in model_name.lower()

    def _format_documents(self, texts: List[str]) -> List[str]:
        if self._is_e5(self.model_name):
            return [f"passage: {text}" for text in texts]
        return texts

    def _format_query(self, text: str) -> str:
        if self._is_e5(self.model_name):
            return f"query: {text}"
        return text

    def _encode(self, texts: List[str]) -> List[List[float]]:
        model = self._ensure_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(self._format_documents(texts))

    def embed_query(self, text: str) -> List[float]:
        return self._encode([self._format_query(text)])[0]


def build_text_embeddings() -> Embeddings:
    """Build text/audio embedding provider from config."""
    provider = cfg.embedding_provider
    if provider == "local":
        return LocalSentenceTransformerEmbeddings(cfg.embedding_model)
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=cfg.embedding_model, api_key=cfg.openai_api_key)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER={provider!r}; use 'local' or 'openai'")

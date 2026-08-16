"""
Vector store layer — Pinecone index management, storage, retrieval, reranking.

Design decisions:
  - Deterministic vector IDs (hash of source + modality + timestamp/chunk_index).
  - Index provisioning is separated into `ensure_indexes()` — called explicitly.
  - Rerank fallback is explicit: returns `rerank_applied=False` on failure.
  - Retrieval returns scores when available.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from pinecone import ServerlessSpec

try:
    from pinecone.grpc import PineconeGRPC as Pinecone
except ImportError:  # Backward-compatible fallback for existing environments.
    from pinecone import Pinecone

from src.config import cfg

logger = logging.getLogger(__name__)


# ── Result types ──────────────────────────────────────────────────

@dataclass
class RerankResult:
    """Outcome of a reranking attempt."""
    items: List[Dict[str, Any]]
    rerank_applied: bool = True
    fallback_reason: str | None = None


# ── Helpers ───────────────────────────────────────────────────────

def _make_vector_id(source: str, modality: str, index: int = 0, timestamp: float | None = None) -> str:
    """Build a stable, deterministic ID for a Pinecone vector."""
    parts = [source, modality, str(index)]
    if timestamp is not None:
        parts.append(f"t{timestamp}")
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _is_missing_namespace_error(exc: Exception) -> bool:
    """Return True only for Pinecone's expected empty-namespace 404."""
    status = getattr(exc, "status", None)
    is_not_found = status == 404 or str(status) == "404"

    if not is_not_found:
        code = getattr(exc, "code", None)
        if callable(code):
            try:
                code = code()
            except Exception:
                code = None
        code_name = getattr(code, "name", str(code or "")).upper()
        is_not_found = code_name == "NOT_FOUND" or code_name.endswith(".NOT_FOUND")

    details = " ".join(
        str(value)
        for value in (getattr(exc, "reason", ""), getattr(exc, "body", ""), exc)
        if value
    ).casefold()
    return is_not_found and "namespace not found" in details


# ── VectorStore ───────────────────────────────────────────────────

class VectorStore:
    def __init__(self, *, auto_provision: bool = True):
        if not cfg.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY not set")

        self.pc = Pinecone(api_key=cfg.pinecone_api_key)

        self.index_name_text = cfg.pinecone_index_text
        self.index_name_audio = cfg.pinecone_index_audio
        self.index_name_video = cfg.pinecone_index_video

        if auto_provision:
            self.ensure_indexes()

        from src.embeddings import build_text_embeddings
        self.text_embeddings = build_text_embeddings()

        # LangChain wrappers for text/audio
        self.text_store = PineconeVectorStore(
            index_name=self.index_name_text,
            embedding=self.text_embeddings,
            namespace="text"
        )
        self.audio_store = PineconeVectorStore(
            index_name=self.index_name_text, # Re-use the text index
            embedding=self.text_embeddings,
            namespace="audio"
        )

        # Direct video index handle
        self.video_index = self.pc.Index(self.index_name_video)

    # ── Provisioning (separate from runtime) ──────────────────────

    def ensure_indexes(self) -> None:
        """Create Pinecone indexes if they do not exist. Safe to call multiple times."""
        emb_dim = cfg.embedding_dimension
        self._ensure_index(self.index_name_text, emb_dim)
        # Note: audio now shares the text index using the "audio" namespace.
        self._ensure_index(self.index_name_video, 768)  # CLIP is always 768

    def _ensure_index(self, name: str, dimension: int) -> None:
        existing = self.pc.list_indexes().names()
        if name in existing:
            return
        logger.info("Creating Pinecone index: %s (dim=%d)", name, dimension)
        self.pc.create_index(
            name=name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=cfg.pinecone_cloud, region=cfg.pinecone_region),
        )
        while not self.pc.describe_index(name).status["ready"]:
            time.sleep(1)
        logger.info("Index %s ready", name)

    # ── Storage ───────────────────────────────────────────────────

    def add_documents(self, documents: List[Document]) -> None:
        text_docs: list[Document] = []
        audio_docs: list[Document] = []
        video_vectors: list[dict] = []

        frame_counter: dict[str, int] = {}  # per-source frame counter

        for doc in documents:
            doc_type = doc.metadata.get("type", "text")
            source = str(doc.metadata.get("source", "unknown"))
            doc.metadata.setdefault("source_name", os.path.basename(source))

            if "embedding" in doc.metadata:
                ts = doc.metadata.get("timestamp")
                idx = frame_counter.get(source, 0)
                frame_counter[source] = idx + 1

                vector_id = _make_vector_id(source, doc_type, idx, ts)
                video_vectors.append({
                    "id": vector_id,
                    "values": doc.metadata["embedding"],
                    "metadata": {
                        **{k: v for k, v in doc.metadata.items() if k != "embedding"},
                        "caption": doc.page_content,
                    },
                })
            elif doc_type in ("audio", "video_audio"):
                audio_docs.append(doc)
            else:
                text_docs.append(doc)

        if text_docs:
            logger.info("Adding %d text docs → %s", len(text_docs), self.index_name_text)
            self.text_store.add_documents(text_docs)

        if audio_docs:
            logger.info("Adding %d audio docs → %s", len(audio_docs), self.index_name_audio)
            self.audio_store.add_documents(audio_docs)

        if video_vectors:
            logger.info("Adding %d video vectors → %s", len(video_vectors), self.index_name_video)
            batch_size = max(1, min(cfg.vector_upsert_batch_size, 500))
            pending = [
                self.video_index.upsert(
                    vectors=video_vectors[i : i + batch_size],
                    async_req=True,
                )
                for i in range(0, len(video_vectors), batch_size)
            ]
            for request in pending:
                if hasattr(request, "result"):
                    request.result()
                elif hasattr(request, "get"):
                    request.get()

    @staticmethod
    def _source_filter(source_filter: list[str] | None) -> dict | None:
        if not source_filter:
            return None
        values: set[str] = set()
        for source in source_filter:
            name = os.path.basename(source)
            values.add(source)
            values.add(name)
            values.add(os.path.abspath(os.path.join(cfg.data_dir, name)))
        return {"source": {"$in": sorted(values)}}

    def delete_source(self, source: str) -> None:
        """Delete every vector for a source from all modality namespaces."""
        metadata_filter = self._source_filter([source])
        if metadata_filter is None:
            return

        delete_operations = (
            ("text", self.text_store.delete),
            ("audio", self.audio_store.delete),
            ("video", self.video_index.delete),
        )
        for namespace, delete in delete_operations:
            try:
                delete(filter=metadata_filter)
            except Exception as exc:
                if not _is_missing_namespace_error(exc):
                    raise
                logger.info(
                    "Pinecone namespace %s does not exist yet; nothing to delete",
                    namespace,
                )

    def replace_source(self, source: str, documents: List[Document]) -> None:
        """Replace one source so re-uploads cannot leave stale vectors behind."""
        self.delete_source(source)
        if documents:
            self.add_documents(documents)

    # ── Retrieval ─────────────────────────────────────────────────

    @staticmethod
    def _attach_scores(results) -> List[Document]:
        docs: List[Document] = []
        for item in results:
            if isinstance(item, tuple):
                doc, score = item
                doc.metadata["retrieval_score"] = float(score)
                docs.append(doc)
            else:
                docs.append(item)
        return docs

    def _search_one(
        self,
        store,
        query: str,
        k: int,
        use_mmr: bool,
        metadata_filter: dict | None = None,
    ) -> List[Document]:
        filter_kwargs = {"filter": metadata_filter} if metadata_filter else {}
        if use_mmr and hasattr(store, "max_marginal_relevance_search"):
            try:
                return store.max_marginal_relevance_search(
                    query,
                    k=k,
                    fetch_k=max(k * cfg.retrieval_candidate_multiplier, k + 4),
                    lambda_mult=0.55,
                    **filter_kwargs,
                )
            except Exception as exc:
                logger.warning("MMR search failed, falling back to similarity: %s", exc)
        try:
            return self._attach_scores(
                store.similarity_search_with_score(query, k=k, **filter_kwargs)
            )
        except Exception:
            return store.similarity_search(query, k=k, **filter_kwargs)

    def search(
        self,
        query: str,
        k: int = 3,
        use_mmr: bool | None = None,
        source_filter: list[str] | None = None,
    ) -> Dict[str, List[Document]]:
        """Search text and audio indexes in parallel, optionally using MMR diversity."""
        use_mmr = cfg.use_mmr_retrieval if use_mmr is None else use_mmr
        metadata_filter = self._source_filter(source_filter)
        with ThreadPoolExecutor(max_workers=2) as executor:
            text_future = executor.submit(
                self._search_one,
                self.text_store,
                query,
                k,
                use_mmr,
                metadata_filter,
            )
            audio_future = executor.submit(
                self._search_one,
                self.audio_store,
                query,
                k,
                use_mmr,
                metadata_filter,
            )
            return {"text": text_future.result(), "audio": audio_future.result()}

    def search_video(
        self,
        query_embedding: List[float],
        k: int = 5,
        source_filter: list[str] | None = None,
    ) -> dict:
        """Search the video index with a CLIP embedding."""
        kwargs = {
            "vector": query_embedding,
            "top_k": k,
            "include_metadata": True,
        }
        metadata_filter = self._source_filter(source_filter)
        if metadata_filter:
            kwargs["filter"] = metadata_filter
        return self.video_index.query(
            **kwargs,
        )

    # ── Reranking ─────────────────────────────────────────────────

    def rerank(self, query: str, documents: List[str], top_n: int = 5) -> RerankResult:
        """
        Rerank documents using Pinecone's reranker.
        Returns a RerankResult with explicit `rerank_applied` flag.
        """
        if not documents:
            return RerankResult(items=[], rerank_applied=False, fallback_reason="empty input")

        max_chars = 800
        truncated = [d[:max_chars] for d in documents]

        try:
            results = self.pc.inference.rerank(
                model="bge-reranker-v2-m3",
                query=query,
                documents=truncated,
                top_n=top_n,
                return_documents=True,
            )
            items = [{"index": r.index, "score": r.score} for r in results.data]
            return RerankResult(items=items, rerank_applied=True)
        except Exception as e:
            logger.warning("Reranking failed: %s — returning original order", e)
            items = [{"index": i, "score": 0.0} for i in range(min(top_n, len(documents)))]
            return RerankResult(
                items=items,
                rerank_applied=False,
                fallback_reason=str(e),
            )

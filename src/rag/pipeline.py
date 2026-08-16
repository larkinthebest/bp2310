"""
RAG Pipeline — retrieval, context assembly, generation.

Architecture changes from the original:
  - Sources are derived from retrieval metadata, NOT regex-parsed from LLM output.
  - Context assembly is bounded by MAX_CONTEXT_CHARS to prevent prompt overflow.
  - Domain-specific prompting is loaded from config profiles, not hard-coded.
  - Returns a structured QueryResult dataclass.
  - Uses shared CLIPManager instead of loading its own CLIP.
  - LLM still appends "Sources Used:" for display, but backend ignores it.
"""

from __future__ import annotations

import logging
import os
import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from src.config import cfg
from src.models import clip_manager

logger = logging.getLogger(__name__)


# ── Result types ──────────────────────────────────────────────────

@dataclass
class QueryResult:
    """Structured output from the RAG pipeline."""
    answer: str
    sources: list[str]                          # from retrieval metadata
    contexts: list[str]                         # raw context strings shown to LLM
    video_matches: list[dict]                   # raw Pinecone match dicts
    rerank_applied: bool = False
    rerank_fallback_reason: str | None = None
    context_truncated: bool = False


# ── Pipeline ──────────────────────────────────────────────────────

class RAGPipeline:
    def __init__(self, vector_store):
        self.vector_store = vector_store

        self.llm = self._build_llm()

        self._video_top_k = cfg.video_top_k
        self._text_top_k = cfg.text_top_k
        self._max_context_chars = cfg.max_context_chars

        # Langfuse (optional — fail gracefully if not configured)
        self._callbacks = []
        try:
            from langfuse.langchain import CallbackHandler
            self._callbacks.append(CallbackHandler())
        except Exception:
            logger.debug("Langfuse not configured — skipping callback")

        logger.info("RAG pipeline ready (model=%s)", cfg.llm_model)

    def _build_llm(self):
        """Create the configured chat model."""
        if cfg.llm_provider == "nvidia":
            try:
                from langchain_nvidia_ai_endpoints import ChatNVIDIA
            except ImportError as exc:
                raise ImportError(
                    "LLM_PROVIDER=nvidia requires langchain-nvidia-ai-endpoints. "
                    "Run: pip install -r requirements.txt"
                ) from exc
            if not cfg.nvidia_api_key:
                raise ValueError("NVIDIA_API_KEY is required for LLM_PROVIDER=nvidia")
            return ChatNVIDIA(
                model=cfg.llm_model,
                api_key=cfg.nvidia_api_key,
                temperature=cfg.llm_temperature,
                top_p=cfg.llm_top_p,
                max_tokens=cfg.llm_max_tokens,
            )

        if cfg.llm_provider == "openai":
            from langchain_openai import ChatOpenAI
            if not cfg.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
            return ChatOpenAI(
                model=cfg.llm_model,
                api_key=cfg.openai_api_key,
                temperature=cfg.llm_temperature,
            )

        raise ValueError(f"Unsupported LLM_PROVIDER={cfg.llm_provider!r}; use 'nvidia' or 'openai'")

    # ── Retrieval ─────────────────────────────────────────────────

    def hybrid_retrieval(
        self,
        question: str,
        top_k: int | None = None,
        use_reranking: bool = True,
        source_filter: list[str] | None = None,
    ) -> tuple[list, list, list, bool, str | None]:
        """
        Three-way retrieval: text, audio, video.
        Returns (text_docs, audio_docs, video_matches, rerank_applied, rerank_reason).
        """
        top_k = top_k or self._text_top_k
        candidate_k = top_k * cfg.retrieval_candidate_multiplier if use_reranking else top_k

        # 1. Text + Audio search with lightweight query expansion and MMR diversity.
        queries = self._build_query_variants(question) if cfg.use_query_expansion else [question]
        text_docs = []
        audio_docs = []
        for variant in queries:
            search_results = self.vector_store.search(
                variant,
                k=candidate_k,
                use_mmr=cfg.use_mmr_retrieval,
                source_filter=source_filter,
            )
            text_docs.extend(search_results.get("text", []))
            audio_docs.extend(search_results.get("audio", []))
        text_docs = self._dedupe_documents(text_docs)
        audio_docs = self._dedupe_documents(audio_docs)

        # Apply source filter
        if source_filter:
            names = set(source_filter)
            text_docs = [d for d in text_docs if os.path.basename(d.metadata.get("source", "")) in names]
            audio_docs = [d for d in audio_docs if os.path.basename(d.metadata.get("source", "")) in names]

        # 2. Rerank
        rerank_applied = False
        rerank_reason = None
        if use_reranking:
            all_docs = text_docs + audio_docs
            if all_docs:
                doc_texts = [doc.page_content for doc in all_docs]
                result = self.vector_store.rerank(question, doc_texts, top_n=top_k)
                rerank_applied = result.rerank_applied
                rerank_reason = result.fallback_reason

                reranked_docs = []
                for item in result.items:
                    idx = item["index"]
                    if idx < len(all_docs):
                        doc = all_docs[idx]
                        doc.metadata["rerank_score"] = item["score"]
                        reranked_docs.append(doc)

                text_docs = [d for d in reranked_docs if d.metadata.get("type") not in ("audio", "video_audio")]
                audio_docs = [d for d in reranked_docs if d.metadata.get("type") in ("audio", "video_audio")]

        # 3. Video search (CLIP)
        visual_query = self._build_visual_query(question)
        query_embedding = clip_manager.get_text_embedding(visual_query)
        video_results = self.vector_store.search_video(
            query_embedding,
            k=self._video_top_k,
            source_filter=source_filter,
        )
        video_matches = video_results.get("matches", [])

        if source_filter:
            names = set(source_filter)
            video_matches = [m for m in video_matches if os.path.basename(m["metadata"].get("source", "")) in names]

        return text_docs, audio_docs, video_matches, rerank_applied, rerank_reason

    # ── Context building (bounded) ────────────────────────────────

    def _build_context(self, text_docs, audio_docs, video_matches) -> tuple[str, list[str], bool]:
        """
        Build a bounded context string from retrieved documents.
        Returns (context_string, raw_context_parts, was_truncated).
        """
        parts: list[str] = []

        # For this app, video evidence is usually the primary source. Put it
        # first so frame timelines are not dropped when text/PDF chunks are long.
        video_parts = self._group_temporal_context(video_matches)
        parts.extend(video_parts)

        for d in text_docs:
            src = os.path.basename(d.metadata.get("source", "unknown"))
            parts.append(f"[Source: {src}]\n{d.page_content}")

        for d in audio_docs:
            src = os.path.basename(d.metadata.get("source", "unknown"))
            start = d.metadata.get("timestamp")
            end = d.metadata.get("end_timestamp")
            timing = f" {start}s–{end}s" if start is not None and end is not None else ""
            parts.append(f"[Source: {src}] [Audio Transcript{timing}]\n{d.page_content}")

        # Enforce context budget
        truncated = False
        budget = self._max_context_chars
        selected: list[str] = []
        used = 0
        for part in parts:
            remaining = budget - used
            if remaining <= 0:
                truncated = True
                break
            if len(part) > remaining:
                truncated = True
                if remaining >= 240:
                    selected.append(part[:remaining].rsplit(" ", 1)[0] + "\n[Context truncated]")
                break
            selected.append(part)
            used += len(part)

        selected = self._reorder_for_lost_in_middle(selected)
        context_str = "\n\n".join(selected)
        return context_str, parts, truncated


    # ── RAG quality helpers ───────────────────────────────────────

    @staticmethod
    def _build_query_variants(question: str) -> list[str]:
        """Create cheap domain-aware variants without an extra LLM call."""
        q = " ".join((question or "").split())
        if not q:
            return []
        variants = [q]
        low = q.lower()
        sports_synonyms = {
            "goal": "goal score scoring finish shot net chance",
            "foul": "foul contact challenge penalty free kick card",
            "save": "save goalkeeper stop shot block",
            "tactic": "tactical shape formation pressing transition buildup",
            "moment": "key moment highlight decisive play sequence",
        }
        expansions = [words for key, words in sports_synonyms.items() if key in low]
        if expansions:
            variants.append(f"{q} {' '.join(expansions)}")
        variants.append(f"sports match analysis: {q}")
        deduped = []
        seen = set()
        for item in variants:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(item)
        return deduped[:3]

    @staticmethod
    def _build_visual_query(question: str) -> str:
        """Build an English-heavy CLIP query, including common Russian sports intent."""
        normalized = " ".join((question or "").split())
        low = normalized.lower()
        intent_terms = {
            "гол": "goal scoring shot on target celebration",
            "забил": "goal scoring shot on target",
            "момент": "key moment decisive play highlight",
            "фол": "foul physical challenge referee",
            "наруш": "foul physical challenge referee",
            "сейв": "goalkeeper save shot block",
            "вратар": "goalkeeper save defensive action",
            "удар": "shot on goal attempt",
            "тактик": "tactical shape pressing transition build-up",
            "контратак": "fast counterattack transition",
            "пенальти": "penalty kick referee decision",
            "штрафн": "free kick set piece",
            "углов": "corner kick set piece",
            "goal": "goal scoring shot on target celebration",
            "foul": "foul physical challenge referee",
            "save": "goalkeeper save shot block",
            "tactic": "tactical shape pressing transition build-up",
            "counter": "fast counterattack transition",
        }
        expansions = [value for key, value in intent_terms.items() if key in low]
        if any("\u0400" <= char <= "\u04ff" for char in normalized):
            english = " ".join(expansions) or "key sports match action"
            return f"sports broadcast, {english}"
        if expansions:
            return f"{normalized}. {' '.join(expansions)}"
        return normalized

    @staticmethod
    def _build_retrieval_question(question: str, history: list[dict] | None = None) -> str:
        """Include recent chat context for short follow-ups like 'what happened next'."""
        q = " ".join((question or "").split())
        if not history:
            return q
        recent = []
        for msg in history[-4:]:
            content = " ".join(str(msg.get("content", "")).split())
            if content:
                recent.append(content[:500])
        if not recent:
            return q
        return f"Recent conversation context: {' | '.join(recent)}\nCurrent question: {q}"

    @staticmethod
    def _is_followup_question(question: str) -> bool:
        low = (question or "").lower()
        markers = [
            "next", "then", "after", "before", "that", "this", "it",
            "дальше", "потом", "затем", "после", "до этого", "это",
        ]
        return len(low.split()) <= 8 and any(marker in low for marker in markers)

    @staticmethod
    def _history_sources(history: list[dict] | None) -> list[str]:
        if not history:
            return []
        seen: set[str] = set()
        sources: list[str] = []
        for msg in reversed(history):
            for source in msg.get("sources", []) or []:
                name = os.path.basename(str(source))
                if name and name not in seen:
                    seen.add(name)
                    sources.append(name)
        return sources

    @staticmethod
    def _dedupe_documents(docs) -> list:
        """Remove repeated chunks caused by query expansion / namespace overlap."""
        unique = []
        seen = set()
        for doc in docs:
            source = os.path.basename(doc.metadata.get("source", ""))
            chunk = doc.metadata.get("chunk_index", "")
            content_sig = hashlib.sha1((doc.page_content or "")[:500].encode("utf-8", "ignore")).hexdigest()
            key = (source, chunk, content_sig)
            if key in seen:
                continue
            seen.add(key)
            unique.append(doc)
        return unique

    @staticmethod
    def _reorder_for_lost_in_middle(parts: list[str]) -> list[str]:
        """Put the strongest contexts at prompt edges to reduce lost-in-the-middle."""
        if len(parts) <= 2:
            return parts
        left_edge = parts[::2]
        right_edge = list(reversed(parts[1::2]))
        return left_edge + right_edge

    # ── Source extraction from metadata ────────────────────────────

    @staticmethod
    def _extract_sources(text_docs, audio_docs, video_matches) -> list[str]:
        """Build source list from retrieval metadata — NOT from LLM text."""
        seen: set[str] = set()
        sources: list[str] = []
        for d in text_docs + audio_docs:
            name = os.path.basename(d.metadata.get("source", ""))
            if name and name not in seen:
                seen.add(name)
                sources.append(name)
        for m in video_matches:
            name = os.path.basename(m["metadata"].get("source", ""))
            if name and name not in seen:
                seen.add(name)
                sources.append(name)
        return sources

    # ── Temporal scene grouping ───────────────────────────────────

    @staticmethod
    def _group_temporal_context(video_matches) -> list[str]:
        if not video_matches:
            return []

        source_frames: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for match in video_matches:
            meta = match["metadata"]
            src = meta.get("source", "unknown")
            caption = meta.get("caption", "Visual content")
            timestamp = meta.get("timestamp", 0)
            source_frames[src].append((timestamp, caption))

        context_strs: list[str] = []
        for src, frames in source_frames.items():
            basename = os.path.basename(src)
            frames.sort(key=lambda x: x[0])

            interval = cfg.video_frame_interval
            max_gap = interval * 2.5

            scenes: list[list[tuple[float, str]]] = []
            current: list[tuple[float, str]] = [frames[0]]
            for i in range(1, len(frames)):
                if frames[i][0] - frames[i - 1][0] <= max_gap:
                    current.append(frames[i])
                else:
                    scenes.append(current)
                    current = [frames[i]]
            scenes.append(current)

            for scene in scenes:
                start_t, end_t = scene[0][0], scene[-1][0]
                header = f"[Source: {basename}] [Scene: {start_t}s – {end_t}s]"
                body = "\n".join(f"  [{t}s] {cap}" for t, cap in scene)
                context_strs.append(f"{header}\n{body}")

        return context_strs

    @staticmethod
    def _is_transient_llm_error(exc: Exception) -> bool:
        message = str(exc).lower()
        transient_markers = [
            "[500]",
            "[503]",
            "internal server error",
            "resourceexhausted",
            "all workers are busy",
            "please retry later",
            "service unavailable",
            "failed to generate completions",
            "instance_id",
            "not found for endpoint",
            "temporarily unavailable",
            "timeout",
            "timed out",
            "connection reset",
        ]
        return any(marker in message for marker in transient_markers)

    @staticmethod
    def _invoke_generation_chain(chain, question_text: str, callbacks, attempts: int = 3, delay_seconds: float = 1.0) -> str:
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return chain.invoke(question_text, config={"callbacks": callbacks})
            except Exception as exc:
                last_exc = exc
                if attempt >= attempts or not RAGPipeline._is_transient_llm_error(exc):
                    raise
                logger.warning(
                    "Transient LLM provider error on attempt %s/%s; retrying: %s",
                    attempt,
                    attempts,
                    exc,
                )
                if delay_seconds > 0:
                    time.sleep(delay_seconds * attempt)
        raise last_exc or RuntimeError("LLM generation failed")

    # ── Main query method ─────────────────────────────────────────

    def query(
        self,
        question: str,
        feedback: str | None = None,
        use_reranking: bool = True,
        source_filter: list[str] | None = None,
        history: list[dict] | None = None,
    ) -> QueryResult:
        """Run the full RAG pipeline and return structured results."""

        retrieval_question = self._build_retrieval_question(question, history)
        effective_source_filter = source_filter
        if self._is_followup_question(question):
            history_sources = self._history_sources(history)
            if history_sources:
                selected = set(source_filter or history_sources)
                narrowed = [s for s in history_sources if s in selected]
                if narrowed:
                    effective_source_filter = narrowed

        # 1. Retrieve
        text_docs, audio_docs, video_matches, rerank_applied, rerank_reason = (
            self.hybrid_retrieval(retrieval_question, use_reranking=use_reranking, source_filter=effective_source_filter)
        )

        # 2. Build bounded context
        context_str, raw_contexts, truncated = self._build_context(text_docs, audio_docs, video_matches)

        # 3. Sources from metadata
        sources = self._extract_sources(text_docs, audio_docs, video_matches)

        # 4. History
        history_str = ""
        if history:
            lines = []
            for msg in history[-10:]:
                role = "User" if msg.get("role") == "user" else "Assistant"
                lines.append(f"{role}: {msg.get('content', '')}")
            history_str = "\n".join(lines)

        # 5. Question
        question_text = f"Question: {question}"
        if feedback:
            question_text += f"\nFeedback: {feedback}. Improve accordingly."

        # 6. Generate
        template = """{system_prompt}

Evidence rules:
1. Answer in the same language as the user's latest question.
2. Use only the supplied context for factual claims about the files. Never invent players, scores, events, or timestamps.
3. Cite visual evidence with the exact available timestamp: [Frame: 24s]. Cite transcript evidence as [Audio: 24s].
4. Captions beginning with "Approximate visual cues" are CLIP estimates, not verified facts. Phrase conclusions from them as likely, and prefer conclusions supported by both frames and transcript.
5. For follow-up questions, keep the same match/source from conversation history unless the user clearly switches topic.
6. Lead with the direct answer. Then give 3-7 concise evidence-backed points when useful. Separate direct evidence from tactical interpretation.
7. If evidence is missing or ambiguous, say exactly what is unavailable and suggest the next useful question. Do not fill gaps with general sports knowledge.

{history}

CONTEXT:
{context}

{question_block}"""

        prompt = ChatPromptTemplate.from_template(template)
        chain = (
            {
                "system_prompt": lambda _: cfg.system_prompt,
                "context": lambda _: context_str,
                "question_block": RunnablePassthrough(),
                "history": lambda _: history_str,
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

        answer_text = self._invoke_generation_chain(chain, question_text, self._callbacks)

        # 7. Strip any "Sources Used:" line the LLM may have appended
        # (We already have authoritative sources from metadata.)
        import re
        pattern = r"(?i)(\n|\r\n)\s*(?:\*\*|#+\s*)?Sources?\s*(?:Used)?\s*(?:\*\*|:)?\s*[:\-]?\s*(.*)"
        match = re.search(pattern, answer_text, re.DOTALL)
        if match:
            answer_text = answer_text[: match.start()].strip()

        return QueryResult(
            answer=answer_text,
            sources=sources,
            contexts=raw_contexts,
            video_matches=video_matches,
            rerank_applied=rerank_applied,
            rerank_fallback_reason=rerank_reason,
            context_truncated=truncated,
        )

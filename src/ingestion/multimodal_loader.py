"""
Multimodal ingestion: video, audio, image, text/PDF.

Key design decisions:
  - Uses the shared CLIPManager singleton (src.models) — never loads CLIP itself.
  - Domain-specific captioning is driven by config.caption_prompt, not hard-coded.
  - Video processing uses try/finally for safe resource cleanup.
  - Captioning is optional (ENABLE_CAPTIONS=false skips Vision API calls).
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import threading
from typing import List
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from moviepy.editor import VideoFileClip
import numpy as np
from PIL import Image

from src.config import cfg
from src.models import clip_manager

logger = logging.getLogger(__name__)

SPORTS_VISUAL_LABELS = (
    ("a shot or goal attempt", "a sports match shot or goal attempt"),
    ("a goalkeeper save", "a goalkeeper making a save"),
    ("a foul or physical challenge", "a foul or physical challenge between players"),
    ("a set piece", "a penalty free kick or corner kick"),
    ("players celebrating", "players celebrating a goal or victory"),
    ("a fast counterattack", "a fast counterattack during a sports match"),
    ("a defensive block", "a defensive block near the goal"),
    ("midfield build-up", "a tactical midfield build-up"),
    ("high pressing", "players applying high pressure to win the ball"),
    ("a referee decision", "a referee showing a card or making a decision"),
    ("a replay or close-up", "a replay or close-up shot during a broadcast"),
    ("a wide match view", "a wide broadcast view of the sports match"),
)


class MultimodalLoader:
    """Loads and processes files of any supported modality."""

    _whisper_model = None
    _whisper_lock = None

    def __init__(self, openai_api_key: str | None = None):
        self._caption_prompt = cfg.caption_prompt
        self._caption_model = cfg.caption_model
        self._caption_max_tokens = cfg.caption_max_tokens
        self._enable_captions = cfg.enable_captions
        self._caption_provider = cfg.caption_provider
        self._transcription_provider = cfg.transcription_provider
        self._whisper_model_name = cfg.whisper_model
        self._frame_interval = cfg.video_frame_interval
        self._video_max_frames = cfg.video_max_frames
        self._video_frame_workers = max(1, cfg.video_frame_workers)
        self._video_embedding_batch_size = max(1, cfg.video_embedding_batch_size)
        self._visual_label_embeddings = None
        self._visual_label_lock = threading.Lock()

        self._openai = None
        if (
            (self._enable_captions and self._caption_provider == "openai")
            or self._transcription_provider == "openai"
        ):
            import openai as _openai
            key = openai_api_key or cfg.openai_api_key
            if not key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI caption/transcription providers")
            _openai.api_key = key
            self._openai = _openai

    # ── Image helpers ─────────────────────────────────────────────

    @staticmethod
    def _encode_image_b64(image: Image.Image) -> str:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def caption_image(self, image: Image.Image) -> str:
        """Caption an image using the Vision API. Falls back gracefully."""
        if not self._enable_captions:
            return "Visual content"
        try:
            if self._caption_provider == "openai":
                return self._caption_openai(image)
            logger.info("Image captions disabled or unsupported provider '%s'; using visual placeholder", self._caption_provider)
            return "Visual content"
        except Exception as e:
            logger.warning("Vision caption failed: %s", e)
            return "Visual content (caption unavailable)"

    def _semantic_captions(self, embeddings: list[list[float]]) -> list[str]:
        """Create cheap, explicitly approximate captions from CLIP similarities."""
        if not embeddings:
            return []
        if cfg.domain_profile != "sports":
            return ["Visual frame (local semantic caption unavailable)" for _ in embeddings]

        if self._visual_label_embeddings is None:
            with self._visual_label_lock:
                if self._visual_label_embeddings is None:
                    prompts = [prompt for _, prompt in SPORTS_VISUAL_LABELS]
                    self._visual_label_embeddings = np.asarray(
                        clip_manager.get_text_embeddings(prompts),
                        dtype=np.float32,
                    )

        image_matrix = np.asarray(embeddings, dtype=np.float32)
        scores = image_matrix @ self._visual_label_embeddings.T
        captions: list[str] = []
        for row in scores:
            best = np.argsort(row)[-2:][::-1]
            cues = [SPORTS_VISUAL_LABELS[int(idx)][0] for idx in best]
            captions.append(f"Approximate visual cues: {cues[0]}; {cues[1]}")
        return captions


    def _caption_openai(self, image: Image.Image) -> str:
        """Caption using OpenAI Vision."""
        if self._openai is None:
            raise ValueError("OpenAI client is not configured")
        b64 = self._encode_image_b64(image)
        resp = self._openai.chat.completions.create(
            model=self._caption_model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": self._caption_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
            max_completion_tokens=self._caption_max_tokens,
        )
        content = resp.choices[0].message.content
        if isinstance(content, list):
            text = "".join(p.get("text", "") for p in content if isinstance(p, dict)).strip()
        else:
            text = (content or "").strip()
        return text or "Visual content"

    # ── Audio ─────────────────────────────────────────────────────

    def process_audio(self, audio_path: str) -> str:
        """Transcribe audio using configured provider."""
        if self._transcription_provider == "local":
            result = self._transcribe_local_whisper_result(audio_path)
            return (result.get("text") or "").strip()
        if self._transcription_provider == "openai":
            return self._transcribe_openai(audio_path)
        raise ValueError(f"Unsupported TRANSCRIPTION_PROVIDER={self._transcription_provider!r}")

    def _get_local_whisper_model(self):
        import threading
        if MultimodalLoader._whisper_lock is None:
            MultimodalLoader._whisper_lock = threading.Lock()
        if MultimodalLoader._whisper_model is not None:
            return MultimodalLoader._whisper_model
        with MultimodalLoader._whisper_lock:
            if MultimodalLoader._whisper_model is None:
                import whisper
                logger.info("Loading local Whisper model '%s'", self._whisper_model_name)
                MultimodalLoader._whisper_model = whisper.load_model(self._whisper_model_name)
        return MultimodalLoader._whisper_model

    def _transcribe_local_whisper_result(self, audio_path: str) -> dict:
        model = self._get_local_whisper_model()
        use_fp16 = str(getattr(model, "device", "")).startswith("cuda")
        return model.transcribe(audio_path, verbose=False, fp16=use_fp16)

    def _transcribe_openai(self, audio_path: str) -> str:
        if self._openai is None:
            raise ValueError("OpenAI client is not configured")
        with open(audio_path, "rb") as f:
            result = self._openai.audio.transcriptions.create(model="whisper-1", file=f)
        return result.text

    def _transcript_documents(self, audio_path: str, source: str, doc_type: str) -> List[Document]:
        """Transcribe audio into timestamped chunks that fit embedding limits."""
        if self._transcription_provider != "local":
            text = self.process_audio(audio_path)
            return [
                Document(
                    page_content=text,
                    metadata={"source": source, "type": doc_type, "timestamp": 0.0},
                )
            ] if text else []

        result = self._transcribe_local_whisper_result(audio_path)
        segments = result.get("segments") or []
        if not segments:
            text = (result.get("text") or "").strip()
            return [
                Document(
                    page_content=text,
                    metadata={"source": source, "type": doc_type, "timestamp": 0.0},
                )
            ] if text else []

        docs: List[Document] = []
        current: list[str] = []
        start = float(segments[0].get("start", 0.0))
        end = start
        max_seconds = max(10.0, cfg.transcript_segment_seconds)
        current_chars = 0
        for segment in segments:
            text = (segment.get("text") or "").strip()
            if not text:
                continue
            seg_start = float(segment.get("start", end))
            seg_end = float(segment.get("end", seg_start))
            if current and (seg_end - start >= max_seconds or current_chars + len(text) > 1200):
                docs.append(Document(
                    page_content=" ".join(current),
                    metadata={
                        "source": source,
                        "type": doc_type,
                        "timestamp": round(start, 2),
                        "end_timestamp": round(end, 2),
                    },
                ))
                current = []
                current_chars = 0
            if not current:
                start = seg_start
            current.append(text)
            current_chars += len(text)
            end = seg_end

        if current:
            docs.append(Document(
                page_content=" ".join(current),
                metadata={
                    "source": source,
                    "type": doc_type,
                    "timestamp": round(start, 2),
                    "end_timestamp": round(end, 2),
                },
            ))
        return docs


    # ── Video ─────────────────────────────────────────────────────

    def process_video(self, video_path: str) -> List[Document]:
        """Extract audio transcript + frame embeddings/captions from a video."""
        video = VideoFileClip(video_path)
        documents: List[Document] = []
        try:
            # 1. Audio transcript
            documents.extend(self._extract_audio(video, video_path))

            # 2. Frame embeddings + captions
            documents.extend(self._extract_frames(video, video_path))
        finally:
            video.close()

        return documents

    def _extract_audio(self, video: VideoFileClip, video_path: str) -> List[Document]:
        audio_path = f"{video_path}.tmp.wav"
        docs: List[Document] = []
        try:
            if video.audio is not None:
                video.audio.write_audiofile(
                    audio_path,
                    fps=16000,
                    nbytes=2,
                    codec="pcm_s16le",
                    ffmpeg_params=["-ac", "1"],
                    verbose=False,
                    logger=None,
                )
                docs.extend(self._transcript_documents(audio_path, video_path, "video_audio"))
        except Exception as e:
            logger.error("Audio extraction failed for %s: %s", video_path, e)
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        return docs

    @staticmethod
    def _select_frame_times(duration: float, interval: float, max_frames: int) -> list[float]:
        """Select evenly spaced timestamps, capped for predictable video ingest speed."""
        if duration <= 0:
            return []
        interval = max(interval, 0.5)
        total = int(math.floor(duration / interval)) + 1
        frame_times = [round(i * interval, 2) for i in range(total)]
        if len(frame_times) > max_frames:
            step = (duration - 0.1) / max(max_frames - 1, 1)
            frame_times = [round(i * step, 2) for i in range(max_frames)]
        return [min(t, max(duration - 0.1, 0)) for t in frame_times]

    @staticmethod
    def _prepare_frame(raw_frame) -> Image.Image:
        image = Image.fromarray(raw_frame).convert("RGB")
        # CLIP works at 224px internally and GPT vision does not need full-res frames.
        image.thumbnail((768, 768))
        return image

    def _frame_to_document(self, image: Image.Image, video_path: str, timestamp: float) -> Document:
        embedding = clip_manager.get_image_embedding(image)
        caption = (
            self.caption_image(image)
            if self._enable_captions
            else self._semantic_captions([embedding])[0]
        )
        return Document(
            page_content=f"{caption} (frame at {timestamp}s)",
            metadata={
                "source": video_path,
                "type": "video_frame",
                "timestamp": timestamp,
                "embedding": embedding,
            },
        )

    def _extract_frames(self, video: VideoFileClip, video_path: str) -> List[Document]:
        duration = video.duration
        frame_times = self._select_frame_times(duration, self._frame_interval, self._video_max_frames)
        total = len(frame_times)
        docs: List[Document] = []
        caption_executor = (
            ThreadPoolExecutor(max_workers=self._video_frame_workers)
            if self._enable_captions
            else None
        )
        try:
            for start in range(0, total, self._video_embedding_batch_size):
                batch_times = frame_times[start : start + self._video_embedding_batch_size]
                prepared: list[tuple[float, Image.Image]] = []
                for timestamp in batch_times:
                    safe_t = min(timestamp, max(duration - 0.1, 0))
                    try:
                        prepared.append((timestamp, self._prepare_frame(video.get_frame(safe_t))))
                    except Exception as exc:
                        logger.warning(
                            "Frame read failed at %.1fs in %s: %s",
                            timestamp,
                            video_path,
                            exc,
                        )
                if not prepared:
                    continue

                images = [image for _, image in prepared]
                embeddings = clip_manager.get_image_embeddings(
                    images,
                    batch_size=self._video_embedding_batch_size,
                )
                if caption_executor:
                    captions = list(caption_executor.map(self.caption_image, images))
                else:
                    captions = self._semantic_captions(embeddings)

                for (timestamp, image), embedding, caption in zip(prepared, embeddings, captions):
                    docs.append(Document(
                        page_content=f"{caption} (frame at {timestamp}s)",
                        metadata={
                            "source": video_path,
                            "type": "video_frame",
                            "timestamp": timestamp,
                            "embedding": embedding,
                            "caption_quality": "vision" if self._enable_captions else "clip_semantic",
                        },
                    ))
                    image.close()
                logger.info(
                    "Embedded %d/%d video frames",
                    min(start + len(prepared), total),
                    total,
                )
        finally:
            if caption_executor:
                caption_executor.shutdown(wait=True)

        return docs

    # ── Dispatcher ────────────────────────────────────────────────

    def load_file(self, file_path: str) -> List[Document]:
        _, ext = os.path.splitext(file_path)
        ext = ext.lower().strip()

        if ext in (".jpg", ".jpeg", ".png"):
            with Image.open(file_path) as image:
                prepared = image.convert("RGB")
                embedding = clip_manager.get_image_embedding(prepared)
                caption = (
                    self.caption_image(prepared)
                    if self._enable_captions
                    else self._semantic_captions([embedding])[0]
                )
                prepared.close()
                return [Document(
                    page_content=caption,
                    metadata={
                        "source": file_path,
                        "type": "image",
                        "embedding": embedding,
                        "caption_quality": "vision" if self._enable_captions else "clip_semantic",
                    },
                )]

        if ext in (".mp3", ".wav", ".m4a"):
            return self._transcript_documents(file_path, file_path, "audio")

        if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
            return self.process_video(file_path)

        if ext in (".pdf", ".txt", ".docx", ".md"):
            from src.ingestion.text_loader import UniversalTextLoader
            return UniversalTextLoader().load_file(file_path)

        raise ValueError(f"Unsupported file extension: {ext}")

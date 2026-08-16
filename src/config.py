from __future__ import annotations

import os
from typing import Optional, Dict
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from dotenv import load_dotenv

# Load explicitly to populate os.environ for third-party libraries (LangChain, Pinecone, NVIDIA)
load_dotenv()

# ── Domain prompt profiles ────────────────────────────────────────

PROMPT_PROFILES: Dict[str, Dict[str, str]] = {
    "sports": {
        "system": (
            "You are a careful sports video analyst. "
            "Synthesize visual frames and timestamped transcript evidence, distinguish observation "
            "from interpretation, and keep every claim grounded in the provided match context."
        ),
        "caption": (
            "You are an expert sports commentator. "
            "Describe what is happening in this frame in 2-3 sentences. "
            "Focus on the action, player positions, tactical situation, and notable events. "
            "Respond with plain text only."
        ),
    },
    "general": {
        "system": (
            "You are a careful multimodal analyst. "
            "Answer from the provided evidence and distinguish direct observation from interpretation."
        ),
        "caption": (
            "Describe what is happening in this image in 2-3 sentences. "
            "Be specific and detailed. Respond with plain text only."
        ),
    },
}

PROVIDER_DEFAULTS = {
    # Main generation: default to NVIDIA because the user does not have OpenAI API credits.
    "llm_provider": "nvidia",
    "llm_model": "z-ai/glm-5.2",
    "eval_model": "z-ai/glm-5.2",
    "llm_temperature": 0.2,
    "llm_top_p": 0.9,
    "llm_max_tokens": 4096,

    # Text/audio embeddings: local HF model = no API bill. Pinecone index dimension must match this.
    "embedding_provider": "local",
    "embedding_model": "intfloat/multilingual-e5-large",
    "embedding_dimension": 1024,

    # Vision captions are disabled by default because OpenAI Vision is paid and GLM-5.2 on NVIDIA is text-only.
    # CLIP frame embeddings still work locally for video-frame retrieval.
    "caption_provider": "none",
    "caption_model": "gpt-5-mini",

    # Audio transcription defaults to local Whisper, avoiding paid OpenAI Whisper API.
    "transcription_provider": "local",
    "whisper_model": "base",
}


class Config(BaseSettings):
    """Immutable, validated application configuration."""
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    # ── API Keys ──────────────────────────────────────────────────
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    nvidia_api_key: Optional[str] = Field(default=None, alias="NVIDIA_API_KEY")
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")

    # ── Langfuse (optional) ───────────────────────────────────────
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", alias="LANGFUSE_HOST")

    # ── LLM / Embeddings / Captioning ─────────────────────────────
    raw_llm_provider: Optional[str] = Field(default=None, alias="LLM_PROVIDER")
    raw_llm_model: Optional[str] = Field(default=None, alias="LLM_MODEL")
    raw_eval_model: Optional[str] = Field(default=None, alias="EVAL_MODEL")
    raw_llm_temperature: Optional[float] = Field(default=None, alias="LLM_TEMPERATURE")
    raw_llm_top_p: Optional[float] = Field(default=None, alias="LLM_TOP_P")
    raw_llm_max_tokens: Optional[int] = Field(default=None, alias="LLM_MAX_TOKENS")

    raw_embedding_provider: Optional[str] = Field(default=None, alias="EMBEDDING_PROVIDER")
    raw_embedding_model: Optional[str] = Field(default=None, alias="EMBEDDING_MODEL")
    raw_embedding_dimension: Optional[int] = Field(default=None, alias="EMBEDDING_DIMENSION")

    raw_caption_provider: Optional[str] = Field(default=None, alias="CAPTION_PROVIDER")
    raw_caption_model: Optional[str] = Field(default=None, alias="CAPTION_MODEL")
    raw_transcription_provider: Optional[str] = Field(default=None, alias="TRANSCRIPTION_PROVIDER")
    raw_whisper_model: Optional[str] = Field(default=None, alias="WHISPER_MODEL")

    # ── CLIP ──────────────────────────────────────────────────────
    clip_model_name: str = Field(default="openai/clip-vit-large-patch14", alias="CLIP_MODEL")

    # ── Pinecone ──────────────────────────────────────────────────
    pinecone_cloud: str = Field(default="aws", alias="PINECONE_CLOUD")
    pinecone_region: str = Field(default="us-east-1", alias="PINECONE_REGION")
    pinecone_index_text: str = Field(default="multimodal-rag-text", alias="PINECONE_INDEX_TEXT")
    pinecone_index_audio: str = Field(default="multimodal-rag-audio", alias="PINECONE_INDEX_AUDIO")
    pinecone_index_video: str = Field(default="multimodal-rag-video", alias="PINECONE_INDEX_VIDEO")

    # ── Ingestion ─────────────────────────────────────────────────
    max_ingest_workers: int = Field(default=2, alias="MAX_INGEST_WORKERS")
    video_frame_interval: float = Field(default=3.0, alias="VIDEO_FRAME_INTERVAL_SECONDS")
    caption_max_tokens: int = Field(default=500, alias="CAPTION_MAX_TOKENS")
    enable_captions: bool = Field(default=False, alias="ENABLE_CAPTIONS")

    # ── Text chunking ─────────────────────────────────────────────
    text_chunk_size: int = Field(default=1000, alias="TEXT_CHUNK_SIZE")
    text_chunk_overlap: int = Field(default=200, alias="TEXT_CHUNK_OVERLAP")

    # ── Retrieval / RAG quality ───────────────────────────────────
    video_top_k: int = Field(default=20, alias="VIDEO_TOP_K")
    text_top_k: int = Field(default=5, alias="TEXT_TOP_K")
    retrieval_candidate_multiplier: int = Field(default=4, alias="RETRIEVAL_CANDIDATE_MULTIPLIER")
    use_query_expansion: bool = Field(default=True, alias="USE_QUERY_EXPANSION")
    use_mmr_retrieval: bool = Field(default=True, alias="USE_MMR_RETRIEVAL")
    max_context_chars: int = Field(default=12000, alias="MAX_CONTEXT_CHARS")

    # ── Video processing speed knobs ──────────────────────────────
    video_max_frames: int = Field(default=80, alias="VIDEO_MAX_FRAMES")
    video_frame_workers: int = Field(default=4, alias="VIDEO_FRAME_WORKERS")
    video_embedding_batch_size: int = Field(default=8, alias="VIDEO_EMBEDDING_BATCH_SIZE")
    transcript_segment_seconds: float = Field(default=45.0, alias="TRANSCRIPT_SEGMENT_SECONDS")
    vector_upsert_batch_size: int = Field(default=400, alias="VECTOR_UPSERT_BATCH_SIZE")
    max_upload_mb: int = Field(default=512, alias="MAX_UPLOAD_MB")

    # ── Domain ────────────────────────────────────────────────────
    domain_profile: str = Field(default="sports", alias="DOMAIN_PROFILE")

    # ── Data ──────────────────────────────────────────────────────
    data_dir: str = Field(
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"),
        alias="DATA_DIR"
    )
    tracking_file: str = Field(default="processed_files.json", alias="TRACKING_FILE")
    db_file: str = Field(
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "sqlite.db"),
        alias="DB_FILE"
    )

    @property
    def _defaults(self) -> dict:
        return PROVIDER_DEFAULTS

    @property
    def llm_provider(self) -> str:
        return (self.raw_llm_provider or self._defaults["llm_provider"]).lower()

    @property
    def llm_model(self) -> str:
        return self.raw_llm_model or self._defaults["llm_model"]

    @property
    def eval_model(self) -> str:
        return self.raw_eval_model or self._defaults["eval_model"]

    @property
    def llm_temperature(self) -> float:
        return self.raw_llm_temperature if self.raw_llm_temperature is not None else self._defaults["llm_temperature"]

    @property
    def llm_top_p(self) -> float:
        return self.raw_llm_top_p if self.raw_llm_top_p is not None else self._defaults["llm_top_p"]

    @property
    def llm_max_tokens(self) -> int:
        return self.raw_llm_max_tokens or self._defaults["llm_max_tokens"]

    @property
    def embedding_provider(self) -> str:
        return (self.raw_embedding_provider or self._defaults["embedding_provider"]).lower()

    @property
    def embedding_model(self) -> str:
        return self.raw_embedding_model or self._defaults["embedding_model"]

    @property
    def embedding_dimension(self) -> int:
        return self.raw_embedding_dimension or self._defaults["embedding_dimension"]

    @property
    def caption_provider(self) -> str:
        return (self.raw_caption_provider or self._defaults["caption_provider"]).lower()

    @property
    def caption_model(self) -> str:
        return self.raw_caption_model or self._defaults["caption_model"]

    @property
    def transcription_provider(self) -> str:
        return (self.raw_transcription_provider or self._defaults["transcription_provider"]).lower()

    @property
    def whisper_model(self) -> str:
        return self.raw_whisper_model or self._defaults["whisper_model"]

    @property
    def active_api_key(self) -> str:
        if self.llm_provider == "nvidia":
            return self.nvidia_api_key or ""
        return self.openai_api_key or ""

    @property
    def system_prompt(self) -> str:
        return PROMPT_PROFILES.get(self.domain_profile, PROMPT_PROFILES["general"])["system"]

    @property
    def caption_prompt(self) -> str:
        return PROMPT_PROFILES.get(self.domain_profile, PROMPT_PROFILES["general"])["caption"]

    def validate_keys(self) -> list[str]:
        warnings = []
        if self.llm_provider == "nvidia" and not self.nvidia_api_key:
            warnings.append("NVIDIA_API_KEY is not set")
        if self.llm_provider == "openai" and not self.openai_api_key:
            warnings.append("OPENAI_API_KEY is not set")
        if self.embedding_provider == "openai" and not self.openai_api_key:
            warnings.append("OPENAI_API_KEY is required for OpenAI embeddings")
        if self.enable_captions and self.caption_provider == "openai" and not self.openai_api_key:
            warnings.append("OPENAI_API_KEY is required for OpenAI vision captions")
        if self.transcription_provider == "openai" and not self.openai_api_key:
            warnings.append("OPENAI_API_KEY is required for OpenAI Whisper transcription")
        if not self.pinecone_api_key:
            warnings.append("PINECONE_API_KEY is not set")
        return warnings

    def validate(self) -> list[str]:
        """Backward-compatible project validation helper used by tests/CLI."""
        return self.validate_keys()


# Module-level singleton
cfg = Config()

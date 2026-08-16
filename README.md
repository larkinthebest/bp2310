# bp2310 — Multimodal RAG Chat

A minimal ChatGPT/Gemini-style multimodal RAG app for text, PDF, audio, video, and images.

Default setup now avoids OpenAI billing:

- LLM: `z-ai/glm-5.2` through NVIDIA API (`langchain_nvidia_ai_endpoints.ChatNVIDIA`)
- Text/audio embeddings: local SentenceTransformers model `intfloat/multilingual-e5-large`
- Video frame search: local CLIP
- Audio transcription: local Whisper
- Image/video captions: disabled by default because OpenAI Vision is paid

## Cost note

OpenAI API embeddings are paid per token. If you do not have OpenAI API credits, keep:

```env
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=intfloat/multilingual-e5-large
EMBEDDING_DIMENSION=1024
```

Good free/local embedding alternatives:

| Model | Dimension | Notes |
|---|---:|---|
| `intfloat/multilingual-e5-large` | 1024 | Strong multilingual quality, good default for Russian/English RAG |
| `BAAI/bge-m3` | 1024 | Very strong multilingual retrieval, heavier |
| `intfloat/multilingual-e5-base` | 768 | Faster/lighter than large |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Very fast/light, lower quality, mostly English |

Important: Pinecone index dimension must match the embedding model. If you switch from OpenAI `text-embedding-3-small` (1536) to local E5 large (1024), create a new Pinecone text index or delete/recreate the old one.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Environment Variables

Create `.env`:

```env
# Required
NVIDIA_API_KEY=nvapi-...
PINECONE_API_KEY=pcsk_...

# Main LLM through NVIDIA API
LLM_PROVIDER=nvidia
LLM_MODEL=z-ai/glm-5.2
LLM_TEMPERATURE=0.2
LLM_TOP_P=0.9
LLM_MAX_TOKENS=4096

# Free local embeddings. Pinecone text index dimension must be 1024.
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=intfloat/multilingual-e5-large
EMBEDDING_DIMENSION=1024

# Optional paid OpenAI fallback only if you later add credits
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...
# EMBEDDING_PROVIDER=openai
# EMBEDDING_MODEL=text-embedding-3-small
# EMBEDDING_DIMENSION=1536

# Pinecone
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
PINECONE_INDEX_TEXT=multimodal-rag-text-e5-large
PINECONE_INDEX_AUDIO=multimodal-rag-audio
PINECONE_INDEX_VIDEO=multimodal-rag-video

# Ingestion
MAX_INGEST_WORKERS=2
VIDEO_FRAME_INTERVAL_SECONDS=3
VIDEO_MAX_FRAMES=80
VIDEO_FRAME_WORKERS=4
VIDEO_EMBEDDING_BATCH_SIZE=8
VECTOR_UPSERT_BATCH_SIZE=400
MAX_UPLOAD_MB=512

# Avoid paid OpenAI vision by default
ENABLE_CAPTIONS=false
CAPTION_PROVIDER=none
CAPTION_MAX_TOKENS=500

# Local Whisper transcription
TRANSCRIPTION_PROVIDER=local
WHISPER_MODEL=base
TRANSCRIPT_SEGMENT_SECONDS=45

# Text chunking
TEXT_CHUNK_SIZE=1000
TEXT_CHUNK_OVERLAP=200

# Retrieval / RAG quality
VIDEO_TOP_K=20
TEXT_TOP_K=5
RETRIEVAL_CANDIDATE_MULTIPLIER=4
USE_QUERY_EXPANSION=true
USE_MMR_RETRIEVAL=true
MAX_CONTEXT_CHARS=12000

DOMAIN_PROFILE=sports
```

## Running

```bash
python app.py
# Open http://localhost:8000
```

The development server binds to `127.0.0.1` by default, so the address printed in
the terminal is safe to open directly. Do not open `http://0.0.0.0:8000` in the
browser: `0.0.0.0` is a listen address, not a browser destination.

For Docker, WSL, or access from another device, override the bind address:

```powershell
$env:APP_HOST = "0.0.0.0"
$env:APP_PORT = "8000"
python app.py
```

Then open `http://localhost:8000` on the same machine, or use the machine's LAN
IP address from another device.

## How it works

1. Upload files in the web UI.
2. Text is chunked and embedded locally.
3. Audio is transcribed with local Whisper and embedded locally.
4. Video frames are embedded with local CLIP.
5. Pinecone stores text/audio/video vectors.
6. Retrieval uses query expansion, MMR, reranking fallback, and source/frame evidence.
7. GLM-5.2 via NVIDIA API generates the final answer.

## Notes

- First local embedding run downloads the SentenceTransformers model.
- First local Whisper run downloads the selected Whisper model.
- Local embeddings are free after download but use CPU/RAM/GPU locally.
- Pinecone usage may still be limited by your Pinecone plan.

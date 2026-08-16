"""
FastAPI web application — Sports AI Commentator.

Architecture:
  - All heavy work (pipeline.query, ingestion) runs in threadpool via asyncio.to_thread.
  - CLIP model is loaded once at startup via the shared CLIPManager singleton.
  - MultimodalLoader is created once at startup and reused (not per-upload).
  - Frame extraction is cached in-memory.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import mimetypes
import os
import subprocess
import uuid
import threading
import time
import sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from moviepy.editor import VideoFileClip
from PIL import Image

from src.config import cfg
from src.ingestion.multimodal_loader import MultimodalLoader
from src.rag.pipeline import RAGPipeline
from src.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

# ── Global State ──────────────────────────────────────────────────

DATA_DIR = cfg.data_dir
DB_FILE = cfg.db_file
ALLOWED_UPLOAD_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm",
    ".pdf", ".txt", ".docx", ".md",
    ".mp3", ".wav", ".m4a",
    ".png", ".jpg", ".jpeg",
}
MAX_UPLOAD_BYTES = cfg.max_upload_mb * 1024 * 1024
_ingestion_lock = threading.Lock()
_playback_cache_lock = threading.Lock()


def get_server_bind() -> tuple[str, int]:
    """Return the local development bind address from environment settings."""
    host = os.getenv("APP_HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.getenv("APP_PORT", "8000").strip() or "8000"
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("APP_PORT must be an integer between 1 and 65535") from exc
    if not 1 <= port <= 65535:
        raise ValueError("APP_PORT must be an integer between 1 and 65535")
    return host, port


def sanitize_filename(filename: str) -> str:
    """Return a safe plain filename or raise ValueError."""
    name = (filename or "").strip()
    if not name or name in {".", ".."}:
        raise ValueError("Empty filename")
    if name != os.path.basename(name) or "/" in name or "\\" in name:
        raise ValueError("Path traversal is not allowed")
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {ext or '<none>'}")
    return name


def data_path_for(filename: str) -> str:
    safe = sanitize_filename(filename)
    root = os.path.abspath(DATA_DIR)
    candidate = os.path.abspath(os.path.join(root, safe))
    if os.path.commonpath([root, candidate]) != root:
        raise ValueError("Path escapes data directory")
    return candidate


def playback_cache_path(filename: str) -> str:
    """Return a stable cache path without exposing the original filename."""
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()
    return os.path.join(DATA_DIR, ".playback-cache", f"{digest}.mp4")


def prepare_playback_video(source_path: str, filename: str) -> str:
    """Create a seek-friendly MP4 proxy with stream copy and no quality loss."""
    if Path(filename).suffix.lower() != ".mp4":
        return source_path

    cache_path = playback_cache_path(filename)

    def cache_is_fresh() -> bool:
        return (
            os.path.exists(cache_path)
            and os.path.getsize(cache_path) > 0
            and os.path.getmtime(cache_path) >= os.path.getmtime(source_path)
        )

    if cache_is_fresh():
        return cache_path

    with _playback_cache_lock:
        if cache_is_fresh():
            return cache_path

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        temp_path = f"{cache_path}.{uuid.uuid4().hex}.tmp.mp4"
        try:
            import imageio_ffmpeg

            command = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                source_path,
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-map_metadata",
                "0",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                temp_path,
            ]
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            os.replace(temp_path, cache_path)
            logger.info("Prepared seekable playback cache for %s", filename)
            return cache_path
        except Exception:
            logger.warning(
                "Could not prepare playback cache for %s; serving the source file",
                filename,
                exc_info=True,
            )
            return source_path
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


def is_client_disconnect(context: dict) -> bool:
    """Return True for the harmless Windows reset raised after a client abort."""
    exc = context.get("exception")
    return isinstance(exc, ConnectionResetError) and (
        getattr(exc, "winerror", None) == 10054
        or getattr(exc, "errno", None) == 10054
    )


def classify_chat_exception(exc: Exception) -> tuple[str, int]:
    """Map backend/provider exceptions to a user-facing message and HTTP status."""
    message = str(exc)
    low = message.lower()
    provider = getattr(cfg, "llm_provider", "openai")

    if "401" in message or "authentication" in low or "api key" in low:
        if "openai" in low:
            return "OpenAI authentication failed. Check OPENAI_API_KEY and account access.", 401
        if provider == "nvidia" or "nvidia" in low:
            return "NVIDIA API authentication failed. Check NVIDIA_API_KEY in .env and model access.", 401
        return "OpenAI authentication failed. Check OPENAI_API_KEY and account access.", 401

    nvidia_model_retired = (
        provider == "nvidia"
        and (
            "reached its end of life" in low
            or (
                "[410]" in low
                and "model" in low
                and ("no longer available" in low or "gone" in low)
            )
        )
    )
    if nvidia_model_retired:
        return (
            "The configured NVIDIA model is no longer available. "
            "Set LLM_MODEL to an active NVIDIA model and restart the server.",
            503,
        )

    nvidia_transient = (
        provider == "nvidia"
        and (
            "failed to generate completions" in low
            or "dynamo/backend/generate" in low
            or "instance_id" in low
            or "internal server error" in low
            or "resourceexhausted" in low
            or "all workers are busy" in low
            or "please retry later" in low
            or "service unavailable" in low
            or "[503]" in low
        )
    )
    if nvidia_transient:
        busy = "resourceexhausted" in low or "all workers are busy" in low
        detail = "all workers are busy" if busy else "a temporary provider error occurred"
        return (
            f"NVIDIA AI endpoint temporary error: {detail}. "
            "Retry the same question in a few seconds; if it repeats, switch LLM_PROVIDER/model.",
            503,
        )

    if "pinecone" in low:
        return "Vector database request failed. Check Pinecone keys/indexes.", 502

    return "Analysis failed while contacting the AI/RAG services. See server logs for details.", 502


# ── Dependency Injection Providers ────────────────────────────────

@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    logger.info("Initializing Vector Store…")
    return VectorStore()

@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    logger.info("Initializing RAG Pipeline…")
    vs = get_vector_store()
    return RAGPipeline(vs)

@lru_cache(maxsize=1)
def get_loader() -> MultimodalLoader:
    logger.info("Initializing Multimodal Loader…")
    return MultimodalLoader()


# ── Tracking helpers (SQLite) ─────────────────────────────────────

class ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        result = super().__exit__(exc_type, exc_value, traceback)
        self.close()
        return result


def get_db_connection():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False, factory=ClosingConnection)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS processed_files (filename TEXT PRIMARY KEY, processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            sources_json TEXT NOT NULL DEFAULT '[]',
            frames_json TEXT NOT NULL DEFAULT '[]',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(chat_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        )
        """
    )
    return conn


def _now_touch_chat(conn: sqlite3.Connection, chat_id: str) -> None:
    conn.execute("UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (chat_id,))


def create_chat_session(title: str | None = None) -> dict:
    chat_id = str(uuid.uuid4())
    clean_title = (title or "New chat").strip()[:120] or "New chat"
    with get_db_connection() as conn:
        conn.execute("INSERT INTO chat_sessions (id, title) VALUES (?, ?)", (chat_id, clean_title))
        conn.commit()
    return {"id": chat_id, "title": clean_title}


def add_chat_message(chat_id: str, role: str, content: str, sources=None, frames=None) -> dict:
    if role not in {"user", "assistant"}:
        raise ValueError("Invalid message role")
    message_id = str(uuid.uuid4())
    with get_db_connection() as conn:
        exists = conn.execute("SELECT 1 FROM chat_sessions WHERE id = ?", (chat_id,)).fetchone()
        if not exists:
            raise KeyError("Chat not found")
        conn.execute(
            """
            INSERT INTO chat_messages (id, chat_id, role, content, sources_json, frames_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                chat_id,
                role,
                content,
                json.dumps(sources or [], ensure_ascii=False),
                json.dumps(frames or [], ensure_ascii=False),
            ),
        )
        _now_touch_chat(conn, chat_id)
        conn.commit()
    return {"id": message_id, "chat_id": chat_id, "role": role, "content": content, "sources": sources or [], "frames": frames or []}


def get_chat_messages(chat_id: str) -> list[dict]:
    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, sources_json, frames_json, created_at
            FROM chat_messages WHERE chat_id = ? ORDER BY created_at ASC, rowid ASC
            """,
            (chat_id,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources_json"] or "[]"),
            "frames": json.loads(row["frames_json"] or "[]"),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_chat_session(chat_id: str) -> dict | None:
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM chat_sessions WHERE id = ?",
            (chat_id,),
        ).fetchone()
    if not row:
        return None
    return {"id": row["id"], "title": row["title"], "created_at": row["created_at"], "updated_at": row["updated_at"]}


def list_chat_sessions() -> list[dict]:
    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.created_at, s.updated_at,
                   (SELECT content FROM chat_messages m WHERE m.chat_id = s.id ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1) AS preview
            FROM chat_sessions s
            ORDER BY s.updated_at DESC, s.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]

def load_processed_files() -> set:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT filename FROM processed_files")
        return {row[0] for row in cursor.fetchall()}

def save_processed_file(filename: str):
    with get_db_connection() as conn:
        conn.execute("INSERT OR IGNORE INTO processed_files (filename) VALUES (?)", (filename,))
        conn.commit()

def remove_processed_file(filename: str):
    with get_db_connection() as conn:
        conn.execute("DELETE FROM processed_files WHERE filename = ?", (filename,))
        conn.commit()


# ── Frame extraction (with functools LRU cache) ──────────────────

@lru_cache(maxsize=200)
def extract_frame_base64(video_path: str, timestamp: float) -> str | None:
    video = None
    try:
        video = VideoFileClip(video_path)
        frame = video.get_frame(min(timestamp, video.duration - 0.1))
        img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=80)
        result = base64.b64encode(buf.getvalue()).decode("utf-8")
        return result
    except Exception as e:
        logger.warning("Frame extraction failed at %.1fs in %s: %s", timestamp, video_path, e)
        return None
    finally:
        if video:
            video.close()


# ── Ingestion ─────────────────────────────────────────────────────

ingestion_status = {
    "running": False,
    "progress": "",
    "completed": 0,
    "total": 0,
    "percent": 0,
    "current": None,
    "results": None,
}


def set_ingestion_status(**updates) -> None:
    with _ingestion_lock:
        ingestion_status.update(updates)


def _process_single_file(ldr: MultimodalLoader, vs: VectorStore, data_dir: str, filename: str):
    file_path = os.path.join(data_dir, filename)
    try:
        documents = ldr.load_file(file_path)
        if documents:
            vs.replace_source(file_path, documents)
            save_processed_file(filename)
            return filename, True, None
        return filename, True, "No documents extracted"
    except Exception as e:
        logger.error("Ingestion failed for %s: %s", filename, e)
        return filename, False, str(e)


def _run_ingestion_for_files(files_to_process: list[str], loader: MultimodalLoader, vector_store: VectorStore):
    global ingestion_status
    with _ingestion_lock:
        ingestion_status = {
            "running": True,
            "progress": "Preparing files…",
            "completed": 0,
            "total": len(files_to_process),
            "percent": 0,
            "current": None,
            "results": None,
        }

    if not files_to_process:
        with _ingestion_lock:
            ingestion_status = {
                "running": False,
                "progress": "No files to process",
                "completed": 0,
                "total": 0,
                "percent": 0,
                "current": None,
                "results": {"total": 0, "succeeded": 0, "failed": 0, "errors": []},
            }
        return

    max_workers = cfg.max_ingest_workers
    set_ingestion_status(progress=f"Indexing {len(files_to_process)} file(s)…")

    start = time.time()
    succeeded = failed = 0
    errors: list[dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_process_single_file, loader, vector_store, DATA_DIR, fn): fn
            for fn in files_to_process
        }
        for future in as_completed(futures):
            filename, ok, error = future.result()
            if ok:
                succeeded += 1
            else:
                failed += 1
                errors.append({"file": filename, "error": error or "Unknown error"})
            completed = succeeded + failed
            set_ingestion_status(
                progress=f"Indexed {completed} of {len(files_to_process)}",
                completed=completed,
                percent=round((completed / len(files_to_process)) * 100),
                current=filename,
            )

    elapsed = time.time() - start
    with _ingestion_lock:
        ingestion_status = {
            "running": False,
            "progress": f"Done in {elapsed:.1f}s",
            "completed": len(files_to_process),
            "total": len(files_to_process),
            "percent": 100,
            "current": None,
            "results": {
                "total": len(files_to_process),
                "succeeded": succeeded,
                "failed": failed,
                "errors": errors,
                "elapsed_seconds": round(elapsed, 2),
            },
        }


def run_ingestion(loader: MultimodalLoader, vector_store: VectorStore):
    os.makedirs(DATA_DIR, exist_ok=True)
    all_files = [f for f in os.listdir(DATA_DIR) if os.path.isfile(os.path.join(DATA_DIR, f))]
    processed = load_processed_files()
    _run_ingestion_for_files([f for f in all_files if f not in processed], loader, vector_store)


# ── FastAPI app ───────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    loop = asyncio.get_running_loop()
    previous_exception_handler = loop.get_exception_handler()

    def handle_loop_exception(event_loop, context):
        if is_client_disconnect(context):
            logger.debug("Media client closed a range request early")
            return
        if previous_exception_handler is not None:
            previous_exception_handler(event_loop, context)
            return
        event_loop.default_exception_handler(context)

    loop.set_exception_handler(handle_loop_exception)
    # Keep startup lightweight. Heavy services (Pinecone, CLIP, GPT clients)
    # are initialized lazily on the first endpoint that needs them.
    logger.info("Server ready!")
    try:
        yield
    finally:
        loop.set_exception_handler(previous_exception_handler)


app = FastAPI(title="Multimodal RAG AI", lifespan=lifespan)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Request / Response models ─────────────────────────────────────

class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    chat_id: str | None = None
    question: str
    selected_files: list[str] | None = None
    history: list[HistoryMessage] | None = None


class FrameInfo(BaseModel):
    timestamp: float
    source: str
    caption: str
    image_base64: str | None


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    frames: list[FrameInfo]
    chat_id: str | None = None


class ChatSessionCreate(BaseModel):
    title: str | None = None


class ChatMessageCreate(BaseModel):
    role: str
    content: str
    sources: list[str] | None = None
    frames: list[FrameInfo] | None = None


# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/api/chats")
async def chats_list():
    return JSONResponse({"chats": list_chat_sessions()})


@app.post("/api/chats")
async def chats_create(req: ChatSessionCreate):
    return JSONResponse(create_chat_session(req.title))


@app.get("/api/chats/{chat_id}")
async def chats_get(chat_id: str):
    chat = get_chat_session(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    chat["messages"] = get_chat_messages(chat_id)
    return JSONResponse(chat)


@app.post("/api/chats/{chat_id}/messages")
async def chats_add_message(chat_id: str, req: ChatMessageCreate):
    try:
        frames = [f.model_dump() for f in req.frames] if req.frames else []
        msg = add_chat_message(chat_id, req.role, req.content, req.sources or [], frames)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Chat not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(msg)


@app.delete("/api/chats/{chat_id}")
async def chats_delete(chat_id: str):
    with get_db_connection() as conn:
        conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))
        cur = conn.execute("DELETE FROM chat_sessions WHERE id = ?", (chat_id,))
        conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Chat not found")
    return JSONResponse({"status": "deleted", "id": chat_id})


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    chat_id = req.chat_id
    if chat_id and not get_chat_session(chat_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    if req.selected_files == []:
        return JSONResponse(
            {
                "answer": "Select at least one indexed source before asking a question.",
                "sources": [],
                "frames": [],
                "chat_id": chat_id,
                "error": "no_sources_selected",
            },
            status_code=400,
        )

    history = None
    if chat_id:
        history = [
            {"role": m["role"], "content": m["content"], "sources": m.get("sources", []), "frames": m.get("frames", [])}
            for m in get_chat_messages(chat_id)
        ]
    elif req.history:
        history = [{"role": m.role, "content": m.content} for m in req.history]

    source_filter = req.selected_files
    if chat_id:
        add_chat_message(chat_id, "user", req.question)

    try:
        # Run blocking pipeline in threadpool
        result = await asyncio.to_thread(
            pipeline.query,
            req.question,
            None,   # feedback
            True,   # use_reranking
            source_filter,
            history,
        )
    except Exception as exc:
        logger.exception("/api/chat failed")
        message = str(exc)
        user_message, status = classify_chat_exception(exc)
        return JSONResponse(
            {"answer": user_message, "sources": [], "frames": [], "chat_id": chat_id, "error": message},
            status_code=status,
        )

    # Build frame thumbnails
    frames: list[FrameInfo] = []
    seen: set[str] = set()
    for match in result.video_matches:
        meta = match["metadata"]
        source = meta.get("source", "")
        timestamp = meta.get("timestamp", 0)
        caption = meta.get("caption", "")
        key = f"{source}:{timestamp}"
        if key in seen:
            continue
        seen.add(key)

        video_path = source
        if not os.path.isabs(video_path):
            video_path = os.path.join(DATA_DIR, os.path.basename(video_path))

        img_b64 = extract_frame_base64(video_path, timestamp) if os.path.exists(video_path) else None
        frames.append(FrameInfo(
            timestamp=timestamp,
            source=os.path.basename(source),
            caption=caption,
            image_base64=img_b64,
        ))

    frames = frames[:8]
    if chat_id:
        add_chat_message(
            chat_id,
            "assistant",
            result.answer,
            result.sources,
            [frame.model_dump() for frame in frames],
        )
    return ChatResponse(answer=result.answer, sources=result.sources, frames=frames, chat_id=chat_id)


@app.post("/api/upload")
async def upload_files(
    files: list[UploadFile] = File(...),
    loader: MultimodalLoader = Depends(get_loader),
    vector_store: VectorStore = Depends(get_vector_store)
):
    if ingestion_status["running"]:
        return JSONResponse({"status": "already_running", "progress": ingestion_status["progress"]}, status_code=409)

    os.makedirs(DATA_DIR, exist_ok=True)
    saved_names = []
    for f in files:
        try:
            safe_name = sanitize_filename(f.filename or "")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        dest = data_path_for(safe_name)
        written = 0
        try:
            with open(dest, "wb") as out:
                while chunk := await f.read(1024 * 1024):
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail=f"File too large: {safe_name}")
                    out.write(chunk)
        except Exception:
            if os.path.exists(dest):
                os.remove(dest)
            raise
        saved_names.append(safe_name)

    # Re-index uploads even when the filename already exists. The replacement
    # path deletes old vectors first, preventing stale frames after a re-upload.
    to_ingest = list(dict.fromkeys(saved_names))
    if to_ingest:
        thread = threading.Thread(target=_run_ingestion_for_files, args=(to_ingest, loader, vector_store), daemon=True)
        thread.start()

    return JSONResponse({"status": "started", "uploaded": saved_names, "ingesting": to_ingest})


@app.post("/api/ingest")
async def ingest(
    loader: MultimodalLoader = Depends(get_loader),
    vector_store: VectorStore = Depends(get_vector_store)
):
    if ingestion_status["running"]:
        return JSONResponse({"status": "already_running", "progress": ingestion_status["progress"]})
    thread = threading.Thread(target=run_ingestion, args=(loader, vector_store), daemon=True)
    thread.start()
    return JSONResponse({"status": "started"})


@app.get("/api/ingest/status")
async def ingest_status_ep():
    with _ingestion_lock:
        snapshot = dict(ingestion_status)
    return JSONResponse(snapshot)


@app.get("/api/files")
async def list_files():
    if not os.path.exists(DATA_DIR):
        return JSONResponse({"files": []})
    processed = load_processed_files()
    files = []
    for f in os.listdir(DATA_DIR):
        if os.path.isfile(os.path.join(DATA_DIR, f)):
            files.append({"name": f, "processed": f in processed})
    return JSONResponse({"files": files})


@app.delete("/api/files/{filename}")
async def delete_file(
    filename: str,
    vector_store: VectorStore = Depends(get_vector_store),
):
    try:
        safe_name = sanitize_filename(filename)
        file_path = data_path_for(safe_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        await asyncio.to_thread(vector_store.delete_source, file_path)
    except Exception as exc:
        logger.exception("Vector cleanup failed for %s", safe_name)
        raise HTTPException(
            status_code=502,
            detail="Could not remove indexed data; the source file was kept.",
        ) from exc
    if os.path.exists(file_path):
        os.remove(file_path)
    cached_video_path = playback_cache_path(safe_name)
    if os.path.exists(cached_video_path):
        os.remove(cached_video_path)
    remove_processed_file(safe_name)
    return JSONResponse({"status": "deleted", "filename": safe_name})


@app.get("/api/video/{filename}")
async def serve_video(filename: str):
    try:
        safe_name = sanitize_filename(filename)
        video_path = data_path_for(safe_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not os.path.exists(video_path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    playback_path = await asyncio.to_thread(
        prepare_playback_video,
        video_path,
        safe_name,
    )
    media_type = mimetypes.guess_type(playback_path)[0] or "application/octet-stream"
    return FileResponse(
        playback_path,
        media_type=media_type,
        headers={
            "Content-Disposition": "inline",
            "Cache-Control": "private, no-cache",
        },
    )


if __name__ == "__main__":
    import uvicorn

    server_host, server_port = get_server_bind()
    uvicorn.run("app:app", host=server_host, port=server_port, reload=False)

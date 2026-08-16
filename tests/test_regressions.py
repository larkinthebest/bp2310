"""Regression tests for API safety, RAG quality helpers, and video ingestion speed knobs."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestApiSafetyHelpers(unittest.TestCase):
    def test_server_bind_defaults_to_browser_safe_localhost(self):
        from unittest import mock
        import app as app_module

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APP_HOST", None)
            os.environ.pop("APP_PORT", None)
            self.assertEqual(app_module.get_server_bind(), ("127.0.0.1", 8000))

    def test_server_bind_can_be_overridden_for_containers(self):
        from unittest import mock
        import app as app_module

        with mock.patch.dict(
            os.environ,
            {"APP_HOST": "0.0.0.0", "APP_PORT": "8080"},
        ):
            self.assertEqual(app_module.get_server_bind(), ("0.0.0.0", 8080))

    def test_chat_endpoint_returns_structured_error(self):
        from fastapi.testclient import TestClient
        import app as app_module

        class BrokenPipeline:
            def query(self, *args, **kwargs):
                raise RuntimeError("OpenAI authentication failed: invalid API key")

        app_module.app.dependency_overrides[app_module.get_pipeline] = lambda: BrokenPipeline()
        try:
            client = TestClient(app_module.app)
            resp = client.post("/api/chat", json={"question": "hello", "selected_files": ["game.mp4"]})
            self.assertEqual(resp.status_code, 401)
            data = resp.json()
            self.assertIn("OpenAI authentication failed", data["answer"])
            self.assertEqual(data["sources"], [])
            self.assertEqual(data["frames"], [])
        finally:
            app_module.app.dependency_overrides.clear()

    def test_chat_endpoint_rejects_empty_source_selection(self):
        from fastapi.testclient import TestClient
        import app as app_module

        app_module.app.dependency_overrides[app_module.get_pipeline] = lambda: object()
        try:
            client = TestClient(app_module.app)
            resp = client.post("/api/chat", json={"question": "hello", "selected_files": []})
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()["error"], "no_sources_selected")
        finally:
            app_module.app.dependency_overrides.clear()

    def test_safe_filename_rejects_path_traversal(self):
        from app import sanitize_filename

        with self.assertRaises(ValueError):
            sanitize_filename("../secret.env")
        with self.assertRaises(ValueError):
            sanitize_filename("folder/secret.env")
        with self.assertRaises(ValueError):
            sanitize_filename("folder\\secret.env")

    def test_safe_filename_accepts_supported_file(self):
        from app import sanitize_filename

        self.assertEqual(sanitize_filename("Match Highlights 01.mp4"), "Match Highlights 01.mp4")

    def test_safe_filename_rejects_unsupported_extension(self):
        from app import sanitize_filename

        with self.assertRaises(ValueError):
            sanitize_filename("malware.exe")

    def test_video_endpoint_streams_ranges_inline(self):
        from fastapi.testclient import TestClient
        import tempfile
        from unittest import mock
        import app as app_module

        old_data_dir = app_module.DATA_DIR
        with tempfile.TemporaryDirectory() as tmp_dir:
            app_module.DATA_DIR = tmp_dir
            source_path = os.path.join(tmp_dir, "match.mp4")
            with open(source_path, "wb") as source:
                source.write(b"0123456789")
            try:
                with mock.patch.object(
                    app_module,
                    "prepare_playback_video",
                    return_value=source_path,
                ):
                    response = TestClient(app_module.app).get(
                        "/api/video/match.mp4",
                        headers={"Range": "bytes=2-5"},
                    )
                self.assertEqual(response.status_code, 206)
                self.assertEqual(response.content, b"2345")
                self.assertEqual(response.headers["accept-ranges"], "bytes")
                self.assertEqual(response.headers["content-range"], "bytes 2-5/10")
                self.assertEqual(response.headers["content-disposition"], "inline")
                self.assertEqual(response.headers["cache-control"], "private, no-cache")
            finally:
                app_module.DATA_DIR = old_data_dir

    def test_playback_cache_reuses_a_fresh_proxy(self):
        import tempfile
        from unittest import mock
        import app as app_module

        old_data_dir = app_module.DATA_DIR
        with tempfile.TemporaryDirectory() as tmp_dir:
            app_module.DATA_DIR = tmp_dir
            source_path = os.path.join(tmp_dir, "match.mp4")
            with open(source_path, "wb") as source:
                source.write(b"source")
            cache_path = app_module.playback_cache_path("match.mp4")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "wb") as cached:
                cached.write(b"seekable")
            source_mtime = os.path.getmtime(source_path)
            os.utime(cache_path, (source_mtime + 1, source_mtime + 1))
            try:
                with mock.patch.object(app_module.subprocess, "run") as run:
                    result = app_module.prepare_playback_video(source_path, "match.mp4")
                self.assertEqual(result, cache_path)
                run.assert_not_called()
            finally:
                app_module.DATA_DIR = old_data_dir

    def test_windows_client_disconnect_is_recognized(self):
        from app import is_client_disconnect

        self.assertTrue(
            is_client_disconnect(
                {"exception": ConnectionResetError(10054, "remote host closed connection")}
            )
        )
        self.assertFalse(is_client_disconnect({"exception": RuntimeError("unexpected")}))

    def test_delete_file_removes_vectors_before_source_file(self):
        from fastapi.testclient import TestClient
        import tempfile
        import app as app_module

        class FakeVectorStore:
            def __init__(self):
                self.deleted = []

            def delete_source(self, source):
                self.deleted.append(source)

        fake_store = FakeVectorStore()
        old_data_dir = app_module.DATA_DIR
        old_db_file = app_module.DB_FILE
        with tempfile.TemporaryDirectory() as tmp_dir:
            app_module.DATA_DIR = tmp_dir
            app_module.DB_FILE = os.path.join(tmp_dir, "test.sqlite3")
            app_module.get_db_connection().close()
            source_path = os.path.join(tmp_dir, "match.mp4")
            with open(source_path, "wb") as source:
                source.write(b"video")
            app_module.app.dependency_overrides[app_module.get_vector_store] = lambda: fake_store
            try:
                response = TestClient(app_module.app).delete("/api/files/match.mp4")
                self.assertEqual(response.status_code, 200)
                self.assertFalse(os.path.exists(source_path))
                self.assertEqual(fake_store.deleted, [source_path])
            finally:
                app_module.app.dependency_overrides.clear()
                app_module.DATA_DIR = old_data_dir
                app_module.DB_FILE = old_db_file


class TestChatPersistence(unittest.TestCase):
    def setUp(self):
        import tempfile
        import app as app_module

        self.tmp = tempfile.NamedTemporaryFile(delete=False)
        self.tmp.close()
        self.old_db = app_module.DB_FILE
        app_module.DB_FILE = self.tmp.name
        self.app_module = app_module

    def tearDown(self):
        self.app_module.DB_FILE = self.old_db
        try:
            os.unlink(self.tmp.name)
        except FileNotFoundError:
            pass

    def test_create_session_add_messages_and_reopen_history(self):
        from fastapi.testclient import TestClient

        client = TestClient(self.app_module.app)
        created = client.post("/api/chats", json={"title": "Lightning vs Panthers"})
        self.assertEqual(created.status_code, 200)
        chat_id = created.json()["id"]

        message_payload = {
            "role": "user",
            "content": "What were the key moments?",
            "sources": ["game.mp4"],
            "frames": [{"timestamp": 10, "source": "game.mp4", "caption": "shot", "image_base64": None}],
        }
        resp = client.post(f"/api/chats/{chat_id}/messages", json=message_payload)
        self.assertEqual(resp.status_code, 200)

        detail = client.get(f"/api/chats/{chat_id}")
        self.assertEqual(detail.status_code, 200)
        data = detail.json()
        self.assertEqual(data["id"], chat_id)
        self.assertEqual(data["title"], "Lightning vs Panthers")
        self.assertEqual(len(data["messages"]), 1)
        self.assertEqual(data["messages"][0]["content"], "What were the key moments?")
        self.assertEqual(data["messages"][0]["sources"], ["game.mp4"])

    def test_chat_endpoint_persists_user_and_assistant_messages(self):
        from fastapi.testclient import TestClient
        import app as app_module
        from src.rag.pipeline import QueryResult

        class FakePipeline:
            def query(self, question, feedback=None, use_reranking=True, source_filter=None, history=None):
                return QueryResult(
                    answer=f"Answer to {question}",
                    sources=["game.mp4"],
                    contexts=[],
                    video_matches=[],
                )

        app_module.app.dependency_overrides[app_module.get_pipeline] = lambda: FakePipeline()
        try:
            client = TestClient(app_module.app)
            created = client.post("/api/chats", json={"title": "Session"})
            chat_id = created.json()["id"]
            resp = client.post(
                "/api/chat",
                json={"chat_id": chat_id, "question": "hello", "selected_files": ["game.mp4"]},
            )
            self.assertEqual(resp.status_code, 200)
            detail = client.get(f"/api/chats/{chat_id}").json()
            roles = [m["role"] for m in detail["messages"]]
            self.assertEqual(roles, ["user", "assistant"])
            self.assertEqual(detail["messages"][1]["sources"], ["game.mp4"])
        finally:
            app_module.app.dependency_overrides.clear()


class TestClipManager(unittest.TestCase):
    def test_text_embedding_truncates_to_clip_token_limit(self):
        from src.models import CLIPManager

        manager = CLIPManager()
        manager._initialized = True
        manager._device = "cpu"
        calls = []

        class FakeInputs(dict):
            def to(self, device):
                self["device"] = device
                return self

        class FakeTokenizer:
            model_max_length = 77

        class FakeProcessor:
            tokenizer = FakeTokenizer()

            def __call__(self, **kwargs):
                calls.append(kwargs)
                return FakeInputs(input_ids="fake")

        class FakeArray:
            def __getitem__(self, index):
                return self

            def tolist(self):
                return [0.1, 0.2, 0.3]

        class FakeFeatures:
            def norm(self, p, dim, keepdim):
                return 1

            def __truediv__(self, other):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return FakeArray()

        class FakeModel:
            def get_text_features(self, **kwargs):
                return FakeFeatures()

        old_processor = manager._processor
        old_model = manager._model
        old_device = manager._device
        try:
            manager._processor = FakeProcessor()
            manager._model = FakeModel()
            manager._device = "cpu"
            manager.get_text_embedding("word " * 200)
        finally:
            manager._processor = old_processor
            manager._model = old_model
            manager._device = old_device

        self.assertTrue(calls)
        self.assertTrue(calls[0]["truncation"])
        self.assertEqual(calls[0]["max_length"], 77)


class TestProviderErrorHandling(unittest.TestCase):
    def test_default_nvidia_model_is_current_glm_release(self):
        from src.config import PROVIDER_DEFAULTS

        self.assertEqual(PROVIDER_DEFAULTS["llm_model"], "z-ai/glm-5.2")
        self.assertEqual(PROVIDER_DEFAULTS["eval_model"], "z-ai/glm-5.2")

    def test_nvidia_retired_model_has_actionable_error(self):
        from app import classify_chat_exception

        msg = (
            "[410] Gone\n"
            "The model 'z-ai/glm-5.1' has reached its end of life "
            "and is no longer available."
        )
        user_message, status = classify_chat_exception(Exception(msg))

        self.assertEqual(status, 503)
        self.assertIn("no longer available", user_message.lower())
        self.assertIn("LLM_MODEL", user_message)

    def test_nvidia_transient_500_is_classified_as_retryable_service_error(self):
        from app import classify_chat_exception

        msg = (
            "[500] Failed to generate completions: instance_id=7587895732362779962 "
            "not found for endpoint dynamo/backend/generate"
        )
        user_message, status = classify_chat_exception(Exception(msg))
        self.assertEqual(status, 503)
        self.assertIn("NVIDIA", user_message)
        self.assertIn("temporary", user_message.lower())

    def test_nvidia_resource_exhausted_503_is_classified_as_retryable_service_error(self):
        from app import classify_chat_exception

        msg = "[503] ResourceExhausted: All workers are busy, please retry later"
        user_message, status = classify_chat_exception(Exception(msg))
        self.assertEqual(status, 503)
        self.assertIn("NVIDIA", user_message)
        self.assertIn("busy", user_message.lower())

    def test_generation_chain_retries_transient_provider_error(self):
        from src.rag.pipeline import RAGPipeline

        class FlakyChain:
            def __init__(self, error_message):
                self.calls = 0
                self.error_message = error_message

            def invoke(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise Exception(self.error_message)
                return "ok after retry"

        for error_message in [
            "[500] Failed to generate completions: instance_id=1 not found",
            "[503] ResourceExhausted: All workers are busy, please retry later",
        ]:
            chain = FlakyChain(error_message)
            result = RAGPipeline._invoke_generation_chain(chain, "question", [], attempts=2, delay_seconds=0)
            self.assertEqual(result, "ok after retry")
            self.assertEqual(chain.calls, 2)


class TestRagQualityHelpers(unittest.TestCase):
    def test_query_variants_expand_sports_intent(self):
        from src.rag.pipeline import RAGPipeline

        variants = RAGPipeline._build_query_variants("show key goal moments")
        joined = " ".join(variants).lower()
        self.assertIn("goal", joined)
        self.assertIn("score", joined)
        self.assertGreaterEqual(len(variants), 2)

    def test_visual_query_translates_common_russian_sports_intent(self):
        from src.rag.pipeline import RAGPipeline

        query = RAGPipeline._build_visual_query("Покажи сейв вратаря после удара")
        self.assertIn("goalkeeper save", query)
        self.assertNotIn("Покажи", query)

    def test_retrieval_question_uses_recent_followup_context(self):
        from src.rag.pipeline import RAGPipeline

        history = [
            {"role": "user", "content": "What were the key moments in Lightning vs Panthers?"},
            {"role": "assistant", "content": "Lightning scored at [Frame: 276s] and made it 3-0 at [Frame: 448s].", "sources": ["Panthers vs. Lightning.mp4"]},
        ]
        retrieval_question = RAGPipeline._build_retrieval_question("what happened next", history)
        self.assertIn("what happened next", retrieval_question)
        self.assertIn("Lightning vs Panthers", retrieval_question)
        self.assertIn("Frame: 448s", retrieval_question)

    def test_dedupe_documents_removes_duplicate_content(self):
        from langchain_core.documents import Document
        from src.rag.pipeline import RAGPipeline

        docs = [
            Document(page_content="Same tactical moment", metadata={"source": "a.pdf"}),
            Document(page_content="Same tactical moment", metadata={"source": "a.pdf"}),
            Document(page_content="Different moment", metadata={"source": "b.pdf"}),
        ]
        unique = RAGPipeline._dedupe_documents(docs)
        self.assertEqual(len(unique), 2)

    def test_reorder_context_keeps_high_priority_edges(self):
        from src.rag.pipeline import RAGPipeline

        parts = [f"part-{i}" for i in range(6)]
        reordered = RAGPipeline._reorder_for_lost_in_middle(parts)
        self.assertEqual(reordered[0], "part-0")
        self.assertEqual(reordered[-1], "part-1")
        self.assertNotEqual(reordered[1], "part-5")
        self.assertEqual(set(reordered), set(parts))

    def test_context_budget_keeps_a_truncated_first_evidence_block(self):
        from langchain_core.documents import Document
        from src.rag.pipeline import RAGPipeline

        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline._max_context_chars = 300
        context, _, truncated = pipeline._build_context(
            [Document(page_content="evidence " * 100, metadata={"source": "match.txt"})],
            [],
            [],
        )
        self.assertTrue(truncated)
        self.assertIn("Source: match.txt", context)
        self.assertIn("Context truncated", context)


class TestVideoSpeedHelpers(unittest.TestCase):
    def test_frame_times_are_capped(self):
        from src.ingestion.multimodal_loader import MultimodalLoader

        times = MultimodalLoader._select_frame_times(duration=120, interval=3, max_frames=10)
        self.assertLessEqual(len(times), 10)
        self.assertEqual(times[0], 0)
        self.assertLess(times[-1], 120)

    def test_local_transcript_is_split_into_timestamped_documents(self):
        from src.ingestion.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader.__new__(MultimodalLoader)
        loader._transcription_provider = "local"
        loader._transcribe_local_whisper_result = lambda _: {
            "text": "one two three",
            "segments": [
                {"start": 0, "end": 20, "text": "one"},
                {"start": 20, "end": 50, "text": "two"},
                {"start": 50, "end": 80, "text": "three"},
            ],
        }
        docs = loader._transcript_documents("audio.wav", "match.mp4", "video_audio")
        self.assertGreaterEqual(len(docs), 2)
        self.assertEqual(docs[0].metadata["timestamp"], 0.0)
        self.assertIn("end_timestamp", docs[0].metadata)

    def test_frame_embeddings_are_requested_in_batches(self):
        from unittest.mock import patch
        import numpy as np
        from src.ingestion.multimodal_loader import MultimodalLoader

        class FakeVideo:
            duration = 9

            @staticmethod
            def get_frame(_timestamp):
                return np.zeros((24, 24, 3), dtype=np.uint8)

        loader = MultimodalLoader.__new__(MultimodalLoader)
        loader._frame_interval = 3
        loader._video_max_frames = 10
        loader._video_embedding_batch_size = 2
        loader._video_frame_workers = 1
        loader._enable_captions = False
        loader._semantic_captions = lambda embeddings: ["local cue" for _ in embeddings]

        batch_sizes = []

        def fake_embeddings(images, batch_size=None):
            batch_sizes.append(len(images))
            return [[0.1, 0.2] for _ in images]

        with patch(
            "src.ingestion.multimodal_loader.clip_manager.get_image_embeddings",
            side_effect=fake_embeddings,
        ):
            docs = loader._extract_frames(FakeVideo(), "match.mp4")

        self.assertEqual(len(docs), 4)
        self.assertEqual(batch_sizes, [2, 2])


if __name__ == "__main__":
    unittest.main()

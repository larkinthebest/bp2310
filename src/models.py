"""
Shared model registry — lazy singleton CLIP model manager.

The previous module-level `clip_manager = CLIPManager()` eagerly loaded CLIP during
imports. That made FastAPI startup/tests slow and fragile. This version keeps the
same public API, but loads the model only on first embedding request.
"""

from __future__ import annotations

import logging
import threading
from typing import Sequence, Union

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

from src.config import cfg

logger = logging.getLogger(__name__)
_lock = threading.Lock()


class CLIPManager:
    """Process-wide lazy singleton that holds the CLIP model and processor."""

    _instance: "CLIPManager | None" = None

    def __new__(cls) -> "CLIPManager":
        if cls._instance is None:
            with _lock:
                if cls._instance is None:
                    obj = super().__new__(cls)
                    obj._initialized = False
                    obj._model = None
                    obj._processor = None
                    obj._device = None
                    obj._inference_lock = threading.Lock()
                    cls._instance = obj
        return cls._instance

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        with _lock:
            if self._initialized:
                return
            model_name = cfg.clip_model_name
            logger.info("Loading CLIP model '%s' …", model_name)
            self._model = CLIPModel.from_pretrained(model_name)
            # Avoid CLIPImageProcessorFast here: it requires torchvision, which is
            # not needed for this app and is often missing in Windows .venv setups.
            self._processor = CLIPProcessor.from_pretrained(model_name, use_fast=False)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device)  # type: ignore[union-attr,arg-type]
            self._model.eval()  # type: ignore[union-attr]
            logger.info("CLIP loaded on %s", self._device)
            self._initialized = True

    def get_image_embedding(self, image_input: Union[str, Image.Image]) -> list[float]:
        """Return a normalised CLIP embedding for an image path or PIL image."""
        return self.get_image_embeddings([image_input])[0]

    def get_image_embeddings(
        self,
        image_inputs: Sequence[Union[str, Image.Image]],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Return normalised CLIP embeddings using batched inference."""
        if not image_inputs:
            return []
        self._ensure_loaded()
        images: list[Image.Image] = []
        opened: list[Image.Image] = []
        try:
            for image_input in image_inputs:
                if isinstance(image_input, str):
                    image = Image.open(image_input).convert("RGB")
                    opened.append(image)
                    images.append(image)
                else:
                    images.append(image_input.convert("RGB"))

            size = max(1, batch_size or cfg.video_embedding_batch_size)
            vectors: list[list[float]] = []
            # Processor/model instances are shared by concurrent file-ingestion
            # workers. Serialise each batched forward pass instead of running many
            # single-frame forwards against the same model.
            with self._inference_lock:
                for start in range(0, len(images), size):
                    batch = images[start : start + size]
                    inputs = self._processor(
                        images=batch,
                        return_tensors="pt",
                        padding=True,
                    ).to(self._device)  # type: ignore[operator]
                    with torch.inference_mode():
                        features = self._model.get_image_features(**inputs)  # type: ignore[union-attr,operator]
                    features = features / features.norm(p=2, dim=-1, keepdim=True)
                    vectors.extend(features.cpu().numpy().tolist())
            return vectors
        finally:
            for image in opened:
                image.close()

    def get_text_embedding(self, text: str) -> list[float]:
        """Return a normalised CLIP text embedding for video retrieval."""
        return self.get_text_embeddings([text])[0]

    def get_text_embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        """Return normalised CLIP text embeddings in one forward pass."""
        if not texts:
            return []
        self._ensure_loaded()
        tokenizer = getattr(self._processor, "tokenizer", None)
        max_length = getattr(tokenizer, "model_max_length", None)
        if not isinstance(max_length, int) or max_length <= 0 or max_length > 10000:
            text_config = getattr(getattr(self._model, "config", None), "text_config", None)
            max_length = getattr(text_config, "max_position_embeddings", 77)

        inputs = self._processor(
            text=list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self._device)  # type: ignore[operator]
        with self._inference_lock, torch.inference_mode():
            features = self._model.get_text_features(**inputs)  # type: ignore[union-attr,operator]
        features = features / features.norm(p=2, dim=-1, keepdim=True)
        return features.cpu().numpy().tolist()


clip_manager = CLIPManager()

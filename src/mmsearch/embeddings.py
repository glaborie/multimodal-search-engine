"""Embedding backends.

Two model families, for two different jobs:

* **SigLIP2** — a dual-encoder with a *shared* text/image space. A text query
  and an image query are embedded by different towers but land in the same
  vector space, so one named vector field serves both cross-modal directions.
  This is what makes "search images with a sentence" work at all.

* **ColBERT** — a *late interaction* model. It produces one vector per token
  instead of one vector per document, and scores a document by MaxSim over
  token pairs. It is far more precise on long, multi-term queries, at a much
  higher storage and compute cost, which is why it lives in its own collection
  and is only used to rescore a candidate pool.

Both are wrapped so the rest of the engine never touches a model directly.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


def _resolve_device(preference: str) -> str:
    import torch

    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class SiglipEncoder:
    """Shared-space text/image encoder built on SigLIP2."""

    model_name: str = "google/siglip2-base-patch16-256"
    device: str = "auto"
    dtype: str = "float16"
    batch_size: int = 32

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.device = _resolve_device(self.device)
        # fp16 on CPU is not supported for most ops; fall back to fp32 there.
        if self.device == "cpu":
            self.dtype = "float32"

        self._dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[self.dtype]

        log.info("loading SigLIP2 %s on %s (%s)", self.model_name, self.device, self.dtype)
        self.processor = AutoProcessor.from_pretrained(self.model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(self.model_name, torch_dtype=self._dtype).to(
            self.device
        )
        self.model.eval()

    # -- encoding ----------------------------------------------------
    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Embed text into the shared space."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        torch = self._torch
        out: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start : start + self.batch_size])
            inputs = self.processor(
                text=chunk, return_tensors="pt", padding="max_length", truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = self.model.get_text_features(**inputs)
            out.append(_normalize(feats.float().cpu().numpy()))
        return np.concatenate(out, axis=0).astype(np.float32)

    def encode_images(self, images: Sequence) -> np.ndarray:
        """Embed PIL images into the shared space."""
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)

        torch = self._torch
        out: list[np.ndarray] = []
        for start in range(0, len(images), self.batch_size):
            chunk = list(images[start : start + self.batch_size])
            inputs = self.processor(images=chunk, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device, self._dtype)
            with torch.no_grad():
                feats = self.model.get_image_features(pixel_values=pixel_values)
            out.append(_normalize(feats.float().cpu().numpy()))
        return np.concatenate(out, axis=0).astype(np.float32)

    @property
    def dim(self) -> int:
        return int(self.model.config.text_config.hidden_size)


@dataclass
class ColBertEncoder:
    """Late-interaction encoder producing per-token vectors.

    Uses the FastEmbed ONNX runtime when available, because running the raw
    ColBERT checkpoint through transformers requires the query/passage
    asymmetry and projection layer to be reimplemented by hand — an easy place
    to silently get the wrong vectors.
    """

    model_name: str = "answerdotai/answerai-colbert-small-v1"

    def __post_init__(self) -> None:
        from fastembed import LateInteractionTextEmbedding

        log.info("loading late-interaction model %s", self.model_name)
        self._encoder = LateInteractionTextEmbedding(self.model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        """One matrix of token vectors per document."""
        if not texts:
            return []
        return [np.asarray(m, dtype=np.float32) for m in self._encoder.embed(list(texts))]

    def embed_query(self, text: str) -> np.ndarray:
        """One matrix of token vectors for the query.

        Queries use the model's query encoder (with its query-side projection
        and the [Q] marker token), which is *not* interchangeable with the
        document encoder.
        """
        return np.asarray(next(iter(self._encoder.query_embed([text]))), dtype=np.float32)

    @property
    def dim(self) -> int:
        return int(self._encoder.model.dim if hasattr(self._encoder, "model") else 96)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows so cosine similarity is a plain dot product."""
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms

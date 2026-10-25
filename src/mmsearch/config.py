"""Configuration for the multimodal search engine.

Every knob is an environment variable with a sane local default, so the stack
runs with no configuration file and can still be overridden in CI or Docker.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MM_", env_file=".env", extra="ignore")

    # --- Qdrant -------------------------------------------------------
    qdrant_url: str = "http://localhost:6340"
    qdrant_api_key: str | None = None
    qdrant_prefer_grpc: bool = False

    # --- Collections --------------------------------------------------
    dense_collection: str = "mm_assets"
    rerank_collection: str = "mm_rerank"

    # --- Embedding models --------------------------------------------
    # SigLIP2 places text and images in one shared space, which is what makes
    # cross-modal retrieval (text query -> image hit) possible.
    siglip_model: str = "google/siglip2-base-patch16-256"
    siglip_dim: int = 768
    siglip_batch_size: int = 32

    # Late-interaction model for the rerank stage.
    colbert_model: str = "answerdotai/answerai-colbert-small-v1"
    colbert_dim: int = 96

    device: str = "auto"
    dtype: str = "float16"

    # --- Search defaults ---------------------------------------------
    default_limit: int = 10
    # Candidate pool for the rerank stage. Deliberately far above the final
    # limit: reranking only reorders what it is given.
    rerank_candidate_limit: int = 100
    rrf_k: int = 2
    # Weighted-RRF weights for the two prefetches, in declaration order:
    # (lexical/BM25, dense/semantic).
    #
    # Tuned by sweep on Flickr8k and validated on a held-out half of the
    # golden set. The Qdrant default of equal weights (0.5/0.5) measured
    # *worse* than dense alone on this corpus, because the BM25 leg fires on
    # common words and drags the semantic ranking down. See README.
    rrf_weights: list[float] = Field(default_factory=lambda: [0.3, 0.7])
    # --- Data ----------------------------------------------------------
    dataset: str = "jxie/flickr8k"
    dataset_split: str = "test"
    max_assets: int = 2000

    # --- Storage -------------------------------------------------------
    # turbo16 is the right default for CLIP-family models: the 1.20 release
    # notes call out float16 as rounding poorly on embeddings with a few
    # large coordinates (CLIP and Cohere are named explicitly).
    dense_datatype: Literal["float32", "float16", "turbo16", "turbo8", "turbo4"] = "turbo16"
    enable_quantization: bool = False

    # --- Server -------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8100

    # --- Evaluation ---------------------------------------------------
    eval_k: list[int] = Field(default_factory=lambda: [1, 5, 10])

    # --- MLflow tracking ----------------------------------------------
    # Tracking is observability, not a dependency: if the server is
    # unreachable, searches still work (they are simply not traced).
    mlflow_enabled: bool = True
    # From the host this is http://localhost:5001; inside the compose
    # network the service is reachable as http://mlflow:5000.
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment: str = "multimodal-search"
    # Trace individual search requests. Off by default for bulk evaluation
    # runs, where one trace per query would drown the Traces tab.
    mlflow_trace_searches: bool = True

    @property
    def torch_dtype(self):
        import torch

        return {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[self.dtype]


@lru_cache
def get_settings() -> Settings:
    return Settings()

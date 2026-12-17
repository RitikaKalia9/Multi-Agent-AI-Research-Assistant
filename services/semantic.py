"""Sentence-embedding model (via FastEmbed) for semantic similarity.

The model is loaded lazily, once. If it cannot be loaded (package missing, no internet
for the first download), `get_encoder()` returns None and ranking falls back to TF-IDF
alone with a warning. Nothing is ever invented in its place.
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Iterable, Optional

import numpy as np

from config import settings

_lock = threading.Lock()
_state = {"model": None, "encoder": None, "error": ""}


class SentenceTransformerEncoder:
    """encode(texts) -> unit-length vectors, one row per text.

    Runs the sentence-transformers model through FastEmbed (ONNX Runtime), without PyTorch.
    """

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # heavy import, done lazily

        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name, threads=1)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        vectors = list(self.model.embed(list(texts), batch_size=8))  # small batches limit peak memory
        return unit_rows(np.asarray(vectors, dtype=float))


class GeminiEncoder:
    """Same interface, but Google's Gemini API does the work, so no model sits in memory."""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:batchEmbedContents"

    def __init__(self, api_key: str, model: str = "gemini-embedding-001"):
        self.api_key = api_key
        self.model_name = model

    def _post(self, texts):
        body = {"requests": [{"model": f"models/{self.model_name}",
                              "content": {"parts": [{"text": t}]},
                              "taskType": "SEMANTIC_SIMILARITY",
                              "outputDimensionality": 768} for t in texts]}
        request = urllib.request.Request(
            self.URL.format(self.model_name), data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
        for wait in (10, 30, None):  # free quota is per minute: wait and retry on 429
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    return json.load(response)["embeddings"]
            except urllib.error.HTTPError as e:
                if e.code != 429 or wait is None:
                    print(f"[SEMANTIC] Gemini API returned HTTP {e.code}")
                    raise
                time.sleep(wait)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        rows = []
        for start in range(0, len(texts), 50):
            rows.extend(item["values"] for item in self._post(texts[start:start + 50]))
        return unit_rows(np.asarray(rows, dtype=float))


def get_encoder() -> Optional[object]:
    """The shared encoder, or None when semantic scoring is off or unavailable."""
    if not settings.SEMANTIC_ENABLED:
        return None
    with _lock:
        if _state["model"] != settings.EMBEDDING_MODEL:  # first use, or the model changed
            _state.update(model=settings.EMBEDDING_MODEL, encoder=None, error="")
            try:
                print("[SEMANTIC] Using " + ("the Gemini API" if os.getenv("GEMINI_API_KEY", "").strip()
                                              else f"local model {settings.EMBEDDING_MODEL}"))
                key = os.getenv("GEMINI_API_KEY", "").strip()
                _state["encoder"] = (GeminiEncoder(key) if key
                                     else SentenceTransformerEncoder(settings.EMBEDDING_MODEL))
            except Exception as e:  # noqa: BLE001 - missing package, offline, bad name
                _state["error"] = f"{type(e).__name__}: {str(e)[:150]}"
                print(f"[SEMANTIC] Embedding model unavailable ({_state['error']})")
        return _state["encoder"]


def unavailable_reason() -> str:
    if not settings.SEMANTIC_ENABLED:
        return "disabled (SEMANTIC_ENABLED=0)"
    return _state["error"] or "no embedding model loaded"


def reset() -> None:
    """Forget the loaded model (used by tests)."""
    with _lock:
        _state.update(model=None, encoder=None, error="")


def paper_text(title: str, abstract: str) -> str:
    """Text embedded for a paper. Models read ~256 tokens, so long abstracts are cut."""
    return f"{title}. {abstract[:1500]}"


def unit_rows(matrix) -> np.ndarray:
    """Scale every row to length 1 (zero rows stay zero)."""
    m = np.asarray(matrix, dtype=float)
    if m.ndim == 1:
        m = m[None, :]
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def query_vector(vectors: np.ndarray, original_weight: float) -> np.ndarray:
    """Blend the topic vector (row 0) with the mean of the expansion-term vectors."""
    vectors = unit_rows(vectors)
    topic, terms = vectors[0], vectors[1:]
    if len(terms) == 0:
        return topic
    blend = original_weight * topic + (1.0 - original_weight) * terms.mean(axis=0)
    return unit_rows(blend)[0]

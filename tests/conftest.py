"""Keep the suite offline: no embedding model is downloaded unless a test asks for one."""
import pytest

from config import settings
from services import semantic


@pytest.fixture(autouse=True)
def no_embedding_model(monkeypatch):
    monkeypatch.setattr(settings, "SEMANTIC_ENABLED", False)
    semantic.reset()
    yield
    semantic.reset()


@pytest.fixture(autouse=True)
def _no_gemini_key(monkeypatch):
    """Tests must never call the real Gemini API, even with a key in .env."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

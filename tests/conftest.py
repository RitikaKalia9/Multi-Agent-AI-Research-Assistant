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

"""Réglages communs des tests."""
import pytest


@pytest.fixture(autouse=True)
def _private_history(tmp_path, monkeypatch):
    """Chaque test a sa propre base : jamais l'historique réel de l'utilisateur."""
    from fatigue_guard import storage

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history-test.db")

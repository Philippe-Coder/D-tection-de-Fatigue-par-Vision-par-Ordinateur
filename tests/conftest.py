"""Réglages communs des tests."""
import pytest


@pytest.fixture(autouse=True)
def _private_history(tmp_path, monkeypatch):
    """Chaque test a sa propre base et son propre dossier d'images d'yeux :
    jamais les données réelles de l'utilisateur."""
    from fatigue_guard import storage
    from fatigue_guard.learning import eyes

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history-test.db")
    monkeypatch.setattr(eyes, "PERSONAL_DIR", tmp_path / "personnel-test")

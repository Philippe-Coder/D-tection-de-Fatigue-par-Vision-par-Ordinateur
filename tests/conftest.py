"""Réglages communs des tests."""
import sys

import pytest


def pytest_sessionfinish(session, exitstatus):
    """Qt : détruit les éléments d'interface restants avant la sortie de Python.

    Sans cela, des widgets créés par les tests (et des destructions encore en
    attente) sont libérés après l'application Qt, ce qui fait planter Python à
    la sortie (0xC0000005), une fois sur deux, alors que tous les tests sont
    passés : le code de retour devient une erreur.
    """
    if "PySide6" not in sys.modules:
        return
    from PySide6 import QtCore, QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture(autouse=True)
def _private_history(tmp_path, monkeypatch):
    """Chaque test a sa propre base et son propre dossier d'images d'yeux :
    jamais les données réelles de l'utilisateur."""
    from fatigue_guard import diagnostics, storage
    from fatigue_guard.learning import eyes

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history-test.db")
    monkeypatch.setattr(eyes, "PERSONAL_DIR", tmp_path / "personnel-test")
    monkeypatch.setattr(diagnostics, "DIAG_DIR", tmp_path / "diagnostics-test")

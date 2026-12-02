"""Point d'entrée de l'interface graphique (le code est dans `fatigue_guard.ui`)."""
from .ui.window import MainWindow, create_app, run_gui

__all__ = ["MainWindow", "create_app", "run_gui"]

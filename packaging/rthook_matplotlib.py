"""Hook d'exécution PyInstaller : remplace matplotlib par un module vide.

`mediapipe.tasks.python.vision` importe `matplotlib.pyplot` au chargement,
uniquement pour une fonction de tracé 3D de débogage (`plot_landmarks`) que
Fatigue Guard n'appelle jamais. Plutôt que de livrer matplotlib et ses
dépendances (~50 Mo), on fournit un module dont tout usage lève une erreur
explicite.
"""
import importlib.util
import sys
import types


class _Missing(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise ImportError("matplotlib n'est pas inclus dans la version installée de Fatigue Guard")


if importlib.util.find_spec("matplotlib") is None:
    for _name in ("matplotlib", "matplotlib.pyplot"):
        sys.modules[_name] = _Missing(_name)
    sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]

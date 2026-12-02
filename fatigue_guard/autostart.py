"""Démarrage automatique à l'ouverture de session Windows.

Une entrée est ajoutée dans la clé « Run » de l'utilisateur courant (HKCU) :
aucun droit administrateur n'est nécessaire et rien n'est installé pour les
autres comptes de la machine.
"""
from __future__ import annotations

import sys
from pathlib import Path

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
ENTRY = "FatigueGuard"
GUI_EXE = "FatigueGuard.exe"   # exécutable graphique de la version installée


def supported() -> bool:
    return sys.platform == "win32"


def build_command(profile: str = "bureau", monitoring: bool = True, port: int | None = None) -> str:
    """Commande lancée à l'ouverture de session.

    `pythonw.exe` évite la fenêtre de console. Avec `monitoring`, la
    surveillance démarre tout de suite ; sinon l'application attend dans la
    zone de notification.
    """
    args = ["gui", "--minimized" if monitoring else "--tray", "--profile", profile]
    if port:
        args += ["--port", str(port)]
    exe = Path(sys.executable)
    if getattr(sys, "frozen", False):
        # Version installée : l'exécutable graphique (sans console), à côté de la console.
        return f'"{exe.with_name(GUI_EXE)}" ' + " ".join(args)
    windowless = exe.with_name("pythonw.exe")
    launcher = windowless if windowless.exists() else exe
    return f'"{launcher}" -m fatigue_guard ' + " ".join(args)


def current() -> str | None:
    """Commande enregistrée, ou None si le démarrage automatique est désactivé."""
    if not supported():
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            return winreg.QueryValueEx(key, ENTRY)[0]
    except FileNotFoundError:
        return None


def enable(profile: str = "bureau", monitoring: bool = True, port: int | None = None) -> str:
    if not supported():
        raise OSError("Le démarrage automatique n'est disponible que sous Windows.")
    import winreg

    command = build_command(profile, monitoring, port)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
        winreg.SetValueEx(key, ENTRY, 0, winreg.REG_SZ, command)
    return command


def disable() -> bool:
    """Retire l'entrée ; renvoie False si elle n'existait pas."""
    if not supported():
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, ENTRY)
        return True
    except FileNotFoundError:
        return False

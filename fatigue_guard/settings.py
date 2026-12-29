"""Réglages de l'utilisateur, conservés entre deux lancements.

Stockés en JSON dans `~/.fatigue_guard/settings.json`. Un fichier absent,
illisible ou partiel n'empêche jamais le lancement : chaque valeur manquante
ou invalide reprend sa valeur par défaut.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .config import DATA_DIR, DEFAULT_PROFILE, PROFILES

SETTINGS_PATH = DATA_DIR / "settings.json"

VOLUMES = ("faible", "normal", "fort")
NOTIFY_LEVELS = ("toutes", "importantes", "alarmes")
THEMES = ("systeme", "sombre", "clair")
MODES = ("personnel", "supervision")


@dataclass
class Settings:
    profile: str = DEFAULT_PROFILE
    camera: int = 0
    sound: bool = True
    volume: str = "normal"
    fullscreen_alarm: bool = True      # alarme plein écran à acquitter en cas de sommeil
    notify: str = "importantes"        # notifications Windows quand la fenêtre est cachée
    show_video: bool = True            # faux = mode discret, la vidéo n'est jamais affichée
    show_landmarks: bool = True        # points du visage dessinés sur la vidéo
    mini_window: bool = False          # mini-fenêtre flottante, toujours visible
    mini_pos: list[int] | None = None  # position de la mini-fenêtre (x, y)
    start_on_launch: bool = False      # démarrer la surveillance dès l'ouverture
    detect_phone: bool = True          # repérer un téléphone en main (selon le profil)
    learn_feedback: bool = True        # retours sur les alertes et ajustements appris
    learn_portrait: bool = True        # repères personnels appris d'une session à l'autre
    diagnostic_log: bool = False       # journal de diagnostic : chiffres de l'usage réel
    alarm_auto_stop: bool = True       # l'alarme s'arrête quand on rouvre les yeux
    mode: str = "personnel"            # personnel (une personne) | supervision (plusieurs)
    pause_min: int = 15                # durée du bouton « Pause »
    theme: str = "systeme"             # systeme | sombre | clair
    onboarded: bool = False            # assistant de premier lancement terminé

    def validate(self) -> Settings:
        defaults = Settings()
        if self.theme not in THEMES:
            self.theme = defaults.theme
        if self.mode not in MODES:
            self.mode = defaults.mode
        if self.profile not in PROFILES:
            self.profile = defaults.profile
        if not isinstance(self.camera, int) or not 0 <= self.camera <= 9:
            self.camera = defaults.camera
        if self.volume not in VOLUMES:
            self.volume = defaults.volume
        if self.notify not in NOTIFY_LEVELS:
            self.notify = defaults.notify
        if not isinstance(self.pause_min, int) or not 1 <= self.pause_min <= 240:
            self.pause_min = defaults.pause_min
        if not (isinstance(self.mini_pos, list) and len(self.mini_pos) == 2
                and all(isinstance(v, int) for v in self.mini_pos)):
            self.mini_pos = None
        for f in fields(self):
            if f.type == "bool" and not isinstance(getattr(self, f.name), bool):
                setattr(self, f.name, getattr(defaults, f.name))
        return self


def load(path: Path | None = None) -> Settings:
    path = path or SETTINGS_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    if not isinstance(raw, dict):
        return Settings()
    known = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in raw.items() if k in known}).validate()


def save(settings: Settings, path: Path | None = None) -> None:
    """Écrit les réglages de façon atomique (jamais de fichier à moitié écrit)."""
    path = path or SETTINGS_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(settings), indent=2, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass  # un réglage non sauvegardé ne doit jamais faire planter l'application

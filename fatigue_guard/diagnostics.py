"""Journal de diagnostic : les mesures de l'usage réel, pour corriger les fausses alertes.

Facultatif, désactivé par défaut (Réglages → Système). Pendant la surveillance
ordinaire, chaque image analysée donne une ligne de CHIFFRES : angles de la
tête, lecture des yeux et de la bouche, qualité de l'image, état, alertes. Vos
clics « Fausse alerte » / « C'était juste » y sont notés au moment où ils ont
lieu. Aucune image n'est enregistrée.

Le format est celui du test guidé (evaluation.py) : un journal se rejoue tel
quel dans l'analyse (`evaluation.replay_rows`), ce qui permet de voir pourquoi
une alerte s'est déclenchée et de vérifier qu'une correction la supprime sur
vos vraies données, sans refaire la scène devant la caméra.

Fichiers : ~/.fatigue_guard/diagnostics/diagnostic_<date>.csv ; les plus anciens
sont effacés au-delà de KEEP_FILES. Environ 15 Mo par heure à 15 images/s.
"""
from __future__ import annotations

import csv
import threading
import time
from datetime import datetime
from pathlib import Path

from .config import DATA_DIR
from .evaluation import FIELDS as EVAL_FIELDS
from .evaluation import markers

DIAG_DIR = DATA_DIR / "diagnostics"
KEEP_FILES = 20
FLUSH_S = 2.0
FIELDS = EVAL_FIELDS + ["profile", "quality", "denoise", "degraded", "fps", "event"]
SIGNALS = ("eye_mediapipe", "eye_cnn", "eye_fused", "ear", "ear3d", "mouth", "pitch_raw",
           "yaw_raw", "roll_raw", "gaze_h", "distance_cm", "jaw", "eye_level", "eye_spread")


def folder(root: Path | None = None) -> Path:
    return root or DIAG_DIR


def journals(root: Path | None = None) -> list[Path]:
    return sorted(folder(root).glob("diagnostic_*.csv"))


def _clean(value):
    return round(value, 4) if isinstance(value, float) else value


class DiagnosticLog:
    """Un fichier par session. Écriture depuis le moteur ; événements depuis l'interface."""

    def __init__(self, root: Path | None = None, header: str = ""):
        out = folder(root)
        out.mkdir(parents=True, exist_ok=True)
        self.path = out / f"diagnostic_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS, extrasaction="ignore")
        self._writer.writeheader()
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._last_flush = self._t0
        self.rows = 0
        if header:
            self.event(header)
        for old in journals(root)[:-KEEP_FILES]:
            old.unlink(missing_ok=True)

    def _t(self, monotonic: float | None = None) -> float:
        return round((monotonic if monotonic is not None else time.monotonic()) - self._t0, 3)

    def frame(self, now: float, snap, signals: dict, face_present: bool, *, profile: str,
              quality: str, denoise: bool, degraded: bool, fps: float) -> None:
        row = {"t": self._t(now), "step": "usage", "phase": "hold",
               "face": int(face_present), "pitch": snap.pitch, "yaw": snap.yaw,
               "roll": snap.roll, "eyes_closed_s": snap.eyes_closed_s, "perclos": snap.perclos,
               "state": snap.state, "vigilance": snap.vigilance, "phone": int(snap.phone),
               "hand_mouth": int(snap.hand_mouth), "eyes_hidden": int(snap.eyes_hidden),
               "alerts": "|".join(markers(snap)), "profile": profile, "quality": quality,
               "denoise": int(denoise), "degraded": int(degraded), "fps": round(fps, 1)}
        if face_present:
            for key in SIGNALS:
                row[key] = signals.get(key)
        self._write(row, now)

    def event(self, text: str, at: float | None = None) -> None:
        """Événement daté (retour sur une alerte, recalibrage…) : ligne sans mesure.

        `at` : instant (time.monotonic) de l'événement ; par défaut, maintenant.
        """
        self._write({"t": self._t(at), "step": "usage", "phase": "hold", "face": "",
                     "event": text}, None)

    def _write(self, row: dict, now: float | None) -> None:
        with self._lock:
            if self._file.closed:
                return
            self._writer.writerow({k: _clean(v) for k, v in row.items()})
            self.rows += 1
            t = now if now is not None else time.monotonic()
            if t - self._last_flush >= FLUSH_S:
                self._file.flush()
                self._last_flush = t

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()

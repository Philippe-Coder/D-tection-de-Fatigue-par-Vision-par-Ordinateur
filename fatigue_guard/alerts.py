"""Alertes sonores (sons générés localement, lecture non bloquante).

`play(level)` joue un son une fois ; `loop(level)` le répète jusqu'à `stop()`
(utilisé par l'alarme plein écran, qui sonne tant qu'on ne l'a pas acquittée).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import wave
from pathlib import Path

import numpy as np

from .config import DATA_DIR

SOUND_DIR = DATA_DIR / "sounds"
RATE = 22050
LEVELS = ("info", "warn", "alarm", "siren")
VOLUME_GAIN = {"faible": 0.3, "normal": 0.65, "fort": 1.0}

_loop_stop: threading.Event | None = None


def _tone(freq: float, dur: float, volume: float) -> np.ndarray:
    t = np.linspace(0.0, dur, int(RATE * dur), endpoint=False)
    wave_ = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
    fade = max(1, int(RATE * 0.012))
    env = np.ones_like(t)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return volume * wave_ * env / 1.3


def _silence(dur: float) -> np.ndarray:
    return np.zeros(int(RATE * dur))


def _build(level: str) -> np.ndarray:
    if level == "siren":   # escalade : plus aigu, plus rapide, sans pause
        beep = np.concatenate([_tone(1760, 0.09, 1.0), _silence(0.02),
                               _tone(1320, 0.09, 1.0), _silence(0.02)])
        return np.tile(beep, 6)
    if level == "alarm":   # sirène insistante
        beep = np.concatenate([_tone(1320, 0.14, 0.95), _silence(0.05),
                               _tone(990, 0.14, 0.95), _silence(0.05)])
        return np.tile(beep, 4)
    if level == "warn":
        return np.concatenate([_tone(880, 0.16, 0.6), _silence(0.07), _tone(660, 0.22, 0.6)])
    return np.concatenate([_tone(784, 0.12, 0.35), _tone(1047, 0.2, 0.35)])


def sound_path(level: str, volume: str = "normal") -> Path:
    level = level if level in LEVELS else "info"
    volume = volume if volume in VOLUME_GAIN else "normal"
    # La sirène d'escalade ignore le volume choisi : elle doit réveiller.
    gain = 1.0 if level == "siren" else VOLUME_GAIN[volume]
    path = SOUND_DIR / f"{level}_{volume}.wav"
    if not path.exists():
        SOUND_DIR.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(_build(level) * gain, -1, 1) * 32767).astype("<i2")
        tmp = path.with_suffix(".tmp")
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        tmp.replace(path)
    return path


def _player() -> str | None:
    for name in ("afplay", "paplay", "aplay"):
        exe = shutil.which(name)
        if exe:
            return exe
    return None


def play(level: str, volume: str = "normal") -> None:
    """Joue le son du niveau donné sans bloquer ; ne lève jamais d'exception."""
    if _loop_stop is not None:
        return  # une alarme en boucle est en cours : elle a la priorité
    try:
        path = str(sound_path(level, volume))
        if sys.platform == "win32":
            import winsound

            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC
                               | winsound.SND_NODEFAULT)
            return
        exe = _player()
        if exe:
            subprocess.Popen([exe, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:
        pass


def loop(level: str = "alarm", volume: str = "normal") -> None:
    """Répète le son jusqu'à `stop()` (remplace une boucle déjà en cours)."""
    global _loop_stop
    stop()
    try:
        path = str(sound_path(level, volume))
        if sys.platform == "win32":
            import winsound

            _loop_stop = threading.Event()
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC
                               | winsound.SND_LOOP | winsound.SND_NODEFAULT)
            return
        exe = _player()
        if exe is None:
            return
        event = _loop_stop = threading.Event()

        def run() -> None:
            while not event.is_set():
                proc = subprocess.Popen([exe, path], stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL)
                while proc.poll() is None:
                    if event.wait(0.1):
                        proc.terminate()
                        return

        threading.Thread(target=run, name="alarm-loop", daemon=True).start()
    except Exception:
        _loop_stop = None


def stop() -> None:
    """Arrête la boucle en cours, s'il y en a une."""
    global _loop_stop
    event, _loop_stop = _loop_stop, None
    if event is None:
        return
    event.set()
    if sys.platform == "win32":
        try:
            import winsound

            winsound.PlaySound(None, 0)
        except Exception:
            pass


def looping() -> bool:
    return _loop_stop is not None

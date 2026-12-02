"""Qualité de l'image : ce qui rend la détection peu fiable.

Deux usages :
  - `assess()` : contrôle instantané de l'assistant de premier lancement ;
  - `QualityMonitor` : pendant la surveillance, signale un problème qui dure
    (pièce sombre, contre-jour, flou, visage trop loin, caméra trop lente)
    avec un conseil concret. Hystérésis et délais évitent qu'il clignote.
Seuls des chiffres sont calculés : aucune image n'est conservée.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ------------------------------------------------------------------ assistant
# Luminosité 0-255 du visage, largeur du visage relative à l'image.
DARK_LEVEL = 70
BRIGHT_LEVEL = 215
FACE_MIN_W = 0.16
FACE_MAX_W = 0.55


def face_box(shape, landmarks: np.ndarray) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    x0, x1 = int(max(0.0, xs.min()) * w), int(min(1.0, xs.max()) * w)
    y0, y1 = int(max(0.0, ys.min()) * h), int(min(1.0, ys.max()) * h)
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def assess(frame_shape, landmarks: np.ndarray | None, gray: np.ndarray) -> dict:
    """Évalue l'éclairage et le cadrage d'une image (fonction pure, testée)."""
    if landmarks is None:
        return {"face": False, "light": "unknown", "framing": "unknown", "brightness": None}
    x0, y0, x1, y1 = face_box(frame_shape, landmarks)
    face = gray[y0:y1, x0:x1]
    brightness = float(face.mean()) if face.size else float(gray.mean())
    light = "dark" if brightness < DARK_LEVEL else "bright" if brightness > BRIGHT_LEVEL else "ok"
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    width = float(xs.max() - xs.min())
    cx, cy = float(xs.mean()), float(ys.mean())
    if width < FACE_MIN_W:
        framing = "far"
    elif width > FACE_MAX_W:
        framing = "close"
    elif not (0.28 <= cx <= 0.72 and 0.22 <= cy <= 0.78):
        framing = "off"
    else:
        framing = "ok"
    return {"face": True, "light": light, "framing": framing, "brightness": brightness}


# ------------------------------------------------------------------ mesures
SHARPNESS_SIZE = 96   # le visage est ramené à cette taille : netteté comparable


def measure(gray: np.ndarray, landmarks: np.ndarray | None) -> dict:
    """Luminosité (visage, fond, image), netteté et taille du visage."""
    frame = float(gray.mean())
    if landmarks is None:
        return {"face": False, "frame": frame, "face_light": None, "background": None,
                "sharpness": None, "width": None}
    x0, y0, x1, y1 = face_box(gray.shape, landmarks)
    roi = gray[y0:y1, x0:x1]
    face_sum, face_n = float(roi.sum()), roi.size
    rest_n = gray.size - face_n
    background = (float(gray.sum()) - face_sum) / rest_n if rest_n > 0 else frame
    sharpness = None
    if roi.shape[0] >= 24 and roi.shape[1] >= 24:
        small = cv2.resize(roi, (SHARPNESS_SIZE, SHARPNESS_SIZE), interpolation=cv2.INTER_AREA)
        sharpness = float(cv2.Laplacian(small, cv2.CV_64F).var())
    xs = landmarks[:, 0]
    return {"face": True, "frame": frame, "face_light": face_sum / max(face_n, 1),
            "background": background, "sharpness": sharpness,
            "width": float(xs.max() - xs.min())}


# ------------------------------------------------------------------ surveillance
@dataclass(frozen=True)
class Issue:
    code: str
    title: str
    advice: str
    icon: str


ISSUES = {i.code: i for i in (
    Issue("dark", "Image trop sombre",
          "La détection des yeux devient moins fiable. Allumez une lumière face à vous.",
          "brightness"),
    Issue("backlight", "Contre-jour",
          "Une lumière derrière vous assombrit votre visage. Éclairez votre visage ou "
          "tournez-vous.", "brightness"),
    Issue("bright", "Visage surexposé",
          "Trop de lumière directe sur votre visage : atténuez-la ou éloignez la lampe.",
          "brightness"),
    Issue("far", "Visage trop loin",
          "Rapprochez-vous de la caméra : vos yeux sont trop petits pour être bien analysés.",
          "ruler"),
    Issue("blurry", "Image floue",
          "Nettoyez l'objectif de la caméra, ou restez un peu plus immobile.", "camera"),
    Issue("slow", "Caméra trop lente",
          "Trop peu d'images par seconde : des clignements peuvent être manqués. Améliorez "
          "l'éclairage ou fermez les applications gourmandes.", "timer"),
)}
PRIORITY = ("dark", "backlight", "bright", "far", "blurry", "slow")

# (seuil de déclenchement, seuil de retour à la normale) : l'écart évite le clignotement.
DARK_FACE = (60, 72)
DARK_FRAME = (40, 52)          # sans visage : souvent parce qu'il fait trop sombre
BACKLIGHT_GAP = (70, 55)       # fond plus lumineux que le visage, de tant de niveaux
BACKLIGHT_BG = 160
BRIGHT_FACE = (225, 212)
FAR_WIDTH = (0.11, 0.13)
BLUR = (12.0, 20.0)            # variance du laplacien sur le visage ramené à 96 px
SLOW_FPS = (8.0, 10.0)


class QualityMonitor:
    """Signale un problème d'image qui dure, et le retire quand il est corrigé."""

    SAMPLE_S = 0.5     # une mesure toutes les 0,5 s suffit
    RAISE_S = 6.0      # le problème doit durer pour être signalé
    CLEAR_S = 3.0      # et l'image rester bonne pour qu'il disparaisse

    def __init__(self):
        self.active: set[str] = set()
        self.metrics: dict = {}
        self._bad_since: dict[str, float] = {}
        self._good_since: dict[str, float] = {}
        self._last = float("-inf")

    @property
    def issue(self) -> Issue | None:
        for code in PRIORITY:
            if code in self.active:
                return ISSUES[code]
        return None

    def due(self, t: float) -> bool:
        return t - self._last >= self.SAMPLE_S

    def update(self, t: float, gray: np.ndarray, landmarks: np.ndarray | None,
               fps: float) -> Issue | None:
        self._last = t
        self.metrics = m = measure(gray, landmarks)
        m["fps"] = fps
        for code, bad in self._conditions(m, fps).items():
            if bad is None:          # non mesurable sur cette image : on garde l'état
                continue
            if bad:
                self._good_since.pop(code, None)
                since = self._bad_since.setdefault(code, t)
                if t - since >= self.RAISE_S:
                    self.active.add(code)
            else:
                self._bad_since.pop(code, None)
                since = self._good_since.setdefault(code, t)
                if t - since >= self.CLEAR_S:
                    self.active.discard(code)
        return self.issue

    def _limit(self, code: str, pair):
        return pair[1] if code in self.active else pair[0]

    def _conditions(self, m: dict, fps: float) -> dict[str, bool | None]:
        lim = self._limit
        if not m["face"]:
            return {"dark": m["frame"] < lim("dark", DARK_FRAME), "backlight": None,
                    "bright": None, "far": None, "blurry": None,
                    "slow": fps < lim("slow", SLOW_FPS) if fps > 0 else None}
        face, bg = m["face_light"], m["background"]
        return {
            "dark": face < lim("dark", DARK_FACE),
            "backlight": bg > BACKLIGHT_BG and bg - face > lim("backlight", BACKLIGHT_GAP),
            "bright": face > lim("bright", BRIGHT_FACE),
            "far": m["width"] < lim("far", FAR_WIDTH),
            "blurry": (m["sharpness"] < lim("blurry", BLUR)
                       if m["sharpness"] is not None else None),
            "slow": fps < lim("slow", SLOW_FPS) if fps > 0 else None,
        }

    def reset(self) -> None:
        self.__init__()

"""Détection du téléphone dans l'image (MediaPipe Object Detector, EfficientDet-Lite0).

Le modèle reconnaît les 80 classes du jeu COCO ; on ne garde que « cell phone ».
Il tourne quelques fois par seconde seulement (voir engine.py) : un téléphone
ne bouge pas aussi vite qu'un clignement. L'image est analysée en mémoire
puis oubliée, comme pour le visage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detector import ensure_model

PHONE_MODEL_NAME = "efficientdet_lite0.tflite"
PHONE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
                   "efficientdet_lite0/int8/1/efficientdet_lite0.tflite")
PHONE_CLASS = "cell phone"
PHONE_SCORE = 0.45       # en dessous, trop de télécommandes et d'étuis pris pour des téléphones


@dataclass
class Phone:
    score: float
    box: tuple[float, float, float, float]   # x, y, largeur, hauteur, normalisés [0, 1]


def ensure_phone_model(progress=None):
    return ensure_model(PHONE_MODEL_NAME, PHONE_MODEL_URL, "de détection du téléphone", progress)


class PhoneDetector:
    def __init__(self, progress=None, score: float = PHONE_SCORE):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = ensure_phone_model(progress)
        options = vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            max_results=3,
            score_threshold=score,
            category_allowlist=[PHONE_CLASS],
        )
        self._detector = vision.ObjectDetector.create_from_options(options)

    def detect(self, frame_rgb: np.ndarray) -> list[Phone]:
        """Téléphones visibles, le plus probable en premier."""
        h, w = frame_rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(frame_rgb))
        result = self._detector.detect(image)
        phones = []
        for det in result.detections or []:
            score = max((c.score for c in det.categories if c.category_name == PHONE_CLASS),
                        default=0.0)
            if score <= 0:
                continue
            b = det.bounding_box
            phones.append(Phone(float(score), (b.origin_x / w, b.origin_y / h, b.width / w,
                                               b.height / h)))
        phones.sort(key=lambda p: p.score, reverse=True)
        return phones

    def close(self) -> None:
        try:
            self._detector.close()
        except Exception:
            pass

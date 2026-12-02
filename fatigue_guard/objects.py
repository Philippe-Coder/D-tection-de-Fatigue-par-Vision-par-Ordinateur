"""Ce qui entre dans l'image avec le visage : téléphone et mains.

- Téléphone : MediaPipe Object Detector (EfficientDet-Lite0) ; des 80 classes
  du jeu COCO, on ne garde que « cell phone ».
- Main devant la bouche : MediaPipe Hand Landmarker, sur un recadrage autour
  de la bouche (la main y paraît plus grande, et le calcul coûte moins).

Ces détecteurs tournent quelques fois par seconde seulement (voir engine.py).
L'image est analysée en mémoire puis oubliée, comme pour le visage.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detector import ensure_model
from .features import FACE_SIDES, MOUTH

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


# ------------------------------------------------------------------ mains
HAND_MODEL_NAME = "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
# La bouche doit se trouver à l'intérieur de la main d'au moins 5 % de la
# largeur du visage. Mesuré sur des photos publiques : bouches couvertes
# +0,13 à +0,26 ; main sous le menton ou sur la joue (pose de réflexion)
# toujours à l'extérieur, au plus -0,01.
HAND_COVER = 0.05
HAND_CROP = 1.2          # demi-côté du recadrage, en largeurs de visage
HAND_CROP_PX = 256
FACE_MIN_PX = 40


def ensure_hand_model(progress=None):
    return ensure_model(HAND_MODEL_NAME, HAND_MODEL_URL, "de détection des mains", progress)


def mouth_and_width(landmarks: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """Centre de la bouche (pixels) et largeur du visage (pixels)."""
    pts = landmarks[:, :2] * (width, height)
    mouth = (pts[MOUTH[2]] + pts[MOUTH[3]]) / 2.0
    return mouth, float(np.linalg.norm(pts[FACE_SIDES[0]] - pts[FACE_SIDES[1]]))


def hand_covers(hand_px: np.ndarray, mouth: np.ndarray, face_w: float) -> bool:
    """Vrai si la bouche est franchement à l'intérieur de la main (enveloppe convexe)."""
    hull = cv2.convexHull(hand_px.astype(np.float32))
    inside = cv2.pointPolygonTest(hull, (float(mouth[0]), float(mouth[1])), True)
    return inside / max(face_w, 1.0) >= HAND_COVER


class HandDetector:
    def __init__(self, progress=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = ensure_hand_model(progress)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.4,   # main plaquée sur le visage : peu contrastée
            min_hand_presence_confidence=0.4,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

    def covers_mouth(self, frame_rgb: np.ndarray, face_landmarks: np.ndarray) -> bool:
        h, w = frame_rgb.shape[:2]
        mouth, face_w = mouth_and_width(face_landmarks, w, h)
        if face_w < FACE_MIN_PX:
            return False
        half = HAND_CROP * face_w
        x0, y0 = int(max(0, mouth[0] - half)), int(max(0, mouth[1] - half))
        x1, y1 = int(min(w, mouth[0] + half)), int(min(h, mouth[1] + half))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return False
        crop = frame_rgb[y0:y1, x0:x1]
        scale = min(1.0, HAND_CROP_PX / max(crop.shape[:2]))
        if scale < 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ch, cw = crop.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(crop))
        result = self._detector.detect(image)
        for hand in result.hand_landmarks or []:
            pts = np.array([[p.x * cw, p.y * ch] for p in hand]) / scale + (x0, y0)
            if hand_covers(pts, mouth, face_w):
                return True
        return False

    def close(self) -> None:
        try:
            self._detector.close()
        except Exception:
            pass

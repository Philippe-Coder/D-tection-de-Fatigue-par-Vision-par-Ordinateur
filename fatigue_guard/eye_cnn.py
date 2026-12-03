"""CNN d'état des yeux (ouvert / fermé), optionnel.

Le modèle est entraîné par `fatigue-guard train` puis exporté en ONNX. S'il est
absent, l'application fonctionne avec les seules mesures MediaPipe. L'inférence
passe par OpenCV DNN : aucune dépendance lourde à l'exécution.

Le modèle a deux sorties : `logits` (ouvert, fermé) et `features`, les 128
caractéristiques qui précèdent la dernière couche. Un modèle des yeux personnel
(learning/eyes.py, niveau 3) peut remplacer cette dernière couche par une
couche apprise sur vos propres yeux.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .config import MODEL_DIR, PROJECT_MODELS
from .features import eye_frames

INPUT_SIZE = 32
MODEL_NAME = "eye_state.onnx"
LOGITS = "logits"
FEATURES = "features"
FEATURE_SIZE = 128


def find_model() -> Path | None:
    for folder in (PROJECT_MODELS, MODEL_DIR):
        path = folder / MODEL_NAME
        if path.exists():
            return path
    return None


def model_id(path: Path) -> str:
    """Empreinte courte du modèle : une tête personnelle ne vaut que pour lui."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def preprocess(gray: np.ndarray) -> np.ndarray:
    """Recadrage d'œil en niveaux de gris -> tenseur (1, 32, 32) dans [0, 1].

    Même traitement à l'entraînement et à l'inférence.
    """
    img = cv2.resize(gray, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.equalizeHist(img)
    return (img.astype(np.float32) / 255.0)[None, :, :]


def aligned_eye_crops(frame_bgr: np.ndarray, landmarks: np.ndarray, size: int = 64):
    """Recadrages d'yeux en niveaux de gris, redressés à l'horizontale.

    Le CNN a appris sur des yeux à peu près horizontaux : sans redressement,
    une tête penchée sur l'épaule lui présente des yeux en biais.
    """
    h, w = frame_bgr.shape[:2]
    crops = []
    for cx, cy, half, angle in eye_frames(landmarks, w, h):
        if half < 5:
            continue
        m = cv2.getRotationMatrix2D((cx, cy), angle, size / (2.0 * half))
        m[0, 2] += size / 2.0 - cx
        m[1, 2] += size / 2.0 - cy
        crop = cv2.warpAffine(frame_bgr, m, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    return crops


def eye_images(frame_bgr: np.ndarray, landmarks: np.ndarray) -> list[np.ndarray]:
    """Yeux en 32×32 niveaux de gris (uint8), tels qu'ils entrent dans le CNN."""
    return [cv2.resize(c, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
            for c in aligned_eye_crops(frame_bgr, landmarks)]


def softmax_closed(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e[:, 1] / e.sum(axis=1)


class EyeStateCNN:
    def __init__(self, path: Path):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.path = path
        self.has_features = FEATURES in self.net.getUnconnectedOutLayersNames()
        self.head = None          # tête personnelle (learning/eyes.PersonalHead)

    @property
    def personal(self) -> bool:
        return self.head is not None

    @classmethod
    def load(cls, personal: bool = True) -> "EyeStateCNN | None":
        """Charge le CNN, et la tête personnelle si elle existe et vaut pour ce modèle."""
        path = find_model()
        if path is None:
            return None
        try:
            cnn = cls(path)
        except cv2.error:
            return None
        if personal and cnn.has_features:
            from .learning.eyes import load_head

            cnn.head = load_head(model_id(path))
        return cnn

    def infer(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """`batch` (N, 1, 32, 32) -> logits (N, 2) et caractéristiques (N, 128) ou None."""
        self.net.setInput(batch.astype(np.float32))
        if self.has_features:
            logits, feats = self.net.forward([LOGITS, FEATURES])
            return logits.reshape(len(batch), -1), feats.reshape(len(batch), -1)
        return self.net.forward().reshape(len(batch), -1), None

    def closed_probabilities(self, images: list[np.ndarray]) -> np.ndarray:
        """Probabilité « fermé » de chaque image 32×32 (modèle personnel s'il est adopté)."""
        batch = np.stack([preprocess(i) for i in images])
        logits, feats = self.infer(batch)
        if self.head is not None and feats is not None:
            return self.head.predict(feats, logits)
        return softmax_closed(logits)

    def closed_probability(self, frame_bgr: np.ndarray, landmarks: np.ndarray) -> float | None:
        """Probabilité moyenne (0..1) que les yeux soient fermés."""
        images = eye_images(frame_bgr, landmarks)
        if not images:
            return None
        return float(self.closed_probabilities(images).mean())

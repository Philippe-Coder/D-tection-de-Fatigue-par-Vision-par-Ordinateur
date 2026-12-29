"""Plusieurs personnes : détection par tuiles, suivi de chacune, analyse indépendante.

Mesuré (benchmarks/bench_multiface.py, scènes 1280×720 de vrais visages publics) :
le Face Landmarker sur l'image entière ne trouve presque aucun visage de moins de
130 px, parce que son détecteur réduit l'image à 128×128. Sur 6 tuiles qui se
recouvrent, suivies d'un passage sur le recadrage de chaque visage, 93 à 100 %
des visages de 60 px et plus sont trouvés. Le suivi d'une personne coûte
environ 35 ms par image sur un processeur ordinaire : les personnes sont donc
analysées à tour de rôle (voir `PeopleTracker.due`).

Chaque personne a son propre `FatigueAnalyzer` (calibration, compteurs,
alarmes) : ce qui arrive à l'une ne touche jamais les autres. Une personne qui
sort du champ puis revient à la même place retrouve son numéro et son analyse ;
aucune reconnaissance faciale, rien n'est conservé après la session.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import ensure_model

DETECTOR_MODEL_NAME = "blaze_face_short_range.tflite"
DETECTOR_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                      "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")

# Précision par taille du visage (largeur en pixels de l'image analysée), mesurée :
FULL_PX = 90        # au-dessus : yeux lus fermés à tort < 5 % des images
REDUCED_PX = 60     # 60-90 px : 7 à 11 % ; sous 60 px, visage à peine trouvé
DETECT_EVERY_S = 1.0        # recherche de nouveaux visages
LOST_S = 1.5                # sans être vue si longtemps, la personne est « absente »
SEAT_S = 120.0              # revenue à sa place dans ce délai : même personne
MATCH_DIST = 0.6            # appariement : écart des centres < 0,6 largeur de visage
CROP_MARGIN = 1.0           # recadrage : visage + 1 largeur de visage autour
CROP_SIZE = 256
MAX_PEOPLE = 12


def ensure_detector_model(progress=None):
    return ensure_model(DETECTOR_MODEL_NAME, DETECTOR_MODEL_URL, "de détection des visages",
                        progress)


def tier(width_px: float) -> str:
    """« complete », « reduite » (yeux peu fiables) ou « loin » (trop petit)."""
    if width_px >= FULL_PX:
        return "complete"
    if width_px >= REDUCED_PX:
        return "reduite"
    return "loin"


TIER_LABELS = {"complete": "précision complète", "reduite": "précision réduite (loin)",
               "loin": "trop loin pour les yeux"}


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def size(self) -> float:
        return max(self.w, self.h)


def overlap(a: Box, b: Box) -> float:
    """Surface commune rapportée au plus petit des deux cadres (0 à 1)."""
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    smaller = min(a.w * a.h, b.w * b.h)
    return ix * iy / smaller if smaller > 0 else 0.0


def merge_boxes(boxes: list[Box]) -> list[Box]:
    """Un même visage vu par deux tuiles n'est gardé qu'une fois.

    Coupé au bord d'une tuile, un visage donne un cadre partiel, décalé, presque
    entièrement contenu dans le cadre complet vu par la tuile voisine : on garde
    le plus grand (le visage entier).
    """
    keep: list[Box] = []
    for b in sorted(boxes, key=lambda b: -(b.w * b.h)):
        if all(overlap(b, k) < 0.3 for k in keep):
            keep.append(b)
    return keep


def tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """3 × 2 tuiles qui se recouvrent (x, y, largeur, hauteur)."""
    tw, th = int(width / 2.5), int(height / 1.6)
    out = []
    for ty in np.linspace(0, height - th, 2).astype(int):
        for tx in np.linspace(0, width - tw, 3).astype(int):
            out.append((int(tx), int(ty), tw, th))
    return out


def crop_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    """Recadrage carré autour d'un visage, limité à l'image : (x0, y0, x1, y1)."""
    cx, cy = box.center
    half = box.size * (0.5 + CROP_MARGIN)
    return (int(max(0, cx - half)), int(max(0, cy - half)),
            int(min(width, cx + half)), int(min(height, cy + half)))


def to_frame(landmarks: np.ndarray, crop: tuple[int, int, int, int], width: int,
             height: int) -> np.ndarray:
    """Points normalisés dans le recadrage -> points normalisés dans l'image entière."""
    x0, y0, x1, y1 = crop
    out = landmarks.copy()
    out[:, 0] = (x0 + landmarks[:, 0] * (x1 - x0)) / width
    out[:, 1] = (y0 + landmarks[:, 1] * (y1 - y0)) / height
    out[:, 2] = landmarks[:, 2] * (x1 - x0) / width      # profondeur à la même échelle que x
    return out


def box_from_landmarks(landmarks: np.ndarray, width: int, height: int) -> Box:
    xs, ys = landmarks[:, 0] * width, landmarks[:, 1] * height
    return Box(float(xs.min()), float(ys.min()), float(xs.max() - xs.min()),
               float(ys.max() - ys.min()))


@dataclass
class Track:
    """Une personne suivie pendant la session."""

    id: int
    box: Box
    first_seen: float
    last_seen: float
    analyzer: object = None              # FatigueAnalyzer
    landmarker: object = None            # Face Landmarker dédié (mode vidéo)
    label: str = ""
    enabled: bool = True                 # surveillance de cette personne activée
    snapshot: object = None              # dernier état (analyzer.Snapshot)
    last_update: float = -1e9            # dernière analyse
    face: object = None                  # dernier visage (detector.Face), points dans l'image
    alerts: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.label or f"Personne {self.id}"

    def lost_for(self, t: float) -> float:
        return t - self.last_seen

    @property
    def tier(self) -> str:
        return tier(self.box.w)


class PeopleTracker:
    """Associe les visages détectés aux personnes déjà suivies (fonction pure, testée)."""

    def __init__(self, max_people: int = MAX_PEOPLE):
        self.tracks: dict[int, Track] = {}
        self.max_people = max_people
        self._next_id = 1
        self._cursor = 0

    def visible(self, t: float) -> list[Track]:
        return [k for k in self.tracks.values() if k.lost_for(t) <= LOST_S]

    def update(self, t: float, boxes: list[Box]) -> list[Track]:
        """Nouvelles détections : appariement, nouvelles personnes, retour à sa place.

        Renvoie les personnes nouvellement créées.
        """
        free = list(self.tracks.values())
        created = []
        for b in sorted(boxes, key=lambda b: -b.w):
            cx, cy = b.center
            best, best_d = None, None
            for k in free:
                kx, ky = k.box.center
                d = np.hypot(cx - kx, cy - ky) / max(k.box.w, b.w, 1.0)
                # Présente : appariée de près ; partie depuis peu : retour à sa place.
                limit = MATCH_DIST if k.lost_for(t) <= LOST_S else 1.0
                if k.lost_for(t) > SEAT_S:
                    continue
                if d < limit and (best_d is None or d < best_d):
                    best, best_d = k, d
            if best is not None:
                free.remove(best)
                best.box, best.last_seen = b, t
            elif len(self.tracks) < self.max_people:
                k = Track(self._next_id, b, t, t)
                self._next_id += 1
                self.tracks[k.id] = k
                created.append(k)
        for k in [k for k in self.tracks.values() if k.lost_for(t) > SEAT_S]:
            self.forget(k.id)
        return created

    def follow(self, track: Track, t: float, box: Box) -> None:
        """La personne a été retrouvée sur son recadrage : la boîte suit le visage."""
        track.box, track.last_seen = box, t

    def forget(self, track_id: int) -> None:
        k = self.tracks.pop(track_id, None)
        if k is not None and k.landmarker is not None:
            try:
                k.landmarker.close()
            except Exception:  # noqa: BLE001
                pass

    def due(self, t: float, budget: int, primary: int | None = None) -> list[Track]:
        """Personnes à analyser sur cette image : la principale, puis les autres à tour de rôle."""
        candidates = [k for k in self.tracks.values() if k.enabled and k.lost_for(t) <= SEAT_S]
        if not candidates:
            return []
        out = []
        if primary is not None and primary in self.tracks and self.tracks[primary] in candidates:
            out.append(self.tracks[primary])
        others = sorted((k for k in candidates if k not in out), key=lambda k: k.last_update)
        out += others[:max(0, budget - len(out))]
        return out


class FaceSearch:
    """Détecteur de visages MediaPipe sur tuiles : trouve aussi les visages lointains."""

    def __init__(self, progress=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = ensure_detector_model(progress)
        self._detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=mpp.BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.5))

    def find(self, rgb: np.ndarray) -> list[Box]:
        h, w = rgb.shape[:2]
        boxes = []
        for tx, ty, tw, th in tiles(w, h):
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                   data=np.ascontiguousarray(rgb[ty:ty + th, tx:tx + tw]))
            for d in self._detector.detect(image).detections:
                b = d.bounding_box
                boxes.append(Box(tx + b.origin_x, ty + b.origin_y, b.width, b.height,
                                 d.categories[0].score if d.categories else 1.0))
        return merge_boxes(boxes)

    def close(self) -> None:
        try:
            self._detector.close()
        except Exception:  # noqa: BLE001
            pass


class CropLandmarker:
    """Face Landmarker d'une personne, sur son recadrage, en mode vidéo (suivi)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        from .detector import ensure_face_model

        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_buffer=ensure_face_model().read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True))
        self._last_ts = -1

    def detect(self, rgb: np.ndarray, box: Box, timestamp_ms: int):
        """Visage dans le recadrage autour de `box` : detector.Face (points dans l'image) ou None."""
        from .detector import Face

        h, w = rgb.shape[:2]
        crop = crop_box(box, w, h)
        x0, y0, x1, y1 = crop
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        patch = cv2.resize(rgb[y0:y1, x0:x1], (CROP_SIZE, CROP_SIZE),
                           interpolation=cv2.INTER_CUBIC)
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        res = self._lm.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(patch)),
            ts)
        if not res.face_landmarks:
            return None
        pts = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]], np.float32)
        shapes = ({c.category_name: float(c.score) for c in res.face_blendshapes[0]}
                  if res.face_blendshapes else {})
        mats = res.facial_transformation_matrixes
        matrix = np.asarray(mats[0], np.float32) if mats else None
        return Face(to_frame(pts, crop, w, h), shapes, matrix)

    def close(self) -> None:
        try:
            self._lm.close()
        except Exception:  # noqa: BLE001
            pass

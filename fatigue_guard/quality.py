"""Qualité de l'image : ce qui rend la détection peu fiable.

Deux usages :
  - `assess()` : contrôle instantané de l'assistant de premier lancement ;
  - `QualityMonitor` : pendant la surveillance, signale un problème qui dure
    (lunettes de soleil, pièce sombre, contre-jour, flou, visage trop loin,
    caméra trop lente) avec un conseil concret. Hystérésis et délais évitent
    qu'il clignote.
Seuls des chiffres sont calculés : aucune image n'est conservée.

Aucune règle ne juge la lumière sur la luminosité du visage seule : elle dépend
de la couleur de peau autant que de l'éclairage. Mesuré sur 480 visages publics
(FairFace), une telle règle signalait « trop sombre » 32 % des visages à peau
foncée en lumière normale, et « contre-jour » 100 % de ceux devant un mur clair.
On juge donc :
  - l'obscurité sur le BRUIT de l'image (le gain de la caméra monte quand la
    lumière manque, quelle que soit la peau) ;
  - le contre-jour et le flou par rapport à la PERSONNE ELLE-MÊME (son visage
    devient nettement plus sombre ou moins net que d'habitude) ;
  - la surexposition sur la part de pixels saturés.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .features import EYE_CORNERS, LEFT_EYE_LOOP, RIGHT_EYE_LOOP

# ------------------------------------------------------------------ assistant
# Largeur du visage relative à l'image.
FACE_MIN_W = 0.16
FACE_MAX_W = 0.55
# Visage nettement trop sombre pour tout le monde : même les zones les plus
# claires du visage (95e centile) restent sous ce niveau. En lumière normale,
# 95 % des visages à peau foncée mesurés sont au-dessus de 71.
VERY_DARK_FACE = 45
CLIPPED = (0.25, 0.15)     # part de pixels saturés (≥ 250) dans le visage


# ------------------------------------------------------------------ mesures de base
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)

# Ovale intérieur du visage (contour MediaPipe), rétréci pour exclure le fond.
FACE_OVAL_POINTS = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
                    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234,
                    127, 162, 21, 54, 103, 67, 109)


def frame_noise(gray: np.ndarray) -> float:
    """Bruit de l'image (écart-type estimé, méthode d'Immerkær 1996).

    Mesuré en 640×480 : environ 0,3 en lumière normale (95 % des images sous
    0,8), 5 à 7 quand la lumière est divisée par 8 à 16.
    """
    h, w = gray.shape[:2]
    if h < 3 or w < 3:
        return 0.0
    conv = cv2.filter2D(gray.astype(np.float32), -1, _IMMERKAER)
    return float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


def denoise(frame: np.ndarray) -> np.ndarray:
    """Réduction de bruit légère (moyenne 2×2), environ 0,5 ms en 640×480.

    Mesurée sur 480 visages publics dans le noir (lumière divisée par 16) :
    visage trouvé 80 % du temps au lieu de 57 % pour les peaux foncées, 97 %
    au lieu de 92 % pour les peaux brunes, sans dégrader la lecture des yeux.
    Un éclaircissement (gamma, CLAHE) faisait au contraire PIRE : il amplifie
    le bruit autant que le visage.
    """
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _inner_face(gray: np.ndarray, landmarks: np.ndarray):
    """Recadrage autour de l'intérieur du visage et son masque (sans aucun pixel de fond).

    Un fond clair dans les coins du cadre fausse luminosité et netteté, d'autant
    plus que la peau est foncée : mesuré, « image floue » montait à 35 % des
    visages à peau foncée devant un mur clair.
    """
    h, w = gray.shape[:2]
    if landmarks.shape[0] <= max(FACE_OVAL_POINTS):
        x0, y0, x1, y1 = face_box(gray.shape, landmarks)      # points simplifiés (tests)
        roi = gray[y0:y1, x0:x1]
        return roi, np.full(roi.shape, 255, np.uint8)
    poly = landmarks[list(FACE_OVAL_POINTS), :2] * (w, h)
    c = poly.mean(axis=0)
    poly = np.round(c + (poly - c) * 0.8).astype(np.int32)
    x0, y0 = np.clip(poly.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(poly.max(axis=0) + 1, 1, [w, h])
    roi = gray[y0:y1, x0:x1]
    mask = np.zeros(roi.shape, np.uint8)
    cv2.fillPoly(mask, [poly - (x0, y0)], 255)
    return roi, mask


def face_pixels(gray: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Pixels de l'intérieur du visage (ovale rétréci de 20 %, sans coins de fond)."""
    roi, mask = _inner_face(gray, landmarks)
    return roi[mask > 0]


def face_level(pixels: np.ndarray) -> float | None:
    """Zones claires du visage (95e centile) : sert de repère d'exposition."""
    return float(np.percentile(pixels, 95)) if pixels.size >= 50 else None


def robust_sharpness(gray: np.ndarray, landmarks: np.ndarray) -> float | None:
    """Netteté insensible au bruit : énergie des bords à 48 px, rapportée au contraste.

    À 48 px le bruit d'un pixel est moyenné, alors qu'un flou optique efface
    les bords. Mesuré : ~1,5 net, 1,25 avec un flou de 3 px, 1,05 avec 5 px ;
    stable dans le noir (l'ancienne mesure y montait de 92 à 466) et la même
    pour toutes les teintes de peau. Calculée sur l'intérieur du visage seul.
    """
    roi, mask = _inner_face(gray, landmarks)
    if roi.shape[0] < 24 or roi.shape[1] < 24:
        return None
    small = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    inside = cv2.resize(mask, (48, 48), interpolation=cv2.INTER_NEAREST) > 0
    # Le bord du masque n'est pas un trait du visage : on ne garde que l'intérieur.
    inside = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if inside.sum() < 100:
        return None
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)[inside]
    vals = small[inside]
    contrast = float(np.percentile(vals, 95) - np.percentile(vals, 5)) + 1.0
    return float(np.percentile(mag, 90) / contrast)


def face_box(shape, landmarks: np.ndarray) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    x0, x1 = int(max(0.0, xs.min()) * w), int(min(1.0, xs.max()) * w)
    y0, y1 = int(max(0.0, ys.min()) * h), int(min(1.0, ys.max()) * h)
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def assess(frame_shape, landmarks: np.ndarray | None, gray: np.ndarray) -> dict:
    """Évalue l'éclairage et le cadrage d'une image (fonction pure, testée).

    « dark » : image bruitée (la caméra amplifie faute de lumière) ou visage très
    sombre pour tout le monde ; jamais sur la seule luminosité moyenne, qui
    dépend de la couleur de peau.
    """
    if landmarks is None:
        return {"face": False, "light": "unknown", "framing": "unknown", "brightness": None}
    x0, y0, x1, y1 = face_box(frame_shape, landmarks)
    face = gray[y0:y1, x0:x1]
    brightness = float(face.mean()) if face.size else float(gray.mean())
    pixels = face_pixels(gray, landmarks)
    level = face_level(pixels)
    clipped = float((pixels >= 250).mean()) if pixels.size else 0.0
    dark = frame_noise(gray) >= NOISE_DARK[0] or (level is not None and level < VERY_DARK_FACE)
    light = "dark" if dark else "bright" if clipped > CLIPPED[0] else "ok"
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
# Peau de référence pour les yeux : bas des joues et front, hors des verres.
SKIN_POINTS = (205, 425, 151)
EYE_MIN_PX = 10       # en dessous, l'œil est trop petit pour juger
SKIN_MIN_LEVEL = 40   # visage trop sombre : pas de verdict


def _median_patch(gray: np.ndarray, x: float, y: float, half: int) -> np.ndarray:
    h, w = gray.shape[:2]
    x, y = int(round(x)), int(round(y))
    return gray[max(0, y - half):min(h, y + half + 1), max(0, x - half):min(w, x + half + 1)]


def eye_cover(gray: np.ndarray, landmarks: np.ndarray) -> tuple[float, float] | None:
    """Indices de lunettes de soleil : (luminosité des yeux, contraste des yeux).

    Les deux sont rapportés à la peau du visage, donc indépendants de
    l'éclairage et de la couleur de peau. Un œil nu, même sombre, garde du
    contraste (blanc de l'œil, iris, cils) ; un verre teinté est sombre ET
    uniforme. Mesuré sur des photos publiques : les verres sombres donnent
    luminosité < 0,45 et contraste < 0,36 ; aucun œil nu ou fermé n'est
    descendu sous 0,39 de contraste. Les verres miroir, qui reflètent la
    scène, ne sont pas reconnus. None si l'image ne permet pas de juger.
    """
    h, w = gray.shape[:2]
    pts = landmarks[:, :2] * (w, h)
    eye_w = float(np.linalg.norm(pts[EYE_CORNERS[0][0]] - pts[EYE_CORNERS[0][1]]))
    if eye_w < EYE_MIN_PX:
        return None
    skin = []
    for i in SKIN_POINTS:
        p = _median_patch(gray, *pts[i], max(2, int(eye_w * 0.25)))
        if p.size:
            skin.append(float(np.median(p)))
    ref = max(skin, default=0.0)
    if ref < SKIN_MIN_LEVEL:
        return None
    levels, spreads = [], []
    for loop, (a, b) in zip((RIGHT_EYE_LOOP, LEFT_EYE_LOOP), EYE_CORNERS):
        c = pts[list(loop)].mean(axis=0)
        half = max(2, int(float(np.linalg.norm(pts[a] - pts[b])) * 0.45))
        crop = _median_patch(gray, c[0], c[1], half)
        if crop.size < 16:
            return None
        lo, mid, hi = np.percentile(crop, (10, 50, 90))
        levels.append(float(mid) / ref)
        spreads.append(float(hi - lo) / ref)
    # Les deux yeux doivent être couverts : on garde le plus « visible » des deux.
    return max(levels), max(spreads)


def measure(gray: np.ndarray, landmarks: np.ndarray | None) -> dict:
    """Bruit, luminosité (visage, fond, image), netteté, taille du visage, verres teintés."""
    frame = float(gray.mean())
    noise = frame_noise(gray)
    if landmarks is None:
        return {"face": False, "frame": frame, "noise": noise, "face_light": None,
                "face_level": None, "clipped": None, "background": None, "sharpness": None,
                "width": None, "eye_level": None, "eye_spread": None}
    x0, y0, x1, y1 = face_box(gray.shape, landmarks)
    roi = gray[y0:y1, x0:x1]
    face_sum, face_n = float(roi.sum()), roi.size
    rest_n = gray.size - face_n
    background = (float(gray.sum()) - face_sum) / rest_n if rest_n > 0 else frame
    pixels = face_pixels(gray, landmarks)
    xs = landmarks[:, 0]
    cover = eye_cover(gray, landmarks)
    return {"face": True, "frame": frame, "noise": noise, "face_light": face_sum / max(face_n, 1),
            "face_level": face_level(pixels),
            "clipped": float((pixels >= 250).mean()) if pixels.size else None,
            "background": background, "sharpness": robust_sharpness(gray, landmarks),
            "width": float(xs.max() - xs.min()),
            "eye_level": cover[0] if cover else None, "eye_spread": cover[1] if cover else None}


# ------------------------------------------------------------------ surveillance
@dataclass(frozen=True)
class Issue:
    code: str
    title: str
    advice: str
    icon: str


ISSUES = {i.code: i for i in (
    Issue("sunglasses", "Lunettes de soleil",
          "Vos yeux ne sont pas visibles : la fermeture des yeux n'est plus surveillée, "
          "seulement la tête et les bâillements. Retirez-les si vous le pouvez.", "eye"),
    Issue("dark", "Image trop sombre",
          "La lecture des yeux devient moins fiable : la surveillance s'appuie aussi sur les "
          "mouvements de la tête. Allumez une lumière face à vous.", "brightness"),
    Issue("backlight", "Contre-jour",
          "Une lumière derrière vous assombrit votre visage. Éclairez votre visage ou "
          "tournez-vous.", "brightness"),
    Issue("bright", "Visage surexposé",
          "Trop de lumière directe sur votre visage : atténuez-la ou éloignez la lampe.",
          "brightness"),
    Issue("far", "Visage trop loin",
          "Vos yeux sont trop petits pour être bien lus : la surveillance s'appuie aussi sur "
          "les mouvements de la tête. Rapprochez-vous de la caméra.", "ruler"),
    Issue("blurry", "Image floue",
          "La lecture des yeux devient moins fiable : la surveillance s'appuie aussi sur les "
          "mouvements de la tête. Nettoyez l'objectif, ou restez un peu plus immobile.",
          "camera"),
    Issue("slow", "Caméra trop lente",
          "Trop peu d'images par seconde : des clignements peuvent être manqués. Améliorez "
          "l'éclairage ou fermez les applications gourmandes.", "timer"),
)}
PRIORITY = ("sunglasses", "dark", "backlight", "bright", "far", "blurry", "slow")

# (seuil de déclenchement, seuil de retour à la normale) : l'écart évite le clignotement.
SUN_LEVEL = (0.45, 0.50)       # yeux sombres par rapport à la peau…
SUN_SPREAD = (0.36, 0.42)      # …et uniformes (voir eye_cover)
# Obscurité : bruit de l'image. Mesuré : la détection du visage commence à
# décrocher vers 6, pour toutes les teintes (peau foncée lumière ÷8, claire ÷33).
NOISE_DARK = (6.0, 5.0)
DARK_FRAME = (40, 52)          # sans visage : souvent parce qu'il fait trop sombre
# Par rapport aux repères de la personne pendant la session (son visage habituel) :
DARK_DROP = (0.45, 0.55)       # visage tombé sous 45 % de son niveau habituel
BACKLIGHT_DROP = (0.65, 0.75)  # visage sous 65 % de l'habitude, fond lumineux
BACKLIGHT_BG = 170
BACKLIGHT_EXTREME = (50, 200)  # sans repère : visage < 50 devant un fond > 200
FAR_WIDTH = (0.125, 0.14)      # mesuré : sous ~80 px de large (en 640), visage perdu
BLUR_DROP = (0.75, 0.85)       # netteté sous 75 % de l'habitude
BLUR_ABS = (0.85, 0.95)        # sans repère : netteté robuste (95 % des visages nets > 0,96)
SLOW_FPS = (8.0, 10.0)
# Réduction de bruit avant la détection : au-delà de ce bruit (aucune image en
# lumière normale ne l'atteint). Mesuré : dans le noir, visages à peau foncée
# trouvés à 80 % au lieu de 57 % (lumière ÷16), sans effet sur la lecture des yeux.
DENOISE_NOISE = (1.0, 0.8)
REFERENCE_SAMPLES = 120        # repères : 1 min de mesures (une toutes les 0,5 s)
REFERENCE_MIN = 10             # 5 s de bonnes mesures avant de s'y fier


class QualityMonitor:
    """Signale un problème d'image qui dure, et le retire quand il est corrigé."""

    SAMPLE_S = 0.5     # une mesure toutes les 0,5 s suffit
    RAISE_S = 6.0      # le problème doit durer pour être signalé
    CLEAR_S = 3.0      # et l'image rester bonne pour qu'il disparaisse
    # Les lunettes changent l'analyse des yeux : on réagit plus vite, dans les deux sens.
    TIMING = {"sunglasses": (2.0, 2.0)}

    def __init__(self):
        self.active: set[str] = set()
        self.metrics: dict = {}
        self._bad_since: dict[str, float] = {}
        self._good_since: dict[str, float] = {}
        self._last = float("-inf")
        # Repères de la personne pendant la session : niveau du visage et netteté
        # quand l'image est bonne. Ils rendent le jugement indépendant de la peau.
        self._levels: deque[float] = deque(maxlen=REFERENCE_SAMPLES)
        self._sharps: deque[float] = deque(maxlen=REFERENCE_SAMPLES)
        self.denoise = False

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
        limit = DENOISE_NOISE[1] if self.denoise else DENOISE_NOISE[0]
        self.denoise = m["noise"] >= limit
        conditions = self._conditions(m, fps)
        self._learn_reference(m, conditions)
        for code, bad in conditions.items():
            if bad is None:          # non mesurable sur cette image : on garde l'état
                continue
            raise_s, clear_s = self.TIMING.get(code, (self.RAISE_S, self.CLEAR_S))
            if bad:
                self._good_since.pop(code, None)
                since = self._bad_since.setdefault(code, t)
                if t - since >= raise_s:
                    self.active.add(code)
            else:
                self._bad_since.pop(code, None)
                since = self._good_since.setdefault(code, t)
                if t - since >= clear_s:
                    self.active.discard(code)
        return self.issue

    @property
    def sunglasses(self) -> bool:
        return "sunglasses" in self.active

    @property
    def degraded(self) -> bool:
        """Yeux moins lisibles (sombre, flou, visage loin) : renfort par la tête."""
        return bool(self.active & {"dark", "blurry", "far"})

    @property
    def reference(self) -> tuple[float | None, float | None]:
        """(niveau habituel du visage, netteté habituelle) de la session, ou None."""
        def ref(values):
            return float(np.percentile(values, 75)) if len(values) >= REFERENCE_MIN else None
        return ref(self._levels), ref(self._sharps)

    def _learn_reference(self, m: dict, conditions: dict) -> None:
        """Les bonnes images de la session deviennent les repères de la personne."""
        image_issues = ("dark", "backlight", "blurry", "far", "bright")
        if not m["face"] or m["noise"] >= NOISE_DARK[1] or self.active & set(image_issues):
            return
        if any(conditions.get(c) for c in image_issues):
            return
        if m["face_level"] is not None:
            self._levels.append(m["face_level"])
        if m["sharpness"] is not None:
            self._sharps.append(m["sharpness"])

    def _limit(self, code: str, pair):
        return pair[1] if code in self.active else pair[0]

    def _conditions(self, m: dict, fps: float) -> dict[str, bool | None]:
        lim = self._limit
        noisy = m["noise"] >= lim("dark", NOISE_DARK)
        if not m["face"]:
            return {"sunglasses": None, "dark": noisy or m["frame"] < lim("dark", DARK_FRAME),
                    "backlight": None, "bright": None, "far": None, "blurry": None,
                    "slow": fps < lim("slow", SLOW_FPS) if fps > 0 else None}
        ref_level, ref_sharp = self.reference
        face, bg, sharp = m["face_level"], m["background"], m["sharpness"]
        level, spread = m["eye_level"], m["eye_spread"]
        dark = noisy
        backlight = None
        if face is not None:
            # Visage très sombre devant un fond clair : c'est un contre-jour, et le
            # conseil n'est pas le même (se tourner, pas allumer une lampe).
            dark = dark or (face < VERY_DARK_FACE and bg <= BACKLIGHT_BG)
            if ref_level is not None:
                drop = face / ref_level
                dark = dark or (drop < lim("dark", DARK_DROP) and bg <= BACKLIGHT_BG)
                backlight = bg > BACKLIGHT_BG and drop < lim("backlight", BACKLIGHT_DROP)
            else:
                backlight = face < BACKLIGHT_EXTREME[0] and bg > BACKLIGHT_EXTREME[1]
        if sharp is None:
            blurry = None
        elif ref_sharp is not None:
            blurry = sharp < lim("blurry", BLUR_DROP) * ref_sharp
        else:
            blurry = sharp < lim("blurry", BLUR_ABS)
        return {
            "sunglasses": (level < lim("sunglasses", SUN_LEVEL)
                           and spread < lim("sunglasses", SUN_SPREAD)
                           if level is not None else None),
            "dark": dark,
            "backlight": backlight,
            "bright": m["clipped"] > lim("bright", CLIPPED) if m["clipped"] is not None else None,
            "far": m["width"] < lim("far", FAR_WIDTH),
            "blurry": blurry,
            "slow": fps < lim("slow", SLOW_FPS) if fps > 0 else None,
        }

    def reset(self) -> None:
        self.__init__()

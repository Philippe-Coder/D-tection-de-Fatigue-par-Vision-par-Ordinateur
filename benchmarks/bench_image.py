"""Banc de robustesse : que deviennent la détection et la lecture des yeux quand l'image se dégrade ?

Usage : python -I bench_image.py <yeux ouverts> <yeux fermés> <résultat.json>
                                 [--denoise=<seuil de bruit>] [--enhance]
Résultats par teinte de peau mesurée (angle ITA des joues) : foncée, brune, claire.
--denoise=1.0 reproduit l'application ; --denoise=0 débruite toutes les images.

Pour chaque photo publique (faces/ouverts, faces/fermes) :
1. on fabrique une « image de webcam » 640×480, visage d'environ 180 px de large ;
2. on garde les photos dont la lecture propre est cohérente avec la catégorie
   (yeux ouverts < 0,30 ; fermés > 0,50) : c'est la vérité de référence ;
3. on applique des dégradations physiques (peu de lumière avec bruit de capteur
   et gain automatique, flou, visage lointain) et on mesure :
   - taux de détection du visage ;
   - erreur des points du visage (en % de la distance entre les yeux) ;
   - séparation yeux ouverts / fermés (AUC) et justesse au seuil 0,5 ;
   - les mesures de qualité de l'application (luminosité, netteté, bruit).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from fatigue_guard.detector import ensure_face_model
from fatigue_guard.eye_cnn import EyeStateCNN
from fatigue_guard.features import metrics_from_face
from fatigue_guard import quality

RNG = np.random.default_rng(0)
W, H, FACE_W = 640, 480, 180


# ------------------------------------------------------------------ détection
class Detector:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=ensure_face_model().read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.cnn = EyeStateCNN.load(personal=False)

    def read(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                           data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            return None
        pts = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]], np.float32)
        shapes = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        mat = np.asarray(res.facial_transformation_matrixes[0], np.float32)
        m = metrics_from_face(pts, shapes, mat, W / H)
        eye_mp = m.eye_closed
        eye = eye_mp
        if self.cnn is not None:
            p = self.cnn.closed_probability(bgr, pts)
            if p is not None:
                eye = 0.5 * eye_mp + 0.5 * p
        return {"pts": pts, "eye": eye, "eye_mp": eye_mp}


def webcam_frame(img, det):
    """Recadre la photo comme une webcam : 640×480, visage d'environ FACE_W px."""
    r = det.read(img)
    if r is None:
        return None
    h, w = img.shape[:2]
    xs, ys = r["pts"][:, 0] * w, r["pts"][:, 1] * h
    scale = FACE_W / max(1.0, xs.max() - xs.min())
    img = cv2.resize(img, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    cx, cy = xs.mean() * scale, ys.mean() * scale
    m = np.float32([[1, 0, W / 2 - cx], [0, 1, H / 2 - cy]])
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ dégradations
def jpeg(img, q=75):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def low_light(img, light, max_gain=4.0, full_well=1200.0, read_noise=4.0):
    """Lumière divisée par 1/light : photons, bruit de photons et de lecture, gain auto."""
    lin = (img.astype(np.float32) / 255.0) ** 2.2 * light
    electrons = RNG.poisson(np.clip(lin, 0, 1) * full_well).astype(np.float32)
    electrons += RNG.normal(0, read_noise, electrons.shape)
    lin = np.clip(electrons / full_well, 0, None)
    # Gain automatique : vise une image normale, mais plafonné (comme une webcam).
    target = 0.18
    gain = min(max_gain, target / max(float(lin.mean()), 1e-4))
    out = np.clip(lin * gain, 0, 1) ** (1 / 2.2)
    return jpeg((out * 255).astype(np.uint8))


def blur(img, sigma):
    return jpeg(cv2.GaussianBlur(img, (0, 0), sigma))


def motion(img, length):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0 / length
    return jpeg(cv2.filter2D(img, -1, k))


def far(img, face_px):
    """Visage plus petit : l'image est réduite puis replacée au centre."""
    s = face_px / FACE_W
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = np.full_like(img, int(img.mean()))
    h, w = small.shape[:2]
    y0, x0 = (H - h) // 2, (W - w) // 2
    out[y0:y0 + h, x0:x0 + w] = small
    return jpeg(out)


CONDITIONS = {"référence": lambda i: jpeg(i)}
for light in (0.5, 0.25, 0.12, 0.06, 0.03, 0.015):
    CONDITIONS[f"lumière ×{light}"] = lambda i, v=light: low_light(i, v)
for s in (1.5, 3.0, 5.0):
    CONDITIONS[f"flou σ={s}"] = lambda i, v=s: blur(i, v)
CONDITIONS["bougé 15 px"] = lambda i: motion(i, 15)
for px in (120, 80, 55, 40):
    CONDITIONS[f"visage {px} px"] = lambda i, v=px: far(i, v)


# ------------------------------------------------------------------ amélioration
def enhance(img):
    """Correction de faible lumière classique : CLAHE sur la luminance, puis gamma.

    ÉCARTÉE après mesure (option --enhance) : elle amplifie le bruit autant que
    le visage, et fait perdre le visage plus souvent dans le noir (peau foncée,
    lumière ÷8 : 64 % de visages trouvés au lieu de 81 %). Gardée pour mémoire.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    mean = float(l.mean())
    if mean < 100:
        gamma = np.log(110 / 255) / np.log(max(mean, 1) / 255)
        lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
        l = cv2.LUT(l, lut)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# Mêmes fonctions que l'application : le banc mesure le code réel.
frame_noise = quality.frame_noise


def prepare(img, threshold):
    """Réduction de bruit de l'application si le bruit dépasse `threshold` (None = jamais)."""
    if threshold is None:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return quality.denoise(img) if frame_noise(gray) >= threshold else img


# ------------------------------------------------------------------ mesures
def noise_level(gray, pts):
    """Bruit estimé sur la joue : écart-type du résidu haute fréquence (MAD)."""
    h, w = gray.shape
    p = pts[205, :2] * (w, h)
    half = 10
    x, y = int(p[0]), int(p[1])
    patch = gray[max(0, y - half):y + half, max(0, x - half):x + half].astype(np.float32)
    if patch.size < 100:
        return None
    resid = patch - cv2.GaussianBlur(patch, (0, 0), 1.5)
    return float(1.4826 * np.median(np.abs(resid - np.median(resid))))


def auc(neg, pos):
    if not neg or not pos:
        return None
    neg, pos = np.array(neg), np.array(pos)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def skin_ita(frame, pts):
    """Angle ITA de la peau (joues), mesure dermatologique de la teinte : plus bas = plus foncé."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = frame.shape[:2]
    vals = []
    for i in (205, 425, 50, 280):          # joues
        x, y = (pts[i, :2] * (w, h)).astype(int)
        patch = lab[max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3)
        if len(patch):
            vals.append(np.median(patch, axis=0))
    L, _, b = np.median(vals, axis=0)
    L = L * 100 / 255
    b = b - 128
    return float(np.degrees(np.arctan2(L - 50, b)))


def tone(ita):
    return "foncée" if ita < -30 else "brune" if ita < 10 else "claire"


TONES = ("foncée", "brune", "claire")


def load_refs(det, folder: Path, closed: int, refs: list):
    for path in sorted(folder.glob("*.jpg")):
        img = cv2.imread(str(path))
        if img is None:
            continue
        frame = webcam_frame(img, det)
        if frame is None:
            continue
        r = det.read(jpeg(frame))
        if r is None:
            continue
        # Référence cohérente avec l'état attendu, sinon photo écartée.
        if (closed and r["eye_mp"] < 0.5) or (not closed and r["eye_mp"] > 0.3):
            continue
        refs.append((frame, closed, r["pts"], tone(skin_ita(frame, r["pts"]))))


def main(open_dir: Path, closed_dir: Path, out: Path, use_enhance: bool, denoise=None):
    det = Detector()
    refs: list = []
    load_refs(det, open_dir, 0, refs)
    load_refs(det, closed_dir, 1, refs)
    for t in TONES:
        n0 = sum(1 for _, c, _, g in refs if g == t and not c)
        n1 = sum(1 for _, c, _, g in refs if g == t and c)
        print(f"Peau {t:<7} : {n0} yeux ouverts, {n1} yeux fermés")
    rows = {}
    f = lambda v, p="{:.2f}": "—" if v is None else p.format(v)  # noqa: E731
    for name, fn in CONDITIONS.items():
        rows[name] = {}
        for t in TONES:
            group = [r for r in refs if r[3] == t]
            if not group:
                continue
            found, errs, eyes, light, sharp, noise, dark = 0, [], {0: [], 1: []}, [], [], [], 0
            noise_seen = []
            for frame, closed, ref_pts, _ in group:
                img = fn(frame)
                if use_enhance:
                    img = enhance(img)
                raw_noise = frame_noise(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                noise_seen.append(raw_noise)
                img = prepare(img, denoise)
                r = det.read(img)
                if r is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                found += 1
                iod = np.linalg.norm((ref_pts[33, :2] - ref_pts[263, :2]) * (W, H))
                errs.append(float(np.linalg.norm((r["pts"][:, :2] - ref_pts[:, :2]) * (W, H),
                                                 axis=1).mean() / iod * 100))
                eyes[closed].append(r["eye"])
                q = quality.measure(gray, r["pts"])
                light.append(q["face_light"])
                dark += q["face_light"] < quality.DARK_FACE[0]   # règle actuelle « trop sombre »
                if q["sharpness"] is not None:
                    sharp.append(q["sharpness"])
                nz = noise_level(gray, r["pts"])
                if nz is not None:
                    noise.append(nz)
            n = len(group)
            rows[name][t] = row = {
                "n": n, "detect": found / n, "err": float(np.median(errs)) if errs else None,
                "auc": auc(eyes[0], eyes[1]),
                "false_closed": (sum(e >= 0.5 for e in eyes[0]) / len(eyes[0])) if eyes[0] else None,
                "closed_seen": (sum(e >= 0.5 for e in eyes[1]) / len(eyes[1])) if eyes[1] else None,
                "open": float(np.median(eyes[0])) if eyes[0] else None,
                "light": float(np.median(light)) if light else None,
                "dark_flag": dark / found if found else None,
                "sharp": float(np.median(sharp)) if sharp else None,
                "noise": float(np.median(noise)) if noise else None,
                "frame_noise": float(np.median(noise_seen)) if noise_seen else None}
            pct = lambda v: f(v if v is None else v * 100, "{:5.1f}")  # noqa: E731
            print(f"{name:<16} {t:<7} visage {pct(row['detect'])} %  points {f(row['err'], '{:5.1f}')} %  "
                  f"ouverts lus fermés {pct(row['false_closed'])} %  fermés vus {pct(row['closed_seen'])} %  "
                  f"AUC {f(row['auc'])}  lum {f(row['light'], '{:4.0f}')}  « sombre » {pct(row['dark_flag'])} %  "
                  f"net {f(row['sharp'], '{:5.0f}')} bruit {f(row['noise'], '{:4.1f}')} "
                  f"bruit image {f(row['frame_noise'], '{:4.1f}')}")
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    threshold = None
    for arg in sys.argv[4:]:
        if arg.startswith("--denoise="):
            threshold = float(arg.split("=", 1)[1])
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), "--enhance" in sys.argv,
         threshold)

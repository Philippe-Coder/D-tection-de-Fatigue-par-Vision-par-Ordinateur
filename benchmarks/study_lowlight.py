"""Faible lumière : quelle préparation de l'image aide vraiment la détection ?

Résultat : la moyenne 2×2 (quality.denoise) gagne, pour 0,5 ms ; le gamma et
le CLAHE font pire ; le débruitage non-local est 1 800 fois plus lent sans faire mieux.

Usage : python -I study_lowlight.py <yeux ouverts> <yeux fermés>
Mesuré sur les peaux foncées et brunes (le cas difficile), puis claires pour contrôle.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bench_image as B  # noqa: E402


def gamma(img, target=110.0):
    mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    if mean >= target:
        return img
    g = np.log(target / 255) / np.log(max(mean, 1) / 255)
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def denoise_fast(img):
    """Lissage préservant les bords (filtre bilatéral), environ 5 ms en 640×480."""
    return cv2.bilateralFilter(img, 7, 40, 5)


def denoise_half(img):
    """Moyenne 2×2 puis retour à la taille : divise le bruit par 2 pour presque rien."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


VARIANTS = {
    "aucune": lambda i: i,
    "gamma seul": gamma,
    "bilatéral": denoise_fast,
    "bilatéral+gamma": lambda i: gamma(denoise_fast(i)),
    "moyenne 2×2": denoise_half,
    "moyenne 2×2+gamma": lambda i: gamma(denoise_half(i)),
    "non-local (lent)": lambda i: cv2.fastNlMeansDenoisingColored(i, None, 7, 7, 5, 15),
}
CONDS = ["lumière ×0.12", "lumière ×0.06", "lumière ×0.03"]


def main(open_dir, closed_dir):
    det = B.Detector()
    refs = []
    B.load_refs(det, Path(open_dir), 0, refs)
    B.load_refs(det, Path(closed_dir), 1, refs)
    # Les mêmes images dégradées pour toutes les variantes (même tirage de bruit).
    degraded = {c: [(B.CONDITIONS[c](f), g) for f, _, _, g in refs] for c in CONDS}
    print(f"{'variante':<20}" + "".join(f"{c[-5:] + ' ' + t[:6]:>14}" for c in CONDS
                                         for t in ("foncée", "brune", "claire")) + "   ms/image")
    for name, fn in VARIANTS.items():
        cells, spent, n = [], 0.0, 0
        for c in CONDS:
            for t in ("foncée", "brune", "claire"):
                imgs = [i for i, g in degraded[c] if g == t]
                found = 0
                for img in imgs:
                    t0 = time.perf_counter()
                    prepared = fn(img)
                    spent += time.perf_counter() - t0
                    n += 1
                    found += det.read(prepared) is not None
                cells.append(f"{found / max(len(imgs), 1) * 100:13.0f}%")
        print(f"{name:<20}" + "".join(cells) + f"   {spent / max(n, 1) * 1000:8.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
